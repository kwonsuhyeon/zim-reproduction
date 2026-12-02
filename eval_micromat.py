"""MicroMat-3K 에서 ZIM 과 SAM 을 평가한다 (CPU 실행 가능, 이어서 실행 가능).

ZIM 저장소의 script/evaluation.py 는 CUDA 전용이라 CPU 에서 돌지 않는다.
이 스크립트는 같은 평가 절차를 CPU 에서 재현한다.
  - 지표 계산은 ZIM 저장소의 eval/metric.py (compute_eval_scores) 를 그대로 가져다 쓴다.
  - 프롬프트는 데이터셋이 제공하는 prompt/*.json 의 point, bbox 를 그대로 쓴다.
  - 모델 호출 방식은 eval/evaluator.py 의 SamEvaluator / ZimEvaluator 와 같다.

MicroMat-3K 는 이미지 237장에 라벨 3,000개가 붙어 있다. 같은 이미지의 라벨은
이미지 임베딩을 한 번만 계산해 재사용한다.

결과는 샘플마다 CSV 한 줄로 바로 기록한다. 중간에 멈춰도 같은 명령으로 이어서 실행되고,
--max-images 를 늘려 다시 실행하면 이미 계산한 샘플은 건너뛴다.

예시:
  python eval_micromat.py --data-type fine --max-images 20
  python eval_micromat.py --summarize-only
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_DIR = Path(os.environ.get("ZIM_REPO_DIR", HERE.parent / "ZIM"))
sys.path.insert(0, str(REPO_DIR))

import onnxruntime  # noqa: E402
from eval.metric import compute_eval_scores, get_gradfilter  # noqa: E402
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402
from zim_anything import ZimPredictor, zim_model_registry  # noqa: E402

WEIGHTS_DIR = Path(os.environ.get("ZIM_WEIGHTS_DIR", Path.home() / ".cache" / "zim_weights"))
DATA_ROOT = Path(os.environ.get("ZIM_DATA_DIR", Path.home() / ".cache" / "zim_data")) / "MicroMat3K"
ZIM_REPO_URL = os.environ.get("ZIM_REPO_URL", "https://github.com/naver-ai/ZIM")
DEFAULT_CSV = HERE / "outputs" / "micromat3k_per_sample.csv"
DEFAULT_LOG_DIR = HERE / "logs"

METRICS = ["sad", "l2", "l1", "grad", "conn"]  # 표 열 순서: SAD, MSE, MAE, Grad, Conn
CSV_FIELDS = ["model", "data_type", "sample", "image", "prompt", "ratio",
              "sad", "l2", "l1", "grad", "conn", "predict_sec"]

# 논문 Table 1 (ViT-B) 보고값: (SAD, MSE, MAE, Grad, Conn)
PAPER = {
    ("sam", "fine", "point"): (68.076, 21.651, 23.307, 16.496, 67.730),
    ("sam", "fine", "bbox"): (36.086, 11.057, 12.714, 14.867, 35.834),
    ("zim", "fine", "point"): (31.286, 8.213, 10.740, 5.324, 31.009),
    ("zim", "fine", "bbox"): (9.961, 1.893, 3.426, 4.813, 9.655),
    ("sam", "coarse", "point"): (17.093, 5.569, 5.756, 4.800, 17.035),
    ("sam", "coarse", "bbox"): (3.516, 1.044, 1.231, 2.551, 3.450),
    ("zim", "coarse", "point"): (6.645, 1.788, 2.320, 1.469, 6.472),
    ("zim", "coarse", "bbox"): (1.860, 0.448, 0.659, 1.281, 1.807),
}


def parse_args():
    p = argparse.ArgumentParser(description="MicroMat-3K 평가 (ZIM vs SAM)")
    p.add_argument("--data-root", default=str(DATA_ROOT))
    p.add_argument("--data-type", default="fine", help="fine, coarse 또는 fine,coarse")
    p.add_argument("--models", default="zim,sam")
    p.add_argument("--prompts", default="bbox,point")
    p.add_argument("--max-images", type=int, default=20,
                   help="평가할 이미지 수 (데이터 종류별). 전체 목록에서 일정 간격으로 고른다. 0 이면 전체")
    p.add_argument("--backbone", default="vit_b")
    p.add_argument("--zim-ckpt", default=str(WEIGHTS_DIR / "zim_vit_b_2043"))
    p.add_argument("--sam-ckpt", default=str(WEIGHTS_DIR / "sam_vit_b_01ec64.pth"))
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    p.add_argument("--summarize-only", action="store_true")
    return p.parse_args()


def git_commit(repo_dir):
    try:
        return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_groups(data_root, data_type):
    """data_list.txt 를 읽어 이미지별로 라벨을 묶는다."""
    groups = defaultdict(list)
    with open(data_root / "data_list.txt", "r", encoding="utf-8") as f:
        for line in f.read().splitlines():
            if data_type not in line:
                continue
            img_path, matte_path, json_path, _seg = line.split(" ")
            groups[img_path].append((matte_path, json_path))
    return dict(sorted(groups.items()))


def pick_images(image_keys, max_images):
    if max_images <= 0 or max_images >= len(image_keys):
        return list(image_keys)
    idx = np.linspace(0, len(image_keys) - 1, max_images).round().astype(int)
    return [image_keys[i] for i in sorted(set(idx.tolist()))]


def read_done(csv_path):
    done = set()
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["model"], row["data_type"], row["sample"], row["prompt"]))
    return done


def predict(model_name, predictor, prompt, meta):
    """eval/evaluator.py 의 호출 방식을 따른다."""
    coords = labels = box = None
    if prompt == "point":
        pts = np.array(meta["point"], dtype=np.float32)
        coords, labels = pts[:, :2], pts[:, 2]
    else:
        box = np.array(meta["bbox"], dtype=np.float32)
        if model_name == "sam":
            box = box[None, :]
    masks, _, _ = predictor.predict(
        point_coords=coords, point_labels=labels, box=box, multimask_output=False
    )
    return torch.from_numpy(masks).float().unsqueeze(0)  # (1, 1, H, W)


def summarize(csv_path, log):
    rows = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    if not rows:
        log("결과 CSV 가 비어 있습니다.")
        return

    buckets = defaultdict(list)
    images = defaultdict(set)
    for r in rows:
        key = (r["model"], r["data_type"], r["prompt"])
        buckets[key].append([float(r[m]) for m in METRICS])
        images[key].add(r["image"])

    log("")
    log("=== MicroMat-3K 평가 요약 (ours = 이번 실행, paper = 논문 Table 1, ViT-B) ===")
    log(f"{'model':5} {'type':7} {'prompt':6} {'src':6} {'N':>5} {'imgs':>5} "
        f"{'SAD':>9} {'MSE':>9} {'MAE':>9} {'Grad':>9} {'Conn':>9}")
    for key in sorted(buckets, key=lambda k: (k[1], k[2], k[0])):
        arr = np.array(buckets[key])
        mean = arr.mean(axis=0)
        model, dtype, prompt = key
        log(f"{model:5} {dtype:7} {prompt:6} {'ours':6} {len(arr):5d} {len(images[key]):5d} "
            + " ".join(f"{v:9.3f}" for v in mean))
        if key in PAPER:
            total = 750 if dtype == "fine" else 2250
            log(f"{model:5} {dtype:7} {prompt:6} {'paper':6} {total:5d} {'-':>5} "
                + " ".join(f"{v:9.3f}" for v in PAPER[key]))
    log("")
    log("주의: ours 의 N 이 논문의 N 보다 작으면 일부 이미지만 평가한 부분 결과다.")


def main():
    args = parse_args()
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    log_path = log_dir / f"{started.strftime('%Y%m%d_%H%M%S')}_eval_micromat.log"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"started       : {started.isoformat(timespec='seconds')}")
    log(f"command       : python {subprocess.list2cmdline(sys.argv)}")
    log(f"ZIM repo      : {ZIM_REPO_URL} @ {git_commit(REPO_DIR)}")
    log(f"platform      : {platform.platform()}")
    log(f"python        : {platform.python_version()}")
    log(f"torch         : {torch.__version__} (cuda available: {torch.cuda.is_available()})")
    log(f"onnxruntime   : {onnxruntime.__version__}")
    log(f"data root     : {args.data_root}")
    log(f"per-sample csv: {csv_path}")

    if args.summarize_only:
        summarize(csv_path, log)
        log_file.close()
        return

    data_root = Path(args.data_root)
    models = args.models.split(",")
    prompts = args.prompts.split(",")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device        : {device}")
    log(f"models        : {models} | prompts: {prompts} | max images per type: {args.max_images}")

    predictors = {}
    if "zim" in models:
        zim = zim_model_registry[args.backbone](checkpoint=args.zim_ckpt)
        if device == "cuda":
            zim.cuda()
        predictors["zim"] = ZimPredictor(zim)
    if "sam" in models:
        sam = sam_model_registry[args.backbone](checkpoint=args.sam_ckpt).to(device)
        predictors["sam"] = SamPredictor(sam)

    grad_filter = get_gradfilter(device)
    done = read_done(csv_path)
    new_file = not csv_path.exists()
    csv_file = open(csv_path, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    if new_file:
        writer.writeheader()

    for data_type in args.data_type.split(","):
        groups = load_groups(data_root, data_type)
        selected = pick_images(list(groups.keys()), args.max_images)
        n_labels = sum(len(groups[k]) for k in selected)
        log(f"[{data_type}] 전체 이미지 {len(groups)}장 / 라벨 {sum(len(v) for v in groups.values())}개 "
            f"중 이미지 {len(selected)}장 / 라벨 {n_labels}개 평가")

        for i, img_rel in enumerate(selected, 1):
            labels = groups[img_rel]
            todo = {
                m: [(mp, jp, pr) for mp, jp in labels for pr in prompts
                    if (m, data_type, Path(mp).name, pr) not in done]
                for m in predictors
            }
            if not any(todo.values()):
                log(f"[{data_type}] {i}/{len(selected)} {img_rel}: 이미 완료, 건너뜀")
                continue

            image = np.array(Image.open(data_root / img_rel).convert("RGB"))
            t_img = time.perf_counter()
            for model_name, predictor in predictors.items():
                if not todo[model_name]:
                    continue
                t0 = time.perf_counter()
                with torch.inference_mode():
                    predictor.set_image(image)
                t_enc = time.perf_counter() - t0

                for matte_rel, json_rel, prompt in todo[model_name]:
                    matte = np.float32(Image.open(data_root / matte_rel).convert("L")) / 255.0
                    ratio = float((matte > 0.3).sum() / matte.size)
                    with open(data_root / json_rel, "r", encoding="utf-8") as f:
                        meta = json.load(f)

                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        pred = predict(model_name, predictor, prompt, meta)
                    t_pred = time.perf_counter() - t0

                    gt = torch.from_numpy(matte).unsqueeze(0)  # (1, H, W)
                    scores = compute_eval_scores(pred, gt, grad_filter)
                    sample = Path(matte_rel).name
                    writer.writerow({
                        "model": model_name, "data_type": data_type, "sample": sample,
                        "image": img_rel, "prompt": prompt, "ratio": f"{ratio:.6f}",
                        **{m: f"{scores[m]:.6f}" for m in METRICS},
                        "predict_sec": f"{t_pred:.3f}",
                    })
                    csv_file.flush()
                    done.add((model_name, data_type, sample, prompt))
                log(f"[{data_type}] {i}/{len(selected)} {img_rel} {model_name}: "
                    f"encoder {t_enc:.1f}s, {len(todo[model_name])} predictions")
            log(f"[{data_type}] {i}/{len(selected)} {img_rel}: 이미지 처리 {time.perf_counter() - t_img:.1f}s "
                f"({image.shape[1]}x{image.shape[0]}, 라벨 {len(labels)}개)")

    csv_file.close()
    summarize(csv_path, log)
    log(f"total time (s): {(datetime.now() - started).total_seconds():.1f}")
    log(f"log file      : {log_path}")
    log_file.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
