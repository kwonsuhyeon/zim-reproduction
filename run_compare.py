"""같은 이미지·같은 프롬프트로 SAM(이진 마스크)과 ZIM(알파 매트)을 비교한다.

출력 (--out 폴더):
  <name>_prompt.png      프롬프트를 그린 입력 이미지
  <name>_sam_mask.png    SAM 이진 마스크
  <name>_zim_matte.png   ZIM 알파 매트
  <name>_sam_comp.png    SAM 마스크로 새 배경에 합성한 결과
  <name>_zim_comp.png    ZIM 매트로 새 배경에 합성한 결과
  <name>_panel.png       위 다섯 장을 가로로 이은 비교 그림 (--zoom 지정 시 확대 행 추가)
실행 로그는 --log-dir 폴더에 <날짜_시각>_<name>.log 로 남는다
(실행 명령어, ZIM 저장소 커밋, 실행 환경, 프롬프트, 소요 시간, 출력값 통계).

합성은 강의자료의 C = alpha*F + (1-alpha)*B 를 그대로 쓴다.
전경색 F는 따로 추정하지 않고 입력 이미지를 그대로 쓴다.

예시:
  python run_compare.py --image ../ZIM/demo/examples/examples_example1.jpg --box 100 50 600 700
  python run_compare.py --image my.jpg --points 320,240,1 500,100,0 --zoom 200 100 400 300
"""
import argparse
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_DIR = Path(os.environ.get("ZIM_REPO_DIR", Path(__file__).resolve().parent.parent / "ZIM"))
sys.path.insert(0, str(REPO_DIR))

import onnxruntime  # noqa: E402
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402
from zim_anything import ZimPredictor, zim_model_registry  # noqa: E402

WEIGHTS_DIR = Path(os.environ.get("ZIM_WEIGHTS_DIR", Path.home() / ".cache" / "zim_weights"))
DEFAULT_ZIM_CKPT = WEIGHTS_DIR / "zim_vit_b_2043"
DEFAULT_SAM_CKPT = WEIGHTS_DIR / "sam_vit_b_01ec64.pth"
DEFAULT_OUT = Path(__file__).resolve().parent / "outputs"
DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"
ZIM_REPO_URL = os.environ.get("ZIM_REPO_URL", "https://github.com/naver-ai/ZIM")


def git_commit(repo_dir):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"
DEFAULT_BG_COLOR = (60, 180, 75)  # RGB, 새 배경 기본색


def parse_args():
    p = argparse.ArgumentParser(description="SAM vs ZIM 비교")
    p.add_argument("--image", required=True)
    p.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--points", nargs="+", metavar="X,Y,LABEL", help="LABEL 1=전경, 0=배경")
    p.add_argument("--zoom", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--bg", help="새 배경 이미지 경로 (없으면 단색)")
    p.add_argument("--bg-color", type=int, nargs=3, default=DEFAULT_BG_COLOR, metavar=("R", "G", "B"))
    p.add_argument("--backbone", default="vit_b")
    p.add_argument("--zim-ckpt", default=str(DEFAULT_ZIM_CKPT))
    p.add_argument("--sam-ckpt", default=str(DEFAULT_SAM_CKPT))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    p.add_argument("--name", help="출력 파일 접두어 (기본: 이미지 파일명)")
    args = p.parse_args()
    if args.box is None and args.points is None:
        p.error("--box 또는 --points 중 하나는 필요합니다.")
    return args


def read_rgb(path):
    # 한글 경로에서도 읽히도록 imdecode 사용
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path, img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"저장 실패: {path}")
    buf.tofile(str(path))


def draw_prompt(image, box, coords, labels):
    vis = image.copy()
    t = max(2, round(max(image.shape[:2]) / 400))
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), t)
    if coords is not None:
        for (x, y), lab in zip(coords, labels):
            color = (0, 255, 0) if lab == 1 else (255, 0, 0)
            cv2.circle(vis, (int(x), int(y)), t * 4, (255, 255, 255), -1)
            cv2.circle(vis, (int(x), int(y)), t * 3, color, -1)
    return vis


def composite(image, alpha, background):
    """C = alpha * F + (1 - alpha) * B"""
    a = alpha.astype(np.float32)[..., None]
    out = a * image.astype(np.float32) + (1.0 - a) * background.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def to_3ch(gray01):
    g = np.clip(gray01 * 255.0, 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def label_tile(img, text):
    h, w = img.shape[:2]
    bar_h = max(28, h // 14)
    bar = np.full((bar_h, w, 3), 255, np.uint8)
    scale = bar_h / 40
    cv2.putText(bar, text, (8, int(bar_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                max(1, round(scale * 2)), cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or Path(args.image).stem
    started = datetime.now()
    log_path = log_dir / f"{started.strftime('%Y%m%d_%H%M%S')}_{name}.log"
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    log(f"started       : {started.isoformat(timespec='seconds')}")
    log(f"command       : python {subprocess.list2cmdline(sys.argv)}")
    log(f"ZIM repo      : {ZIM_REPO_URL} @ {git_commit(REPO_DIR)}")
    log(f"platform      : {platform.platform()}")
    log(f"processor     : {platform.processor()}")
    log(f"python        : {platform.python_version()}")
    log(f"torch         : {torch.__version__} (cuda available: {torch.cuda.is_available()})")
    log(f"onnxruntime   : {onnxruntime.__version__} (providers: {onnxruntime.get_available_providers()})")
    log(f"zim ckpt      : {args.zim_ckpt}")
    log(f"sam ckpt      : {args.sam_ckpt}")

    image = read_rgb(args.image)
    h, w = image.shape[:2]
    log(f"image         : {args.image} ({w}x{h})")

    box = np.array(args.box, dtype=np.float32) if args.box else None
    coords = labels = None
    if args.points:
        pts = np.array([[float(v) for v in s.split(",")] for s in args.points], dtype=np.float32)
        coords, labels = pts[:, :2], pts[:, 2].astype(np.int32)
    log(f"box prompt    : {None if box is None else box.tolist()}")
    log(f"point prompts : {None if coords is None else np.c_[coords, labels].tolist()}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device        : {device}")

    # ---- ZIM
    t0 = time.perf_counter()
    zim = zim_model_registry[args.backbone](checkpoint=args.zim_ckpt)
    if device == "cuda":
        zim.cuda()
    zim_predictor = ZimPredictor(zim)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    zim_predictor.set_image(image)
    t_enc = time.perf_counter() - t0
    t0 = time.perf_counter()
    zim_out, _, _ = zim_predictor.predict(
        point_coords=coords, point_labels=labels, box=box, multimask_output=False
    )
    t_dec = time.perf_counter() - t0
    zim_matte = np.squeeze(zim_out).astype(np.float32)
    log(f"ZIM time (s)  : load {t_load:.2f} | encoder {t_enc:.2f} | decoder {t_dec:.3f}")

    # ---- SAM
    t0 = time.perf_counter()
    sam = sam_model_registry[args.backbone](checkpoint=args.sam_ckpt).to(device)
    sam_predictor = SamPredictor(sam)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    sam_predictor.set_image(image)
    t_enc = time.perf_counter() - t0
    t0 = time.perf_counter()
    sam_out, _, _ = sam_predictor.predict(
        point_coords=coords, point_labels=labels, box=box, multimask_output=False
    )
    t_dec = time.perf_counter() - t0
    sam_mask = np.squeeze(sam_out).astype(np.float32)
    log(f"SAM time (s)  : load {t_load:.2f} | encoder {t_enc:.2f} | decoder {t_dec:.3f}")

    # ---- 출력값 통계: 매트가 실제로 0~1 사이 값을 갖는지 확인
    for tag, m in (("ZIM", zim_matte), ("SAM", sam_mask)):
        frac = float(((m > 0.05) & (m < 0.95)).mean()) * 100
        log(f"{tag} output    : min {m.min():.3f} max {m.max():.3f} | "
            f"foreground area {m.mean() * 100:.2f}% | fractional(0.05~0.95) pixels {frac:.3f}%")

    # ---- 합성
    if args.bg:
        bg = cv2.resize(read_rgb(args.bg), (w, h), interpolation=cv2.INTER_AREA)
    else:
        bg = np.empty_like(image)
        bg[:] = np.array(args.bg_color, np.uint8)
    sam_comp = composite(image, sam_mask, bg)
    zim_comp = composite(image, zim_matte, bg)

    prompt_vis = draw_prompt(image, box, coords, labels)
    tiles = [
        ("input + prompt", prompt_vis),
        ("SAM mask", to_3ch(sam_mask)),
        ("ZIM matte", to_3ch(zim_matte)),
        ("SAM composite", sam_comp),
        ("ZIM composite", zim_comp),
    ]

    write_rgb(out_dir / f"{name}_prompt.png", prompt_vis)
    write_rgb(out_dir / f"{name}_sam_mask.png", to_3ch(sam_mask))
    write_rgb(out_dir / f"{name}_zim_matte.png", to_3ch(zim_matte))
    write_rgb(out_dir / f"{name}_sam_comp.png", sam_comp)
    write_rgb(out_dir / f"{name}_zim_comp.png", zim_comp)

    rows = [np.hstack([label_tile(img, text) for text, img in tiles])]
    if args.zoom:
        x1, y1, x2, y2 = args.zoom
        zoom_vis = image.copy()
        cv2.rectangle(zoom_vis, (x1, y1), (x2, y2), (255, 128, 0), max(2, round(max(h, w) / 400)))
        crops = [("zoom region", zoom_vis)] + [
            (f"{text} (zoom)", cv2.resize(img[y1:y2, x1:x2], (w, h), interpolation=cv2.INTER_NEAREST))
            for text, img in tiles[1:]
        ]
        rows.append(np.hstack([label_tile(img, text) for text, img in crops]))
        log(f"zoom region   : {args.zoom}")
    panel = np.vstack(rows)
    write_rgb(out_dir / f"{name}_panel.png", panel)

    log(f"saved         : {out_dir / (name + '_panel.png')}")
    log(f"total time (s): {(datetime.now() - started).total_seconds():.1f}")
    log(f"log file      : {log_path}")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
