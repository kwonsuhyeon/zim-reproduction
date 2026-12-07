# -*- coding: utf-8 -*-
"""MicroMat-3K 부분 평가 결과가 논문 보고값과 얼마나 어긋나는지 따져 본다.

outputs/micromat3k_per_sample.csv (eval_micromat.py 가 만든 샘플별 결과)만 읽는다. 모델을 다시 돌리지 않는다.

- 평균의 95% 신뢰구간: 샘플을 복원 추출해 평균을 다시 구하는 부트스트랩 (BOOT_N 회, 백분위수 방식)
- 논문 Table 1 값이 그 구간 안에 드는지
- 같은 샘플에서 ZIM 오차가 SAM 오차보다 낮은 비율과, 차이(SAM - ZIM) 평균의 95% 신뢰구간

사용: python analyze_subset.py [--data-type fine] [--csv 경로]
"""
import argparse
import csv
import datetime
import io
import os
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = Path(os.environ.get("ZIM_EVAL_CSV", ROOT / "outputs" / "micromat3k_per_sample.csv"))
DEFAULT_LOG_DIR = Path(os.environ.get("ZIM_LOG_DIR", ROOT / "logs"))
BOOT_N = int(os.environ.get("ZIM_BOOT_N", "10000"))
SEED = int(os.environ.get("ZIM_BOOT_SEED", "0"))

# 논문 Table 1 (ViT-B): SAD, MSE, Grad
PAPER = {
    ("fine", "sam", "bbox"): (36.086, 11.057, 14.867),
    ("fine", "zim", "bbox"): (9.961, 1.893, 4.813),
    ("fine", "sam", "point"): (68.076, 21.651, 16.496),
    ("fine", "zim", "point"): (31.286, 8.213, 5.324),
}
METRICS = (("SAD", "sad"), ("MSE", "l2"), ("Grad", "grad"))
NAMES = {"sam": "SAM", "zim": "ZIM", "bbox": "박스", "point": "점"}


def boot_ci(values, n=BOOT_N, seed=SEED):
    """평균의 95% 부트스트랩 신뢰구간 (하한, 상한)."""
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(n))
    return means[int(n * 0.025)], means[int(n * 0.975) - 1]


def load(csv_path, data_type):
    """{(model, prompt): {sample: {col: 값}}}"""
    data = defaultdict(dict)
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["data_type"] == data_type:
                data[(r["model"], r["prompt"])][r["sample"]] = {c: float(r[c]) for _, c in METRICS}
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-type", default="fine")
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    args = p.parse_args()

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    started = datetime.datetime.now()
    data = load(args.csv, args.data_type)
    out(f"started       : {started.isoformat(timespec='seconds')}")
    out(f"command       : python {' '.join(sys.argv)}")
    out(f"csv           : {args.csv}")
    out(f"bootstrap     : {BOOT_N}회, seed {SEED}, 백분위수 95% 구간")
    out()
    out("=== 1. 평균의 95% 신뢰구간과 논문 값 ===")
    out(f"{'prompt':6} {'model':5} {'metric':6} {'N':>4} {'mean':>9} {'median':>9} {'CI low':>9} {'CI high':>9} {'paper':>9}  구간 안  상위5개 비중")
    for prompt in ("bbox", "point"):
        for model in ("sam", "zim"):
            rows = data.get((model, prompt), {})
            if not rows:
                continue
            for i, (label, col) in enumerate(METRICS):
                v = [r[col] for r in rows.values()]
                lo, hi = boot_ci(v)
                paper = PAPER.get((args.data_type, model, prompt), (None,) * 3)[i]
                inside = "-" if paper is None else ("예" if lo <= paper <= hi else "아니오")
                top5 = 100 * sum(sorted(v)[-5:]) / sum(v)
                paper_s = "-" if paper is None else f"{paper:9.3f}"
                out(f"{NAMES[prompt]:6} {NAMES[model]:5} {label:6} {len(v):4d} {st.mean(v):9.3f} {st.median(v):9.3f} "
                    f"{lo:9.3f} {hi:9.3f} {paper_s:>9}  {inside:5}  {top5:5.1f}%")
    out()
    out("=== 2. 같은 샘플에서 ZIM과 SAM 비교 (차이 = SAM - ZIM, 양수면 ZIM이 낮음) ===")
    out(f"{'prompt':6} {'metric':6} {'N':>4} {'ZIM이 낮은 샘플':>14} {'차이 평균':>10} {'CI low':>9} {'CI high':>9}")
    for prompt in ("bbox", "point"):
        sam, zim = data.get(("sam", prompt), {}), data.get(("zim", prompt), {})
        common = sorted(set(sam) & set(zim))
        if not common:
            continue
        for label, col in METRICS:
            diff = [sam[s][col] - zim[s][col] for s in common]
            wins = sum(d > 0 for d in diff)
            lo, hi = boot_ci(diff)
            out(f"{NAMES[prompt]:6} {label:6} {len(diff):4d} {wins:6d} ({100 * wins / len(diff):5.1f}%) "
                f"{st.mean(diff):10.3f} {lo:9.3f} {hi:9.3f}")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{started.strftime('%Y%m%d_%H%M%S')}_analyze_subset.log"
    lines.append(f"log file      : {log_path}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nlog file      : {log_path}")


if __name__ == "__main__":
    main()
