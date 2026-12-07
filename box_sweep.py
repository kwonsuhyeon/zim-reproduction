"""박스 크기만 단계적으로 바꿔 ZIM 매트가 언제부터 번지는지 확인한다.

수관에 맞춘 박스(t=0)에서 실패한 넓은 박스(t=1)까지 선형으로 넓힌다.
이미지 encoder는 한 번만 돌리고 decoder만 박스마다 다시 돌린다.
출력: outputs/<name>_strip.png (단계별 프롬프트·매트), logs/<날짜_시각>_<name>.log

예시:
  python box_sweep.py --image inputs/heart_tree_crop.jpg \
      --tight 50 90 1275 1010 --wide 40 20 1290 1075 --steps 6
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from run_compare import (DEFAULT_LOG_DIR, DEFAULT_OUT, DEFAULT_ZIM_CKPT, REPO_DIR, ZimPredictor,
                         draw_prompt, git_commit, label_tile, read_rgb, to_3ch, write_rgb,
                         zim_model_registry)


def main():
    p = argparse.ArgumentParser(description="ZIM 박스 크기 단계 실험")
    p.add_argument("--image", required=True)
    p.add_argument("--tight", type=float, nargs=4, required=True)
    p.add_argument("--wide", type=float, nargs=4, required=True)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--name", default="heart_tree_box_sweep")
    p.add_argument("--zim-ckpt", default=str(DEFAULT_ZIM_CKPT))
    a = p.parse_args()

    started = datetime.now()
    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    log(f"started   : {started.isoformat(timespec='seconds')}")
    log(f"command   : python {' '.join(sys.argv)}")
    log(f"ZIM repo  : {git_commit(REPO_DIR)}")
    image = read_rgb(a.image)
    h, w = image.shape[:2]
    log(f"image     : {a.image} ({w}x{h})")

    zp = ZimPredictor(zim_model_registry["vit_b"](checkpoint=a.zim_ckpt))
    t0 = time.perf_counter()
    zp.set_image(image)
    log(f"encoder   : {time.perf_counter() - t0:.2f}s")

    tight, wide = np.array(a.tight, np.float32), np.array(a.wide, np.float32)
    log("t     box                         box/image area  fg area  fractional(0.05~0.95)")
    tiles_top, tiles_bot = [], []
    for i in range(a.steps):
        t = i / (a.steps - 1)
        box = tight + (wide - tight) * t
        out, _, _ = zp.predict(box=box, multimask_output=False)
        m = np.squeeze(out).astype(np.float32)
        frac = float(((m > 0.05) & (m < 0.95)).mean()) * 100
        barea = (box[2] - box[0]) * (box[3] - box[1]) / (w * h) * 100
        log(f"{t:.1f}  {[int(v) for v in box]!s:28s} {barea:6.1f}%        {m.mean() * 100:5.1f}%   {frac:6.2f}%")
        small = lambda x: cv2.resize(x, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
        tiles_top.append(label_tile(small(draw_prompt(image, box, None, None)), f"t={t:.1f} box {barea:.0f}%"))
        tiles_bot.append(label_tile(small(to_3ch(m)), f"fractional {frac:.1f}%"))
    strip = np.vstack([np.hstack(tiles_top), np.hstack(tiles_bot)])
    out_path = Path(DEFAULT_OUT) / f"{a.name}_strip.png"
    write_rgb(out_path, strip)
    log(f"saved     : {out_path}")
    log_path = Path(DEFAULT_LOG_DIR) / f"{started.strftime('%Y%m%d_%H%M%S')}_{a.name}.log"
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
