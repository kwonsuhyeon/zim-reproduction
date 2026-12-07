"""box_sweep.py 결과 중 선택한 박스를 발표용 타일(위: 입력+박스, 아래: ZIM 매트)로 저장한다.
출력: outputs/box_sweep_<번호>.png
예시: python box_sweep_tiles.py --image inputs/heart_tree_crop.jpg
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np
from run_compare import DEFAULT_OUT, DEFAULT_ZIM_CKPT, ZimPredictor, draw_prompt, read_rgb, to_3ch, write_rgb, zim_model_registry

BOXES = [  # box_sweep 로그의 박스 (면적 80.3, 85.7, 91.2, 92.8, 93.4, 93.9%)
    [50, 90, 1275, 1010], [46, 62, 1281, 1036], [42, 34, 1287, 1062],
    [40, 25, 1288, 1069], [40, 22, 1289, 1072], [40, 20, 1290, 1075]]

p = argparse.ArgumentParser(); p.add_argument("--image", required=True); a = p.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
img = read_rgb(a.image); h, w = img.shape[:2]
zp = ZimPredictor(zim_model_registry["vit_b"](checkpoint=str(DEFAULT_ZIM_CKPT))); zp.set_image(img)
for i, b in enumerate(BOXES, 1):
    box = np.array(b, np.float32)
    m = np.squeeze(zp.predict(box=box, multimask_output=False)[0]).astype(np.float32)
    frac = float(((m > 0.05) & (m < 0.95)).mean()) * 100
    vis = draw_prompt(img, box, None, None)
    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 230, 0), 8)
    tile = np.vstack([vis, np.full((12, w, 3), 255, np.uint8), to_3ch(m)])
    tile = cv2.resize(tile, (w // 3, tile.shape[0] // 3), interpolation=cv2.INTER_AREA)
    write_rgb(Path(DEFAULT_OUT) / f"box_sweep_{i}.png", tile)
    print(i, b, f"fractional {frac:.2f}%", "margin(L,T,R,B)", b[0], b[1], w - b[2], h - b[3])
