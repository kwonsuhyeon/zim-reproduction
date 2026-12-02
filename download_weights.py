"""ZIM(ViT-B)과 SAM(ViT-B) 가중치를 내려받는다.

저장 위치는 환경변수 ZIM_WEIGHTS_DIR 로 바꿀 수 있다 (기본: ~/.cache/zim_weights).
Dropbox 동기화 폴더 밖에 두기 위해 프로젝트 폴더가 아닌 사용자 캐시를 쓴다.
"""
import os
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

WEIGHTS_DIR = Path(os.environ.get("ZIM_WEIGHTS_DIR", Path.home() / ".cache" / "zim_weights"))
ZIM_REPO = os.environ.get("ZIM_HF_REPO", "naver-iv/zim-anything-vitb")
ZIM_SUBDIR = os.environ.get("ZIM_HF_SUBDIR", "zim_vit_b_2043")
SAM_URL = os.environ.get(
    "SAM_CKPT_URL", "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
)


def main() -> None:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    for name in ("encoder.onnx", "decoder.onnx"):
        path = hf_hub_download(
            repo_id=ZIM_REPO, filename=f"{ZIM_SUBDIR}/{name}", local_dir=WEIGHTS_DIR
        )
        print(f"ZIM {name}: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")

    sam_path = WEIGHTS_DIR / Path(SAM_URL).name
    if not sam_path.exists():
        print(f"SAM 가중치 내려받는 중: {SAM_URL}")
        urllib.request.urlretrieve(SAM_URL, sam_path)
    print(f"SAM: {sam_path} ({sam_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
