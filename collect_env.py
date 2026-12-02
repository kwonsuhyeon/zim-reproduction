"""실행 환경을 logs/environment.txt 에 기록한다 (발표의 '실행 환경' 항목용)."""
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_DIR = Path(os.environ.get("ZIM_REPO_DIR", HERE.parent / "ZIM"))
LOG_DIR = Path(os.environ.get("ZIM_LOG_DIR", HERE / "logs"))


def run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, shell=isinstance(cmd, str)).strip()
    except Exception as e:  # 명령이 없는 환경에서도 기록은 계속한다
        return f"(실패: {e})"


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"collected : {datetime.now().isoformat(timespec='seconds')}"]
    lines += [
        f"platform  : {platform.platform()}",
        f"processor : {platform.processor()}",
        f"cpu count : {os.cpu_count()}",
        f"python    : {sys.version}",
        f"ZIM repo  : https://github.com/naver-ai/ZIM @ {run(['git', '-C', str(REPO_DIR), 'rev-parse', 'HEAD'])}",
        "",
        "[GPU / nvidia-smi]",
        run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
    ]
    if platform.system() == "Windows":
        ps = "powershell -NoProfile -Command "
        lines += [
            "",
            "[video controller]",
            run(ps + '"(Get-CimInstance Win32_VideoController).Name"'),
            "",
            "[memory GB]",
            run(ps + '"[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"'),
        ]
    try:
        import torch
        lines += ["", "[torch]", f"version {torch.__version__} | cuda available {torch.cuda.is_available()} "
                  f"| cuda build {torch.version.cuda} | threads {torch.get_num_threads()}"]
    except Exception as e:
        lines += ["", f"[torch] import 실패: {e}"]
    try:
        import onnxruntime
        lines += ["", "[onnxruntime]", f"version {onnxruntime.__version__} | providers {onnxruntime.get_available_providers()}"]
    except Exception as e:
        lines += ["", f"[onnxruntime] import 실패: {e}"]
    lines += ["", "[pip freeze]", run([sys.executable, "-m", "pip", "freeze"])]

    out = LOG_DIR / "environment.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"...\nsaved: {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
