"""Install the Windows CPU checkout runtime and compact produce checkpoints."""
import argparse
import subprocess
import sys
import venv
from pathlib import Path

from model_assets import fetch_asset

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use .tools/wheels and cached models")
    parser.add_argument("--include-broad-model", action="store_true", help="also fetch the legacy Open Images model")
    args = parser.parse_args()
    if sys.version_info[:2] not in [(3, 10), (3, 11), (3, 12)]:
        raise SystemExit("Use Python 3.10, 3.11, or 3.12 for these pinned dependencies.")
    interpreter = ROOT / ".venv/Scripts/python.exe"
    if not interpreter.exists():
        venv.EnvBuilder(with_pip=True).create(ROOT / ".venv")
    command = [str(interpreter), "-m", "pip", "--disable-pip-version-check", "install",
               "--timeout", "30", "--retries", "1"]
    if args.offline:
        command += ["--no-index", "--find-links", str(ROOT / ".tools/wheels")]
    else:
        command += ["--index-url", "https://pypi.org/simple"]
    subprocess.run(command + ["-r", str(ROOT / "requirements.txt")], cwd=ROOT, check=True)
    names = ["yolov8n-fruit-veg.pt", "yolo11n.pt"]
    if args.include_broad_model:
        names.append("yolov8n-oiv7.pt")
    for name in names:
        fetch_asset(name, args.offline)
    print("Setup complete. Double-click start.cmd, or run .venv/Scripts/python.exe live_app.py")


if __name__ == "__main__":
    main()
