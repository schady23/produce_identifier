"""Pinned, checksum-verified checkpoints for the CPU produce scanner."""
import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "yolov8n-fruit-veg.pt": (
        "https://huggingface.co/Aniket2003333333/fruit-veg-yolov8n-detector/resolve/"
        "d1619d86c694ad5ea5af92ccbb27fa51fae75ae5/best.pt",
        "bc65c27a3a814433c8f1ca0ed1c0a1a9531c3137d3ab07ab1934455c18c3b55a",
    ),
    "yolo11n.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    "yolov8n-oiv7.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-oiv7.pt",
        "3851dfbf39ed2a076b1f39215cc22dba64eb5646f282bf964703785b0bed6a41",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_asset(name, offline=False):
    """Verify cached files too; incomplete downloads never become checkpoints."""
    target = ROOT / "models" / name
    url, expected = ASSETS[name]
    if not target.exists():
        if offline:
            raise RuntimeError(f"Missing offline checkpoint: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".download")
        print(f"Downloading {name}", flush=True)
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        if sha256(temporary) != expected:
            raise RuntimeError(f"Checkpoint checksum mismatch: {name}")
        temporary.replace(target)
    if sha256(target) != expected:
        raise RuntimeError(f"Unexpected checkpoint revision: {name}")
    return target
