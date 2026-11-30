"""Install the pinned local LLM runtime used by the PA3 CLI."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".tools" / "pa3"
RELEASE = "b6500"
ARCHIVE = f"llama-{RELEASE}-bin-win-cpu-x64.zip"
WEIGHTS = "Qwen3-0.6B-Q8_0.gguf"
REVISION = "23749fefcc72300e3a2ad315e1317431b06b590a"
DOWNLOADS = {
    ARCHIVE: (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{ARCHIVE}",
        "73e00267e852e666a6fce2c3fb7a2603dd1934a37259f3f45c2c1b6983fa605a",
    ),
    WEIGHTS: (
        f"https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/{REVISION}/{WEIGHTS}?download=true",
        "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_asset(name):
    target = RUNTIME / name
    url, digest = DOWNLOADS[name]
    if target.is_file() and sha256(target) == digest:
        return target
    print(f"Downloading {name}", flush=True)
    with tempfile.NamedTemporaryFile(dir=RUNTIME, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(Request(url, headers={"User-Agent": "ProduceScannerPA3/1.0"}), timeout=60) as response:
                shutil.copyfileobj(response, stream, 1024 * 1024)
        except Exception:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if sha256(temporary) != digest:
            raise RuntimeError(f"SHA-256 mismatch for {name}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    archive = get_asset(ARCHIVE)
    with ZipFile(archive) as package:
        for entry in package.infolist():
            destination = (RUNTIME / entry.filename).resolve()
            if not destination.is_relative_to(RUNTIME):
                raise RuntimeError("unexpected archive path")
        package.extractall(RUNTIME)
    get_asset(WEIGHTS)
    if not (RUNTIME / "llama-server.exe").is_file():
        raise RuntimeError("llama-server.exe missing after extraction")
    print("PA3 runtime ready.")


if __name__ == "__main__":
    main()
