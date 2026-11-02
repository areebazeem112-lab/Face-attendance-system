"""
download_models.py - Download the YuNet and SFace ONNX models from OpenCV Zoo.

Usage:
    python download_models.py            # download anything missing
    python download_models.py --force    # re-download everything

Every file is checked against the size and SHA-256 published in the OpenCV Zoo
repository, so a failed download or an error page can never be mistaken for a
model. The app also calls ensure_models() on start-up, so on a fresh deployment
the models are fetched automatically.
"""

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"

MODELS: List[Dict] = [
    {   # Face detection (OpenCV 5.x, dynamic input shape) - preferred
        "file": "face_detection_yunet_2026may.onnx",
        "url": f"{_ZOO}/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "sha256": "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
        "size": 229738,
        "required": True,
    },
    {   # Face detection (works on OpenCV 4.x) - automatic fallback
        "file": "face_detection_yunet_2023mar.onnx",
        "url": f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "size": 232589,
        "required": False,
    },
    {   # Face recognition
        "file": "face_recognition_sface_2021dec.onnx",
        "url": f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "size": 38696353,
        "required": True,
    },
]

_attempted = False   # ensure_models() only tries the network once per process


def model_ok(spec: Dict) -> bool:
    """Quick check: the file exists and has exactly the expected size."""
    path = MODELS_DIR / spec["file"]
    return path.exists() and path.stat().st_size == spec["size"]


def missing_models(required_only: bool = True) -> List[Dict]:
    return [m for m in MODELS if (m["required"] or not required_only) and not model_ok(m)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(spec: Dict, log: Callable[[str], None]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / spec["file"]
    log(f"Downloading {spec['file']} ({spec['size'] / 1e6:.1f} MB) ...")
    request = urllib.request.Request(spec["url"], headers={"User-Agent": "face-attendance-system"})
    fd, tmp_name = tempfile.mkstemp(dir=MODELS_DIR, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if tmp.stat().st_size != spec["size"]:
            raise RuntimeError(f"size {tmp.stat().st_size} != expected {spec['size']}")
        if _sha256(tmp) != spec["sha256"]:
            raise RuntimeError("SHA-256 mismatch (file corrupted or not the expected model)")
        os.replace(tmp, target)
        log(f"  OK  {spec['file']}")
    finally:
        if tmp.exists():
            tmp.unlink()


def download_all(force: bool = False, log: Callable[[str], None] = print) -> List[str]:
    """Download every model that is missing (or all, with force). Returns error messages."""
    errors: List[str] = []
    for spec in MODELS:
        if not force and model_ok(spec):
            log(f"Already present: {spec['file']}")
            continue
        try:
            _download(spec, log)
        except Exception as exc:                      # network, disk, checksum ...
            errors.append(f"{spec['file']}: {exc}")
            log(f"  FAILED {spec['file']}: {exc}")
    return errors


def ensure_models() -> List[str]:
    """Download missing REQUIRED models once per process. Returns error messages."""
    global _attempted
    if not missing_models() or _attempted:
        return []
    _attempted = True
    return download_all(force=False, log=lambda _msg: None)


if __name__ == "__main__":
    problems = download_all(force="--force" in sys.argv)
    if problems:
        print("\nSome downloads failed:\n  " + "\n  ".join(problems))
        print("\nManual download: open the URLs in download_models.py in a browser, "
              "save the files into the models/ folder, then run the app.")
        sys.exit(1)
    print("\nAll models ready in:", MODELS_DIR)
