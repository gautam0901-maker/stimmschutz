"""
Download everything Experiment 01 needs (run once):
  - kNN-VC code (MIT licence)            -> third_party/knn-vc/
  - kNN-VC weights (WavLM-Large, HiFi-GAN) -> models/   (~1.3 GB)
  - 3 short LibriSpeech excerpts (CC BY 4.0, via the librosa data repo) -> data/

Usage (from this folder):  python download.py
"""

import io
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # this experiment folder
KNNVC_ZIP = "https://codeload.github.com/bshall/knn-vc/zip/refs/heads/master"
WEIGHTS = {
    "prematch_g_02500000.pt": "https://github.com/bshall/knn-vc/releases/download/v0.1/prematch_g_02500000.pt",
    "WavLM-Large.pt": "https://github.com/bshall/knn-vc/releases/download/v0.1/WavLM-Large.pt",
}
SAMPLES = ["198-209-0000.hq.ogg", "3436-172162-0000.hq.ogg", "5703-47212-0000.hq.ogg"]
SAMPLE_URL = "https://raw.githubusercontent.com/librosa/data/main/audio/{}"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  exists: {dest.relative_to(ROOT)}")
        return
    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)


def main() -> None:
    tp = ROOT / "third_party" / "knn-vc"
    if not tp.exists():
        print("kNN-VC code ...")
        tp.parent.mkdir(parents=True, exist_ok=True)
        if shutil.which("git"):
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/bshall/knn-vc.git", str(tp)], check=True)
    if not tp.exists():
        with urllib.request.urlopen(KNNVC_ZIP) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        z.extractall(tp.parent)
        (tp.parent / "knn-vc-master").rename(tp)

    print("Model weights ...")
    (ROOT / "models").mkdir(exist_ok=True)
    for name, url in WEIGHTS.items():
        fetch(url, ROOT / "models" / name)
    zipfile.ZipFile(ROOT / "models" / "WavLM-Large.pt")  # raises if the download is incomplete

    print("Sample speech ...")
    (ROOT / "data").mkdir(exist_ok=True)
    for s in SAMPLES:
        fetch(SAMPLE_URL.format(s), ROOT / "data" / s)
    print("Done.")


if __name__ == "__main__":
    main()
