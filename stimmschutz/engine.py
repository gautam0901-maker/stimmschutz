"""Voice engine: WavLM content features + kNN matching + HiFi-GAN vocoder.

Builds on kNN-VC (Baas, van Niekerk & Kamper, Interspeech 2023, MIT licence), re-implemented
here without torchaudio so it also runs where torchaudio has no wheels (e.g. Windows on ARM).
Long recordings are processed in overlapping chunks, so memory stays bounded for hours of audio.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

from .audio import HOP, SR, WIN, n_frames

KNNVC_GIT = "https://github.com/bshall/knn-vc.git"
KNNVC_ZIP = "https://github.com/bshall/knn-vc/archive/refs/heads/master.zip"
WEIGHTS = {
    "prematch_g_02500000.pt": "https://github.com/bshall/knn-vc/releases/download/v0.1/prematch_g_02500000.pt",
    "WavLM-Large.pt": "https://github.com/bshall/knn-vc/releases/download/v0.1/WavLM-Large.pt",
}
FEATURE_LAYER = 6   # WavLM layer used by kNN-VC (good balance of content and naturalness)


# ------------------------------------------------------------------ downloading

def download(url: str, dest: Path, progress=None, label: str = "") -> None:
    """Download with resume support (HTTP Range) so a broken connection can continue."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length", 0)) + have
        if have and r.status != 206:  # server ignored Range: start again
            have = 0
            part.unlink(missing_ok=True)
        task = progress.add_task(label or dest.name, total=total or None, completed=have) if progress else None
        with open(part, "ab") as f:
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
                if progress:
                    progress.advance(task, len(buf))
    part.rename(dest)


def ensure_assets(assets: Path, progress=None) -> None:
    """Fetch kNN-VC code and weights into the assets folder (once)."""
    code = assets / "knn-vc"
    if not (code / "wavlm" / "WavLM.py").exists():
        code.parent.mkdir(parents=True, exist_ok=True)
        ok = False
        if shutil.which("git"):
            ok = subprocess.run(["git", "clone", "--depth", "1", KNNVC_GIT, str(code)],
                                capture_output=True).returncode == 0
        if not ok:
            with urllib.request.urlopen(KNNVC_ZIP, timeout=120) as r:
                zipfile.ZipFile(io.BytesIO(r.read())).extractall(code.parent)
            (code.parent / "knn-vc-master").rename(code)

    models = assets / "models"
    for name, url in WEIGHTS.items():
        dest = models / name
        if dest.exists():
            try:
                zipfile.ZipFile(dest)
                continue
            except zipfile.BadZipFile:
                dest.unlink()
        for _ in range(5):
            try:
                download(url, dest, progress, f"model {name}")
                zipfile.ZipFile(dest)
                break
            except (OSError, zipfile.BadZipFile):
                continue
        else:
            raise RuntimeError(f"Could not download {name}. Check your internet connection and run setup again.")


# ------------------------------------------------------------------- the engine

class VoiceEngine:
    def __init__(self, assets: Path, threads: int = 0):
        if threads:
            torch.set_num_threads(threads)
        code = assets / "knn-vc"
        if str(code) not in sys.path:
            sys.path.insert(0, str(code))
        from wavlm.WavLM import WavLM, WavLMConfig          # noqa: E402
        from hifigan.models import Generator as HiFiGAN      # noqa: E402
        from hifigan.utils import AttrDict                   # noqa: E402

        with open(code / "hifigan" / "config_v1_wavlm.json") as f:
            h = AttrDict(json.load(f))
        gen = HiFiGAN(h)
        sd = torch.load(assets / "models" / "prematch_g_02500000.pt", map_location="cpu", weights_only=False)
        gen.load_state_dict(sd["generator"])
        gen.eval()
        gen.remove_weight_norm()

        ckpt = torch.load(assets / "models" / "WavLM-Large.pt", map_location="cpu", weights_only=False)
        wavlm = WavLM(WavLMConfig(ckpt["cfg"]))
        wavlm.load_state_dict(ckpt["model"])
        wavlm.eval()

        self.wavlm, self.vocoder = wavlm, gen
        self.params = {
            "wavlm_million": round(sum(p.numel() for p in wavlm.parameters()) / 1e6, 1),
            "vocoder_million": round(sum(p.numel() for p in gen.parameters()) / 1e6, 1),
        }

    # -- content features --------------------------------------------------------
    @torch.inference_mode()
    def features(self, y: np.ndarray, chunk_s: float = 20.0, context_s: float = 1.0) -> torch.Tensor:
        """WavLM layer-6 features (T, 1024) at 50 frames/s, computed in overlapping chunks."""
        total = n_frames(len(y))
        if total == 0:
            return torch.zeros(0, 1024)
        chunk = int(chunk_s * SR) // HOP * HOP
        ctx = int(context_s * SR) // HOP * HOP
        out = []
        for start in range(0, len(y), chunk):
            a = max(0, start - ctx)
            b = min(len(y), start + chunk + ctx + WIN)
            x = torch.from_numpy(np.ascontiguousarray(y[a:b], dtype=np.float32))[None]
            feats = self.wavlm.extract_features(x, output_layer=FEATURE_LAYER, ret_layer_results=False)[0][0]
            j0 = (start - a) // HOP
            j1 = j0 + chunk // HOP
            out.append(feats[j0:j1])
        f = torch.cat(out)[:total]
        if f.shape[0] < total:  # pad by repeating the last frame
            f = torch.cat([f, f[-1:].repeat(total - f.shape[0], 1)])
        return f

    # -- kNN matching ------------------------------------------------------------
    @torch.inference_mode()
    def match(self, query: torch.Tensor, pool: torch.Tensor, topk: int = 4, block: int = 2048) -> torch.Tensor:
        """Replace every query frame by the mean of its k nearest pool frames (cosine distance)."""
        pool = pool.float()
        pn = torch.nn.functional.normalize(pool, dim=-1)
        out = []
        for i in range(0, query.shape[0], block):
            q = torch.nn.functional.normalize(query[i:i + block].float(), dim=-1)
            sim = q @ pn.T
            idx = sim.topk(k=min(topk, pool.shape[0]), dim=-1).indices
            out.append(pool[idx].mean(dim=1))
        return torch.cat(out) if out else query

    # -- vocoder -----------------------------------------------------------------
    @torch.inference_mode()
    def vocode(self, feats: torch.Tensor, chunk: int = 1500, ctx: int = 24) -> np.ndarray:
        """HiFi-GAN synthesis in chunks with context frames, so long audio fits in memory."""
        t = feats.shape[0]
        pieces = []
        for s in range(0, t, chunk):
            e = min(t, s + chunk)
            a, b = max(0, s - ctx), min(t, e + ctx)
            wav = self.vocoder(feats[a:b][None].float()).squeeze().numpy()
            pieces.append(wav[(s - a) * HOP:(e - a) * HOP])
        return np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, np.float32)
