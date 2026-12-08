"""Self-attacks: the tool tries to re-identify the speaker before you see the result.

Voice attacker  – an independent speaker-recognition model compares original and result.
                  Uses the strongest model available: ECAPA-TDNN (SpeechBrain) > GE2E (Resemblyzer)
                  > a weak built-in fallback (pooled WavLM features).
                  The score is calibrated per recording:
                      risk = (anonymized - impostor) / (genuine - impostor), clipped to 0..1
                  genuine  = similarity of two halves of the original (same person)
                  impostor = similarity of the original to other people (pool speakers)
Timing attacker – compares speaking-rate patterns over time.
Word check      – optional: transcribes original and result (Whisper) and lists only the
                  places where the words differ, so nobody has to listen to everything.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import numpy as np
import torch

from .audio import SR


# --------------------------------------------------------------------- verifiers

class Verifier:
    name = "none"
    strength = "none"

    def embed(self, y: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class EcapaVerifier(Verifier):
    name, strength = "ECAPA-TDNN (SpeechBrain)", "strong"

    def __init__(self, savedir):
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(savedir), run_opts={"device": "cpu"})

    @torch.inference_mode()
    def embed(self, y):
        return self.model.encode_batch(torch.from_numpy(y.astype(np.float32))[None]).squeeze().numpy()


class Ge2eVerifier(Verifier):
    name, strength = "GE2E (Resemblyzer)", "medium"

    def __init__(self):
        from resemblyzer import VoiceEncoder, preprocess_wav
        self.enc, self.pre = VoiceEncoder(device="cpu", verbose=False), preprocess_wav

    def embed(self, y):
        return self.enc.embed_utterance(self.pre(y, source_sr=SR))


class BuiltinVerifier(Verifier):
    name, strength = "built-in (pooled WavLM layer 6, weak)", "weak"

    def __init__(self, engine):
        self.engine = engine

    def embed(self, y):
        f = self.engine.features(y).float()
        return torch.cat([f.mean(0), f.std(0)]).numpy()


def load_verifier(assets, engine, prefer: str = "auto") -> Verifier:
    order = {"auto": ["ecapa", "ge2e", "builtin"], "ecapa": ["ecapa"], "ge2e": ["ge2e"],
             "builtin": ["builtin"]}[prefer]
    errors = []
    for kind in order:
        try:
            if kind == "ecapa":
                return EcapaVerifier(assets / "verifiers" / "ecapa")
            if kind == "ge2e":
                return Ge2eVerifier()
            return BuiltinVerifier(engine)
        except Exception as e:  # missing package, no internet for first download, ...
            errors.append(f"{kind}: {type(e).__name__}")
    raise RuntimeError("No speaker verifier available: " + "; ".join(errors))


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# -------------------------------------------------------------- calibrated risk

@dataclass
class Baseline:
    genuine: float
    impostor: float
    ref_embedding: np.ndarray


def make_baseline(verifier: Verifier, original: np.ndarray, impostor_clips: list[np.ndarray]) -> Baseline:
    half = len(original) // 2
    e_full = verifier.embed(original)
    genuine = cos(verifier.embed(original[:half]), verifier.embed(original[half:]))
    impostor = float(np.mean([cos(e_full, verifier.embed(c)) for c in impostor_clips])) if impostor_clips else 0.0
    return Baseline(genuine, impostor, e_full)


def voice_risk(verifier: Verifier, base: Baseline, anonymized: np.ndarray) -> tuple[float, float]:
    sim = cos(base.ref_embedding, verifier.embed(anonymized))
    span = max(base.genuine - base.impostor, 1e-6)
    return float(np.clip((sim - base.impostor) / span, 0.0, 1.0)), sim


def traffic_light(risk: float) -> str:
    return "green" if risk < 0.25 else ("yellow" if risk < 0.5 else "red")


# ------------------------------------------------------------------ word check

@dataclass
class WordCheck:
    available: bool
    wer: float | None = None
    differences: list[dict] = field(default_factory=list)
    original_text: str = ""
    anonymized_text: str = ""
    note: str = ""


def word_check(original: np.ndarray, anonymized: np.ndarray, model_name: str = "base",
               language: str | None = None) -> WordCheck:
    try:
        import whisper
    except ImportError:
        return WordCheck(False, note="install 'openai-whisper' to enable the automatic word check")
    model = whisper.load_model(model_name, device="cpu")
    opts = {"fp16": False, "language": language}
    t1 = model.transcribe(original.astype(np.float32), **opts)["text"].strip()
    t2 = model.transcribe(anonymized.astype(np.float32), **opts)["text"].strip()

    def norm(t):
        return "".join(c.lower() if c.isalnum() or c.isspace() else " " for c in t).split()

    a, b = norm(t1), norm(t2)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    diffs, errors = [], 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            errors += max(i2 - i1, j2 - j1)
            diffs.append({"type": tag, "original": " ".join(a[i1:i2]), "anonymized": " ".join(b[j1:j2]),
                          "context": " ".join(a[max(0, i1 - 4):i1])})
    return WordCheck(True, errors / max(len(a), 1), diffs, t1, t2)
