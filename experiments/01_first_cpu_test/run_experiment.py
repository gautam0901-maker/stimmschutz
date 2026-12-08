"""
Stimmschutz – Experiment 01: first CPU test of kNN-VC voice anonymization.

What it does
------------
For every speaker in the data folder ("protected speaker"):
  1. Split the recording into two halves:
       part A = the interview segment we want to protect
       part B = another recording of the same person that an attacker might have
  2. Anonymize part A with kNN-VC, using the OTHER speakers as the voice pool
     (so the new voice is built from pieces of other people, never the protected speaker).
  3. Measure with an independent speaker encoder (Resemblyzer, GE2E):
       genuine     = similarity(B, original A)     -> how easy identification is without protection
       anonymized  = similarity(B, anonymized A)   -> how easy it is after Stimmschutz
       impostor    = similarity(B, other speakers) -> what "a different person" looks like
       informed    = similarity(anonymized B, anonymized A)
                     -> attacker who knows the tool and runs it on B too (linkability)
  4. Measure CPU speed (real-time factor) and median pitch before/after.

Results are written to results/01_first_cpu_test.json and .md, audio to results/audio/.

Limits (honest)
---------------
- Tiny data: one utterance per speaker and a very small pool. A real pool needs
  several minutes from many speakers (e.g. LibriSpeech dev-clean). Expect much better
  quality with a bigger pool.
- One verifier only (GE2E). Later: ECAPA-TDNN and the VoicePrivacy attacker setup.
- No word check yet (Whisper) and no rhythm perturbation yet.

Usage
-----
python experiments/01_first_cpu_test.py \
    python download.py        (once)
    python run_experiment.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

SR = 16000
HERE = Path(__file__).resolve().parent


def load_wav(path: Path) -> np.ndarray:
    """Load audio as mono float32 at 16 kHz."""
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()
    return y


def load_knnvc(knnvc_dir: Path, models_dir: Path):
    """Build kNN-VC (WavLM-Large encoder + prematched HiFi-GAN) from local weights, on CPU."""
    sys.path.insert(0, str(knnvc_dir))
    from wavlm.WavLM import WavLM, WavLMConfig
    from hifigan.models import Generator as HiFiGAN
    from hifigan.utils import AttrDict
    from matcher import KNeighborsVC

    with open(knnvc_dir / "hifigan" / "config_v1_wavlm.json") as f:
        h = AttrDict(json.load(f))
    gen = HiFiGAN(h)
    sd = torch.load(models_dir / "prematch_g_02500000.pt", map_location="cpu", weights_only=False)
    gen.load_state_dict(sd["generator"])
    gen.eval()
    gen.remove_weight_norm()

    ckpt = torch.load(models_dir / "WavLM-Large.pt", map_location="cpu", weights_only=False)
    wavlm = WavLM(WavLMConfig(ckpt["cfg"]))
    wavlm.load_state_dict(ckpt["model"])
    wavlm.eval()

    n_wavlm = sum(p.numel() for p in wavlm.parameters())
    n_gen = sum(p.numel() for p in gen.parameters())
    return KNeighborsVC(wavlm, gen, h, device="cpu"), n_wavlm, n_gen


def limit_peak(y: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Avoid clipping: kNN-VC's loudness normalization can push peaks above 1.0."""
    m = float(np.max(np.abs(y)))
    return y * (peak / m) if m > peak else y


def median_f0(y: np.ndarray) -> float:
    import librosa
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=SR, frame_length=1024)
    f0 = f0[voiced] if voiced is not None else f0
    f0 = f0[~np.isnan(f0)]
    return float(np.median(f0)) if len(f0) else float("nan")


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--knnvc-dir", type=Path, default=HERE / "third_party" / "knn-vc")
    ap.add_argument("--models-dir", type=Path, default=HERE / "models")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    files = sorted([p for p in args.data.iterdir() if p.suffix.lower() in {".wav", ".flac", ".ogg"}])
    if len(files) < 3:
        sys.exit("Need at least 3 recordings from different speakers in --data.")

    (args.out / "audio").mkdir(parents=True, exist_ok=True)

    print("Loading kNN-VC on CPU ...")
    t0 = time.perf_counter()
    knnvc, n_wavlm, n_gen = load_knnvc(args.knnvc_dir, args.models_dir)
    load_s = time.perf_counter() - t0
    print(f"  WavLM-Large: {n_wavlm/1e6:.1f}M params, HiFi-GAN: {n_gen/1e6:.1f}M params, load {load_s:.1f}s")

    from resemblyzer import VoiceEncoder, preprocess_wav
    enc = VoiceEncoder(device="cpu", verbose=False)

    def embed(y: np.ndarray) -> np.ndarray:
        return enc.embed_utterance(preprocess_wav(y, source_sr=SR))

    audio = {f.stem.split(".")[0]: load_wav(f) for f in files}
    results = []

    for spk, y in audio.items():
        others = {k: v for k, v in audio.items() if k != spk}
        half = len(y) // 2
        part_a, part_b = y[:half], y[half:]

        # matching set (voice pool) from the other speakers only
        pool = knnvc.get_matching_set([torch.from_numpy(v)[None] for v in others.values()])

        t = time.perf_counter()
        q = knnvc.get_features(torch.from_numpy(part_a)[None])
        anon_a = limit_peak(knnvc.match(q, pool, topk=args.topk).numpy())
        conv_s = time.perf_counter() - t
        rtf = conv_s / (len(part_a) / SR)

        anon_b = limit_peak(knnvc.match(knnvc.get_features(torch.from_numpy(part_b)[None]), pool, topk=args.topk).numpy())

        sf.write(args.out / "audio" / f"{spk}_original_A.wav", part_a, SR)
        sf.write(args.out / "audio" / f"{spk}_anonymized_A.wav", anon_a, SR)

        e_b, e_a, e_anon_a, e_anon_b = embed(part_b), embed(part_a), embed(anon_a), embed(anon_b)
        e_others = {k: embed(v) for k, v in others.items()}

        r = {
            "speaker": spk,
            "segment_seconds": round(len(part_a) / SR, 2),
            "genuine_similarity": round(cos(e_b, e_a), 3),
            "anonymized_similarity": round(cos(e_b, e_anon_a), 3),
            "impostor_similarity_mean": round(float(np.mean([cos(e_b, e) for e in e_others.values()])), 3),
            "informed_attacker_similarity": round(cos(e_anon_b, e_anon_a), 3),
            "similarity_to_pool_speakers": {k: round(cos(e_anon_a, e), 3) for k, e in e_others.items()},
            "median_f0_original_hz": round(median_f0(part_a), 1),
            "median_f0_anonymized_hz": round(median_f0(anon_a), 1),
            "conversion_seconds": round(conv_s, 2),
            "real_time_factor": round(rtf, 2),
        }
        results.append(r)
        print(json.dumps(r, indent=2))

    summary = {
        "setup": {
            "method": "kNN-VC (WavLM-Large layer 6 + prematched HiFi-GAN), pool = other speakers",
            "verifier": "Resemblyzer GE2E speaker encoder, cosine similarity",
            "topk": args.topk,
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "wavlm_params_million": round(n_wavlm / 1e6, 1),
            "hifigan_params_million": round(n_gen / 1e6, 1),
            "model_load_seconds": round(load_s, 1),
            "n_speakers": len(audio),
        },
        "mean": {
            k: round(float(np.mean([r[k] for r in results])), 3)
            for k in ["genuine_similarity", "anonymized_similarity", "impostor_similarity_mean",
                      "informed_attacker_similarity", "real_time_factor"]
        },
        "per_speaker": results,
    }
    (args.out / "01_first_cpu_test.json").write_text(json.dumps(summary, indent=2))

    m = summary["mean"]
    lines = [
        "# Experiment 01 – first CPU test (kNN-VC)",
        "",
        f"- Method: {summary['setup']['method']}",
        f"- Verifier: {summary['setup']['verifier']}",
        f"- Speakers: {len(audio)} (one utterance each, split into two halves)",
        f"- CPU threads: {summary['setup']['threads']}",
        "",
        "| Measure | Mean |",
        "|---|---|",
        f"| Genuine similarity (same person, unprotected) | {m['genuine_similarity']} |",
        f"| **Similarity after anonymization** | **{m['anonymized_similarity']}** |",
        f"| Impostor similarity (different people) | {m['impostor_similarity_mean']} |",
        f"| Informed attacker (anonymized vs anonymized) | {m['informed_attacker_similarity']} |",
        f"| Real-time factor on CPU (lower = faster) | {m['real_time_factor']} |",
        "",
        "| Speaker | Genuine | Anonymized | Impostor | Informed | F0 before → after (Hz) | RTF |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['speaker']} | {r['genuine_similarity']} | {r['anonymized_similarity']} | "
            f"{r['impostor_similarity_mean']} | {r['informed_attacker_similarity']} | "
            f"{r['median_f0_original_hz']} → {r['median_f0_anonymized_hz']} | {r['real_time_factor']} |"
        )
    lines += [
        "",
        "Reading the numbers: if 'after anonymization' is close to 'impostor', the original speaker",
        "looks like a stranger to the verifier. A high 'informed attacker' value means two anonymized",
        "recordings of the same person can still be linked to each other (expected with a tiny pool;",
        "a known open problem the project addresses with larger pools and rhythm changes).",
    ]
    (args.out / "01_first_cpu_test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
