# Experiment 01 – first CPU test (kNN-VC)

**Question:** Can kNN-VC, running on a CPU only, change a voice enough that a speaker recognizer no longer matches it to the original speaker?

**Setup**
- 3 LibriSpeech speakers, one utterance each (about 14–17 s), split into two halves:
  part A = the "interview" to protect, part B = another recording an attacker might have.
- Part A is anonymized with [kNN-VC](https://github.com/bshall/knn-vc) (WavLM-Large layer 6 + prematched HiFi-GAN, k = 4).
  The voice pool contains **only the other speakers**, so the new voice is built from other people.
- An independent speaker encoder (Resemblyzer, GE2E) compares the recordings (cosine similarity).
- Hardware: cloud container, 2 CPU threads, no GPU.

**Results (22 Nov 2026)**

| Measure | Mean |
|---|---|
| Genuine similarity (same person, unprotected) | 0.935 |
| **Similarity after anonymization** | **0.638** |
| Impostor similarity (different people) | 0.590 |
| Informed attacker (anonymized B vs anonymized A) | 0.947 |
| Real-time factor on CPU | 0.29 (≈ 3.5× faster than real time) |

Full per-speaker numbers: [`results/01_first_cpu_test.md`](results/01_first_cpu_test.md) · audio examples: [`results/audio/`](results/audio/)

**What this shows**
- ✅ **The core works on a CPU.** Without protection the verifier matches the speaker easily (0.935). After anonymization the similarity drops to 0.638 – close to what two *different* people score (0.590).
- ✅ **Fast enough for a laptop:** about 0.3 seconds of compute per second of audio on 2 CPU threads, before any ONNX/INT8 optimization.
- ⚠️ **Linkability is high (0.947).** Two anonymized recordings of the same person still sound like the same new voice. With only two pool speakers, everyone is mapped onto almost the same voice, so this number cannot yet tell whether an informed attacker could *identify* the person – it needs a bigger pool and a proper "informed impostor" comparison. This is exactly the known weakness the project plans to address (larger pools, randomized pseudo-speakers, rhythm changes).
- ⚠️ **Not a privacy proof.** One verifier, three speakers, short clips. The official VoicePrivacy evaluation (EER with ECAPA-TDNN, informed attackers, many speakers) comes next.
- Pitch values in the detailed table are rough estimates (pYIN on short clips).

**What changed after this experiment** (prototype v0.2): larger voice pool (LibriSpeech, 30 speakers), a fresh random voice mix per recording, rhythm anonymization, and an attacker-in-the-loop with automatic retries.

**Next experiments**
1. Bigger pool: LibriSpeech dev-clean (40 speakers, ~5 h), fixed pool, informed-impostor comparison, EER instead of single similarity values.
2. Second verifier: ECAPA-TDNN (SpeechBrain).
3. Word check with Whisper (word error rate before/after).
4. Rhythm perturbation and its effect on duration-based attacks.
5. Speed: WavLM-Large vs. WavLM-Base+, FP32 vs. INT8 (ONNX Runtime).

**Run it yourself**
```bash
cd experiments/01_first_cpu_test
pip install -r requirements.txt
python download.py          # kNN-VC code + weights (~1.3 GB) + 3 sample clips
python run_experiment.py
```

**Credits:** kNN-VC by Baas, van Niekerk & Kamper (MIT licence). Speech samples from LibriSpeech (Panayotov et al., CC BY 4.0), via the librosa data repository. Speaker encoder: Resemblyzer (Apache 2.0).
