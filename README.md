# Stimmschutz

**Offline voice anonymization you can verify.**

Stimmschutz ("voice protection") will be a free, open-source desktop program that replaces a person's voice in audio or video recordings with an artificial voice that belongs to nobody – and then tests how recognizable the person still is.

> **Status (December 2026):** working command-line prototype (v0.2) – record your voice, get it back in a voice of nobody with a randomized rhythm, plus a self-attack risk report. Not yet a release for non-technical users.

---

## The problem

Journalists, researchers and NGOs record people who must stay anonymous: whistleblowers, informants, victims of violence, refugees, research participants. Their voice alone can reveal them.

Current ways to hide a voice have serious gaps:

| Method | Problem |
|---|---|
| Pitch shifting / robot effects | Can often be reversed; offers little protection against modern speaker recognition |
| Online AI voice changers | The original, unprotected recording must be uploaded to a company's server |
| Local AI voice changers (e.g. RVC) | Built to copy real people's voices; need a graphics card and technical setup |
| Re-recording with another speaker | Costs time and loses the original emotion |
| All of the above | Nobody tells the user whether the result is actually safe |

A documented example: in a BBC Panorama programme, an anonymous source's face was hidden but his real voice was kept – friends recognized him, and the UK regulator Ofcom upheld his privacy complaint. More evidence: [docs/research.md](docs/research.md).

---

## The planned solution

Stimmschutz runs **completely offline** on a normal laptop. Nothing is uploaded.

```
Recording (audio or video)
   ↓  1. Analyze      – find where the protected person speaks (speaker diarization)
   ↓                    and separate WHAT is said, HOW it is said, WHO says it
   ↓  2. Remove       – discard the voice identity, normalize the personal pitch level,
   ↓                    slightly vary sound durations (rhythm can identify people)
   ↓  3. New voice    – rebuild speech from tiny pieces of many speakers (kNN-VC)
   ↓                    → a natural voice that belongs to nobody
   ↓  4. Rebuild      – a neural vocoder (HiFi-GAN) produces clear audio
   ↓  5. Check        – independent attacker tests try to re-identify the speaker;
                        speech recognition checks the words are correct
Result: 🟢 safe   🟡 unsure   🔴 not safe   (+ hidden file metadata removed)
```

Details: [docs/method.md](docs/method.md)

**Design principles**
- **Offline only** – no network connection, models are shipped with the program
- **No voice cloning** – outputs only artificial voices of nobody, never a real person's voice
- **Honest** – shows an estimated risk, never promises "100 % anonymous"
- **Runs on normal laptops** – models exported to ONNX and compressed with INT8 quantization
- **Open source** – everyone can verify what the program does

---

## Try the prototype

Needs Python 3.10–3.12 and about 3 GB of disk space. Everything runs on the CPU; after the one-time download nothing leaves your computer.

```bash
git clone https://github.com/gautam0901-maker/stimmschutz.git
cd stimmschutz
python -m venv .venv
# Windows: .venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS/Linux:
.venv/bin/pip install -r requirements.txt

python run.py setup      # once: models (~1.3 GB) + LibriSpeech voice pool (~340 MB)
python run.py record     # speak 10–30 s, press Enter, hear before/after + risk report
python run.py anonymize -i interview.wav
```

What the prototype does today:

| Step | Status |
|---|---|
| Content features + vocoder (WavLM + HiFi-GAN, from kNN-VC) | ✅ re-implemented without torchaudio, chunked for long recordings |
| **One-time voice:** fresh random mix of pool speakers per recording | ✅ |
| **Rhythm anonymization:** syllables found from loudness, random smooth speed changes, pause changes | ✅ (small measured effect so far) |
| **Attacker-in-the-loop:** calibrated re-identification risk, automatic retries | ✅ ECAPA / GE2E / built-in fallback |
| Automatic word check (lists only differing words) | ✅ optional, with Whisper |
| Speaker selection in interviews, video, desktop UI, ONNX/INT8 | planned |

Windows on ARM (Snapdragon): install Python 3.12 **ARM64**, then `pip install torch --extra-index-url https://download.pytorch.org/whl` before the other requirements.

---

## First experiment (November 2026)

kNN-VC on a CPU only (2 threads), 3 LibriSpeech speakers, independent speaker encoder (GE2E):

| | Similarity to the speaker's other recording |
|---|---|
| Unprotected | 0.935 |
| **After anonymization** | **0.638** |
| Two different people (reference) | 0.590 |

About 0.3 s of compute per second of audio. Not a privacy proof: with a tiny voice pool, two anonymized recordings of the same person were still easy to link, and the voice sounded robotic – which led to the one-time voice, the larger pool and the rhythm module in the prototype. Details: [experiments/01_first_cpu_test](experiments/01_first_cpu_test/README.md).

---

## Who it is for

- Freelance journalists, local newsrooms, podcasters and documentary makers
- NGOs working with refugees or victims of violence
- Researchers who must anonymize interview recordings
- Whistleblower support organizations

---

## Roadmap

- [x] Problem and user research
- [x] Analysis of existing tools and research
- [x] Method selection
- [x] First CPU test: anonymize sample recordings and measure speaker similarity
- [x] Offline pipeline (analysis → anonymization → vocoder) – prototype v0.2
- [x] Rhythm (duration) perturbation – first version
- [x] Built-in risk test with automatic retries – first version
- [ ] Proper privacy evaluation (EER, informed attackers, many speakers)
- [ ] German voice pool
- [ ] Speaker selection for interviews (diarization)
- [ ] Video support and metadata removal
- [ ] Model compression (ONNX + INT8) and CPU benchmarks
- [ ] Simple desktop interface
- [ ] User tests with journalists and NGOs
- [ ] Packaged releases for Windows and Linux (macOS planned)

---

## Limitations (honest)

- No tool can make a voice perfectly unidentifiable. Stimmschutz estimates the risk; it does not guarantee anonymity.
- Word choice, speaking style and the content itself can still reveal a person.
- First languages: German and English.

---

## Built on research

Stimmschutz does not reinvent voice anonymization. It builds on published research, including the [VoicePrivacy Challenge](https://arxiv.org/html/2601.11846), [kNN-VC](https://www.isca-archive.org/interspeech_2023/baas23_interspeech.html) and [VoicePAT](https://github.com/DigitalPhonetics/VoicePAT). Full list: [docs/research.md](docs/research.md).

---

## Author

Gautam Ramesh – M.Sc. Business Intelligence & Data Analytics, Hochschule Emden/Leer. Background in speech ML ([chola-compressor](https://huggingface.co/Gautam0901/chola-compressor)), edge AI on NVIDIA Jetson and model quantization.

## License

Code: [MIT](LICENSE). Model weights are downloaded from [kNN-VC](https://github.com/bshall/knn-vc) (MIT); voice pool data: LibriSpeech (CC BY 4.0) or CMU ARCTIC.
