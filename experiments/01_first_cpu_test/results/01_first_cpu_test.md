# Experiment 01 – first CPU test (kNN-VC)

- Method: kNN-VC (WavLM-Large layer 6 + prematched HiFi-GAN), pool = other speakers
- Verifier: Resemblyzer GE2E speaker encoder, cosine similarity
- Speakers: 3 (one utterance each, split into two halves)
- CPU threads: 2

| Measure | Mean |
|---|---|
| Genuine similarity (same person, unprotected) | 0.935 |
| **Similarity after anonymization** | **0.638** |
| Impostor similarity (different people) | 0.59 |
| Informed attacker (anonymized vs anonymized) | 0.947 |
| Real-time factor on CPU (lower = faster) | 0.29 |

| Speaker | Genuine | Anonymized | Impostor | Informed | F0 before → after (Hz) | RTF |
|---|---|---|---|---|---|---|
| 198-209-0000 | 0.926 | 0.617 | 0.592 | 0.942 | 261.7 → 147.7 | 0.28 |
| 3436-172162-0000 | 0.944 | 0.65 | 0.604 | 0.951 | 143.5 → 101.5 | 0.29 |
| 5703-47212-0000 | 0.935 | 0.647 | 0.575 | 0.948 | 78.3 → 155.6 | 0.3 |

Reading the numbers: if 'after anonymization' is close to 'impostor', the original speaker
looks like a stranger to the verifier. A high 'informed attacker' value means two anonymized
recordings of the same person can still be linked to each other (expected with a tiny pool;
a known open problem the project addresses with larger pools and rhythm changes).
