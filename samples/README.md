# Bundled sample clips

All WAV files in `refs/` and `tests/` are synthetic speech generated with
[Piper TTS](https://github.com/OHF-Voice/piper1-gpl) using voices from
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) (MIT
licence). They are included so the test suite runs fully offline without
Piper or any model weights.

| Character | Piper voice | Role |
|---|---|---|
| Mira | `en_US-amy-medium` | enrolled (5 refs, 3 test lines) |
| Taro | `en_US-ryan-medium` | enrolled (5 refs, 3 test lines) |
| Nova | `en_US-lessac-medium` | enrolled (5 refs, 3 test lines) |
| Kai | `en_US-joe-medium` | unknown male speaker, not enrolled |
| Zoe | `en_US-kristin-medium` | unknown female speaker, not enrolled |

Derived clips:

- `tests/Mira_short.wav` — 1.72 s clip (short-clip handling).
- `tests/Mira_noisy.wav` — `Mira_test1.wav` with white noise added at 15 dB SNR
  (noise handling).

All clips are 16 kHz mono 16-bit PCM WAV, peak-normalised to about -3 dBFS and
capped at 4 s. Regenerate with `scripts/generate_samples.py` (see its docstring).

Files:

- `manifest.csv` — 15 verification rows (clean, mislabelled, unknown, short, noisy).
- `labeled.csv` — 13 labelled rows for threshold calibration.
- `model.json`, `report.json`, `calibration.json` — outputs from the commands in
  the top-level README.
