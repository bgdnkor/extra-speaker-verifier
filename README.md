# Speaker Identity Verifier

Offline character-voice QC: enrol each character from a few reference clips, then check whether a new line really sounds like the expected character. Pure Python + NumPy/SciPy, no network, no pretrained weights, MIT licensed.

Built for small game/audio teams who get a batch of voice lines back from a TTS model or a voice actor and need a fast, explainable first pass before a human listens.

## What it does

- **Enrol** a character from 1+ WAV reference clips (`refs/<character>/*.wav`).
- **Verify** a CSV or JSON manifest of clips (`clip,expected`) and get a JSON report with `pass` / `flag`, a confidence score, per-character scores, and a plain reason (`ok`, `wrong_character`, `unknown_speaker`, `low_confidence`, `short_clip`, `low_snr`).
- **Calibrate** the pass threshold on a labelled manifest (`clip,expected,label` where label is `match` or `mismatch`) and get accuracy, false-pass rate and false-flag rate per threshold.
- **Handle edge cases gracefully**: short clips (<2 s), noisy clips, silent files, corrupt WAVs, 8/16/24/32-bit PCM, stereo and non-16 kHz input all produce a clear result or a typed error instead of a crash.

## Quick start

```bash
pip install -r requirements.txt
python -m speakerverifier enroll --refs samples/refs --out model.json
python -m speakerverifier verify --model model.json --manifest samples/manifest.csv --out report.json
python -m speakerverifier calibrate --model model.json --labeled samples/labeled.csv --out calibration.json
```

`verify --fail-on-flag` exits with code 2 when any clip is flagged, so it can gate a CI or asset pipeline. Errors exit with code 1 and print `error: ...` to stderr.

### Manifest formats

`verify` manifest:

```csv
clip,expected
tests/Mira_test1.wav,Mira
tests/Mira_test1.wav,Taro
```

`calibrate` manifest adds a `label` column (`match` when the clip really is the expected character, `mismatch` when it is a wrong or unknown speaker):

```csv
clip,expected,label
tests/Mira_test1.wav,Mira,match
tests/Zoe_test1.wav,Mira,mismatch
```

Relative clip paths are resolved against the manifest's folder. JSON manifests are also accepted: either a list of objects or an object with a `clips` / `items` list, e.g. `[{"clip": "tests/Mira_test1.wav", "expected": "Mira"}]`.

### Report shape

```json
{
  "threshold": 0.45,
  "unknown_threshold": 0.2,
  "margin_threshold": 0.5,
  "n_clips": 15,
  "summary": {"pass": 9, "flag": 6},
  "results": [
    {
      "clip": "tests/Mira_test1.wav",
      "expected": "Mira",
      "best_character": "Mira",
      "confidence": 0.79489,
      "margin": 1.8264,
      "verdict": "pass",
      "reason": "ok",
      "scores": {"Mira": 0.79489, "Nova": 0.18, "Taro": 0.12},
      "duration_s": 3.82,
      "snr_db": 24.1,
      "warnings": []
    }
  ]
}
```

## How the score works (plain language)

1. **Conditioning**: silence trim, 80–3800 Hz band-pass, and light spectral subtraction of the stationary noise floor.
2. **Features** (25 ms frames, 10 ms hop): MFCCs 1–20 with cepstral mean normalisation, their first-order deltas, log-mel band energies, pitch (autocorrelation F0), spectral centroid and flatness. Each block is L2-normalised and weighted, giving a ~140-dim vector.
3. **Model**: each character gets the mean feature vector of its reference clips. A shared within-speaker spread is estimated from the references and blended with the global spread (so a single-reference character still works). Each dimension is weighted by a clipped diagonal Fisher score (between-character variance / within-character variance).
4. **Score**: `raw = -0.5 * weighted_mean(((x - mean) / sigma)^2)` and `confidence = exp(raw)` in 0..1, where 1.0 is a perfect match.
5. **Decision**:
   - `best_character != expected` → `flag` / `wrong_character`
   - `confidence >= threshold` → `pass` / `ok`
   - otherwise, if the clip was short or had low SNR → `flag` / `short_clip` or `low_snr`
   - otherwise, if `confidence < unknown_threshold` or the lead over the runner-up (`margin`) is below `margin_threshold` → `flag` / `unknown_speaker`
   - otherwise → `flag` / `low_confidence`

Defaults: `threshold=0.45`, `unknown_threshold=0.20`, `margin_threshold=0.50`. Override per run with `--threshold`, `--unknown-threshold`, `--margin-threshold`, or tune on labelled data with `calibrate`.

## How accuracy changes with the number of references

`scripts/refs_ablation.py` enrols from the first *n* reference clips per character and evaluates the bundled labelled set (9 clean matches, 2 deliberately mislabelled, 2 unknown speakers). Measured offline:

| Refs / character | Clean pass | Wrong char flagged | Unknown flagged | Calibration accuracy | Recommended threshold | Min clean confidence |
|---|---|---|---|---|---|---|
| 1 | 0/9 | 2/2 | 2/2 | 0.31 | 0.95 | 0.000 |
| 2 | 3/9 | 2/2 | 2/2 | 0.92 | 0.25 | 0.205 |
| 3 | 7/9 | 2/2 | 2/2 | 0.92 | 0.41 | 0.430 |
| 4 | 8/9 | 2/2 | 2/2 | 0.92 | 0.49 | 0.509 |
| 5 | 9/9 | 2/2 | 2/2 | 1.00 | 0.55 | 0.552 |

Takeaway: 3 short references already work (7/9 clean lines pass at the default 0.45 threshold, 92% calibration accuracy after tuning the threshold to 0.41); 5 references give the full 9/9 and a clean 1.00 calibration. One reference is not enough for this feature set. More varied sentences per character help most when two characters have similar voices.

## Robustness: what survives and what does not

`scripts/robustness_eval.py` applies synthetic degradations to the 9 clean test clips (3 per enrolled character) and scores them with the default model/thresholds. Measured offline:

| Variant | Pass | Correct identity | Reasons | Mean conf | Min conf |
|---|---|---|---|---|---|
| clean | 9/9 | 9/9 | ok:9 | 0.692 | 0.552 |
| short_1.5s (first 1.5 s) | 6/9 | 8/9 | ok:6, short_clip:2, wrong_character:1 | 0.483 | 0.312 |
| noise_15db (white noise) | 0/9 | 6/9 | low_snr:6, wrong_character:3 | 0.126 | 0.082 |
| noise_10db (white noise) | 0/9 | 6/9 | low_snr:6, wrong_character:3 | 0.031 | 0.012 |
| reverb_mild (RT60 ~0.35 s, 30% wet) | 6/9 | 8/9 | ok:6, low_confidence:1, low_snr:1, wrong_character:1 | 0.555 | 0.425 |
| music_bed (C-major chord at -18 dB) | 0/9 | 3/9 | low_snr:3, wrong_character:6 | 0.000 | 0.000 |
| pitch_up_2st (+2 semitones, faster) | 8/9 | 8/9 | ok:8, wrong_character:1 | 0.553 | 0.463 |
| pitch_down_2st (-2 semitones, slower) | 8/9 | 9/9 | ok:8, low_confidence:1 | 0.532 | 0.407 |

Plain statement of what the method survives:

- **Clean lines**: yes, 9/9 pass with clear margins.
- **Mild reverb**: mostly survives (6/9 pass, 8/9 correct identity); the rest are flagged, not silently accepted.
- **Emotional delivery (simulated by +/-2 semitone pitch/tempo shifts)**: mostly survives (8/9 pass each way); stronger shifts or whispered/shouted delivery are untested and should be calibrated on real samples.
- **Short clips (<2 s)**: handled without crashing; clips under 2 s are flagged `short_clip` even when the identity is right, so a human can decide. 6/9 short variants still passed because the 1.5 s cut left enough voiced audio; 2 were flagged `short_clip`.
- **White noise**: handled and flagged `low_snr`; identity is often still right (6/9) but confidence drops below the pass threshold. Treat noisy lines as "needs a listen", not as automatic rejects.
- **Background music**: **not survived** with this simple spectral-subtraction front end (0/9 pass, 3/9 correct identity). Music overlaps the speech band and biases the noise-floor estimate. For music-heavy material, verify music-free stems or add a dedicated source-separation step first.

## Bundled samples and measured results

`samples/` contains 15 reference clips (5 each for Mira, Taro, Nova), 12 test clips, plus `manifest.csv`, `labeled.csv`, `model.json`, `report.json` and `calibration.json`. All clips are synthetic TTS from Piper voices (MIT, see `samples/README.md`), 16 kHz mono 16-bit WAV, ~3–4 s each.

Measured on the bundled set (`samples/report.json`, default thresholds):

| Case | Clips | Result |
|---|---|---|
| Clean lines from enrolled characters | 9 | 9/9 `pass` (confidence 0.55–0.81) |
| Lines labelled as the wrong character | 2 | 2/2 `flag` / `wrong_character` |
| Unknown speakers (one male, one female, never enrolled) | 2 | 2/2 `flag` / `unknown_speaker` |
| Short clip (1.72 s) | 1 | `flag` / `short_clip` |
| Noisy clip (white noise, ~12 dB SNR) | 1 | `flag` / `low_snr` |

Calibration on `samples/labeled.csv` (13 labelled clips: 9 clean matches, 2 mislabelled, 2 unknown): **accuracy 1.00, false-pass 0.00, false-flag 0.00** at the recommended threshold **0.55**; every threshold from 0.45 to 0.55 also gives 1.00 on this set. The default 0.45 leaves headroom for noisier real recordings.

## Tests

```bash
python -m pytest -q
```

36 offline tests cover audio loading (8-bit, stereo, resampling, corrupt/empty/silent files), feature extraction (determinism, pitch ordering, short/noisy warnings), enrolment, model save/load, verification verdicts, calibration, manifest/model error paths, single-reference/single-character models, and the CLI (including `--fail-on-flag` exit code 2).

## Honest limitations

- **Not anti-spoofing.** A voice clone or a skilled impression of an enrolled character can pass. Use it as a first-pass QC filter, not as proof of identity.
- **Similar voices are the hard case.** In the bundled set the closest pair is Mira vs Nova (both female TTS voices); the tightest clean margin is 0.0006 on `Nova_test2.wav` (still correct, confidence 0.55). With real actors of similar timbre, add more reference clips and calibrate on your own labelled data.
- **Content and language matter.** Features are averaged over the clip; very short clips or clips with unusual content (whispering, singing, heavy accents, different language) can drift. Short/noisy clips are flagged rather than silently accepted.
- **Unknown detection is a heuristic.** It uses low confidence plus a small lead over the runner-up. A new speaker who happens to sound close to an enrolled character may be accepted; calibrate `threshold`, `unknown_threshold` and `margin_threshold` on your own data.
- **No diarisation.** One clip is assumed to contain one speaker. Overlapping speakers or long multi-speaker files should be split first.
- **Background music is the weakest case.** See the robustness table: a music bed at -18 dB breaks the current noise-floor estimate. Use music-free stems or a source-separation step before verifying.
- **Mandarin production.** All bundled samples are English, and the features are language-agnostic DSP (MFCCs, log-mel envelope, F0, spectral shape), so the tool runs on Mandarin audio unchanged. However, Mandarin is tonal: lexical tone changes F0 within a syllable, which can blur the pitch cue and shift the confidence distribution. Enrol Mandarin reference clips per character and run `calibrate` on Mandarin labelled clips before trusting the default thresholds; do not assume the English threshold (0.45) transfers. Tonal minimal pairs and code-switching should be checked by a human.
- **CPU-only hand-crafted features.** No x-vectors or neural embeddings; accuracy is lower than a trained speaker-verification model, in exchange for zero weights, tiny footprint and full explainability.

## When a human must still decide

Use the tool to triage a batch and catch obvious wrong-voice lines; a human should make the final call when:

- a clip is flagged only because it is short or noisy (`short_clip`, `low_snr`) but the identity looks right;
- two enrolled characters have very similar voices and the margin is small;
- the line is whispered, shouted, sung, or delivered with strong emotion;
- the material has background music or heavy processing;
- the voice is a clone or an impression of an enrolled character (the tool is not anti-spoofing);
- the language/accent differs from the enrolment clips (especially tonal Mandarin vs English-calibrated thresholds).

## Requirements and dependencies

- Python 3.11+ (uses modern type hints such as `str | Path`).
- Runtime: `numpy>=1.24` (arrays, FFT, linear algebra) and `scipy>=1.10` (DCT, Butterworth band-pass, polyphase resampling). Both are standard, open-source (BSD-3-Clause), CPU-only, and available offline once installed.
- Tests: `pytest` (dev only, not needed at runtime).
- No network calls, no pretrained weights, no paid APIs, no credentials.

## Licence and provenance

- Code: MIT (see `LICENSE`).
- Bundled sample audio: generated with [Piper TTS](https://github.com/OHF-Voice/piper1-gpl) voices from [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) (MIT). Voice names: `en_US-amy-medium` (Mira), `en_US-ryan-medium` (Taro), `en_US-lessac-medium` (Nova), `en_US-joe-medium` (Kai), `en_US-kristin-medium` (Zoe). See `samples/README.md`.
- No pretrained weights are shipped or downloaded at runtime.
