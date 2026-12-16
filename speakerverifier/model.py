"""Enrolment, verification and threshold calibration.

Scoring model (plain language):
  * Every enrolled character gets a mean feature vector from its reference
    clips.
  * A shared within-speaker spread (``sigma``) is estimated from how much the
    reference clips of the same character vary, blended with the global spread
    so a character with one reference still works.
  * Each feature dimension is weighted by how well it separates the enrolled
    characters relative to within-speaker variation (a diagonal Fisher score),
    clipped so no single dimension dominates.
  * A clip's raw score is the negative weighted mean squared distance from a
    character's mean, divided by two.  ``confidence = exp(raw_score)`` maps it
    to a 0..1 similarity where 1.0 is a perfect match.
  * A clip is flagged as an unknown speaker when its confidence is low and its
    lead over the runner-up character is small.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .audio import load_wav
from .errors import ManifestError, ModelError
from .features import extract_features

MODEL_VERSION = 2
DEFAULT_THRESHOLD = 0.45
DEFAULT_UNKNOWN_THRESHOLD = 0.20
DEFAULT_MARGIN_THRESHOLD = 0.50
AUDIO_SUFFIXES = {".wav"}


@dataclass
class CharacterModel:
    name: str
    mean: np.ndarray
    n_refs: int
    ref_fit_mean: float
    ref_fit_min: float

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "mean": [round(float(x), 8) for x in self.mean],
            "n_refs": self.n_refs,
            "ref_fit_mean": round(self.ref_fit_mean, 5),
            "ref_fit_min": round(self.ref_fit_min, 5),
        }

    @classmethod
    def from_json(cls, data: dict) -> "CharacterModel":
        try:
            mean = np.asarray(data["mean"], dtype=np.float64)
            return cls(
                name=str(data["name"]),
                mean=mean,
                n_refs=int(data["n_refs"]),
                ref_fit_mean=float(data["ref_fit_mean"]),
                ref_fit_min=float(data["ref_fit_min"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelError(f"malformed character entry: {exc}") from exc


@dataclass
class SpeakerModel:
    characters: dict[str, CharacterModel]
    sigma: np.ndarray
    weight: np.ndarray
    threshold: float = DEFAULT_THRESHOLD
    unknown_threshold: float = DEFAULT_UNKNOWN_THRESHOLD
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD
    embedding_dim: int = 0
    metadata: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "version": MODEL_VERSION,
            "embedding_dim": self.embedding_dim,
            "threshold": self.threshold,
            "unknown_threshold": self.unknown_threshold,
            "margin_threshold": self.margin_threshold,
            "metadata": self.metadata,
            "sigma": [round(float(x), 8) for x in self.sigma],
            "weight": [round(float(x), 8) for x in self.weight],
            "characters": [c.to_json() for c in self.characters.values()],
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SpeakerModel":
        p = Path(path)
        if not p.exists():
            raise ModelError(f"model file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelError(f"model file is not valid JSON: {p}: {exc}") from exc
        if data.get("version") != MODEL_VERSION:
            raise ModelError(f"unsupported model version: {data.get('version')!r}")
        chars = {}
        for entry in data.get("characters", []):
            cm = CharacterModel.from_json(entry)
            chars[cm.name] = cm
        if not chars:
            raise ModelError("model contains no characters")
        try:
            sigma = np.asarray(data["sigma"], dtype=np.float64)
            weight = np.asarray(data["weight"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelError(f"model is missing sigma/weight: {exc}") from exc
        dim = int(data.get("embedding_dim", len(sigma)))
        if len(sigma) != dim or len(weight) != dim:
            raise ModelError("model sigma/weight length does not match embedding_dim")
        for cm in chars.values():
            if len(cm.mean) != dim:
                raise ModelError(f"character {cm.name!r} mean length does not match embedding_dim")
        return cls(
            characters=chars,
            sigma=sigma,
            weight=weight,
            threshold=float(data.get("threshold", DEFAULT_THRESHOLD)),
            unknown_threshold=float(data.get("unknown_threshold", DEFAULT_UNKNOWN_THRESHOLD)),
            margin_threshold=float(data.get("margin_threshold", DEFAULT_MARGIN_THRESHOLD)),
            embedding_dim=dim,
            metadata=dict(data.get("metadata", {})),
        )


def _list_ref_clips(refs_dir: Path) -> dict[str, list[Path]]:
    if not refs_dir.exists() or not refs_dir.is_dir():
        raise ModelError(f"reference directory not found: {refs_dir}")
    out: dict[str, list[Path]] = {}
    for child in sorted(refs_dir.iterdir()):
        if not child.is_dir():
            continue
        clips = sorted(p for p in child.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES)
        if clips:
            out[child.name] = clips
    if not out:
        raise ModelError(f"no character folders with WAV clips found in {refs_dir}")
    return out


def _raw_score(x: np.ndarray, mean: np.ndarray, sigma: np.ndarray, weight: np.ndarray) -> float:
    d2 = ((x - mean) / sigma) ** 2
    return float(-0.5 * np.sum(weight * d2) / np.sum(weight))


def _similarity(raw_score: float) -> float:
    return float(np.exp(np.clip(raw_score, -50.0, 0.0)))


def enroll(
    refs_dir: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    unknown_threshold: float = DEFAULT_UNKNOWN_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> SpeakerModel:
    """Build a speaker model from ``refs_dir/<character>/*.wav``."""
    root = Path(refs_dir)
    grouped = _list_ref_clips(root)
    per_char: dict[str, np.ndarray] = {}
    dim = 0
    for name, clips in grouped.items():
        vectors = []
        for clip_path in clips:
            feats = extract_features(load_wav(clip_path))
            vectors.append(feats.raw)
            dim = len(feats.raw)
        per_char[name] = np.vstack(vectors)

    all_ref = np.vstack(list(per_char.values()))
    global_mean = np.mean(all_ref, axis=0)
    global_std = np.std(all_ref, axis=0)
    residuals = np.vstack([mat - np.mean(mat, axis=0) for mat in per_char.values()])
    within_var = np.mean(residuals**2, axis=0)
    char_means = {name: np.mean(mat, axis=0) for name, mat in per_char.items()}
    between_var = np.mean([(m - global_mean) ** 2 for m in char_means.values()], axis=0)

    # Blend within-speaker and global spread; guards against tiny/zero variance.
    sigma = np.sqrt(0.5 * within_var + 0.5 * global_std**2) + 1e-6
    weight = np.clip(between_var / (within_var + 1e-6), 0.1, 10.0)

    characters: dict[str, CharacterModel] = {}
    for name, mat in per_char.items():
        mean = char_means[name]
        if len(mat) >= 2:
            fits = []
            for i in range(len(mat)):
                others = np.delete(mat, i, axis=0)
                loo_mean = np.mean(others, axis=0)
                fits.append(_similarity(_raw_score(mat[i], loo_mean, sigma, weight)))
            fit_mean = float(np.mean(fits))
            fit_min = float(np.min(fits))
        else:
            fit_mean = 1.0
            fit_min = 1.0
        characters[name] = CharacterModel(
            name=name,
            mean=mean,
            n_refs=len(mat),
            ref_fit_mean=fit_mean,
            ref_fit_min=fit_min,
        )

    return SpeakerModel(
        characters=characters,
        sigma=sigma,
        weight=weight,
        threshold=threshold,
        unknown_threshold=unknown_threshold,
        margin_threshold=margin_threshold,
        embedding_dim=dim,
        metadata={"refs_dir": str(root), "n_characters": len(characters)},
    )


def _read_manifest(path: str | Path, required: Iterable[str]) -> list[dict[str, str]]:
    """Read a CSV or JSON manifest.

    CSV: header row with the required columns.  JSON: either a list of objects
    or an object with a ``clips`` / ``items`` list of objects.  Values are
    coerced to strings so both formats behave identically downstream.
    """
    p = Path(path)
    if not p.exists():
        raise ManifestError(f"manifest not found: {p}")
    required = list(required)
    if p.suffix.lower() == ".json":
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ManifestError(f"manifest is not valid JSON: {p}: {exc}") from exc
        if isinstance(data, dict):
            for key in ("clips", "items", "rows"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise ManifestError(f"JSON manifest must be a list of objects: {p}")
        rows = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ManifestError(f"JSON manifest row {i} is not an object: {p}")
            missing = [c for c in required if c not in item]
            if missing:
                raise ManifestError(f"JSON manifest row {i} is missing keys: {', '.join(missing)}")
            rows.append({k: str(v) for k, v in item.items()})
    else:
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ManifestError(f"manifest is empty: {p}")
            missing = [c for c in required if c not in reader.fieldnames]
            if missing:
                raise ManifestError(f"manifest {p} is missing columns: {', '.join(missing)}")
            rows = [dict(row) for row in reader]
    if not rows:
        raise ManifestError(f"manifest has no data rows: {p}")
    return rows


def _resolve_clip(base: Path, clip: str) -> Path:
    cp = Path(clip)
    return cp if cp.is_absolute() else (base / cp)


def score_clip(model: SpeakerModel, clip_path: str | Path) -> dict:
    """Score one clip against every enrolled character."""
    feats = extract_features(load_wav(clip_path))
    if model.embedding_dim and len(feats.raw) != model.embedding_dim:
        raise ModelError(
            f"embedding dimension mismatch: model={model.embedding_dim}, clip={len(feats.raw)}"
        )
    raw_scores = {
        name: _raw_score(feats.raw, cm.mean, model.sigma, model.weight)
        for name, cm in model.characters.items()
    }
    ranked = sorted(raw_scores.items(), key=lambda kv: -kv[1])
    best, best_raw = ranked[0]
    margin = float(best_raw - ranked[1][1]) if len(ranked) > 1 else 999.0
    sims = {name: _similarity(v) for name, v in raw_scores.items()}
    return {
        "best_character": best,
        "confidence": round(float(sims[best]), 5),
        "margin": round(margin, 4),
        "scores": {k: round(float(v), 5) for k, v in sorted(sims.items(), key=lambda kv: -kv[1])},
        "duration_s": round(feats.duration_s, 3),
        "median_f0_hz": round(feats.median_f0_hz, 1),
        "snr_db": round(feats.snr_db, 1),
        "voiced_fraction": round(feats.voiced_fraction, 3),
        "warnings": feats.warnings,
    }


def decide(
    result: dict,
    expected: str,
    threshold: float,
    unknown_threshold: float,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> tuple[str, str]:
    """Return ``(verdict, reason)`` for a scored clip."""
    best = result["best_character"]
    conf = float(result["confidence"])
    margin = float(result.get("margin", 999.0))
    warnings = result.get("warnings", [])
    if best != expected:
        return "flag", "wrong_character"
    if conf >= threshold:
        return "pass", "ok"
    if "short_clip_under_2s" in warnings:
        return "flag", "short_clip"
    if "low_snr" in warnings:
        return "flag", "low_snr"
    if conf < unknown_threshold or margin < margin_threshold:
        return "flag", "unknown_speaker"
    return "flag", "low_confidence"


def verify(
    model: SpeakerModel,
    manifest_path: str | Path,
    threshold: float | None = None,
    unknown_threshold: float | None = None,
    margin_threshold: float | None = None,
) -> dict:
    """Verify every row of a CSV manifest (columns: clip, expected)."""
    thr = model.threshold if threshold is None else float(threshold)
    unk = model.unknown_threshold if unknown_threshold is None else float(unknown_threshold)
    mar = model.margin_threshold if margin_threshold is None else float(margin_threshold)
    mp = Path(manifest_path)
    rows = _read_manifest(mp, ["clip", "expected"])
    base = mp.parent
    results = []
    counts = {"pass": 0, "flag": 0}
    for row in rows:
        clip = row["clip"].strip()
        expected = row["expected"].strip()
        if not clip or not expected:
            raise ManifestError(f"manifest row has empty clip/expected: {row}")
        if expected not in model.characters:
            raise ManifestError(f"expected character {expected!r} is not enrolled (known: {sorted(model.characters)})")
        scored = score_clip(model, _resolve_clip(base, clip))
        verdict, reason = decide(scored, expected, thr, unk, mar)
        counts[verdict] += 1
        results.append(
            {
                "clip": clip,
                "expected": expected,
                "best_character": scored["best_character"],
                "confidence": scored["confidence"],
                "margin": scored["margin"],
                "verdict": verdict,
                "reason": reason,
                "scores": scored["scores"],
                "duration_s": scored["duration_s"],
                "snr_db": scored["snr_db"],
                "warnings": scored["warnings"],
            }
        )
    return {
        "threshold": thr,
        "unknown_threshold": unk,
        "margin_threshold": mar,
        "n_clips": len(results),
        "summary": counts,
        "results": results,
    }


def calibrate(
    model: SpeakerModel,
    labeled_path: str | Path,
    thresholds: Iterable[float] | None = None,
) -> dict:
    """Sweep thresholds on a labelled manifest (columns: clip, expected, label).

    ``label`` is ``match`` when the clip really is the expected character and
    ``mismatch`` when it is a wrong or unknown speaker.  Reports accuracy,
    false-pass rate (mismatch accepted) and false-flag rate (match rejected)
    for every threshold and recommends one.
    """
    mp = Path(labeled_path)
    rows = _read_manifest(mp, ["clip", "expected", "label"])
    base = mp.parent
    scored_rows = []
    for row in rows:
        clip = row["clip"].strip()
        expected = row["expected"].strip()
        label = row["label"].strip().lower()
        if label not in {"match", "mismatch"}:
            raise ManifestError(f"label must be 'match' or 'mismatch', got {label!r}")
        if expected not in model.characters:
            raise ManifestError(f"expected character {expected!r} is not enrolled")
        scored = score_clip(model, _resolve_clip(base, clip))
        scored_rows.append((scored, expected, label))

    if thresholds is None:
        grid = [round(0.05 + 0.02 * i, 2) for i in range(46)]  # 0.05 .. 0.95
    else:
        grid = [float(t) for t in thresholds]
    unk = model.unknown_threshold
    mar = model.margin_threshold
    table = []
    for thr in grid:
        tp = tn = fp = fn = 0
        for scored, expected, label in scored_rows:
            verdict, _ = decide(scored, expected, thr, unk, mar)
            if label == "match":
                if verdict == "pass":
                    tp += 1
                else:
                    fn += 1
            else:
                if verdict == "pass":
                    fp += 1
                else:
                    tn += 1
        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total else 0.0
        false_pass = fp / (fp + tn) if (fp + tn) else 0.0
        false_flag = fn / (fn + tp) if (fn + tp) else 0.0
        table.append(
            {
                "threshold": round(thr, 3),
                "accuracy": round(accuracy, 4),
                "false_pass_rate": round(false_pass, 4),
                "false_flag_rate": round(false_flag, 4),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )
    # Prefer highest accuracy, then lowest false-pass rate, then lowest false-flag.
    best = sorted(table, key=lambda r: (-r["accuracy"], r["false_pass_rate"], r["false_flag_rate"], -r["threshold"]))[0]
    return {
        "n_labeled": len(scored_rows),
        "unknown_threshold": unk,
        "margin_threshold": mar,
        "recommended_threshold": best["threshold"],
        "best": best,
        "table": table,
    }
