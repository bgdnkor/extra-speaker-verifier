import json
from pathlib import Path

import numpy as np
import pytest

from speakerverifier.errors import ManifestError, ModelError
from speakerverifier.model import (
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_THRESHOLD,
    DEFAULT_UNKNOWN_THRESHOLD,
    SpeakerModel,
    calibrate,
    decide,
    enroll,
    verify,
)

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="module")
def model() -> SpeakerModel:
    return enroll(SAMPLES / "refs")


@pytest.fixture(scope="module")
def report(model: SpeakerModel) -> dict:
    return verify(model, SAMPLES / "manifest.csv")


def test_enroll_has_all_characters(model: SpeakerModel):
    assert sorted(model.characters) == ["Mira", "Nova", "Taro"]
    for cm in model.characters.values():
        assert cm.n_refs == 5
        assert cm.ref_fit_mean > 0.5
        assert cm.ref_fit_min > 0.4
    assert model.embedding_dim == len(model.sigma) == len(model.weight)
    assert np.all(model.sigma > 0)
    assert np.all(model.weight >= 0.1) and np.all(model.weight <= 10.0)


def test_model_save_load_roundtrip(model: SpeakerModel, tmp_path):
    p = tmp_path / "model.json"
    model.save(p)
    loaded = SpeakerModel.load(p)
    assert sorted(loaded.characters) == sorted(model.characters)
    assert np.allclose(loaded.sigma, model.sigma)
    assert np.allclose(loaded.weight, model.weight)
    assert loaded.threshold == model.threshold
    for name in model.characters:
        assert np.allclose(loaded.characters[name].mean, model.characters[name].mean)


def test_model_load_errors(tmp_path):
    with pytest.raises(ModelError):
        SpeakerModel.load(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelError):
        SpeakerModel.load(bad)
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"version": 999, "characters": []}), encoding="utf-8")
    with pytest.raises(ModelError):
        SpeakerModel.load(wrong)


def test_enroll_missing_refs_dir(tmp_path):
    with pytest.raises(ModelError):
        enroll(tmp_path / "nope")


def test_verify_clean_clips_pass(report: dict):
    by_clip = {(r["clip"], r["expected"]): r for r in report["results"]}
    for name in ["Mira", "Taro", "Nova"]:
        for i in (1, 2, 3):
            r = by_clip[(f"tests/{name}_test{i}.wav", name)]
            assert r["verdict"] == "pass", r
            assert r["reason"] == "ok"
            assert r["best_character"] == name
            assert r["confidence"] >= DEFAULT_THRESHOLD
    assert report["summary"]["pass"] == 9


def test_verify_mislabeled_clip_flags_wrong_character(report: dict):
    by_clip = {(r["clip"], r["expected"]): r for r in report["results"]}
    r = by_clip[("tests/Mira_test1.wav", "Taro")]
    assert r["verdict"] == "flag"
    assert r["reason"] == "wrong_character"
    assert r["best_character"] == "Mira"


def test_verify_unknown_speaker_flagged(report: dict):
    by_clip = {(r["clip"], r["expected"]): r for r in report["results"]}
    zoe = by_clip[("tests/Zoe_test1.wav", "Mira")]
    assert zoe["verdict"] == "flag"
    assert zoe["reason"] == "unknown_speaker"
    kai = by_clip[("tests/Kai_test1.wav", "Taro")]
    assert kai["verdict"] == "flag"
    assert kai["reason"] == "unknown_speaker"


def test_verify_short_and_noisy_clips_flagged_with_reason(report: dict):
    by_clip = {(r["clip"], r["expected"]): r for r in report["results"]}
    short = by_clip[("tests/Mira_short.wav", "Mira")]
    assert short["verdict"] == "flag"
    assert short["reason"] == "short_clip"
    assert "short_clip_under_2s" in short["warnings"]
    noisy = by_clip[("tests/Mira_noisy.wav", "Mira")]
    assert noisy["verdict"] == "flag"
    assert noisy["reason"] == "low_snr"
    assert "low_snr" in noisy["warnings"]


def test_verify_threshold_override_changes_verdict(model: SpeakerModel):
    strict = verify(model, SAMPLES / "manifest.csv", threshold=0.99)
    assert strict["summary"]["pass"] == 0
    assert strict["threshold"] == 0.99


def test_verify_manifest_errors(model: SpeakerModel, tmp_path):
    with pytest.raises(ManifestError):
        verify(model, tmp_path / "missing.csv")
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ManifestError):
        verify(model, empty)
    bad_cols = tmp_path / "bad.csv"
    bad_cols.write_text("file,who\nx.wav,Mira\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        verify(model, bad_cols)
    unknown_expected = tmp_path / "unknown.csv"
    unknown_expected.write_text("clip,expected\nx.wav,Ghost\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        verify(model, unknown_expected)


def test_verify_json_manifest(model: SpeakerModel, tmp_path):
    manifest = tmp_path / "manifest.json"
    rows = [
        {"clip": str(SAMPLES / "tests" / "Mira_test1.wav"), "expected": "Mira"},
        {"clip": str(SAMPLES / "tests" / "Mira_test1.wav"), "expected": "Taro"},
    ]
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    report = verify(model, manifest)
    assert report["n_clips"] == 2
    assert report["results"][0]["verdict"] == "pass"
    assert report["results"][1]["reason"] == "wrong_character"
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"clips": rows}), encoding="utf-8")
    assert verify(model, wrapped)["n_clips"] == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"clip": "x.wav"}]), encoding="utf-8")
    with pytest.raises(ManifestError):
        verify(model, bad)


def test_calibrate_reaches_perfect_accuracy(model: SpeakerModel):
    result = calibrate(model, SAMPLES / "labeled.csv")
    assert result["n_labeled"] == 13
    assert result["best"]["accuracy"] == 1.0
    assert result["best"]["false_pass_rate"] == 0.0
    assert result["best"]["false_flag_rate"] == 0.0
    assert 0.05 <= result["recommended_threshold"] <= 0.95
    assert len(result["table"]) == 46


def test_calibrate_custom_thresholds(model: SpeakerModel):
    result = calibrate(model, SAMPLES / "labeled.csv", thresholds=[0.1, 0.5, 0.9])
    assert [row["threshold"] for row in result["table"]] == [0.1, 0.5, 0.9]


def test_calibrate_bad_label(model: SpeakerModel, tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("clip,expected,label\ntests/Mira_test1.wav,Mira,maybe\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        calibrate(model, p)


def test_decide_priority():
    base = {
        "best_character": "Mira",
        "confidence": 0.9,
        "margin": 1.0,
        "warnings": [],
    }
    assert decide(base, "Mira", 0.45, 0.2, 0.5) == ("pass", "ok")
    assert decide(base, "Taro", 0.45, 0.2, 0.5) == ("flag", "wrong_character")
    low = dict(base, confidence=0.1, margin=0.1)
    assert decide(low, "Mira", 0.45, 0.2, 0.5) == ("flag", "unknown_speaker")
    short = dict(base, confidence=0.3, margin=1.0, warnings=["short_clip_under_2s"])
    assert decide(short, "Mira", 0.45, 0.2, 0.5) == ("flag", "short_clip")
    noisy = dict(base, confidence=0.3, margin=1.0, warnings=["low_snr"])
    assert decide(noisy, "Mira", 0.45, 0.2, 0.5) == ("flag", "low_snr")
    mid = dict(base, confidence=0.3, margin=1.0)
    assert decide(mid, "Mira", 0.45, 0.2, 0.5) == ("flag", "low_confidence")


def test_single_ref_and_single_character_enrollment(tmp_path):
    refs = tmp_path / "refs" / "Solo"
    refs.mkdir(parents=True)
    (refs / "a.wav").write_bytes((SAMPLES / "refs" / "Mira" / "Mira_ref1.wav").read_bytes())
    m = enroll(tmp_path / "refs")
    assert list(m.characters) == ["Solo"]
    assert m.characters["Solo"].n_refs == 1
    assert m.characters["Solo"].ref_fit_mean == 1.0
    manifest = tmp_path / "m.csv"
    clip = str(SAMPLES / "tests" / "Mira_test1.wav")
    manifest.write_text(f"clip,expected\n{clip},Solo\n", encoding="utf-8")
    rep = verify(m, manifest)
    assert rep["results"][0]["margin"] == 999.0
    assert rep["results"][0]["best_character"] == "Solo"
