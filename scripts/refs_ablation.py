#!/usr/bin/env python3
"""Measure how verification accuracy changes with the number of reference clips.

Uses only the bundled offline samples.  For n = 1..5 references per character,
enrols a model from the first n clips and evaluates the labelled manifest
(clean matches, deliberately mislabelled clips, unknown speakers).

Run from the project root:

    python scripts/refs_ablation.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speakerverifier.model import calibrate, enroll, verify  # noqa: E402

SAMPLES = ROOT / "samples"


def main() -> int:
    rows = []
    for n in range(1, 6):
        with tempfile.TemporaryDirectory() as td:
            refs = Path(td) / "refs"
            for char_dir in sorted((SAMPLES / "refs").iterdir()):
                if not char_dir.is_dir():
                    continue
                dst = refs / char_dir.name
                dst.mkdir(parents=True)
                for clip in sorted(char_dir.glob("*.wav"))[:n]:
                    shutil.copy2(clip, dst / clip.name)
            model = enroll(refs)
            report = verify(model, SAMPLES / "manifest.csv")
            cal = calibrate(model, SAMPLES / "labeled.csv")
            by_clip = {(r["clip"], r["expected"]): r for r in report["results"]}
            clean = [by_clip[(f"tests/{c}_test{i}.wav", c)] for c in ("Mira", "Taro", "Nova") for i in (1, 2, 3)]
            wrong = [by_clip[("tests/Mira_test1.wav", "Taro")], by_clip[("tests/Taro_test1.wav", "Nova")]]
            unknown = [by_clip[("tests/Zoe_test1.wav", "Mira")], by_clip[("tests/Kai_test1.wav", "Taro")]]
            rows.append(
                {
                    "n_refs": n,
                    "clean_pass": sum(r["verdict"] == "pass" for r in clean),
                    "clean_total": len(clean),
                    "wrong_flagged": sum(r["verdict"] == "flag" and r["reason"] == "wrong_character" for r in wrong),
                    "wrong_total": len(wrong),
                    "unknown_flagged": sum(r["verdict"] == "flag" for r in unknown),
                    "unknown_total": len(unknown),
                    "calibration_accuracy": cal["best"]["accuracy"],
                    "recommended_threshold": cal["recommended_threshold"],
                    "min_clean_confidence": round(min(r["confidence"] for r in clean), 3),
                }
            )
    out = SAMPLES / "refs_ablation.json"
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("| Refs / character | Clean pass | Wrong char flagged | Unknown flagged | Calibration accuracy | Recommended threshold | Min clean confidence |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['n_refs']} | {r['clean_pass']}/{r['clean_total']} | "
            f"{r['wrong_flagged']}/{r['wrong_total']} | {r['unknown_flagged']}/{r['unknown_total']} | "
            f"{r['calibration_accuracy']:.2f} | {r['recommended_threshold']} | {r['min_clean_confidence']} |"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
