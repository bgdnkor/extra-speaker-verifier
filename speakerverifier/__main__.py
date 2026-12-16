"""Command-line interface for the speaker identity verifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .errors import SpeakerVerifierError
from .model import (
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_THRESHOLD,
    DEFAULT_UNKNOWN_THRESHOLD,
    SpeakerModel,
    calibrate,
    enroll,
    verify,
)


def _write_json(data: dict, out: str | None) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        print(f"wrote {p}")
    else:
        sys.stdout.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speakerverifier",
        description="Offline speaker identity verifier for character voices.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser("enroll", help="Build a speaker model from reference clips.")
    p_enroll.add_argument("--refs", required=True, help="Folder with one sub-folder per character of WAV clips.")
    p_enroll.add_argument("--out", required=True, help="Output model JSON path.")
    p_enroll.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_enroll.add_argument("--unknown-threshold", type=float, default=DEFAULT_UNKNOWN_THRESHOLD)
    p_enroll.add_argument("--margin-threshold", type=float, default=DEFAULT_MARGIN_THRESHOLD)

    p_verify = sub.add_parser("verify", help="Verify clips listed in a CSV manifest.")
    p_verify.add_argument("--model", required=True)
    p_verify.add_argument("--manifest", required=True, help="CSV with columns: clip,expected")
    p_verify.add_argument("--out", help="Output report JSON path (default: stdout).")
    p_verify.add_argument("--threshold", type=float, default=None)
    p_verify.add_argument("--unknown-threshold", type=float, default=None)
    p_verify.add_argument("--margin-threshold", type=float, default=None)
    p_verify.add_argument("--fail-on-flag", action="store_true", help="Exit with code 2 if any clip is flagged.")

    p_cal = sub.add_parser("calibrate", help="Recommend a threshold from a labelled manifest.")
    p_cal.add_argument("--model", required=True)
    p_cal.add_argument("--labeled", required=True, help="CSV with columns: clip,expected,label (match|mismatch)")
    p_cal.add_argument("--out", help="Output calibration JSON path (default: stdout).")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "enroll":
            model = enroll(
                args.refs,
                threshold=args.threshold,
                unknown_threshold=args.unknown_threshold,
                margin_threshold=args.margin_threshold,
            )
            model.save(args.out)
            print(f"enrolled {len(model.characters)} characters -> {args.out}")
            for name, cm in sorted(model.characters.items()):
                print(f"  {name}: {cm.n_refs} refs, leave-one-out fit mean={cm.ref_fit_mean:.3f} min={cm.ref_fit_min:.3f}")
            return 0
        if args.command == "verify":
            model = SpeakerModel.load(args.model)
            report = verify(
                model,
                args.manifest,
                threshold=args.threshold,
                unknown_threshold=args.unknown_threshold,
                margin_threshold=args.margin_threshold,
            )
            _write_json(report, args.out)
            if args.fail_on_flag and report["summary"]["flag"] > 0:
                return 2
            return 0
        if args.command == "calibrate":
            model = SpeakerModel.load(args.model)
            result = calibrate(model, args.labeled)
            _write_json(result, args.out)
            print(
                f"recommended threshold={result['recommended_threshold']} "
                f"accuracy={result['best']['accuracy']} "
                f"false_pass={result['best']['false_pass_rate']} "
                f"false_flag={result['best']['false_flag_rate']}",
                file=sys.stderr,
            )
            return 0
    except SpeakerVerifierError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
