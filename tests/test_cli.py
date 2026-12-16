import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "speakerverifier", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_enroll_verify_calibrate(tmp_path):
    model_path = tmp_path / "model.json"
    p = run_cli("enroll", "--refs", str(SAMPLES / "refs"), "--out", str(model_path))
    assert p.returncode == 0, p.stderr
    assert model_path.exists()
    assert "enrolled 3 characters" in p.stdout

    report_path = tmp_path / "report.json"
    p = run_cli("verify", "--model", str(model_path), "--manifest", str(SAMPLES / "manifest.csv"), "--out", str(report_path))
    assert p.returncode == 0, p.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["n_clips"] == 15
    assert report["summary"] == {"pass": 9, "flag": 6}

    cal_path = tmp_path / "calibration.json"
    p = run_cli("calibrate", "--model", str(model_path), "--labeled", str(SAMPLES / "labeled.csv"), "--out", str(cal_path))
    assert p.returncode == 0, p.stderr
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    assert cal["best"]["accuracy"] == 1.0


def test_cli_verify_stdout_and_fail_on_flag(tmp_path):
    model_path = tmp_path / "model.json"
    assert run_cli("enroll", "--refs", str(SAMPLES / "refs"), "--out", str(model_path)).returncode == 0
    p = run_cli("verify", "--model", str(model_path), "--manifest", str(SAMPLES / "manifest.csv"))
    assert p.returncode == 0, p.stderr
    report = json.loads(p.stdout)
    assert report["summary"]["flag"] > 0
    p = run_cli(
        "verify",
        "--model",
        str(model_path),
        "--manifest",
        str(SAMPLES / "manifest.csv"),
        "--fail-on-flag",
    )
    assert p.returncode == 2


def test_cli_error_exit_code(tmp_path):
    p = run_cli("verify", "--model", str(tmp_path / "missing.json"), "--manifest", str(SAMPLES / "manifest.csv"))
    assert p.returncode == 1
    assert "error:" in p.stderr
