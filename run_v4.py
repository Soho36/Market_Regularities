"""One preregistered V4 comparison on the existing discovery-only V3 audit."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from staging import staging_directory
from v3_design import HERE, identity, fingerprint, validate
from v3_features import load_audit
from v4_calendar import build, NQ_FEATURES, EXTRA_FEATURES
from v4_models import forecast
from v4_power import select
from v4_report import render
from v4_scores import score

ROOT = HERE / "data/v4"
LOCK = "v4_discovery.lock.json"
RULES = ("RESEARCH_PROTOCOL_V4.md", "V4_POWER_PLAN.md")
POWER = "v4_power.csv"
FILES = (*RULES, POWER, "run_v4.py", "v4_power.py", "v4_calendar.py", "v4_models.py",
         "v4_scores.py", "v4_report.py", "v2_report.py", "v3_design.py", "v3_features.py",
         "discovery_stats.py", "features.py", "staging.py", "requirements.txt")
HORIZON = 30


def source_hashes():
    # Text tracked by Git can have CRLF or LF line endings on different machines.
    return {name: hashlib.sha256((HERE / name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in FILES}


def verify(audit, commit):
    """Use the published Git object as the reference for the local lock and scripts."""
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Supply the full published V4 protocol commit ID")
    archived = subprocess.check_output(["git", "show", f"{commit}:{LOCK}"], cwd=HERE)
    lock = json.loads(archived)
    if (lock != json.loads((HERE / LOCK).read_text(encoding="utf-8"))
            or lock["files"] != source_hashes() or lock["horizon"] != HORIZON
            or lock["end_exclusive"] != "2019-01-01"
            or select(pd.read_csv(HERE / POWER, keep_default_na=False)) != HORIZON):
        raise ValueError("Published V4 protocol or implementation mismatch")
    if (set(lock["audit"]) != {"manifest.json", "minutes.parquet", "audit.csv"}
            or lock["audit"] != identity(audit, lock["audit"])):
        raise ValueError("Expected the pinned V3 discovery archive")
    return lock


def analyze(audit):
    calendar = build(audit, HORIZON)
    validate(calendar, HORIZON)
    # Calculate histories independently first, then use a single mask for all models.
    calendar["nq_ready"] = np.isfinite(calendar[NQ_FEATURES + ["y"]]).all(axis=1)
    calendar["matched"] = calendar.nq_ready & np.isfinite(calendar[EXTRA_FEATURES]).all(axis=1)
    coverage = calendar.groupby(calendar.day.dt.year.rename("year")).agg(
        slots=("slot", "size"), nq_ready=("nq_ready", "sum"), matched=("matched", "sum")
    ).reset_index()
    paired = forecast(calendar.loc[calendar.matched], HORIZON, NQ_FEATURES, EXTRA_FEATURES)
    summary, annual, calibration = score(paired, HORIZON)
    return calendar, paired, summary, annual, calibration, coverage


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n",
                    encoding="utf-8", newline="\n")


def run(audit, commit):
    lock = verify(audit, commit)
    calendar, paired, summary, annual, calibration, coverage = analyze(load_audit(audit))
    ROOT.mkdir(exist_ok=True, parents=True)
    with staging_directory(ROOT) as stage:
        for name, df in [("annual", annual), ("calibration", calibration), ("coverage", coverage)]:
            df.to_csv(stage / (name + ".csv"), index=False, lineterminator="\n")
        for name, df in [("calendar", calendar), ("forecasts", paired)]:
            df.to_parquet(stage / (name + ".parquet"), index=False, compression="zstd")
        for name in (*RULES, POWER, LOCK):
            (stage / name).write_text((HERE / name).read_text(encoding="utf-8"),
                                        encoding="utf-8", newline="\n")
        summary.update(protocol_commit=commit)
        write_json(stage / "summary.json", summary)
        (stage / "REPORT.html").write_text(render(stage), encoding="utf-8", newline="\n")
        if verify(audit, commit) != lock:
            raise ValueError("V4 lock changed during discovery")
        files = identity(stage, sorted(p.name for p in stage.iterdir()))
        receipt = dict(stage="discovery", protocol_commit=commit, lock=lock, files=files)
        write_json(stage / "manifest.json", receipt)
        name = "discovery-" + fingerprint(stage / "manifest.json")[:12]
        output = ROOT / name
        if not output.exists():
            stage.rename(output)
        elif identity(output, [*files, "manifest.json"]) != identity(stage, [*files, "manifest.json"]):
            raise ValueError("V4 archive changed")
    print(output)
    print((output / "summary.json").read_text(encoding="utf-8"))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--protocol-commit", required=True, help="Full SHA of the published V4 lock commit")
    args = parser.parse_args()
    run(args.audit, args.protocol_commit)
