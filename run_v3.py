"""Run the frozen intraday discovery family on the pinned pre-2019 calendar."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery_stats import block_weights, holm
from staging import staging_directory
from v2_stats import LAGS, critical, pvalue, score_se
from v3_design import HERE, ROOT, MENU, baseline, fingerprint, identity, usable, validate, weeks
from v3_features import SYMBOLS
from v3_power import AUDIT, CODE, select

HORIZON = 5
SLOTS = 360 // HORIZON
PROTOCOL = "RESEARCH_PROTOCOL_V3.md"
LOCK = "v3_discovery.lock.json"
ANALYSIS = (*CODE, "nq_sessions.py", "discovery_stats.py", "staging.py", "run_v3.py", PROTOCOL)
BOOT, LENGTH, SEED = 9_999, 4, 310841


def inputs(audit, power):
    """Lock the analysis and all inputs, including the unselected calendars."""
    meta = json.loads((power / "manifest.json").read_text(encoding="utf-8"))
    code = identity(HERE, ANALYSIS)
    expected = {"power.csv", "calendar_5.parquet", "calendar_15.parquet",
                "calendar_30.parquet", "calendar_60.parquet"}
    if (meta["stage"] != "power" or meta["horizon"] != HORIZON
            or meta["code"] != {name: code[name] for name in CODE}
            or set(meta["files"]) != expected or identity(power, expected) != meta["files"]
            or meta["audit"] != identity(audit, AUDIT)
            or select(pd.read_csv(power / "power.csv")) != HORIZON):
        raise ValueError("Inconsistent power inputs or horizon")
    return dict(horizon=HORIZON, tests=len(MENU), files=code,
                power_manifest=fingerprint(power / "manifest.json"), audit=meta["audit"])


def verify(audit, power):
    locked = json.loads((HERE / LOCK).read_text(encoding="utf-8"))
    if inputs(audit, power) != locked["inputs"]:
        raise ValueError("Discovery lock mismatch")
    return locked


def score_interval(slope, influence):
    """Linearized four-calendar-week moving block diagnostic."""
    rng = np.random.default_rng(SEED)
    w = len(influence)
    delta = influence - influence.mean()
    draws = np.empty(BOOT)
    for i in range(0, BOOT, 512):
        size = min(512, BOOT - i)
        starts = rng.integers(w, size=(size, (w + LENGTH - 1) // LENGTH))
        draws[i:i+size] = block_weights(starts, w, LENGTH) @ delta
    return slope + np.quantile(draws, [.025, .975])


def inference(base, x, y, week):
    """Partial regression as in V2, retaining weekly influences for the bootstrap."""
    n, k = base.shape
    xy = np.column_stack((x, y))
    coef, _, rank, _ = np.linalg.lstsq(base, xy, rcond=None)
    rx, ry = (xy - base @ coef).T
    xx = rx @ rx
    if n <= k + 1 or rank != k or xx < 1e-10:
        raise ValueError("singular")
    slope = rx @ ry / xx
    scores = np.bincount(week - week.min(), weights=rx * (ry - slope * rx))
    sd = np.sqrt(xx / n)
    out = dict(slope=slope, weeks=len(scores), sd_unique=sd, effect=slope * sd)
    for lag in LAGS:
        se = score_se(scores, xx, n, k+1, lag)
        if not (np.isfinite(se) and se > 0):
            raise ValueError("invalid_se")
        out[f"se_{lag}w"] = se
        out[f"p_{lag}w"] = pvalue(slope / se, len(scores), lag)
    width = critical(.05, len(scores), 4) * out["se_4w"]
    out.update(lo=slope-width, hi=slope+width)
    out["boot_lo"], out["boot_hi"] = score_interval(slope, scores / xx)
    return out


def _solve(gram):
    """Last row/column holds the outcome. Reject singular training designs."""
    xx = gram[:-1, :-1]
    if np.linalg.matrix_rank(xx) != len(xx):
        return None
    return np.linalg.solve(xx, gram[:-1, -1])


def forecasts(base, x, y, days):
    """Use cumulative cross-products so each training row is accumulated once."""
    years = days.dt.year.to_numpy()
    cols = base.shape[1] + 2
    reference = np.r_[0:cols-2, cols-1]
    train = np.zeros((cols, cols))
    train_days = n = 0
    folds = []
    for year in np.unique(years):
        test = years == year
        count = days[test].nunique()
        rows = np.column_stack((base[test], x[test], y[test]))
        gram = rows.T @ rows
        if train_days >= 200 and count >= 30:
            full = _solve(train)
            simple = _solve(train[np.ix_(reference, reference)])
            if full is not None and simple is not None:
                observed = _solve(gram)
                sse0 = np.sum((y[test] - rows[:, :-2] @ simple)**2)
                sse1 = np.sum((y[test] - rows[:, :-1] @ full)**2)
                folds.append(dict(year=year, training_days=train_days, evaluated_days=count,
                                  training=n, evaluated=len(rows), trained_slope=full[-1],
                                  annual_slope=observed[-1] if observed is not None else np.nan,
                                  baseline_sse=sse0, extended_sse=sse1,
                                  gain_pct=100*(1-sse1/sse0) if sse0 > 0 else np.nan))
        train += gram
        train_days += count
        n += len(rows)
    return folds


def decide(table):
    """Keep the original registry for multiplicity and deterministic tie breaks."""
    if list(zip(table.symbol, table.feature)) != MENU:
        raise ValueError("Expected the complete ordered discovery registry")
    out = table.copy().reset_index(drop=True)
    ok = out.status.eq("ok")
    for lag in LAGS:
        out[f"holm_{lag}w"] = holm(out[f"p_{lag}w"].where(ok))
    out["corrected"] = ok & out.holm_4w.le(.05) & out.holm_8w.le(.05)
    out["screen"] = (ok & out.p_4w.le(.05) & out.p_8w.le(.05) & out.gain_pct.gt(0)
                     & out.folds.ge(2) & (3*out.agree >= 2*out.folds))
    passing = out[out.screen].sort_values("gain_pct", ascending=False, kind="stable")
    out["lead"] = out.index.isin(passing.drop_duplicates("symbol").index)
    return out


def evaluate(frame, symbol, feature):
    source = frame[f"{symbol}_ret"] if feature == "disagreement" else frame[f"{symbol}_{feature}"]
    if feature == "disagreement":
        source = (source - frame.NQ_ret).abs() / np.sqrt(12)
    mask = usable(frame, source)
    sample = frame.loc[mask]
    days = sample.day.drop_duplicates()
    minimum = days.dt.day_of_week.value_counts().reindex(range(5), fill_value=0).min()
    per_slot = sample.slot.value_counts().reindex(range(SLOTS), fill_value=0).min()
    key = dict(symbol=symbol, feature=feature)
    row = dict(**key, rows=len(sample), days=len(days), min_weekday=minimum,
               min_slot=per_slot, folds=0, agree=0, gain_pct=np.nan,
               status="coverage", p_4w=np.nan, p_8w=np.nan)
    if len(days) < 250 or minimum < 25 or per_slot < 100:
        return row, []
    base = baseline(sample, SLOTS)
    x, y = source[mask].to_numpy(), sample.y.to_numpy()
    try:
        row.update(inference(base, x, y, weeks(sample.day)))
    except ValueError as exc:
        if str(exc) not in {"singular", "invalid_se"}:
            raise
        row.update(status=str(exc))
        return row, []
    folds = forecasts(base, x, y, sample.day)
    sse = sum(f["baseline_sse"] for f in folds)
    gain = 100*(1-sum(f["extended_sse"] for f in folds)/sse) if sse > 0 else np.nan
    agree = sum(f["annual_slope"] * row["slope"] > 0 for f in folds)
    row.update(status="ok", folds=len(folds), agree=agree, gain_pct=gain)
    return row, [dict(**key, **fold) for fold in folds]


def coverage(audit):
    info = json.loads((audit / "manifest.json").read_text(encoding="utf-8"))["sources"]
    log = pd.read_csv(audit / "audit.csv")
    valid = log.loc[log.status.eq("ok")]
    sessions = {s: set(valid.day[valid.symbol.eq(s)]) for s in SYMBOLS}
    return pd.DataFrame([dict(symbol=s, first=info[s]["first"], last=info[s]["last"],
                              accepted=len(sessions[s]), matched=len(sessions[s] & sessions["NQ"]),
                              rolls=info[s]["rolls"]) for s in SYMBOLS])


def run(audit, power):
    from v3_report import render

    locked = verify(audit, power)
    frame = pd.read_parquet(power / f"calendar_{HORIZON}.parquet")
    validate(frame, HORIZON)
    results, annual = [], []
    for symbol, feature in MENU:
        row, folds = evaluate(frame, symbol, feature)
        results.append(row)
        annual.extend(folds)
        print(symbol, feature, row["status"], row["days"], row["folds"], flush=True)
    table = decide(pd.DataFrame(results))
    with staging_directory(ROOT) as stage:
        for name, data in [("results", table), ("annual", pd.DataFrame(annual)),
                           ("coverage", coverage(audit))]:
            data.to_csv(stage / (name + ".csv"), index=False, lineterminator="\n")
        (stage / "power.csv").write_bytes((power / "power.csv").read_bytes())
        for name in (PROTOCOL, LOCK, "V3_POWER_PLAN.md"):
            (stage / name).write_bytes((HERE / name).read_bytes())
        (stage / "REPORT.html").write_text(render(stage), encoding="utf-8")
        if verify(audit, power) != locked:
            raise ValueError("Inputs changed during discovery")
        files = identity(stage, sorted(p.name for p in stage.iterdir()))
        receipt = dict(stage="discovery", end_exclusive="2019-01-01", lock=locked,
                       report=identity(HERE, ["v3_report.py", "v2_report.py"]), files=files)
        (stage / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        output = ROOT / ("discovery-" + fingerprint(stage / "manifest.json")[:12])
        if not output.exists():
            stage.rename(output)
        elif identity(output, [*files, "manifest.json"]) != identity(stage, [*files, "manifest.json"]):
            raise ValueError("Existing discovery output changed")
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("power", type=Path)
    args = parser.parse_args()
    run(args.audit, args.power)
