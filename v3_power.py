"""Compare v3 horizons using simulated outcomes before any predictive test."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from staging import staging_directory
from v2_stats import critical, score_se
from v3_design import HERE, ROOT, HORIZONS, MENU, baseline, identity, usable, validate, weeks
from v3_features import load_audit, from_audit

REPS, SEED, BLOCK = 2_000, 310721, 20
EFFECTS = (0., .01, .02, .03, .05)
AUDIT = ("manifest.json", "minutes.parquet", "audit.csv")
CODE = ("V3_POWER_PLAN.md", "v3_design.py", "v3_power.py", "v3_features.py",
        "v3_audit.py", "features.py", "v2_stats.py", "requirements.txt")


def day_draws(rng, n, size):
    starts = rng.integers(n, size=(size, (n + BLOCK - 1) // BLOCK))
    return ((starts[:, :, None] + np.arange(BLOCK)) % n).reshape(size, -1)[:, :n]


def simulate(base, x, pool, week, reps, seed):
    """Simulated scores only. Each draw uses whole profiles in circular day blocks."""
    days, slots = pool.shape
    n, k = base.shape
    if n != days * slots or len(week) != days or days < 2*BLOCK or (np.diff(week) < 0).any():
        raise ValueError("Incomplete simulation design")
    q, r = np.linalg.qr(base, mode="reduced")
    if np.linalg.matrix_rank(r) != k:
        raise ValueError("Singular controls")
    x = x - q @ (q.T @ x)
    spread = np.sqrt(np.mean(x*x))
    if spread < 1e-10:
        raise ValueError("No unique predictor variation")
    x = x / spread
    pool = pool - pool.mean(axis=0)
    pool /= np.sqrt(np.mean(pool**2))
    starts = np.r_[0, np.flatnonzero(np.diff(week)) + 1]
    columns = week[starts]
    rng = np.random.default_rng(seed)
    draws = np.empty((reps, 3))
    for pos in range(0, reps, 64):
        size = min(64, reps - pos)
        y = pool[day_draws(rng, days, size)].reshape(size, n)
        y -= (y @ q) @ q.T
        slope = (y @ x) / n
        y -= slope[:, None] * x
        y *= x
        daily = y.reshape(size, days, slots).sum(axis=2)
        weekly = np.zeros((size, week.max()+1))
        weekly[:, columns] = np.add.reduceat(daily, starts, axis=1)
        draws[pos:pos+size, 0] = slope
        for i, lag in enumerate((4, 8), 1):
            draws[pos:pos+size, i] = score_se(weekly, n, n, k+1, lag)
    if not np.isfinite(draws).all() or (draws[:, 1:] <= 0).any():
        raise ValueError("Undefined simulation")
    return draws, spread


def lag_one(matrix):
    return np.corrcoef(matrix[:, :-1].ravel(), matrix[:, 1:].ravel())[0, 1]


def measure(frame, h, reps=REPS):
    validate(frame, h)
    slots = 360 // h
    mask = usable(frame, frame.ES_ret) & frame.day.dt.year.ge(2016)
    sample = frame.loc[mask.groupby(frame.day).transform("all")]
    x = sample.ES_ret.to_numpy()
    pool = sample.y.to_numpy().reshape(-1, slots)
    week = weeks(sample.day.iloc[::slots])
    draws, spread = simulate(baseline(sample, slots), x, pool, week, reps, SEED+h)
    info = dict(horizon=h, days=len(pool), slots=slots, rows=len(x), weeks=week.max()+1,
                sd_unique=spread, source_ac1=lag_one(x.reshape(-1, slots)), target_ac1=lag_one(pool),
                null_sd=draws[:, 0].std(ddof=1), equivalent_n=1/draws[:, 0].var(ddof=1), reps=reps)
    rows = []
    for family in (1, len(MENU)):
        threshold = [critical(.05 / family, info["weeks"], lag) for lag in (4, 8)]
        for effect in EFFECTS:
            # Adding a multiple of the regressor shifts its slope and preserves residuals.
            hits = np.abs(draws[:, :1]+effect) / draws[:, 1:] >= threshold
            joint = hits.all(axis=1).mean()
            rows.append(dict(**info, family=family, effect=effect, lag4=hits[:, 0].mean(),
                             lag8=hits[:, 1].mean(), joint=joint,
                             mc_se=np.sqrt(joint*(1-joint)/reps)))
    return rows


def select(table):
    single = table[table.family.eq(1)]
    null = single[single.effect.eq(0)].set_index("horizon")
    if set(null.index) != set(HORIZONS) or not null.index.is_unique:
        raise ValueError("Missing or repeated horizon")
    eligible = null.index[null.lag4.le(.065) & null.lag8.le(.065)]
    power = single[single.effect.eq(.02) & single.horizon.isin(eligible)]
    if power.empty:
        raise ValueError("No calibrated horizon. Stop before discovery.")
    return int(power.sort_values(["joint", "horizon"], ascending=False).iloc[0].horizon)


def run(folder):
    ROOT.mkdir(exist_ok=True, parents=True)
    inputs = identity(folder, AUDIT)
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (meta["stage"] != "audit" or meta["end_exclusive"] != "2019-01-01"
            or meta["audit_sha256"] != inputs["audit.csv"]
            or meta["minutes_sha256"] != inputs["minutes.parquet"]):
        raise ValueError("Audit files disagree with manifest")
    data = load_audit(folder)
    with staging_directory(ROOT) as stage:
        all_rows = []
        for h in HORIZONS:
            frame = from_audit(data, h)
            measured = measure(frame, h)
            all_rows.extend(measured)
            print(h, measured[0], flush=True)
            frame.to_parquet(stage / f"calendar_{h}.parquet", index=False, compression="zstd")
        table = pd.DataFrame(all_rows)
        table.to_csv(stage / "power.csv", index=False, lineterminator="\n")
        choice = select(table)
        files = identity(stage, sorted(p.name for p in stage.iterdir()))
        receipt = dict(stage="power", audit=inputs, code=identity(HERE, CODE), files=files,
                       horizon=choice, seed=SEED, replicates=REPS)
        (stage / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        name = identity(stage, ["manifest.json"])["manifest.json"][:12]
        output = ROOT / ("power-" + name)
        if not output.exists():
            stage.rename(output)
        elif identity(output, files) != files:
            raise ValueError("Existing power output changed")
    print(table[table.family.eq(1)][["horizon","effect","joint","lag4","lag8"]].to_string(index=False))
    print("Selected", choice, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    run(parser.parse_args().audit)
