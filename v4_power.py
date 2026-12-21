"""Synthetic-only V4 design. No historical calendar or vendor inputs are read."""

import numpy as np
import pandas as pd

from v4_scores import bounds, decision

HORIZONS = (15, 30, 60)
SCENARIOS = {"null": 0., "half": .005, "minimum": .01, "double": .02}
REPS, DRAWS, SEED = 1_000, 999, 410320
YEAR, WARM = 250, 90
FLOOR = 20


def panel(h, rng):
    n, slots = 9 * YEAR, 360 // h
    # Draw a stationary persistent log volatility process, including warm-up.
    rho = .97
    state = rng.normal(0, .32 * np.sqrt(1 - rho**2), WARM + n)
    state[0] /= np.sqrt(1 - rho**2)
    for i in range(1, len(state)):
        state[i] += rho * state[i-1]
    prior = np.lib.stride_tricks.sliding_window_view(state[:-1], 60)[-n:].mean(axis=1)
    clock = 16*np.sqrt(h/15) * (1 + .4*np.linspace(-1., 1., slots)**2)
    ticks = np.maximum(FLOOR, np.ceil(np.exp(prior[:, None]) * clock))
    typical = np.exp(state[WARM:, None]) * clock
    logits = 2*np.log(typical / ticks) + rng.normal(0, .35, ticks.shape)
    p = 1 / (1 + np.exp(-logits))
    v = p*(1-p)
    x = rng.choice([-1., 1.], size=(n, 16))
    a = np.sqrt(np.array(list(SCENARIOS.values())) * v.mean() / (v*v).mean())
    truth = p[:, :, None] + (v * x[:, :1])[:, :, None] * a
    if truth.min() < 0 or truth.max() > 1:
        raise ValueError("Invalid simulated probabilities")
    u = np.where(rng.random(p.shape) < .25, rng.random((n, 1)), rng.random(p.shape))
    y = (u[:, :, None] < truth).astype(float)
    base_err = y - p[:, :, None]
    loss = np.empty((7, 3, 50, len(a)))
    gram = np.zeros((16, 16))
    gradient = np.zeros((16, len(a)))
    counts = np.zeros((slots, len(a)))
    daily_w = v.sum(axis=1)
    daily_r = base_err.sum(axis=1)
    for year in range(9):
        j = slice(year * YEAR, (year + 1) * YEAR)
        if year >= 2:
            coef = np.linalg.solve(gram + np.eye(16)*(.001*year*YEAR*slots), gradient)
            update = (x[j] @ coef)[:, None, :] * v[j, :, None]
            joint = np.clip(p[j, :, None] + update, 0, 1)
            for k, err in enumerate([base_err[j], y[j] - joint, y[j] - counts/(year*YEAR)]):
                loss[year-2, k] = (err*err).reshape(50, -1, len(a)).sum(axis=1)
        gram += (x[j].T * daily_w[j]) @ x[j]
        gradient += x[j].T @ daily_r[j]
        counts += y[j].sum(axis=0)
    active = ticks[2*YEAR:]
    return loss, np.median(active), (active == FLOOR).mean()


def measure(h, reps=REPS, draws=DRAWS):
    rng = np.random.default_rng(SEED + h)
    losses, medians, floors = zip(*(panel(h, rng) for _ in range(reps)))
    base, joint, climate = np.stack(losses).transpose(2, 1, 3, 0, 4)
    flat = (7*50, -1)
    low4, low8 = bounds(base.reshape(flat), joint.reshape(flat), reps=draws)
    b = base.sum(axis=(0, 1))
    gain = 100 * (1 - joint.sum(axis=(0, 1)) / b)
    positive = (joint.sum(axis=1) < base.sum(axis=1)).sum(axis=0)
    detect, advance = decision(gain, positive, b < climate.sum(axis=(0, 1)),
                               low4.reshape(gain.shape), low8.reshape(gain.shape))
    for j, scenario in enumerate(SCENARIOS):
        d, a = detect[:, j].mean(), advance[:, j].mean()
        yield dict(horizon=h, scenario=scenario, reps=reps, median_ticks=np.median(medians),
                   floor_rate=np.mean(floors), mean_gain_pct=gain[:, j].mean(),
                   detect_rate=d, advance_rate=a, detect_se=np.sqrt(d*(1-d)/reps),
                   advance_se=np.sqrt(a*(1-a)/reps))


def select(table):
    if (len(table) != len(HORIZONS)*len(SCENARIOS)
            or set(zip(table.horizon, table.scenario)) != {(h, s) for h in HORIZONS for s in SCENARIOS}
            or not table.floor_rate.between(0, 1).all() or not table.detect_rate.between(0, 1).all()):
        raise ValueError("Incomplete design comparison")
    rates = table.pivot(index="horizon", columns="scenario", values="detect_rate")
    floor = table.groupby("horizon").floor_rate.max()
    eligible = rates.loc[(floor <= .5) & (rates.null <= .065) & (rates.minimum >= .8), "half"]
    if eligible.empty:
        raise ValueError("No eligible horizon. Stop before discovery.")
    return int(eligible.index[eligible >= eligible.max() - .02 - 1e-12].max())


if __name__ == "__main__":
    table = pd.DataFrame([row for h in HORIZONS for row in measure(h)])
    print(table.to_string(index=False), flush=True)
    choice = select(table)
    table.to_csv("v4_power.csv", index=False, lineterminator="\n", float_format="%.10g")
    print("Selected", choice)
