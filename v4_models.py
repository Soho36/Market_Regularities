"""V4 matched, expanding-year forecasts for two-sided NQ excursions."""

import numpy as np
import pandas as pd


RIDGE = 0.001
TOL = 1e-10
MAX_ITER = 80
YEARS = range(2012, 2019)
START = pd.Timestamp("2010-06-07", tz="UTC")
STOP = pd.Timestamp("2019-01-01", tz="UTC")


def _sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def _fit(x, y):
    """Newton steps with backtracking on mean logistic loss plus ridge."""
    n, k = x.shape
    penalty = np.full(k, RIDGE)
    penalty[0] = 0.
    beta = np.zeros(k)
    beta[0] = np.log(y.mean() / (1 - y.mean()))
    sign = 1 - 2*y

    def loss(b):
        return np.logaddexp(0., sign * (x @ b)).mean() + .5 * RIDGE * (b[1:] @ b[1:])

    for _ in range(MAX_ITER):
        prob = _sigmoid(x @ beta)
        gradient = x.T @ (prob - y) / n + penalty * beta
        if np.max(np.abs(gradient)) <= TOL:
            return beta
        w = prob * (1 - prob)
        hessian = x.T @ (w[:, None] * x) / n + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        current = loss(beta)
        descent = gradient @ step
        for i in range(30):
            rate = .5**i
            trial = beta - rate * step
            # Allow for rounding when the expected decrease is below machine precision.
            if loss(trial) <= current - 1e-4 * rate * descent + 1e-15:
                beta = trial
                break
        else:
            raise ArithmeticError("V4 logistic line search failed")
    raise ArithmeticError("V4 logistic regression did not converge")


def predict(train_x, train_y, eval_x):
    """Fit once, using training population moments for both design matrices."""
    x, y, test = (np.asarray(a, dtype=float) for a in (train_x, train_y, eval_x))
    if (x.ndim != 2 or test.ndim != 2 or x.shape[1] != test.shape[1]
            or y.shape != (len(x),) or not np.array_equal(np.unique(y), [0., 1.])
            or not np.isfinite(x).all() or not np.isfinite(test).all()):
        raise ValueError("Expected finite matched features and both binary training classes")
    # Exact constants such as 0.1 can have a tiny nonzero computed sample deviation.
    keep = x.max(axis=0) != x.min(axis=0)
    x = x[:, keep]
    center, sd = x.mean(axis=0), x.std(axis=0)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        design = np.column_stack((np.ones(len(x)), (x - center) / sd))
        beta = _fit(design, y)
        return _sigmoid(beta[0] + ((test[:, keep] - center) / sd) @ beta[1:])


def _validate(frame, h, features):
    if (h not in (15, 30, 60) or not isinstance(h, (int, np.integer))
            or frame.empty or not frame.columns.is_unique
            or not {"day", "slot", "y", *features}.issubset(frame)
            or len(set(features)) != len(features) or {"day", "slot", "y"}.intersection(features)):
        raise ValueError("Invalid V4 horizon or feature columns")
    days, slot = frame.day, frame.slot
    if (not isinstance(days.dtype, pd.DatetimeTZDtype) or str(days.dt.tz) != "UTC"
            or not days.between(START, STOP, inclusive="left").all()
            or not days.eq(days.dt.normalize()).all() or not days.dt.day_of_week.lt(5).all()
            or not pd.api.types.is_integer_dtype(slot) or slot.isna().any()
            or not slot.between(0, 360 // h - 1).all()
            or not days.is_monotonic_increasing
            or (days.eq(days.shift()) & slot.le(slot.shift())).any()):
        raise ValueError("Expected unique ordered V4 discovery windows in UTC")
    if (not frame.y.isin([0, 1]).all()
            or not np.isfinite(frame[features].to_numpy(dtype=float)).all()):
        raise ValueError("Both models require identical finite rows and binary outcomes")


def forecast(frame, h, nq_features, extra_features):
    """Forecast each 2012–2018 fold using strictly earlier matched observations."""
    nq, extra = list(nq_features), list(extra_features)
    _validate(frame, h, nq + extra)
    slots = 360 // h
    slot = frame.slot.to_numpy(dtype=int)
    weekday = frame.day.dt.day_of_week.to_numpy()
    years = frame.day.dt.year.to_numpy()
    y = frame.y.to_numpy(dtype=float)
    base = np.column_stack((np.eye(slots)[slot], np.eye(5)[weekday], frame[nq].to_numpy(float)))
    joint = np.column_stack((base, frame[extra].to_numpy(float)))
    folds = []
    for year in YEARS:
        train, test = years < year, years == year
        train_days, test_days = frame.day[train].nunique(), frame.day[test].nunique()
        counts = np.bincount(slot[train], minlength=slots)
        if (train_days < 200 or test_days < 150 or counts.min() < 20
                or np.bincount(slot[test], minlength=slots).min() < 20):
            raise ValueError(f"Insufficient V4 day or slot coverage in {year}")
        climate = np.bincount(slot[train], weights=y[train], minlength=slots) / counts
        fold = frame.loc[test].copy()
        fold["p_nq"] = predict(base[train], y[train], base[test])
        fold["p_joint"] = predict(joint[train], y[train], joint[test])
        fold["p_climate"] = climate[slot[test]]
        fold["train_days"] = train_days
        fold["train_rows"] = int(train.sum())
        folds.append(fold)
    return pd.concat(folds)
