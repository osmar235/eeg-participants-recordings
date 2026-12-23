"""Interpolation helpers for learning curves (shared by scripts 08 and 12)."""
from __future__ import annotations

import numpy as np


def x_for_y(y_target, xs, ys, increasing=False):
    """x where the curve ys(xs) reaches y_target, interpolated in log x.

    Curves are decreasing for errors (MAE) and increasing for scores (AUC). Returns (x, flag) with
    flag interpolated, below_grid, above_grid or not_monotone.
    """
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if increasing:
        ys, y_target = -ys, -y_target
    if y_target > ys[0]:
        return float(xs[0]), "below_grid"
    if y_target < ys[-1]:
        return float(xs[-1]), "above_grid"
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if (y0 - y_target) * (y1 - y_target) <= 0 and y0 != y1:
            f = (y0 - y_target) / (y0 - y1)
            return float(np.exp(np.log(xs[i]) + f * (np.log(xs[i + 1]) - np.log(xs[i])))), "interpolated"
    return float("nan"), "not_monotone"


def people_equivalent(values, base, increasing, rng, n_boot):
    """People equivalent of a design's mean metric on a reference learning curve (scripts 24 and 29).

    values: metric of the design per resample (array); base: reference curve as a resamples x N table
    (pandas DataFrame, columns N). Returns (estimate, 2.5 and 97.5 bootstrap percentiles, flag); the
    bootstrap resamples the design's and the reference's resamples independently.
    """
    import numpy as _np
    v, b, ns = _np.asarray(values, float), base.to_numpy(float), base.columns.to_numpy(float)
    est, flag = x_for_y(v.mean(), ns, b.mean(axis=0), increasing=increasing)
    boots = [x_for_y(v[rng.integers(0, len(v), len(v))].mean(), ns,
                     b[rng.integers(0, len(b), len(b))].mean(axis=0), increasing=increasing)[0]
             for _ in range(n_boot)]
    lo, hi = _np.nanquantile(boots, [.025, .975])
    return est, float(lo), float(hi), flag
