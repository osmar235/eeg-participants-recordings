"""Classification metrics used for the sex target (D042)."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(y01, score) -> float:
    """Area under the ROC curve (Mann Whitney form, ties averaged)."""
    y01 = np.asarray(y01).astype(bool)
    n1, n0 = y01.sum(), (~y01).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y01].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def balanced_accuracy(y01, score, threshold) -> float:
    y01 = np.asarray(y01).astype(bool)
    pred = np.asarray(score) >= threshold
    return float(0.5 * ((pred & y01).sum() / y01.sum() + (~pred & ~y01).sum() / (~y01).sum()))
