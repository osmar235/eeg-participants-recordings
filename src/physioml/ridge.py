"""Kernel form ridge regression with person grouped selection of the regularization (D031).

Equivalent to standardizing features on the training rows, centering, and fitting ridge with an
intercept, but computed through the n x n Gram matrix, which is much cheaper when the number of
training rows (up to a few thousand) is far below the number of features (about 10,000).
Inner folds reuse the outer standardization (scale only); centering is redone exactly per fold
through kernel centering.
"""
from __future__ import annotations

import numpy as np


def _center(K, Kx=None):
    rm, tm = K.mean(axis=1), K.mean()
    Kc = K - rm[None, :] - rm[:, None] + tm
    if Kx is None:
        return Kc
    return Kc, Kx - rm[None, :] - Kx.mean(axis=1)[:, None] + tm


def _predict_all(K, Kx, y, alphas):
    Kc, Kxc = _center(K, Kx)
    lam, Q = np.linalg.eigh(Kc)
    lam = np.clip(lam, 0, None)
    qy = Q.T @ (y - y.mean())
    W = Q @ (qy[:, None] / (lam[:, None] + alphas[None, :]))
    return Kxc @ W + y.mean()          # rows of Kx by alphas


def grouped_folds(groups, n_folds, rng):
    uniq = rng.permutation(np.unique(groups))
    n_folds = min(n_folds, len(uniq))
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(n_folds)]


def fit_predict(Xtr, ytr, groups, Xte, alphas, n_folds, rng):
    """Returns (test predictions, chosen alpha, inner CV mean squared error per alpha)."""
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    K = A @ A.T
    mse = np.zeros(len(alphas))
    for tr, va in grouped_folds(groups, n_folds, rng):
        P = _predict_all(K[np.ix_(tr, tr)], K[np.ix_(va, tr)], ytr[tr], alphas)
        mse += ((P - ytr[va][:, None]) ** 2).sum(axis=0)
    mse /= len(ytr)
    best = int(np.argmin(mse))
    pred = _predict_all(K, B @ A.T, ytr, alphas[[best]])[:, 0]
    return pred, float(alphas[best]), mse
