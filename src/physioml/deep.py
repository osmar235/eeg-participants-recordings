"""Shared deep network helpers for scripts 19 and 23 (decisions D049, D051, D053, D056).

Moved out of script 19 without changes to the computations (sandbox check: identical results).
Requires the deep learning environment (.venv-dl, D047).
"""
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd
import torch

from physioml.provenance import REPO_ROOT


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def make_model(dp, n_chans, n_times):
    arch = dp["architecture"]
    if arch == "shallow":
        from braindecode.models import ShallowFBCSPNet
        return ShallowFBCSPNet(n_chans=n_chans, n_outputs=1, n_times=n_times, final_conv_length="auto")
    if arch == "deep4":
        from braindecode.models import Deep4Net
        return Deep4Net(n_chans=n_chans, n_outputs=1, n_times=n_times, final_conv_length="auto",
                        **dp.get("deep4", {}))
    raise ValueError(f"Unknown architecture {arch}")


def predict(model, X, dev, bs, idx=None):
    """Window predictions for X (or for the rows idx of X)."""
    model.eval()
    n = len(X) if idx is None else len(idx)
    out = []
    with torch.no_grad():
        for i in range(0, n, bs):
            xb = X[i:i + bs] if idx is None else X[idx[i:i + bs]]
            out.append(model(xb.float()).reshape(-1).cpu())
    return torch.cat(out).numpy()


def fit(dp, X, idx, y, lr, epochs, torch_seed, gen_seed, n_chans, n_times, dev, target, max_steps=None):
    """Train one network on the windows idx of X with targets y (aligned with idx); returns (model, last loss).

    max_steps (D070): when given, training runs for exactly this many parameter updates (passes over
    reshuffled windows continue until it is reached; the cosine schedule spans max_steps). When None,
    training runs for `epochs` full passes, exactly as before (same random draws in the same order).
    """
    torch.manual_seed(torch_seed)
    gen = np.random.default_rng(gen_seed)
    model = make_model(dp, n_chans, n_times).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(dp["weight_decay"]))
    bs = int(dp["batch_size"])
    steps = epochs * int(np.ceil(len(idx) / bs)) if max_steps is None else int(max_steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    loss_fn = torch.nn.L1Loss() if target == "age" else torch.nn.BCEWithLogitsLoss()
    model.train()
    loss = torch.tensor(float("nan"))
    done = 0
    while done < steps:
        perm = torch.from_numpy(gen.permutation(len(idx))).to(dev)
        for i in range(0, len(perm), bs):
            if done >= steps:
                break
            b = perm[i:i + bs]
            loss = loss_fn(model(X[idx[b]].float()).reshape(-1), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            done += 1
    return model, float(loss.item())


def validation_split(ids, y_people, frac, rng):
    """Person level split stratified on the target: sort people by target (random order within ties),
    cut into n_val consecutive blocks and draw one validation person per block."""
    ids = np.asarray(ids)
    n_val = min(len(ids) - 2, max(2, int(round(frac * len(ids)))))
    perm = rng.permutation(len(ids))
    order = perm[np.argsort(np.asarray(y_people)[perm], kind="stable")]
    val = np.array([rng.choice(block) for block in np.array_split(order, n_val)])
    mask = np.zeros(len(ids), bool)
    mask[val] = True
    return ids[~mask].tolist(), ids[mask].tolist()


def person_loss(pred_windows, owner, y_of, target, mu, sd):
    """Validation loss on person predictions (mean over a person's windows): L1 in target units for
    age, binary cross entropy for sex. Non finite predictions give an infinite loss."""
    person = pd.Series(pred_windows).groupby(owner).mean()
    y = y_of.loc[person.index].to_numpy()
    p = person.to_numpy() * sd + mu
    if not np.all(np.isfinite(p)):
        return float("inf")
    if target == "age":
        return float(np.mean(np.abs(p - y)))
    return float(np.mean(np.logaddexp(0, p) - y * p))
