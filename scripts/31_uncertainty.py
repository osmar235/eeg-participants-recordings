r"""31_uncertainty.py

Uncertainty of the people equivalents and of the protocol contrasts (decision D067). No model
fitting: predictions per test person come from the folders of config uncertainty.prediction_sources
(script 30 for ridge; the script 23 variants of D070 for ShallowNet, when they have been run);
the ShallowNet run of record (script 23, metrics only) gets the two training set schemes.

Three bootstrap schemes, each with config uncertainty.bootstrap replicates:
  train_unpaired     training sets resampled, the design's and the reference's independently; test
                     people fixed. This is the scheme of record (scripts 08, 12, 24, 29), repeated
                     here so that the other two can be compared with it on the same footing.
  train_paired       training sets resampled once per replicate and the same draw used for every
                     cell, so the design and its reference keep their pairing (same people at each N).
  train_test_paired  as train_paired, and the test people resampled as well (one draw of the fixed
                     test set per replicate, shared by every cell; the question b people are the
                     drawn people who have every tier recording). Ridge only, because it needs the
                     prediction for each test person.
None of the three resamples the training pool itself, so the intervals are conditional on the pool
(D067).

Quantities, per model, experiment, target, design, N and K (positive gains are better):
  people equivalents  question a on the a test set, against the K = 1 curve; question b protocol B
                      (trained on K recordings, test person gives resting state) and protocol C
                      (trained on K, test person gives the same K recordings, predictions averaged),
                      both against protocol A (K = 1, resting state) on the b test set
  contrasts           a: K against K = 1; b: B minus A (training recordings), C minus B (assessment
                      recordings), C minus A (whole protocol); Tier 2: active minus passive (a and C).
                      Sources with the duration matched test protocol (D071, script 23 variants) add
                      a people equivalent b_Cmatched and the contrasts Cmatched minus A (variety at
                      equal test minutes) and C minus Cmatched (the extra test minutes of C)
For every interval the share of replicates whose people equivalent fell outside the grid of the
reference curve is reported; above config uncertainty.censor_share the interval is censored (a bound).
The spread of single studies (central 95 percent over training sets) is reported separately from the
interval of the mean (study_spread.tsv).

Inputs : outputs/30_ridge_predictions/; outputs/23_deep_task_diversity/results.tsv and, if present,
         its variant folders with predictions
Outputs: outputs/31_uncertainty/
  people_equivalent.tsv   one row per (model, experiment, target, design, question, N, K)
  contrasts.tsv           one row per (model, experiment, target, contrast, design, N, K)
  study_spread.tsv        per cell and quantity: mean, SD and central 95 percent of single studies,
                          and the intervals of the mean under each scheme
  record_check.tsv        point estimates against the outputs of record (must agree)
  intervals.png/.pdf      people equivalent per person at the largest K, three schemes side by side
  run_manifest.json

Usage (repository root):  .\.venv\Scripts\python.exe scripts\31_uncertainty.py
Runtime: a few minutes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.curves import x_for_y  # noqa: E402
from physioml.provenance import REPO_ROOT, load_config, output_dir, sha256_file, write_manifest  # noqa: E402

SCHEMES = ("train_unpaired", "train_paired", "train_test_paired")
QUESTIONS = (("a", "a", "a"), ("b_B", "br", "br"), ("b_C", "ba", "br"))   # (label, design metric, reference metric)


def weighted_auc(order, y_sorted, w, tie_rows=(), scores=None, y=None):
    """AUC of every row (fit) with person weights w (bootstrap counts). order: argsort of each
    row's scores; y_sorted: labels in that order (bool). Rows with tied scores use the exact form."""
    ws = w[order]
    neg = ws * ~y_sorted
    below = np.cumsum(neg, axis=1) - neg
    w1, w0 = (w * y).sum(), (w * ~y).sum()
    out = (ws * y_sorted * below).sum(axis=1) / (w1 * w0)
    for r in tie_rows:
        s = scores[r]
        u, inv = np.unique(s, return_inverse=True)
        neg_u = np.bincount(inv, weights=w * ~y, minlength=len(u))
        pos_u = np.bincount(inv, weights=w * y, minlength=len(u))
        below_u = np.cumsum(neg_u) - neg_u
        out[r] = float((pos_u * (below_u + 0.5 * neg_u)).sum() / (w1 * w0))
    return out


class RidgeSource:
    """Per test person predictions of one experiment and target, in the layout of script 30 (also
    written by the script 23 variants that save predictions, D070)."""

    def __init__(self, P, fits, keys, target, tasks):
        self.target, self.increasing = target, target == "sex"
        ycol = "age" if target == "age" else "sex01"
        ka, kb = keys[keys["set"] == "a"], keys[keys["set"] == "b"]
        ids_a = ka["participant_id"].tolist()
        ids_b = kb["participant_id"].drop_duplicates().tolist()
        pos = {i: j for j, i in enumerate(ids_a)}
        self.b_pos = np.array([pos[i] for i in ids_b])
        self.n_a = len(ids_a)
        rows = fits["row"].to_numpy()
        pa = P[np.ix_(rows, ka["col"].to_numpy())]
        Pb = P[np.ix_(rows, kb["col"].to_numpy())].reshape(len(rows), len(ids_b), len(tasks))
        mask = np.array([[t in s.split(";") for t in tasks] for s in fits["tasks"]], float)
        rest_b = Pb[:, :, tasks.index("RestingState")]
        avg_b = (Pb * mask[:, None, :]).sum(axis=2) / mask.sum(axis=1)[:, None]
        ya = ka[ycol].to_numpy(float)
        yb = kb.drop_duplicates("participant_id")[ycol].to_numpy(float)
        self.parts = {"a": (pa, ya), "br": (rest_b, yb), "ba": (avg_b, yb)}
        km = keys[keys["set"] == "bm"]
        if len(km):   # D071 duration matched test protocol (script 23 variants)
            assert km["participant_id"].tolist() == ids_b
            self.parts["bm"] = (P[np.ix_(rows, km["col"].to_numpy())], yb)
        if not self.increasing:
            self.err = {q: np.abs(p - y[None, :]) for q, (p, y) in self.parts.items()}
        else:
            self.sort = {}
            for q, (p, y) in self.parts.items():
                o = np.argsort(p, axis=1, kind="stable")
                ps = np.take_along_axis(p, o, axis=1)
                ties = np.where((np.diff(ps, axis=1) == 0).any(axis=1))[0]
                self.sort[q] = (o, y.astype(bool)[o], ties, p, y.astype(bool))

    def metrics(self, w_a=None):
        w_a = np.ones(self.n_a) if w_a is None else w_a
        w = {"a": w_a, **{q: w_a[self.b_pos] for q in ("br", "ba", "bm")}}
        if not self.increasing:
            return {q: self.err[q] @ w[q] / w[q].sum() for q in self.parts}
        out = {}
        for q in self.parts:
            o, ys, ties, p, y = self.sort[q]
            out[q] = weighted_auc(o, ys, w[q], ties, p, y)
        return out


def cell_index(fits, R):
    cells = fits[["design", "n", "k"]].drop_duplicates().sort_values(["design", "n", "k"]).reset_index(drop=True)
    pos = {(r.design, r.n, r.k, r.resample): i for i, r in enumerate(fits.itertuples())}
    idx = np.array([[pos[(c.design, c.n, c.k, r)] for r in range(R)] for c in cells.itertuples()])
    return cells, idx


def derive(M, cells, idx, ref_cell, ns, u_des, u_ref, increasing):
    """Means per cell, people equivalents and paired gains for one replicate."""
    des = {q: M[q][idx[:, u_des]].mean(axis=1) for q in M}
    ref = des if u_ref is u_des else {q: M[q][idx[:, u_ref]].mean(axis=1) for q in M}
    pe = {}
    for lab, qd, qr in questions(M):
        curve = np.array([ref[qr][ref_cell[n]] for n in ns])
        vals = [x_for_y(des[qd][c], ns, curve, increasing=increasing) for c in range(len(cells))]
        pe[lab] = (np.array([v[0] for v in vals]), np.array([v[1] for v in vals]))
    sign = 1.0 if increasing else -1.0
    rc = np.array([ref_cell[n] for n in cells["n"]])
    gains = {"a_k_vs_rest": sign * (des["a"] - des["a"][rc]),
             "b_B_minus_A": sign * (des["br"] - des["br"][rc]),
             "b_C_minus_B": sign * (des["ba"] - des["br"]),
             "b_C_minus_A": sign * (des["ba"] - des["br"][rc])}
    if "bm" in des:   # D071: variety at equal test minutes, and the extra minutes of protocol C
        gains["b_Cmatched_minus_A"] = sign * (des["bm"] - des["br"][rc])
        gains["b_C_minus_Cmatched"] = sign * (des["ba"] - des["bm"])
    return des, pe, gains


def questions(M):
    return QUESTIONS + ((("b_Cmatched", "bm", "br"),) if "bm" in M else ())


def analyse(model, experiment, target, fits, base, weighted, R, n_boot, rng, censor):
    increasing = target == "sex"
    cells, idx = cell_index(fits, R)
    ns = np.array(sorted(cells["n"].unique()), float)
    ref_cell = {n: int(cells.index[(cells["design"] == "random") & (cells["n"] == n) & (cells["k"] == 1)][0])
                for n in cells["n"].unique()}
    des0, pe0, g0 = derive(base, cells, idx, ref_cell, ns, np.arange(R), np.arange(R), increasing)

    boot = {}
    for scheme in SCHEMES:
        if scheme == "train_test_paired" and weighted is None:
            continue
        rec_pe = {lab: [] for lab, _, _ in questions(base)}
        rec_fl = {lab: [] for lab, _, _ in questions(base)}
        rec_g = {g: [] for g in g0}
        rec_m = {q: [] for q in base}
        for _ in range(n_boot):
            u = rng.integers(0, R, R)
            u2 = rng.integers(0, R, R) if scheme == "train_unpaired" else u
            M = base
            if scheme == "train_test_paired":
                M = weighted.metrics(rng.multinomial(weighted.n_a, np.full(weighted.n_a, 1 / weighted.n_a)).astype(float))
            des, pe, g = derive(M, cells, idx, ref_cell, ns, u, u2, increasing)
            for lab in pe:
                rec_pe[lab].append(pe[lab][0]); rec_fl[lab].append(pe[lab][1])
            if scheme != "train_unpaired":
                for k in g:
                    rec_g[k].append(g[k])
                for q in des:
                    rec_m[q].append(des[q])
        boot[scheme] = ({k: np.array(v) for k, v in rec_pe.items()}, {k: np.array(v) for k, v in rec_fl.items()},
                        {k: np.array(v) for k, v in rec_g.items() if v}, {k: np.array(v) for k, v in rec_m.items() if v})

    pe_rows = []
    for c, cell in enumerate(cells.itertuples()):
        for lab, qd, _ in questions(base):
            row = {"model": model, "experiment": experiment, "target": target, "design": cell.design,
                   "question": lab, "n": cell.n, "k": cell.k, "metric_mean": des0[qd][c],
                   "people_equivalent": pe0[lab][0][c], "flag": pe0[lab][1][c],
                   "people_equivalent_per_person": pe0[lab][0][c] / cell.n}
            for scheme in SCHEMES:
                if scheme not in boot:
                    continue
                x, fl = boot[scheme][0][lab][:, c], boot[scheme][1][lab][:, c]
                lo, hi = np.nanquantile(x, [.025, .975])
                below, above = float((fl == "below_grid").mean()), float((fl == "above_grid").mean())
                row.update({f"ci_low_{scheme}": lo, f"ci_high_{scheme}": hi,
                            f"share_below_grid_{scheme}": below, f"share_above_grid_{scheme}": above,
                            f"share_not_monotone_{scheme}": float((fl == "not_monotone").mean()),
                            f"censored_{scheme}": bool(below > censor or above > censor)})
            pe_rows.append(row)

    # Per study (training set) values on the full test set, for shares and spread
    per = {q: base[q][idx] for q in base}            # cells x R
    sign = 1.0 if increasing else -1.0
    rc = np.array([ref_cell[n] for n in cells["n"]])
    per_gain = {"a_k_vs_rest": sign * (per["a"] - per["a"][rc]), "b_B_minus_A": sign * (per["br"] - per["br"][rc]),
                "b_C_minus_B": sign * (per["ba"] - per["br"]), "b_C_minus_A": sign * (per["ba"] - per["br"][rc])}
    if "bm" in per:
        per_gain["b_Cmatched_minus_A"] = sign * (per["bm"] - per["br"][rc])
        per_gain["b_C_minus_Cmatched"] = sign * (per["ba"] - per["bm"])
    ct_rows = []
    for c, cell in enumerate(cells.itertuples()):
        if cell.design == "random" and cell.k == 1:
            continue
        for gname in g0:
            row = {"model": model, "experiment": experiment, "target": target, "contrast": gname,
                   "design": cell.design, "n": cell.n, "k": cell.k, "mean_gain": g0[gname][c],
                   "share_studies_better": float((per_gain[gname][c] > 0).mean()),
                   "study_gain_p2_5": float(np.quantile(per_gain[gname][c], .025)),
                   "study_gain_p97_5": float(np.quantile(per_gain[gname][c], .975)), "n_studies": R}
            for scheme in ("train_paired", "train_test_paired"):
                if scheme in boot:
                    lo, hi = np.quantile(boot[scheme][2][gname][:, c], [.025, .975])
                    row.update({f"ci_low_{scheme}": lo, f"ci_high_{scheme}": hi})
            ct_rows.append(row)
    if {"active", "passive"} <= set(cells["design"]):
        for n in sorted(cells["n"].unique()):
            ca = int(cells.index[(cells["design"] == "active") & (cells["n"] == n)][0])
            cp = int(cells.index[(cells["design"] == "passive") & (cells["n"] == n)][0])
            for gname, q in (("active_minus_passive_a", "a"), ("active_minus_passive_C", "ba")):
                d = sign * (per[q][ca] - per[q][cp])
                row = {"model": model, "experiment": experiment, "target": target, "contrast": gname,
                       "design": "active", "n": n, "k": int(cells.loc[ca, "k"]), "mean_gain": sign * (des0[q][ca] - des0[q][cp]),
                       "share_studies_better": float((d > 0).mean()), "study_gain_p2_5": float(np.quantile(d, .025)),
                       "study_gain_p97_5": float(np.quantile(d, .975)), "n_studies": R}
                for scheme in ("train_paired", "train_test_paired"):
                    if scheme in boot:
                        m = boot[scheme][3][q]
                        lo, hi = np.quantile(sign * (m[:, ca] - m[:, cp]), [.025, .975])
                        row.update({f"ci_low_{scheme}": lo, f"ci_high_{scheme}": hi})
                ct_rows.append(row)

    sp_rows = []
    for c, cell in enumerate(cells.itertuples()):
        for q, lab in (("a", "a_resting_state"), ("br", "b_resting_state"), ("ba", "b_averaged"), ("bm", "b_matched")):
            if q not in per:
                continue
            v = per[q][c]
            row = {"model": model, "experiment": experiment, "target": target, "design": cell.design, "n": cell.n,
                   "k": cell.k, "quantity": lab, "metric": "auc" if increasing else "mae", "mean": v.mean(),
                   "study_sd": v.std(ddof=1), "study_p2_5": float(np.quantile(v, .025)),
                   "study_p97_5": float(np.quantile(v, .975)), "n_studies": R}
            for scheme in ("train_paired", "train_test_paired"):
                if scheme in boot:
                    lo, hi = np.quantile(boot[scheme][3][q][:, c], [.025, .975])
                    row.update({f"mean_ci_low_{scheme}": lo, f"mean_ci_high_{scheme}": hi})
            sp_rows.append(row)
    return pe_rows, ct_rows, sp_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--bootstrap", type=int, default=None, help="sandbox only: fewer replicates")
    args = ap.parse_args()
    cfg = load_config()
    uc, td, t2 = cfg["uncertainty"], cfg["task_diversity"], cfg["tier2"]
    seed = int(cfg["seed"])
    n_boot = int(uc["bootstrap"]) if args.bootstrap is None else args.bootstrap
    if args.bootstrap is not None and Path(args.out_root).parts[0] == "outputs":
        raise RuntimeError("--bootstrap is for sandbox runs only; the run of record uses the config value.")
    censor = float(uc["censor_share"])
    out = output_dir(__file__, args.out_root)
    root = REPO_ROOT / args.in_root
    f23 = root / uc["deep_source"] / "results.tsv"
    rng = np.random.default_rng(np.random.SeedSequence([seed, 31]))

    inputs = {}
    PE, CT, SP = [], [], []
    for model, folder in uc["prediction_sources"].items():
        src_dir = root / folder
        if not (src_dir / "fits.tsv").exists():
            print(f"{model}: {folder} has no predictions, skipped")
            continue
        fits = pd.read_csv(src_dir / "fits.tsv", sep="\t")
        if "seed" in fits and fits.groupby(["experiment", "target", "design", "n", "resample", "k"]).size().max() > 1:
            raise RuntimeError(f"{model}: more than one random start per training set; not supported (D067).")
        inputs[f"{model}_fits_sha256"] = sha256_file(src_dir / "fits.tsv")
        for exp, fe in fits.groupby("experiment", sort=True):
            tasks = list(td["tiers"]["tier1"]) if exp == "tier1" else list(t2["tasks"])
            keys = pd.read_csv(src_dir / f"keys_{exp}.tsv", sep="\t", dtype={"participant_id": str})
            with np.load(src_dir / f"predictions_{exp}.npz") as z:
                P = z["P"]
            inputs[f"{model}_predictions_{exp}_sha256"] = sha256_file(src_dir / f"predictions_{exp}.npz")
            for target, ft in fe.groupby("target", sort=True):
                ft = ft.reset_index(drop=True)
                R = int(ft["resample"].nunique())
                src = RidgeSource(P, ft, keys, target, tasks)
                pe, ct, sp = analyse(model, exp, target, ft, src.metrics(), src, R, n_boot, rng, censor)
                PE += pe; CT += ct; SP += sp
                print(f"{model} {exp} {target}: {len(ft)} fits, {R} resamples")
            del P
    if f23.exists():
        r23 = pd.read_csv(f23, sep="\t")
        inputs["results23_sha256"] = sha256_file(f23)
        for target, d in r23.groupby("target", sort=True):
            m = "mae" if target == "age" else "auc"
            g = d.groupby(["n", "resample", "k"], as_index=False)[[f"{m}_a", f"{m}_b_rest_only", f"{m}_b_averaged"]].mean()
            g = g.assign(design="random").sort_values(["n", "k", "resample"]).reset_index(drop=True)
            base = {"a": g[f"{m}_a"].to_numpy(), "br": g[f"{m}_b_rest_only"].to_numpy(), "ba": g[f"{m}_b_averaged"].to_numpy()}
            R = int(g["resample"].nunique())
            pe, ct, sp = analyse("shallownet", "tier1", target, g, base, None, R, n_boot, rng, censor)
            PE += pe; CT += ct; SP += sp
            print(f"shallownet tier1 {target}: {len(g)} training sets, {R} resamples")

    PE, CT, SP = pd.DataFrame(PE), pd.DataFrame(CT), pd.DataFrame(SP)
    PE.to_csv(out / "people_equivalent.tsv", sep="\t", index=False, lineterminator="\n")
    CT.to_csv(out / "contrasts.tsv", sep="\t", index=False, lineterminator="\n")
    SP.to_csv(out / "study_spread.tsv", sep="\t", index=False, lineterminator="\n")

    # Point estimates must equal those of record (same means, same interpolation)
    checks = []

    def check(label, ref_file, sel, ref_filter, ref_col="people_equivalent", key=("n", "k")):
        if not ref_file.exists():
            return
        ref = ref_filter(pd.read_csv(ref_file, sep="\t"))
        j = sel.merge(ref[list(key) + [ref_col]].rename(columns={ref_col: "ref"}), on=list(key))
        checks.append({"check": label, "reference": f"{ref_file.parent.name}/{ref_file.name}", "n_compared": len(j),
                       "max_abs_diff": float(np.nanmax(np.abs(j["people_equivalent"] - j["ref"]))) if len(j) else np.nan})

    def mine(model, exp, target, q, design="random"):
        return PE[(PE["model"] == model) & (PE["experiment"] == exp) & (PE["target"] == target)
                  & (PE["question"] == q) & (PE["design"] == design)]

    ind = lambda d: d[d["alignment"] == "indicator"]  # noqa: E731
    check("ridge tier1 age a", root / "08_exchange_rate" / "people_equivalent.tsv", mine("ridge_spectra", "tier1", "age", "a"), ind)
    check("ridge tier1 sex a", root / "12_sex_exchange_rate" / "people_equivalent.tsv", mine("ridge_spectra", "tier1", "sex", "a"), ind)
    check("ridge tier1 sex b protocol C", root / "12_sex_exchange_rate" / "people_equivalent_protocol.tsv",
          mine("ridge_spectra", "tier1", "sex", "b_C"), ind)
    for target in ("age", "sex"):
        for q, ql in (("a", "a"), ("b", "b_C")):
            for design in ("random", "passive", "active"):
                check(f"ridge tier2 {target} {q} {design}", root / "29_exchange_rate_tier2" / "people_equivalent.tsv",
                      mine("ridge_spectra", "tier2", target, ql, design),
                      lambda d, t=target, qq=q, de=design: d[(d["target"] == t) & (d["question"] == qq) & (d["design"] == de)])
        check(f"shallownet {target} a", root / "24_deep_exchange_rate" / "people_equivalent.tsv",
              mine("shallownet", "tier1", target, "a"), lambda d, t=target: d[d["target"] == t])
        check(f"shallownet {target} b protocol C", root / "24_deep_exchange_rate" / "people_equivalent_protocol.tsv",
              mine("shallownet", "tier1", target, "b_C"), lambda d, t=target: d[d["target"] == t])
    chk = pd.DataFrame(checks)
    chk.to_csv(out / "record_check.tsv", sep="\t", index=False, lineterminator="\n")
    if len(chk):
        print(chk.to_string(index=False))

    # Diagnostic figure: people equivalent per person at the largest K of the random design
    panels = PE[["model", "experiment", "target"]].drop_duplicates().to_records(index=False)
    fig, ax = plt.subplots(2, len(panels), figsize=(3.4 * len(panels), 6.4), squeeze=False)
    for j, (model, exp, target) in enumerate(panels):
        d = PE[(PE["model"] == model) & (PE["experiment"] == exp) & (PE["target"] == target) & (PE["design"] == "random")]
        kmax = d["k"].max()
        for i, q in enumerate(("a", "b_C")):
            s = d[(d["question"] == q) & (d["k"] == kmax)].sort_values("n")
            for o, scheme in enumerate(SCHEMES):
                if f"ci_low_{scheme}" not in s or s[f"ci_low_{scheme}"].isna().all():
                    continue
                x = s["n"] * (1 + 0.06 * (o - 1))
                y = s["people_equivalent_per_person"]
                ax[i, j].errorbar(x, y, yerr=[np.clip(y - s[f"ci_low_{scheme}"] / s["n"], 0, None),
                                              np.clip(s[f"ci_high_{scheme}"] / s["n"] - y, 0, None)],
                                  fmt="o", ms=3, capsize=2, label=scheme)
            ax[i, j].axhline(1, color="grey", ls=":")
            ax[i, j].set_xscale("log"); ax[i, j].set_xlabel("Training people (N)")
            ax[i, j].set_ylabel("Rest only people per person")
            ax[i, j].set_title(f"{model}, {exp}, {target}, {q}, K = {kmax}", fontsize=7)
            ax[i, j].legend(fontsize=6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"intervals.{ext}", dpi=200)

    write_manifest(out, __file__, args.out_root, inputs=inputs,
                   extra={"bootstrap": n_boot, "censor_share": censor,
                          "record_check_max_abs_diff": float(chk["max_abs_diff"].max()) if len(chk) else None})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
