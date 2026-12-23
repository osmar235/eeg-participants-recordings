r"""26_manuscript_figures.py

Manuscript figures and tables, draft 2 (decisions D059, D065, D075). Reads only outputs of record;
no model fitting and no new statistics: every plotted or tabulated value is copied or reformatted
from the source file named below, so each number in the manuscript traces to one output of record.
Intervals are the two level intervals of script 31 (training sets and test people resampled, D067)
unless a legend says otherwise; open markers are censored intervals or bounds.

Figures (PDF and PNG), numbered in the order of first citation in draft 2:
  fig1_design               design schematic (no data)
  fig2_training_side        question 1: people equivalent per person; ridge by K; ShallowNet
                            decomposed into recordings at equal updates and longer training   [31, 34]
  fig3_measurement_side     question 2: gains of protocols B and C over A, and the duration
                            matched protocol, K = max, ridge and ShallowNet                    [31]
  fig4_tier2_task_kind      Tier 2: movie battery, visual task battery and all seven recordings
                            against resting state, questions a and b                          [31]
  fig5_cost                 cost ratio (question a, ridge) and deployment break even (question b) [25, 32]
  fig6_mechanism            single recording accuracy per task                                 [14]
  fig7_learning_curves      individual studies, mean and central 95 percent of studies, shares of
                            studies that fail and that collapse                               [04, 10, 21]
  fig8_age_coverage         mean signed error by test age band per training window             [09]
  fig9_model_families       learning curves of the model families, ShallowNet at 280 epochs (primary,
                            D074) and at 35 epochs                                             [21]
  figS1_alignment           question a for both task alignments, ridge (training set intervals) [08, 12]
  figS2_measurement_all_k   protocol C against A for every K                                   [31]
  figS3_deep4               Deep4Net with fixed and selected learning rate against ShallowNet  [21]
  figS4_schedule            ShallowNet test accuracy against training epochs                   [35]
Tables (TSV, plus tables.md with the same content for drafting):
  table1_sample             sample characteristics                                    [03, 04, 05, 27]
  table2_training_side      question 1: people per person and break even person cost  [25, 31, 34]
  table3_measurement_side   question 2: protocols B, C and duration matched C; deployment break even [31, 32]
  table4_model_comparison   mean, central 95 percent of studies, people equivalent    [17, 21]
  tableS1_complete_case     people with and without every recording                   [33]
  tableS2_minutes           minutes ratio to reach each accuracy target               [08, 12, 24]
The script first removes its own previous fig* and table* files, so the folder holds only this draft.

Colors: categorical slots in a fixed order per model (the same model has the same color in every
figure) with a distinct marker per model; number of recordings K as a single hue ramp.

Usage (repository root):  .\.venv\Scripts\python.exe scripts\26_manuscript_figures.py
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
from physioml.provenance import REPO_ROOT, load_config, output_dir, sha256_file, write_manifest  # noqa: E402

# Fixed categorical order: color follows the model in every figure
MODELS = {"spectra_ridge": ("Ridge, spectra (129 ch)", "#2a78d6", "o"),
          "shallownet_e280": ("ShallowNet, 280 epochs", "#eb6834", "D"),
          "shallownet_r100": ("ShallowNet, 35 epochs", "#eb6834", "d"),
          "shallownet": ("ShallowNet", "#eb6834", "D"),
          "covariance_ridge": ("Ridge, covariance (19 ch)", "#1baf7a", "^"),
          "spectra19_ridge": ("Ridge, spectra (19 ch)", "#eda100", "s"),
          "deep4net": ("Deep4Net, reference rate", "#e87ba4", "v"),
          "deep4net_tuned": ("Deep4Net, selected rate", "#008300", "P")}
K_COLORS = {1: "#b7d3f6", 2: "#86b6ef", 3: "#2a78d6", 5: "#104281"}   # single hue ramp (blue)
INK, INK2, GRID, STUDY = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
WINDOWS = {"full": ("Full range (5 to 22 y)", "#2a78d6", "o"),
           "train_10_17": ("10 to 17 y only", "#eb6834", "D"),
           "train_5_10": ("5 to 10 y only", "#1baf7a", "^")}


TIER2 = {"passive": ("#6250d6", "o", "-"), "active": ("#e34948", "s", "-"),
         "random": ("#1baf7a", "^", "--")}   # validated as a set (all pairs); markers and line styles also differ
REC_COLORS = {"Resting state": "#104281", "Movie": "#86b6ef", "Visual task": "#e34948"}
# Short model names for Table 4 (presentation only; key in the table caption)
TABLE4_LABELS = {"spectra_ridge": "Ridge, spectra, 129 ch", "shallownet_e280": "ShallowNet, 280 ep",
                 "shallownet_r100": "ShallowNet, 35 ep", "covariance_ridge": "Ridge, covariance, 19 ch",
                 "spectra19_ridge": "Ridge, spectra, 19 ch", "deep4net": "Deep4Net, reference rate",
                 "deep4net_tuned": "Deep4Net, selected rate"}

# Protocol contrasts of question b (D067, D071) and ShallowNet decomposition (D073)
CONTRAST = {"b_B_minus_A": ("Training recordings (B minus A)", "#86b6ef", "o", "-"),
            "b_C_minus_B": ("Assessment recordings (C minus B)", "#e34948", "s", "-"),
            "b_C_minus_A": ("Whole protocol (C minus A)", "#104281", "D", "-"),
            "b_Cmatched_minus_A": ("Whole protocol, equal test minutes", "#1baf7a", "^", "--")}
SHALLOW = {"record": ("ShallowNet run of record: K recordings, 35 epochs, against rest at 35 epochs", "#eb6834", "D", "-"),
           "equal_updates": ("K recordings against rest trained for the same updates", "#104281", "s", "-"),
           "longer_rest": ("Rest trained for those updates against rest at 35 epochs", "#8a8984", "^", "--")}


def draw_design(out):
    """Figure 1 (draft 4, D077): the training sample, the model, the two ways of testing new participants,
    and where more participants and more recordings are compared. Schematic, no data."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100); ax.set_ylim(0, 66.7); ax.axis("off")
    BLUE, RED, GREY = "#104281", "#b3261e", "#52514e"
    PANEL = {"blue": ("#f3f7fd", "#2a78d6"), "grey": ("#f4f3f0", "#8a8984"), "red": ("#fdf3f2", "#e34948"),
             "green": ("#f1f8f4", "#1baf7a")}

    def panel(x, y, w, h, num, title, kind="blue"):
        fc, ec = PANEL[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=.9))
        ax.add_patch(FancyBboxPatch((x, y + h - 4.6), w, 4.6, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=ec, ec=ec, lw=.9))
        ax.add_patch(plt.Circle((x + 2.6, y + h - 2.3), 1.55, fc="white", ec="none"))
        ax.text(x + 2.6, y + h - 2.3, str(num), ha="center", va="center", fontsize=7.5, fontweight="bold", color=ec)
        ax.text(x + 5.0, y + h - 2.3, title, ha="left", va="center", fontsize=8, fontweight="bold", color="white")

    def chip(x, y, kind, w=4.2, h=2.6):
        lab = {"Resting state": "RS", "Movie": "M", "Visual task": "V"}[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.6", fc=REC_COLORS[kind],
                                    ec="white", lw=.8))
        ax.text(x + w / 2, y + h / 2, lab, ha="center", va="center", fontsize=6.5, fontweight="bold",
                color="white" if kind != "Movie" else INK)

    def t(x, y, s, size=6.8, **kw):
        kw.setdefault("color", INK)
        ax.text(x, y, s, fontsize=size, **kw)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=GREY, lw=1))

    # 1. Training sample
    panel(1, 23, 31, 42.5, 1, "Training sample")
    t(16.5, 58.3, "N participants, K recordings each", 7.5, ha="center", fontweight="bold")
    t(16.5, 55.0, "N = 25, 50, 100, 200, 400 or 800\nK = 1, 2, 3 or 5 (Tier 1); up to 7 (Tier 2)", 6.5,
      ha="center", va="top", color=INK2)
    t(16.5, 47.6, "Example: K = 3 (Tier 2)", 6.8, ha="center", fontweight="bold", color=BLUE)
    rows = [("Participant 1", 43.0), ("Participant 2", 39.2), (None, 35.9), ("Participant N", 32.0)]
    for name, y in rows:
        if name is None:
            t(19.5, y, "...", 9, ha="center", va="center", color=GREY)
            continue
        t(3.2, y + 1.3, name, 6.6, va="center")
        for c, kind in enumerate(["Resting state", "Movie", "Visual task"]):
            chip(14.8 + c * 5.0, y, kind)
    t(16.5, 29.4, "Resting state is always included. The other\nK minus 1 recordings are drawn at random once\n"
      "per training sample and are the same for every\nparticipant in it. 50 training samples per N and K.",
      6.0, ha="center", va="top", color=INK2)

    # 2. Model
    panel(35, 23, 15, 42.5, 2, "Model", kind="grey")
    t(42.5, 50.5, "Fit on the\ntraining\nparticipants\nonly", 7.2, ha="center", va="center")
    t(42.5, 37.5, "Ridge regression\non spectra, or\nShallowNet", 6.8, ha="center", va="center", fontweight="bold")
    t(42.5, 28.0, "Targets:\nage and sex", 6.5, ha="center", va="center", color=INK2)
    arrow(32.4, 44, 34.6, 44); arrow(50.4, 44, 52.6, 44)

    # 3. Evaluation on new participants
    panel(53, 23, 46, 42.5, 3, "Evaluation on new participants")
    t(76, 58.3, "Fixed test set of 600 participants, never used for training", 6.7, ha="center", color=INK2)
    ax.add_patch(FancyBboxPatch((55, 48.0), 42, 8.3, boxstyle="round,pad=0,rounding_size=1", fc="white",
                                ec="#2a78d6", lw=.8))
    ax.add_patch(FancyBboxPatch((56.2, 50.6), 11.5, 3.4, boxstyle="round,pad=0,rounding_size=1.6", fc=BLUE, ec="none"))
    t(61.95, 52.3, "Question 1", 6.8, ha="center", va="center", fontweight="bold", color="white")
    t(69.0, 54.4, "Extra recordings in training only", 6.6, va="center", fontweight="bold")
    t(69.0, 50.6, "All 600 test participants give\nresting state only", 6.4, va="center", color=INK2)
    ax.add_patch(FancyBboxPatch((55, 24.6), 42, 22.2, boxstyle="round,pad=0,rounding_size=1", fc="white",
                                ec="#e34948", lw=.8))
    ax.add_patch(FancyBboxPatch((56.2, 41.6), 11.5, 3.4, boxstyle="round,pad=0,rounding_size=1.6", fc=RED, ec="none"))
    t(61.95, 43.3, "Question 2", 6.8, ha="center", va="center", fontweight="bold", color="white")
    t(69.0, 44.9, "Extra recordings in training and testing", 6.4, va="center", fontweight="bold")
    t(69.0, 41.6, "Test participants with every recording\n(445 in Tier 1, 274 in Tier 2)", 6.3, va="center",
      color=INK2)
    cols = [57.0, 65.5, 80.5]
    yh = 37.3
    for x, h in zip(cols, ["Protocol", "Training", "Testing"]):
        t(x, yh, h, 6.4, va="center", fontweight="bold")
    ax.plot([56, 96], [yh - 1.6, yh - 1.6], color=GREY, lw=.6)
    prot = [("A", "Resting state only", "Resting state only"),
            ("B", "K recordings", "Resting state only"),
            ("C", "K recordings", "Same K recordings,\npredictions averaged")]
    for i, (p, tr, te) in enumerate(prot):
        y = yh - 3.9 - i * 3.2
        t(cols[0] + 2.2, y, p, 6.6, ha="center", va="center", fontweight="bold")
        t(cols[1], y, tr, 6.3, va="center")
        t(cols[2], y - (0.7 if "\n" in te else 0), te, 6.3, va="center")

    # 4. Where more participants and more recordings are compared
    panel(1, 1, 64, 20.2, 4, "Where more participants and more recordings are compared", kind="green")
    t(3.2, 8.9, "Reference: training with resting state only (K = 1) at every N,\nscored on the same test participants.\n"
      "Participant equivalent (PE): the number of resting state only\ntraining participants that reaches the "
      "accuracy of N participants\nwith K recordings each. PE / N = 1: a participant with K recordings\n"
      "is worth one resting state participant; above 1, the extra\nrecordings add value.", 6.3, va="center")
    ia = fig.add_axes([0.52, 0.075, 0.12, 0.16])
    xs = np.linspace(0, 1, 50)
    ia.plot(xs, 1 - np.exp(-2.2 * xs) * .8, color=BLUE, lw=1.2)
    xk, yk = .35, 1 - np.exp(-2.2 * .55) * .8
    ia.plot([xk], [yk], "o", color="#1baf7a", ms=4)
    ia.plot([xk, .55], [yk, yk], ls=":", color=GREY, lw=.8)
    ia.plot([.55, .55], [0.15, yk], ls=":", color=GREY, lw=.8)
    ia.text(.55, 0.17, " PE", fontsize=6, color=INK2, va="bottom")
    ia.text(xk, yk + .06, "N, K", fontsize=6, color="#1baf7a", ha="center")
    ia.text(.98, .55, "K = 1", fontsize=6, color=BLUE, ha="right")
    ia.set_xticks([xk]); ia.set_xticklabels(["N"], fontsize=6); ia.set_yticks([])
    ia.set_xlabel("Training participants", fontsize=6, labelpad=1); ia.set_ylabel("Accuracy", fontsize=6, labelpad=1)
    ia.set_ylim(.15, 1.0); ia.set_xlim(0, 1)
    for s in ("top", "right"):
        ia.spines[s].set_visible(False)
    ia.patch.set_alpha(0)

    # Tiers and recording types
    ax.add_patch(FancyBboxPatch((67, 1), 32, 20.2, boxstyle="round,pad=0,rounding_size=1.2", fc="#faf9f7",
                                ec="#8a8984", lw=.8))
    t(68.6, 19.0, "Recordings", 7, va="center", fontweight="bold")
    for (kind, lab), (x, y) in zip([("Resting state", "Resting state"), ("Movie", "Movie (four films)"),
                                     ("Visual task", "Visual task (two)")], [(68.6, 15.2), (68.6, 12.3), (83.2, 15.2)]):
        chip(x, y, kind, w=3.4, h=2.2)
        t(x + 4.2, y + 1.1, lab, 6.0, va="center", color=INK2)
    t(68.6, 7.6, "Tier 1: resting state and four movies;\n1,601 training participants; ridge and ShallowNet",
      6.0, va="center")
    t(68.6, 3.4, "Tier 2: adds the two visual tasks;\n1,001 training participants; ridge", 6.0, va="center")
    save(fig, out, "fig1_design")


def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True,
                         "lines.linewidth": 1.5, "lines.markersize": 5, "legend.frameon": False,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})


def log_n_axis(ax, grid):
    ax.set_xscale("log")
    ax.set_xlim(min(grid) * .8, max(grid) * 1.25)
    ax.set_xticks(grid)
    ax.set_xticklabels([f"{n:,}" for n in grid])
    ax.minorticks_off()


def panel_label(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=600)
    plt.close(fig)


def fmt_ci(v, lo, hi, nd=2):
    return f"{v:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"


def ci_err(y, lo, hi):
    return [np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)]


def tl(target):
    return "Age" if target == "age" else "Sex"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    args = ap.parse_args()
    cfg = load_config()
    fc = cfg["figures"]
    out = output_dir(__file__, args.out_root)
    for old in list(out.glob("fig*")) + list(out.glob("table*")):
        try:
            old.unlink()
        except OSError:
            print(f"WARNING: could not remove {old.name}; remove stale files by hand")
    root = REPO_ROOT / args.in_root
    style()
    used = {}
    S2 = "train_test_paired"            # interval scheme shown (D067)

    def read(rel):
        f = root / rel
        used[rel] = f
        return pd.read_csv(f, sep="\t", dtype={"participant_id": str})

    rel21 = read("21_single_study_reliability/reliability.tsv")
    pe31 = read("31_uncertainty/people_equivalent.tsv")
    ct31 = read("31_uncertainty/contrasts.tsv")
    pe34 = read("34_budget_control/people_equivalent.tsv")
    rng = np.random.default_rng(int(cfg["seed"]))
    kmax = int(pe31.loc[(pe31["experiment"] == "tier1"), "k"].max())

    def pe_rows(model, target, question, k=None, design="random", experiment="tier1"):
        d = pe31[(pe31["model"] == model) & (pe31["experiment"] == experiment) & (pe31["target"] == target)
                 & (pe31["question"] == question) & (pe31["design"] == design)]
        return (d if k is None else d[d["k"] == k]).sort_values("n")

    def plot_pe(a, s, color, marker, ls, label, off, lo_col, hi_col, cens_col):
        s = s[s["flag"] == "interpolated"]          # values outside the reference curve are bounds, not shown
        y = s["people_equivalent_per_person"]
        lo, hi = s[lo_col] / s["n"], s[hi_col] / s["n"]
        ok = (s["flag"] == "interpolated") & ~s[cens_col].astype(bool)
        a.errorbar(s["n"] * off, y, yerr=ci_err(y, lo, hi), fmt=ls, color=color, lw=1.2, capsize=2, elinewidth=.8)
        a.plot((s["n"] * off)[ok], y[ok], marker, color=color, label=label)
        a.plot((s["n"] * off)[~ok], y[~ok], marker, mfc="white", color=color)

    # Figure 2: training side (question a)
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.8), sharey="row")
    for i, target in enumerate(("age", "sex")):
        a = ax[i, 0]
        for k in (2, 3, kmax):
            s = pe_rows("ridge_spectra", target, "a", k)
            plot_pe(a, s, K_COLORS[k], "o", "-", f"K = {k} recordings", {2: .94, 3: 1.0, kmax: 1.06}[k],
                    f"ci_low_{S2}", f"ci_high_{S2}", f"censored_{S2}")
        a.set_title(f"{tl(target)}: {MODELS['spectra_ridge'][0]}")
        a = ax[i, 1]
        rec = pe_rows("shallownet_predictions", target, "a", kmax)
        eq = pe34[(pe34["comparison"] == "recordings_at_equal_updates") & (pe34["target"] == target)
                  & (pe34["question"] == "a") & (pe34["budget_k"] == kmax)].sort_values("n")
        lr = pe34[(pe34["comparison"] == "longer_training_of_rest") & (pe34["target"] == target)
                  & (pe34["question"] == "a") & (pe34["budget_k"] == kmax)].sort_values("n")
        for (key, s), off in zip((("record", rec), ("equal_updates", eq), ("longer_rest", lr)), (.94, 1.0, 1.06)):
            lab, c, m, ls = SHALLOW[key]
            plot_pe(a, s, c, m, ls, lab, off, f"ci_low_{S2}", f"ci_high_{S2}", f"censored_{S2}")
        a.set_title(f"{tl(target)}: ShallowNet, K = {kmax}")
        for j in (0, 1):
            ax[i, j].axhline(1, color=INK2, ls="--", lw=1)
            log_n_axis(ax[i, j], sorted(pe31.loc[pe31["experiment"] == "tier1", "n"].unique()))
            ax[i, j].set_xlabel("Training participants (N)")
            panel_label(ax[i, j], "ABCD"[2 * i + j])
        ax[i, 0].set_ylabel("Participant equivalent per participant")
    ax[0, 0].legend(loc="upper right")
    fig.tight_layout(rect=(0, .1, 1, 1))
    h, lab = ax[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=1, bbox_to_anchor=(.5, .035), fontsize=6.5)
    fig.text(.5, .005, "Test participants give resting state only. Dashed line: worth exactly one participant. Bars: 95% interval,\n"
             "training sets and test participants resampled; open markers: censored interval; values outside the "
             "reference curve are not shown.", ha="center", fontsize=6.5, color=INK2)
    save(fig, out, "fig2_training_side")

    # Figure 3: measurement side (question b), protocol contrasts at K = max
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey="row")
    for i, (target, ylab) in enumerate((("age", "Gain in MAE (years)"), ("sex", "Gain in AUC"))):
        for j, (model, mname) in enumerate((("ridge_spectra", MODELS["spectra_ridge"][0]),
                                            ("shallownet_predictions", "ShallowNet, 35 epochs"))):
            a = ax[i, j]
            names = [c for c in CONTRAST if (c != "b_Cmatched_minus_A" or model != "ridge_spectra")]
            offs = np.exp(np.linspace(-.08, .08, len(names)))
            for cname, off in zip(names, offs):
                s = ct31[(ct31["model"] == model) & (ct31["experiment"] == "tier1") & (ct31["target"] == target)
                         & (ct31["contrast"] == cname) & (ct31["k"] == kmax)].sort_values("n")
                lab, c, m, ls = CONTRAST[cname]
                a.errorbar(s["n"] * off, s["mean_gain"], yerr=ci_err(s["mean_gain"], s[f"ci_low_{S2}"], s[f"ci_high_{S2}"]),
                           fmt=m, ls=ls, color=c, capsize=2, elinewidth=.8, label=lab)
            a.axhline(0, color=INK2, ls="--", lw=1)
            log_n_axis(a, sorted(s["n"].unique()))
            a.set_title(f"{tl(target)}: {mname}, K = {kmax}")
            a.set_xlabel("Training participants (N)")
            if j == 0:
                a.set_ylabel(ylab)
            panel_label(a, "ABCD"[2 * i + j])
    h, lab = ax[0, 1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(.5, .025))
    fig.text(.5, 0, "Same test participants (all Tier 1 recordings). A: trained and tested on resting state; B: trained "
             "on K recordings, tested on resting state; C: trained and tested on K recordings, predictions "
             "averaged. Positive is better. Bars: 95% interval, training sets and test participants resampled.",
             ha="center", fontsize=6.5, color=INK2, wrap=True)
    save(fig, out, "fig3_measurement_side")

    # Figure 4: Tier 2, kind of task
    kmax2 = int(ct31.loc[(ct31["experiment"] == "tier2") & (ct31["design"] == "random"), "k"].max())
    series = [("passive", 3, "Rest + 2 movies", TIER2["passive"]),
              ("active", 3, "Rest + surround suppression + contrast change", TIER2["active"]),
              ("random", kmax2, f"All {kmax2} recordings", TIER2["random"])]
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True)
    for i, (target, ylab) in enumerate([("age", "Gain in MAE (years)"), ("sex", "Gain in AUC")]):
        for j, (cname, ttl) in enumerate([("a_k_vs_rest", "test participants give resting state"),
                                          ("b_C_minus_A", "test participants give the same recordings")]):
            a = ax[i, j]
            for (design, k, lab, (c, m, ls)), off in zip(series, (.95, 1.0, 1.05)):
                s = ct31[(ct31["model"] == "ridge_spectra") & (ct31["experiment"] == "tier2") & (ct31["target"] == target)
                         & (ct31["contrast"] == cname) & (ct31["design"] == design) & (ct31["k"] == k)].sort_values("n")
                a.errorbar(s["n"] * off, s["mean_gain"], yerr=ci_err(s["mean_gain"], s[f"ci_low_{S2}"], s[f"ci_high_{S2}"]),
                           fmt=m, ls=ls, color=c, capsize=2, elinewidth=.8, label=lab)
            a.axhline(0, color=INK2, ls="--", lw=1)
            log_n_axis(a, sorted(s["n"].unique()))
            a.set_title(f"{tl(target)}: {ttl}")
            if j == 0:
                a.set_ylabel(ylab)
            if i == 1:
                a.set_xlabel("Training participants (N)")
            panel_label(a, "ABCD"[2 * i + j])
    fig.tight_layout(rect=(0, .06, 1, 1))
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(.5, .025))
    fig.text(.5, 0, "Gain over resting state only on identical training participants; positive is better. Ridge on "
             "spectra. Bars: 95% interval, training sets and test participants resampled.", ha="center", fontsize=6.5,
             color=INK2)
    save(fig, out, "fig4_tier2_task_kind")

    # Figure 5: cost (question a, ridge) and deployment break even (question b)
    cr = read("25_cost_model/cost_ratio.tsv")
    dep = read("32_deployment_cost/deployment.tsv")
    ncost = int(fc["cost_n"])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for j, target in enumerate(("age", "sex")):
        a = ax[j]
        d = cr[(cr["question"] == "a") & (cr["model"] == "ridge_spectra") & (cr["target"] == target) & (cr["n"] == ncost)]
        for k, s in d.groupby("k"):
            if k == kmax:
                a.fill_between(s["person_cost_minutes"], s["cost_ratio_ci_low"], s["cost_ratio_ci_high"],
                               color=K_COLORS[k], alpha=.15, linewidth=0)
            a.plot(s["person_cost_minutes"], s["cost_ratio"], marker="o", color=K_COLORS[k], label=f"K = {k}")
        a.axhline(1, color=INK2, ls="--", lw=1)
        a.set_title(f"{tl(target)}: ridge, question 1, N = {ncost}")
        a.set_ylabel("Cost relative to rest only" if j == 0 else "")
        panel_label(a, "AB"[j])
    ax[0].legend(loc="upper right")
    a = ax[2]
    for model, (mname, c, m) in (("ridge_spectra", MODELS["spectra_ridge"]),
                                 ("shallownet_predictions", ("ShallowNet, 35 epochs", MODELS["shallownet"][1], "D"))):
        s = dep[(dep["model"] == model) & (dep["target"] == "sex") & (dep["n"] == ncost) & (dep["k"] == kmax)
                & (dep["design"] == "random") & (dep["experiment"] == "tier1")].sort_values("person_cost_minutes")
        a.fill_between(s["person_cost_minutes"], s["break_even_assessed_people_ci_low"] / s["n"],
                       s["break_even_assessed_people_ci_high"] / s["n"], color=c, alpha=.15, linewidth=0)
        a.plot(s["person_cost_minutes"], s["break_even_assessed_per_training_person"], marker=m, color=c, label=mname)
    a.set_title(f"Sex: question 2, K = {kmax}, N = {ncost}")
    a.set_ylabel("Break even: assessed participants\nper training participant")
    a.legend(loc="upper left"); panel_label(a, "C")
    for a in ax:
        a.set_xscale("symlog", linthresh=15)
        ticks = sorted(cr["person_cost_minutes"].unique())
        a.set_xticks(ticks); a.set_xticklabels([f"{c:g}" for c in ticks], rotation=45); a.minorticks_off()
        a.set_xlabel("Cost of one participant (minutes)")
    fig.text(.5, -.06, "A, B: below the dashed line, K recordings per participant reach the same accuracy more cheaply "
             "than more participants (band: 95% interval, largest K). C: the K recording protocol stays cheaper while "
             "fewer participants than shown are assessed after training (band: 95% interval).", ha="center",
             fontsize=6.5, color=INK2, wrap=True)
    fig.tight_layout()
    save(fig, out, "fig5_cost")

    # Figure 6: single recording accuracy per task
    pt = read("14_per_task_accuracy/per_task.tsv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    tasks = sorted(pt["task"].unique(), key=lambda t: (t != "RestingState", t))
    for j, (target, col, lab) in enumerate([("age", "mae", "MAE (years), lower is better"),
                                            ("sex", "auc", "AUC, higher is better")]):
        a = ax[j]
        for n, kk in zip(sorted(pt["n"].unique()), (2, 5)):
            s = pt[(pt["target"] == target) & (pt["n"] == n)].set_index("task").loc[tasks]
            a.plot(s[col], range(len(tasks)), "o", color=K_COLORS[kk], label=f"N = {n}")
        a.set_yticks(range(len(tasks))); a.set_yticklabels(tasks); a.invert_yaxis()
        a.set_xlabel(lab)
        a.set_title(f"{tl(target)}: ridge, one recording per test participant")
        a.legend(loc="lower right" if target == "age" else "lower left")
        panel_label(a, "AB"[j])
    fig.tight_layout()
    save(fig, out, "fig6_mechanism")

    # Figure 7: learning curves and single study reliability
    r04, r10 = read("04_learning_curves_ridge/results.tsv"), read("10_sex_learning_curves/results.tsv")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for j, (target, res, col, lab, ref_y, ref_lab) in enumerate([
            ("age", r04, "mae", "Test MAE (years)", r04["mae_reference_mean"].mean(), "predicting the mean age"),
            ("sex", r10, "auc", "Test AUC (sex)", .5, "chance")]):
        a = ax[0, j]
        jit = np.exp(rng.uniform(-.06, .06, len(res)))
        a.scatter(res["n"] * jit, res[col], s=4, color=STUDY, alpha=.35, linewidths=0, label="single studies")
        s = rel21[(rel21["model"] == "spectra_ridge") & (rel21["target"] == target)]
        name, c, m = MODELS["spectra_ridge"]
        a.fill_between(s["n"], s["p2_5"], s["p97_5"], color=c, alpha=.15, linewidth=0, label="central 95% of studies")
        a.plot(s["n"], s["mean"], marker=m, color=c, label="mean")
        a.axhline(ref_y, color=INK2, ls="--", lw=1)
        a.text(s["n"].max(), ref_y, ref_lab, ha="right", va="top" if target == "age" else "bottom", fontsize=7,
               color=INK2)
        log_n_axis(a, sorted(s["n"]))
        a.set_xlabel("Training participants (N)"); a.set_ylabel(lab)
        a.set_title(f"{tl(target)}: {name}")
        a.legend(loc="upper right" if target == "age" else "center right")
        panel_label(a, "AB"[j])
        b = ax[1, j]
        fail = "share_worse_than_reference" if target == "age" else "share_at_or_below_chance"
        fail_lab = "worse than the mean age" if target == "age" else "AUC at or below 0.5"
        for model in ("spectra_ridge", "shallownet_e280"):
            s = rel21[(rel21["model"] == model) & (rel21["target"] == target)]
            name, c, m = MODELS[model]
            b.plot(s["n"], 100 * s[fail], marker=m, color=c, label=f"{name}: {fail_lab}")
            if model == "spectra_ridge":
                b.plot(s["n"], 100 * s["share_collapse"], marker=m, color=c, ls="--", mfc="white",
                       label=f"{name}: collapsed to the mean")
        log_n_axis(b, sorted(s["n"]))
        b.set_xlabel("Training participants (N)"); b.set_ylabel("Share of studies (%)")
        shown = (rel21["target"] == target) & rel21["model"].isin(["spectra_ridge", "shallownet_e280"])
        top = 100 * max(rel21.loc[shown, fail].max(),
                        rel21.loc[(rel21["target"] == target) & (rel21["model"] == "spectra_ridge"), "share_collapse"].max())
        b.set_ylim(0, top * 1.7); b.legend(loc="upper right")
        panel_label(b, "CD"[j])
    fig.tight_layout()
    save(fig, out, "fig7_learning_curves")

    # Figure 8: age coverage
    bs = read("09_age_coverage_ridge/band_summary.tsv")
    n7 = int(fc["coverage_n"])
    bands = list(dict.fromkeys(bs["test_band"]))
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for w, (lab, c, m) in WINDOWS.items():
        s = bs[(bs["window"] == w) & (bs["n"] == n7)].set_index("test_band").loc[bands]
        ax.errorbar(range(len(bands)), s["bias_mean"], yerr=s["bias_sd"], fmt="-" + m, color=c, capsize=2,
                    elinewidth=.8, label=lab)
    ax.axhline(0, color=INK2, ls="--", lw=1)
    ax.set_xticks(range(len(bands))); ax.set_xticklabels([b.replace("_", " to ") for b in bands])
    ax.set_xlabel("Test age band (years)"); ax.set_ylabel("Mean signed error (years)")
    ax.set_title(f"Age, ridge on spectra, N = {n7} training participants"); ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, out, "fig8_age_coverage")

    # Figure 9 and S3: model families from the single study table
    def family_plot(models, name, size, dashed=()):
        fig, ax = plt.subplots(1, 2, figsize=size)
        for j, (target, lab) in enumerate([("age", "Test MAE (years)"), ("sex", "Test AUC (sex)")]):
            a = ax[j]
            offs = np.exp(np.linspace(-.09, .09, len(models)))
            for model, off in zip(models, offs):
                s = rel21[(rel21["model"] == model) & (rel21["target"] == target)]
                mname, c, m = MODELS[model]
                a.errorbar(s["n"] * off, s["mean"], yerr=[s["mean"] - s["p2_5"], s["p97_5"] - s["mean"]],
                           fmt=("--" if model in dashed else "-") + m, color=c, capsize=2, elinewidth=.8,
                           mfc="white" if model in dashed else c, label=mname)
            log_n_axis(a, sorted(rel21["n"].unique()))
            a.set_xlabel("Training participants (N)"); a.set_ylabel(lab)
            a.set_title(tl(target))
            if j == 0:
                a.legend(loc="upper right", fontsize=6.5)
            panel_label(a, "AB"[j])
        fig.text(.5, -.03, "Marker: mean over studies; bar: central 95% of studies. Same training participants and "
                 "test set for every model; ShallowNet at 280 epochs uses the first 30 training sets per N.",
                 ha="center", fontsize=6.5, color=INK2)
        fig.tight_layout()
        save(fig, out, name)

    family_plot(["spectra_ridge", "shallownet_e280", "shallownet_r100", "covariance_ridge", "spectra19_ridge"],
                "fig9_model_families", (7.2, 3.0), dashed=("shallownet_r100",))
    family_plot(["shallownet_r100", "deep4net", "deep4net_tuned"], "figS3_deep4", (7.2, 2.9))

    # Figure S1: task alignment sensitivity, ridge (training set intervals of record)
    pe_al = {"age": read("08_exchange_rate/people_equivalent.tsv"), "sex": read("12_sex_exchange_rate/people_equivalent.tsv")}
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey="row")
    for i, target in enumerate(("age", "sex")):
        d = pe_al[target]
        for j, al in enumerate(sorted(d["alignment"].unique())):
            a = ax[i, j]
            for k in sorted(d["k"].unique()):
                if k == 1:
                    continue
                s_ = d[(d["alignment"] == al) & (d["k"] == k)].assign(cens=False)
                plot_pe(a, s_, K_COLORS[k], "o", "-", f"K = {k} recordings", {2: .94, 3: 1.0, 5: 1.06}[k],
                        "ci_low", "ci_high", "cens")
            a.axhline(1, color=INK2, ls="--", lw=1)
            log_n_axis(a, sorted(d["n"].unique()))
            a.set_title(f"{tl(target)}: alignment {al.replace('_', ' ')}")
            a.set_xlabel("Training participants (N), each with K recordings")
            if j == 0:
                a.set_ylabel("Participant equivalent per participant")
            if i == 0 and j == 1:
                a.legend(loc="upper right")
            panel_label(a, "ABCD"[2 * i + j])
    fig.text(.5, -.01, "Ridge on spectra, question 1. Indicator: shared standardization plus a task indicator; "
             "taskwise z: features standardized within each task. Bars: 95% interval over training sets.",
             ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "figS1_alignment")

    # Figure S2: protocol C against A for every K
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey="row")
    for i, (target, ylab) in enumerate([("age", "Gain in MAE (years)"), ("sex", "Gain in AUC")]):
        for j, (model, mname) in enumerate((("ridge_spectra", MODELS["spectra_ridge"][0]),
                                            ("shallownet_predictions", "ShallowNet, 35 epochs"))):
            a = ax[i, j]
            for k in (2, 3, kmax):
                s_ = ct31[(ct31["model"] == model) & (ct31["experiment"] == "tier1") & (ct31["target"] == target)
                          & (ct31["contrast"] == "b_C_minus_A") & (ct31["k"] == k)].sort_values("n")
                off = {2: .94, 3: 1.0, kmax: 1.06}[k]
                a.errorbar(s_["n"] * off, s_["mean_gain"], yerr=ci_err(s_["mean_gain"], s_[f"ci_low_{S2}"], s_[f"ci_high_{S2}"]),
                           fmt="-o", color=K_COLORS[k], capsize=2, elinewidth=.8, label=f"K = {k} recordings")
            a.axhline(0, color=INK2, ls="--", lw=1)
            log_n_axis(a, sorted(s_["n"].unique()))
            a.set_title(f"{tl(target)}: {mname}")
            a.set_xlabel("Training participants (N)")
            if j == 0:
                a.set_ylabel(ylab)
            if i == 1 and j == 0:
                a.legend(loc="upper right")
            panel_label(a, "ABCD"[2 * i + j])
    fig.text(.5, -.01, "Protocol C (trained and tested on K recordings, predictions averaged) against A (resting "
             "state only), same test participants; positive is better. Bars: 95% interval, training sets and test "
             "participants resampled.", ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "figS2_measurement_all_k")

    # Figure S4: ShallowNet training schedule
    sch = read("35_shallownet_schedule/schedule.tsv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ramp = dict(zip(sorted(sch["n"].unique()), ["#d6e5fa", "#b7d3f6", "#86b6ef", "#2a78d6", "#1a5aa8", "#104281"]))
    for j, (target, lab) in enumerate([("age", "Test MAE (years)"), ("sex", "Test AUC (sex)")]):
        a = ax[j]
        for n, s in sch[sch["target"] == target].groupby("n"):
            a.plot(s["epochs"], s["mean"], "o-", color=ramp[n], label=f"N = {n:,}")
        eps = sorted(sch["epochs"].unique())
        a.set_xscale("log"); a.set_xticks(eps); a.set_xticklabels([str(e) for e in eps]); a.minorticks_off()
        a.set_xlabel("Training epochs"); a.set_ylabel(lab); a.set_title(f"{tl(target)}: ShallowNet")
        if j == 1:
            a.legend(loc="lower right", ncol=2, fontsize=6.5)
        panel_label(a, "AB"[j])
    fig.text(.5, -.03, "Same 30 training sets and initial weights at every schedule; mean test accuracy.",
             ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "figS4_schedule")

    # Figure 1: design schematic (no data)
    draw_design(out)

    # Table 1: sample
    p03 = read("03_features_rest_logpsd/participants_features.tsv")
    test = set(read("04_learning_curves_ridge/test_set.tsv")["participant_id"])
    pool5 = read("05_features_tasks_logpsd/task_pool.tsv")
    rec = pd.concat([read("05_features_tasks_logpsd/recordings.tsv"), read("27_features_active_tasks/recordings.tsv")])
    have = set(zip(rec["participant_id"], rec["task"]))
    t2_tasks = list(cfg["tier2"]["tasks"])
    tier2 = pool5[[all((i, t) in have for t in t2_tasks) for i in pool5["participant_id"]]]
    in_test, all_t = pool5["in_test_set"].astype(str) == "True", pool5["all_tier_tasks"].astype(str) == "True"
    t2_test = tier2["in_test_set"].astype(str) == "True"
    groups = [("Resting state sample (learning curves)", p03),
              ("  fixed test set", p03[p03["participant_id"].isin(test)]),
              ("  training pool", p03[~p03["participant_id"].isin(test)]),
              ("Tier 1 training pool (all five recordings)", pool5[all_t & ~in_test]),
              ("Tier 1 test participants with all five recordings (question 2)", pool5[all_t & in_test]),
              ("Tier 2 training pool (all seven recordings)", tier2[~t2_test]),
              ("Tier 2 test participants with all seven recordings (question 2)", tier2[t2_test])]
    t1 = pd.DataFrame([{"group": g, "n": len(d), "age_mean_sd": f"{d['age'].mean():.1f} ({d['age'].std():.1f})",
                        "age_median": f"{d['age'].median():.1f}",
                        "age_range": f"{d['age'].min():.1f} to {d['age'].max():.1f}",
                        "female_n_pct": f"{(d['sex'] == 'F').sum()} ({100 * (d['sex'] == 'F').mean():.0f}%)"}
                       for g, d in groups])

    def fmt_pe(r, lo="ci_low_" + S2, hi="ci_high_" + S2, cens="censored_" + S2):
        txt = fmt_ci(r["people_equivalent_per_person"], r[lo] / r["n"], r[hi] / r["n"])
        if r["flag"] != "interpolated":
            txt += f", {r['flag'].replace('_', ' ')}"
        elif bool(r[cens]):
            txt += ", censored"
        return txt

    # Table 2: training side
    be = read("25_cost_model/break_even.tsv")
    rows = []
    for target in ("age", "sex"):
        for n in fc["table_n"]:
            r = pe_rows("ridge_spectra", target, "a", kmax)
            r = r[r["n"] == n].iloc[0]
            b = be[(be["model"] == "ridge_spectra") & (be["target"] == target) & (be["question"] == "a")
                   & (be["n"] == n) & (be["k"] == kmax)].iloc[0]
            bev = ("not estimable" if pd.isna(b.break_even_person_cost) else "never"
                   if np.isinf(b.break_even_person_cost) else
                   f"{b.break_even_person_cost:.0f} ({b.break_even_ci_low:.0f} to "
                   f"{'unbounded' if np.isinf(b.break_even_ci_high) else f'{b.break_even_ci_high:.0f}'})")
            rows.append({"model": "Ridge", "target": target, "n": n, "k": kmax,
                         "people_per_person": fmt_pe(r), "break_even_person_cost_minutes": bev,
                         "largest_saving_pct": "" if pd.isna(b.ceiling_cost_ratio) else
                         f"{100 * max(0.0, 1 - b.ceiling_cost_ratio):.0f}"})
            r = pe_rows("shallownet_predictions", target, "a", kmax)
            r = r[r["n"] == n].iloc[0]
            rows.append({"model": "ShallowNet, as run (35 epochs)", "target": target, "n": n, "k": kmax,
                         "people_per_person": fmt_pe(r), "break_even_person_cost_minutes": "not priced",
                         "largest_saving_pct": ""})
            for comp, lab in (("recordings_at_equal_updates", "ShallowNet, recordings at equal updates"),
                              ("longer_training_of_rest", "ShallowNet, rest trained as long")):
                r = pe34[(pe34["comparison"] == comp) & (pe34["target"] == target) & (pe34["question"] == "a")
                         & (pe34["budget_k"] == kmax) & (pe34["n"] == n)].iloc[0]
                rows.append({"model": lab, "target": target, "n": n, "k": kmax, "people_per_person": fmt_pe(r),
                             "break_even_person_cost_minutes": "", "largest_saving_pct": ""})
    t2 = pd.DataFrame(rows)

    # Table 3: measurement side
    dep60 = dep[(dep["person_cost_minutes"] == 60) & (dep["design"] == "random") & (dep["k"] == kmax)
                & (dep["experiment"] == "tier1")]
    rows = []
    for model, mname in (("ridge_spectra", "Ridge"), ("shallownet_predictions", "ShallowNet (35 epochs)")):
        for target in ("age", "sex"):
            for n in fc["table_n"]:
                row = {"model": mname, "target": target, "n": n, "k": kmax}
                for q, lab in (("b_B", "B_training_recordings"), ("b_C", "C_whole_protocol"),
                               ("b_Cmatched", "C_equal_test_minutes")):
                    r = pe_rows(model, target, q, kmax)
                    r = r[r["n"] == n]
                    row[lab] = fmt_pe(r.iloc[0]) if len(r) else ""
                d = dep60[(dep60["model"] == model) & (dep60["target"] == target) & (dep60["n"] == n)]
                if len(d) and np.isfinite(d.iloc[0]["break_even_assessed_people"]):
                    d = d.iloc[0]
                    v, hi_ = d["break_even_assessed_per_training_person"], d["break_even_assessed_people_ci_high"] / n
                    txt = (("never" if hi_ == 0 else f"never (upper limit {hi_:.1f})") if v == 0 else
                           f"{v:.1f} ({d['break_even_assessed_people_ci_low'] / n:.1f} to {hi_:.1f})")
                    row["deployment_break_even_per_training_person_c60"] = txt + (", censored" if d["pe_interval_censored"] else "")
                else:
                    row["deployment_break_even_per_training_person_c60"] = "not estimable"
                rows.append(row)
    t3 = pd.DataFrame(rows)

    # Table 4: model comparison
    c17 = read("17_model_comparison/comparison.tsv")
    rows = []
    for model in ("spectra_ridge", "shallownet_e280", "shallownet_r100", "covariance_ridge", "spectra19_ridge",
                  "deep4net", "deep4net_tuned"):
        for target in ("age", "sex"):
            for n in fc["table3_n"]:
                s = rel21[(rel21["model"] == model) & (rel21["target"] == target) & (rel21["n"] == n)]
                c = c17[(c17["model"] == model) & (c17["target"] == target) & (c17["n"] == n)]
                if s.empty or c.empty:
                    continue
                s, c = s.iloc[0], c.iloc[0]
                rows.append({"model": TABLE4_LABELS.get(model, MODELS[model][0]), "target": target, "n": n, "studies": int(s["n_studies"]),
                             "mean_central95": fmt_ci(s["mean"], s["p2_5"], s["p97_5"], 3 if target == "sex" else 2),
                             "people_equivalent": f"{c['people_equivalent']:.0f} ({c['pe_ci_low']:.0f} to "
                                                  f"{c['pe_ci_high']:.0f})" + ("" if c["pe_flag"] == "interpolated"
                                                                               else f", {c['pe_flag'].replace('_', ' ')}")})
    t4 = pd.DataFrame(rows)

    # Table S1: complete case comparison
    ch = read("33_complete_case/characteristics.tsv")
    df33 = read("33_complete_case/differences.tsv")
    acc = read("33_complete_case/accuracy.tsv")
    rows = []
    for (tier, st), g in ch.groupby(["tier", "set"], sort=False):
        d = df33[(df33["tier"] == tier) & (df33["set"] == st)].set_index("variable")
        c1, c0 = g[g["group"] == "complete"].iloc[0], g[g["group"] == "incomplete"].iloc[0]
        rows.append({"tier": tier, "set": st.replace("_", " "), "n_complete": int(c1["n"]), "n_incomplete": int(c0["n"]),
                     "age_mean_complete_incomplete": f"{c1['age_mean']:.1f} / {c0['age_mean']:.1f}",
                     "age_smd": f"{d.loc['age', 'smd_complete_minus_incomplete']:.2f}",
                     "female_pct_complete_incomplete": f"{100 * c1['share_female']:.0f} / {100 * c0['share_female']:.0f}",
                     "rest_minutes_smd": f"{d.loc['rest_minutes', 'smd_complete_minus_incomplete']:.2f}",
                     "release_cramers_v": f"{d.loc['release', 'cramers_v']:.2f}",
                     "R10_pct_complete_incomplete": f"{100 * c1['share_R10']:.0f} / {100 * c0['share_R10']:.0f}"})
    tS1 = pd.DataFrame(rows)
    a400 = acc[acc["n"] == int(fc["coverage_n"])]
    tS1b = pd.DataFrame([{"tier": r.tier, "target": r.target, "n": r.n,
                          "complete_vs_incomplete": f"{r.mean_complete:.3f} / {r.mean_incomplete:.3f}",
                          "share_training_sets_complete_better": f"{100 * r.share_complete_better:.0f}%"}
                         for r in a400.itertuples()])

    # Table S2: minutes needed relative to rest only
    mins = []
    for model, target, rel in (("ridge_spectra", "age", "08_exchange_rate/minutes_to_target.tsv"),
                               ("ridge_spectra", "sex", "12_sex_exchange_rate/minutes_to_target.tsv"),
                               ("shallownet", "both", "24_deep_exchange_rate/minutes_to_target.tsv")):
        d = read(rel)
        if "alignment" in d:
            d = d[d["alignment"] == fc["alignment"]]
        d = d.rename(columns={"target_mae": "accuracy_target", "target_auc": "accuracy_target"})
        if "target" not in d:
            d = d.assign(target=target)
        lab = "Ridge" if model == "ridge_spectra" else "ShallowNet (35 epochs)"
        mins.append(d[d["k"] > 1].assign(model=lab)[["model", "target", "k", "accuracy_target", "ratio_to_rest_only"]])
    tS2 = pd.concat(mins)
    tS2["accuracy_target"] = np.where(tS2["target"] == "age", "MAE " + tS2["accuracy_target"].map("{:.1f}".format),
                                      "AUC " + tS2["accuracy_target"].map("{:.2f}".format))
    tS2["ratio_to_rest_only"] = tS2["ratio_to_rest_only"].map(lambda v: "below range" if pd.isna(v) else f"{v:.2f}")
    tS2 = tS2.pivot_table(index=["model", "target", "k"], columns="accuracy_target", values="ratio_to_rest_only",
                          aggfunc="first", fill_value="").reset_index()
    tS2.columns.name = None

    md = []
    for name, t, cap in (("table1_sample", t1, "Table 1. Sample [outputs 03, 04, 05, 27]"),
                         ("table2_training_side", t2, f"Table 2. Question 1: K = {kmax} recordings against extra "
                          "participants [outputs 25, 31, 34]"),
                         ("table3_measurement_side", t3, f"Table 3. Question 2: protocols at K = {kmax}, people "
                          "equivalent per person on protocol A, and deployment break even at a person cost of 60 "
                          "minutes [outputs 31, 32]"),
                         ("table4_model_comparison", t4, "Table 4. Model families; people equivalents on the ridge "
                          "on spectra curve [outputs 17, 21]"),
                         ("tableS1_complete_case", tS1, "Table S1. People with and without every recording "
                          "[output 33]"),
                         ("tableS1b_complete_case_accuracy", tS1b, "Table S2. Rest only models on test participants with "
                          "and without every recording (age MAE, sex AUC) [output 33]"),
                         ("tableS2_minutes", tS2, "Table S3. Minutes needed relative to rest only [outputs 08, 12, 24]")):
        t.to_csv(out / f"{name}.tsv", sep="\t", index=False, lineterminator="\n")
        md += [f"## {cap}", "", "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        md += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)] + [""]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    write_manifest(out, __file__, args.out_root, inputs={rel + "_sha256": sha256_file(f) for rel, f in sorted(used.items())},
                   extra={"figures": fc, "interval_scheme": S2})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
