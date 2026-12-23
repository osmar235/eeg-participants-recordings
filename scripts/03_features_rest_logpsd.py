r"""03_features_rest_logpsd.py

Paper 1 feature extraction (decisions D017, D020, D021, D026): log power spectral density per
channel, computed separately for eyes open and eyes closed resting state segments of the HBN-EEG
100 Hz BDF recordings, then concatenated into one feature vector per participant.

Eligibility: resting state flagged "available" in participants.tsv (script 01), age present,
BDF and events files present, enough clean seconds per condition, and the common channel set.
Every excluded participant is listed with the reason.

Segments: from instruction onset plus skip_after_instruction_s to the earliest of (onset plus
nominal duration, next event onset, end of recording).

Inputs : outputs/01_inventory_hbn_metadata/participants_all.tsv
         <data root>/raw/hbn_l100/R*_L100_bdf/sub-*/eeg/*task-RestingState_eeg.bdf and _events.tsv
Outputs: outputs/03_features_rest_logpsd/
  participants_features.tsv   included participants: id, release, age, sex, seconds per condition
  exclusions.tsv              excluded participants and reason
  feature_index.tsv           column index: condition, channel, frequency
  run_manifest.json           includes the SHA256 of the feature file
         <data root>/derived/03_features_rest_logpsd.npz (too large for git; hash in manifest)

Usage (repository root):  .\.venv\Scripts\python.exe scripts\03_features_rest_logpsd.py
Assistant smoke tests:    python scripts/03_features_rest_logpsd.py --out-root sandbox
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.provenance import (REPO_ROOT, data_path, data_root, load_config, output_dir,  # noqa: E402
                                 sha256_file, write_manifest)

mne.set_log_level("ERROR")


def segments(events: pd.DataFrame, event: str, nominal: float, skip: float, t_end: float):
    ev = events.sort_values("onset").reset_index(drop=True)
    out = []
    for i, row in ev[ev["value"] == event].iterrows():
        nxt = ev["onset"].iloc[i + 1] if i + 1 < len(ev) else t_end
        start, stop = row["onset"] + skip, min(row["onset"] + nominal, nxt, t_end)
        if stop > start:
            out.append((start, stop))
    return out


def condition_psd(data, sfreq, segs, fc):
    """Median Welch PSD over all windows of all segments of one condition."""
    n_win = int(round(fc["welch_window_s"] * sfreq))
    psds = []
    for start, stop in segs:
        a, b = int(round(start * sfreq)), int(round(stop * sfreq))
        if b - a < n_win:
            continue
        p, freqs = mne.time_frequency.psd_array_welch(
            data[:, a:b], sfreq, fmin=fc["fmin"], fmax=fc["fmax"], n_fft=n_win, n_per_seg=n_win,
            n_overlap=int(n_win * fc["welch_overlap"]), average=None, verbose=False)
        psds.append(p)  # channels x freqs x windows
    if not psds:
        return None, None
    allwin = np.concatenate(psds, axis=2)
    agg = np.median(allwin, axis=2) if fc["welch_average"] == "median" else allwin.mean(axis=2)
    return agg, freqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs", help="where script 01 outputs are read from")
    ap.add_argument("--limit", type=int, default=None, help="first N participants only (smoke tests)")
    args = ap.parse_args()

    cfg = load_config()
    fc = cfg["features_rest"]
    out = output_dir(__file__, args.out_root)
    l100 = data_path(cfg, "hbn_l100")
    derived = data_root() / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    suffix = "" if Path(args.out_root).parts[0] == "outputs" else "_sandbox"
    feat_file = derived / f"03_features_rest_logpsd{suffix}.npz"

    parts = pd.read_csv(REPO_ROOT / args.in_root / "01_inventory_hbn_metadata" / "participants_all.tsv",
                        sep="\t", dtype=str, keep_default_na=False)
    rest_cols = [c for c in parts.columns if c.startswith("RestingState")]
    if args.limit:
        parts = parts.iloc[: args.limit]

    rows, excl, feats, ref_channels, freqs_ref = [], [], [], None, None
    for k, p in enumerate(parts.itertuples(index=False)):
        pid, rel = p.participant_id, p.release
        d = p._asdict()
        if any(d[c] != "available" for c in rest_cols):
            excl.append((pid, rel, "resting state not flagged available")); continue
        try:
            age = float(d["age"])
        except ValueError:
            excl.append((pid, rel, "age missing")); continue
        eeg_dir = l100 / f"{rel}_L100_bdf" / pid / "eeg"
        bdf = eeg_dir / f"{pid}_task-RestingState_eeg.bdf"
        evf = eeg_dir / f"{pid}_task-RestingState_events.tsv"
        if not (bdf.exists() and evf.exists()):
            excl.append((pid, rel, "BDF or events file missing")); continue
        try:
            raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False)
        except Exception as e:  # noqa: BLE001
            excl.append((pid, rel, f"BDF unreadable: {type(e).__name__}")); continue
        raw.pick("eeg")
        if ref_channels is None:
            ref_channels = list(raw.ch_names)
        if list(raw.ch_names) != ref_channels:
            excl.append((pid, rel, "channel set differs from first participant")); continue
        if fc["reference"] == "average":
            raw.set_eeg_reference("average", projection=False, verbose=False)
        data, sfreq = raw.get_data(units="uV"), raw.info["sfreq"]
        t_end = data.shape[1] / sfreq
        ev = pd.read_csv(evf, sep="\t", keep_default_na=False)
        ev["onset"] = pd.to_numeric(ev["onset"], errors="coerce")
        ev = ev.dropna(subset=["onset"])

        vec, secs, reason = [], {}, None
        for cond, c in fc["conditions"].items():
            segs = segments(ev, c["event"], c["nominal_s"], fc["skip_after_instruction_s"], t_end)
            secs[cond] = round(sum(b - a for a, b in segs), 2)
            if secs[cond] < fc["min_seconds"][cond]:
                reason = f"{cond}: {secs[cond]} s below minimum"; break
            psd, freqs = condition_psd(data, sfreq, segs, fc)
            if psd is None:
                reason = f"{cond}: no complete Welch window"; break
            freqs_ref = freqs if freqs_ref is None else freqs_ref
            vec.append(np.log10(psd + fc["log_floor"]).astype(np.float32).ravel())
        if reason:
            excl.append((pid, rel, reason)); continue
        feats.append(np.concatenate(vec))
        rows.append({"participant_id": pid, "release": rel, "age": age, "sex": d["sex"],
                     **{f"seconds_{c}": s for c, s in secs.items()}, "sfreq": sfreq})
        if (k + 1) % 100 == 0:
            print(f"  {k + 1} participants processed, {len(rows)} included")

    X = np.vstack(feats)
    inc = pd.DataFrame(rows)
    np.savez_compressed(feat_file, X=X, participant_id=inc["participant_id"].to_numpy(dtype=str))
    inc.to_csv(out / "participants_features.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(excl, columns=["participant_id", "release", "reason"]).to_csv(
        out / "exclusions.tsv", sep="\t", index=False, lineterminator="\n")
    idx = [(cond, ch, f) for cond in fc["conditions"] for ch in ref_channels for f in freqs_ref]
    pd.DataFrame(idx, columns=["condition", "channel", "freq_hz"]).to_csv(
        out / "feature_index.tsv", sep="\t", index=True, index_label="column", lineterminator="\n")

    sums = REPO_ROOT / cfg["paths"]["checksums"] / "hbn_l100_rest_sha256.tsv"
    write_manifest(out, __file__, args.out_root,
                   inputs={"participants_all_sha256": sha256_file(
                       REPO_ROOT / args.in_root / "01_inventory_hbn_metadata" / "participants_all.tsv"),
                       "hbn_l100_rest_checksums_sha256": sha256_file(sums) if sums.exists() else None},
                   extra={"feature_file": feat_file.relative_to(data_root()).as_posix(),
                          "feature_file_sha256": sha256_file(feat_file),
                          "n_included": len(inc), "n_excluded": len(excl), "n_features": int(X.shape[1])})
    print(f"Wrote {out}: {len(inc)} included, {len(excl)} excluded, {X.shape[1]} features")


if __name__ == "__main__":
    main()
