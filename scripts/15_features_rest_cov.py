r"""15_features_rest_cov.py

Second classical representation for Paper 1 (decisions D024, D046): filterbank covariance of the
resting state EEG, mapped to a vector space with the matrix logarithm (log Euclidean mapping, which
needs no reference estimated from data and so cannot leak test information).

Per participant included in script 03 (same people, same eyes open and eyes closed segments):
average reference over all channels, then the 19 channel subset (config covariance), then for each
frequency band and condition: band pass filter, covariance over the concatenated segments with
Ledoit Wolf shrinkage, matrix logarithm, upper triangle with off diagonal terms scaled by sqrt(2).

Inputs : outputs/03_features_rest_logpsd/participants_features.tsv (people and segments rules)
         <data root>/raw/hbn_l100/.../*task-RestingState_eeg.bdf and _events.tsv
Outputs: outputs/15_features_rest_cov/ (participants_features.tsv, exclusions.tsv, feature_index.tsv,
         run_manifest.json); feature file <data root>/derived/15_features_rest_cov.npz (hash in manifest)

Usage (repository root):  .\.venv\Scripts\python.exe scripts\15_features_rest_cov.py
Smoke tests only: --all-channels uses every channel instead of the 19 channel subset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.features import read_events, rest_segments  # noqa: E402
from physioml.provenance import (REPO_ROOT, data_path, data_root, load_config, output_dir,  # noqa: E402
                                 sha256_file, write_manifest)

mne.set_log_level("ERROR")


def logm_vec(C):
    w, V = np.linalg.eigh(C)
    L = (V * np.log(np.clip(w, 1e-12, None))) @ V.T
    iu = np.triu_indices(C.shape[0])
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return (L[iu] * scale).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--all-channels", action="store_true", help="smoke tests only")
    args = ap.parse_args()

    cfg = load_config()
    fc, cv = cfg["features_rest"], cfg["covariance"]
    out = output_dir(__file__, args.out_root)
    l100 = data_path(cfg, "hbn_l100")
    derived = data_root() / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    suffix = "" if Path(args.out_root).parts[0] == "outputs" else "_sandbox"
    feat_file = derived / f"15_features_rest_cov{suffix}.npz"
    f03 = REPO_ROOT / args.in_root / "03_features_rest_logpsd" / "participants_features.tsv"
    people = pd.read_csv(f03, sep="\t", dtype={"participant_id": str})

    feats, rows, excl, chans = [], [], [], None
    for k, p in enumerate(people.itertuples(index=False)):
        eeg_dir = l100 / f"{p.release}_L100_bdf" / p.participant_id / "eeg"
        bdf = eeg_dir / f"{p.participant_id}_task-RestingState_eeg.bdf"
        evf = eeg_dir / f"{p.participant_id}_task-RestingState_events.tsv"
        try:
            raw = mne.io.read_raw_bdf(bdf, preload=True, verbose=False)
        except Exception as e:  # noqa: BLE001
            excl.append((p.participant_id, p.release, f"BDF unreadable: {type(e).__name__}")); continue
        raw.pick("eeg")
        raw.set_eeg_reference("average", projection=False, verbose=False)
        use = list(raw.ch_names) if args.all_channels else cv["channels"]
        missing = [c for c in use if c not in raw.ch_names]
        if missing:
            excl.append((p.participant_id, p.release, f"channels missing: {';'.join(missing)}")); continue
        raw.pick(use)
        chans = chans or use
        data, sfreq = raw.get_data(units="uV"), raw.info["sfreq"]
        ev = read_events(evf)
        cond_idx, ok = {}, True
        for cond_name, c in fc["conditions"].items():
            segs = rest_segments(ev, {cond_name: c}, fc["skip_after_instruction_s"], data.shape[1] / sfreq)
            idx = np.concatenate([np.arange(int(round(a * sfreq)), int(round(b * sfreq))) for a, b in segs]) \
                if segs else np.array([], int)
            if len(idx) < 10 * len(use):
                ok = False; break
            cond_idx[cond_name] = idx
        vec = {cond: [] for cond in fc["conditions"]}
        if ok:
            for lo, hi in cv["bands"]:
                xb = mne.filter.filter_data(data, sfreq, lo, hi, verbose=False)   # filter once per band
                for cond_name, idx in cond_idx.items():
                    C, _ = ledoit_wolf(xb[:, idx].T)
                    vec[cond_name].append(logm_vec(C))
            vec = [v for cond in fc["conditions"] for v in vec[cond]]   # condition, then band order
        if not ok:
            excl.append((p.participant_id, p.release, "too few samples in a condition")); continue
        feats.append(np.concatenate(vec))
        rows.append({"participant_id": p.participant_id, "release": p.release, "age": p.age, "sex": p.sex})
        if (k + 1) % 100 == 0:
            print(f"  {k + 1} participants processed")

    X = np.vstack(feats)
    inc = pd.DataFrame(rows)
    np.savez_compressed(feat_file, X=X, participant_id=inc["participant_id"].to_numpy(dtype=str))
    inc.to_csv(out / "participants_features.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(excl, columns=["participant_id", "release", "reason"]).to_csv(
        out / "exclusions.tsv", sep="\t", index=False, lineterminator="\n")
    iu = np.triu_indices(len(chans))
    idx_rows = [(cond, f"{lo}_{hi}", chans[i], chans[j]) for cond in fc["conditions"]
                for lo, hi in cv["bands"] for i, j in zip(*iu)]
    pd.DataFrame(idx_rows, columns=["condition", "band_hz", "channel_1", "channel_2"]).to_csv(
        out / "feature_index.tsv", sep="\t", index=True, index_label="column", lineterminator="\n")
    write_manifest(out, __file__, args.out_root,
                   inputs={"participants03_sha256": sha256_file(f03)},
                   extra={"feature_file": feat_file.relative_to(data_root()).as_posix(),
                          "feature_file_sha256": sha256_file(feat_file), "n_included": len(inc),
                          "n_excluded": len(excl), "n_features": int(X.shape[1]), "channels": chans})
    print(f"Wrote {out}: {len(inc)} included, {len(excl)} excluded, {X.shape[1]} features")


if __name__ == "__main__":
    main()
