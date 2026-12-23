r"""18_windows_rest.py

Window cache for the deep network (decisions D047, D048). For every participant of script 03:
average reference over all channels, the 19 channel subset (config covariance), the eyes open and
eyes closed segments of script 03, cut into non overlapping windows of config deep.window_s
seconds, divided by config deep.scale_uv and clipped to plus or minus config deep.clip. Amplitude
differences between people are preserved (no per recording normalization).

Runs in the main environment (.venv). Output is a float16 memory mapped array, so the deep network
script can read windows without loading everything into memory.

Inputs : outputs/03_features_rest_logpsd/participants_features.tsv
         <data root>/raw/hbn_l100/.../*task-RestingState_eeg.bdf and _events.tsv
Outputs: outputs/18_windows_rest/ (windows_index.tsv: participant, condition, window number, row;
         exclusions.tsv; run_manifest.json with the SHA256 of the cache)
         <data root>/derived/18_windows_rest.f16 (rows x channels x samples) and .json (shape)

Usage (repository root):  .\.venv\Scripts\python.exe scripts\18_windows_rest.py
Smoke tests only: --all-channels uses every channel instead of the 19 channel subset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physioml.features import read_events, rest_segments  # noqa: E402
from physioml.provenance import (REPO_ROOT, data_path, data_root, load_config, output_dir,  # noqa: E402
                                 sha256_file, write_manifest)

mne.set_log_level("ERROR")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--in-root", default="outputs")
    ap.add_argument("--all-channels", action="store_true", help="smoke tests only")
    args = ap.parse_args()

    cfg = load_config()
    fc, cv, dp = cfg["features_rest"], cfg["covariance"], cfg["deep"]
    out = output_dir(__file__, args.out_root)
    l100 = data_path(cfg, "hbn_l100")
    derived = data_root() / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    suffix = "" if Path(args.out_root).parts[0] == "outputs" else "_sandbox"
    cache = derived / f"18_windows_rest{suffix}.f16"
    f03 = REPO_ROOT / args.in_root / "03_features_rest_logpsd" / "participants_features.tsv"
    people = pd.read_csv(f03, sep="\t", dtype={"participant_id": str})

    index, excl, chunks, chans, n_samp = [], [], [], None, None
    for k, p in enumerate(people.itertuples(index=False)):
        eeg_dir = l100 / f"{p.release}_L100_bdf" / p.participant_id / "eeg"
        try:
            raw = mne.io.read_raw_bdf(eeg_dir / f"{p.participant_id}_task-RestingState_eeg.bdf",
                                      preload=True, verbose=False)
        except Exception as e:  # noqa: BLE001
            excl.append((p.participant_id, f"BDF unreadable: {type(e).__name__}")); continue
        raw.pick("eeg")
        raw.set_eeg_reference("average", projection=False, verbose=False)
        use = list(raw.ch_names) if args.all_channels else cv["channels"]
        if any(c not in raw.ch_names for c in use):
            excl.append((p.participant_id, "channels missing")); continue
        raw.pick(use)
        chans = chans or use
        data, sfreq = raw.get_data(units="uV"), raw.info["sfreq"]
        n_samp = n_samp or int(round(dp["window_s"] * sfreq))
        ev = read_events(eeg_dir / f"{p.participant_id}_task-RestingState_events.tsv")
        wins = []
        for cond_name, c in fc["conditions"].items():
            w_i = 0
            for a, b in rest_segments(ev, {cond_name: c}, fc["skip_after_instruction_s"], data.shape[1] / sfreq):
                start, stop = int(round(a * sfreq)), int(round(b * sfreq))
                for s0 in range(start, stop - n_samp + 1, n_samp):
                    wins.append(data[:, s0:s0 + n_samp])
                    index.append({"participant_id": p.participant_id, "condition": cond_name, "window": w_i})
                    w_i += 1
        if not wins:
            excl.append((p.participant_id, "no complete window")); continue
        x = np.clip(np.stack(wins) / dp["scale_uv"], -dp["clip"], dp["clip"]).astype(np.float16)
        chunks.append(x)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1} participants processed, {len(index)} windows")

    n_rows = sum(c.shape[0] for c in chunks)
    mm = np.memmap(cache, mode="w+", dtype=np.float16, shape=(n_rows, len(chans), n_samp))
    pos = 0
    for c in chunks:
        mm[pos:pos + len(c)] = c
        pos += len(c)
    mm.flush()
    del mm
    shape = {"shape": [n_rows, len(chans), n_samp], "dtype": "float16", "channels": chans}
    cache.with_suffix(".json").write_text(json.dumps(shape, indent=2) + "\n", encoding="utf-8", newline="\n")
    idx = pd.DataFrame(index)
    idx.insert(0, "row", np.arange(len(idx)))
    idx.to_csv(out / "windows_index.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(excl, columns=["participant_id", "reason"]).to_csv(out / "exclusions.tsv", sep="\t",
                                                                     index=False, lineterminator="\n")
    write_manifest(out, __file__, args.out_root, inputs={"participants03_sha256": sha256_file(f03)},
                   extra={"cache_file": cache.relative_to(data_root()).as_posix(), "cache_sha256": sha256_file(cache),
                          "cache_shape": shape["shape"], "channels": chans,
                          "n_participants": int(idx["participant_id"].nunique()), "n_excluded": len(excl)})
    print(f"Wrote {out}: {n_rows} windows from {idx['participant_id'].nunique()} participants")


if __name__ == "__main__":
    main()
