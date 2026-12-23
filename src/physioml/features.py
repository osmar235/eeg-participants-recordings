"""Shared EEG feature helpers for scripts 05 onwards (same choices as script 03, D026)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def read_events(path) -> pd.DataFrame:
    ev = pd.read_csv(path, sep="\t", keep_default_na=False)
    ev["onset"] = pd.to_numeric(ev["onset"], errors="coerce")
    return ev.dropna(subset=["onset"]).sort_values("onset").reset_index(drop=True)


def rest_segments(ev: pd.DataFrame, conditions: dict, skip: float, t_end: float):
    """Eyes open and eyes closed segments (as script 03), pooled into one list."""
    out = []
    for c in conditions.values():
        for i, row in ev[ev["value"] == c["event"]].iterrows():
            nxt = ev["onset"].iloc[i + 1] if i + 1 < len(ev) else t_end
            start, stop = row["onset"] + skip, min(row["onset"] + c["nominal_s"], nxt, t_end)
            if stop > start:
                out.append((start, stop))
    return sorted(out)


def movie_segment(ev: pd.DataFrame, start_event: str, stop_event: str, t_end: float):
    """From the first start event to the first stop event after it (or the end of the recording)."""
    st = ev.loc[ev["value"] == start_event, "onset"]
    if st.empty:
        return []
    start = float(st.iloc[0])
    sp = ev.loc[(ev["value"] == stop_event) & (ev["onset"] > start), "onset"]
    stop = min(float(sp.iloc[0]) if not sp.empty else t_end, t_end)
    return [(start, stop)] if stop > start else []


def log_psd(data, sfreq, segs, fc):
    """log10 of the median Welch PSD over all 2 s windows of all segments (channels x freqs)."""
    import mne
    n_win = int(round(fc["welch_window_s"] * sfreq))
    psds, freqs = [], None
    for start, stop in segs:
        a, b = int(round(start * sfreq)), int(round(stop * sfreq))
        if b - a < n_win:
            continue
        p, freqs = mne.time_frequency.psd_array_welch(
            data[:, a:b], sfreq, fmin=fc["fmin"], fmax=fc["fmax"], n_fft=n_win, n_per_seg=n_win,
            n_overlap=int(n_win * fc["welch_overlap"]), average=None, verbose=False)
        psds.append(p)
    if not psds:
        return None, None
    allwin = np.concatenate(psds, axis=2)
    agg = np.median(allwin, axis=2) if fc["welch_average"] == "median" else allwin.mean(axis=2)
    return np.log10(agg + fc["log_floor"]).astype(np.float32), freqs


def block_segments(ev: pd.DataFrame, block_start: str, own_events, end_pad: float, neutral_events, t_end: float):
    """Task period of an active task (D061): one segment per block, from the block start marker
    (regular expression) to the last event of the task inside the block plus end_pad seconds. A block
    ends at the next block start, at the first event that belongs to neither the task nor the neutral
    list (the recording has run on into another task), or at the end of the recording."""
    import re
    pat = re.compile(block_start)
    vals = ev["value"].astype(str).tolist()
    ons = ev["onset"].to_numpy(float)
    starts = [i for i, v in enumerate(vals) if pat.match(v)]
    own, neutral = set(own_events), set(neutral_events)
    out = []
    for j, i0 in enumerate(starts):
        i_end = starts[j + 1] if j + 1 < len(starts) else len(vals)
        limit, last_own = (ons[i_end] if i_end < len(vals) else t_end), None
        for i in range(i0 + 1, i_end):
            v = vals[i]
            if v in own:
                last_own = ons[i]
            elif v not in neutral:
                limit = ons[i]
                break
        if last_own is None:
            continue
        start, stop = ons[i0], min(last_own + end_pad, limit, t_end)
        if stop > start:
            out.append((float(start), float(stop)))
    return out
