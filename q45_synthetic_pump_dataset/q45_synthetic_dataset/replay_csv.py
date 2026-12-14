#!/usr/bin/env python3
"""
Optional CSV replay helper for the synthetic pump dataset. Standalone: it does not touch the
existing simulator, model, training code or dashboard.

Rules it enforces
-----------------
* Only FEATURE_COLUMNS (exact order) are returned as model input.
* Windows are built PER PUMP in chronological order, so a window never mixes pumps.
* Labels/metadata come back separately and are for evaluation only.

Examples
--------
    python replay_csv.py --csv output/synthetic_pumps_test.csv --window 20
    python replay_csv.py --csv output/synthetic_pumps_test.csv --window 20 --interleave   # live-style stream

In code:
  buf = PumpWindowBuffer(window=30)
  for row in iter_stream(df, interleave=True):         # one reading at a time, timestamp order
      w = buf.push(row["pump_id"], row["features"])    # (window, 10) float32 array once warmed up
      if w is not None:
          score = my_model(w)                           # evaluation labels: row["meta"]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_q45_synthetic_dataset import FEATURE_COLUMNS, LABEL_COLUMNS  # single source of truth


def load(csv_path, split=None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing model feature columns: {missing}")
    if split is not None:
        df = df[df["split"] == split]
    return df.sort_values(["pump_id", "reading_idx"], kind="stable").reset_index(drop=True)


def iter_stream(df: pd.DataFrame, interleave: bool = True):
    """Yield one reading at a time. interleave=True mimics a live feed (all pumps, by timestamp)."""
    order = ["timestamp", "pump_id"] if interleave else ["pump_id", "reading_idx"]
    d = df.sort_values(order, kind="stable")
    feats = d[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    meta = d[["pump_id", "timestamp", "reading_idx"] + LABEL_COLUMNS].to_dict("records")
    for f, m in zip(feats, meta):
        yield {"pump_id": m["pump_id"], "timestamp": m["timestamp"], "features": f, "meta": m}


class PumpWindowBuffer:
    """One rolling window per pump_id; windows never contain readings from two pumps."""

    def __init__(self, window: int):
        self.window = window
        self._buf = defaultdict(lambda: deque(maxlen=window))

    def push(self, pump_id, features):
        b = self._buf[pump_id]
        b.append(np.asarray(features, dtype=np.float32))
        return np.stack(b) if len(b) == self.window else None

    def reset(self, pump_id=None):
        """Clear history (e.g. after a long gap). None clears every pump."""
        if pump_id is None:
            self._buf.clear()
        else:
            self._buf.pop(pump_id, None)


def iter_windows(df: pd.DataFrame, window: int, stride: int = 1):
    """Offline batch windows: (pump_id, X[window,10], meta of the LAST row in the window)."""
    for pump_id, g in df.groupby("pump_id", sort=True):
        g = g.sort_values("reading_idx")
        X = g[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        meta = g[["pump_id", "timestamp", "reading_idx"] + LABEL_COLUMNS].to_dict("records")
        for end in range(window, len(g) + 1, stride):
            yield pump_id, X[end - window:end], meta[end - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", choices=["train", "calibration", "test"])
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--interleave", action="store_true", help="stream pumps interleaved by timestamp")
    args = ap.parse_args()
    df = load(args.csv, args.split)
    buf, n_win, n_fault_win = PumpWindowBuffer(args.window), 0, 0
    last_idx = {}
    for row in iter_stream(df, interleave=args.interleave):
        w = buf.push(row["pump_id"], row["features"])
        prev = last_idx.get(row["pump_id"])
        assert prev is None or row["meta"]["reading_idx"] == prev + 1, "gap/out-of-order reading within a pump"
        last_idx[row["pump_id"]] = row["meta"]["reading_idx"]
        if w is not None:
            n_win += 1
            n_fault_win += int(row["meta"]["is_fault"])
    print(f"streamed {len(df):,} readings from {df['pump_id'].nunique()} pumps -> {n_win:,} windows "
          f"(window={args.window}); {n_fault_win:,} windows end on a fault reading")


if __name__ == "__main__":
    main()
