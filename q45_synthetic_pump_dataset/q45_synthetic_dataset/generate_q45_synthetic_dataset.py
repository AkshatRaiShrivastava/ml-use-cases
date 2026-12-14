#!/usr/bin/env python3
"""
Synthetic multi-pump dataset generator for testing a streaming LSTM anomaly-detection pipeline.

IMPORTANT
---------
* Everything here is SYNTHETIC. The fault-to-sensor relationships in FAULT_PROFILES are
  invented, configurable assumptions. They are NOT validated Q45 physics and are NOT real
  field failure signatures. Validate against real sensor data and the Q45 documentation.
* Use this data to exercise replay / streaming / thresholding / false-alarm behaviour.
  Do not use it to claim real-world model accuracy.
* Model input = FEATURE_COLUMNS only (10 columns, fixed order). Every other column is
  identifiers or evaluation-only metadata and must never be fed to the model.

Usage
-----
  python generate_q45_synthetic_dataset.py                       # defaults: 20 pumps x 5000 readings
  python generate_q45_synthetic_dataset.py --n-pumps 30 --n-readings 8000 --seed 7 --out-dir out
  python generate_q45_synthetic_dataset.py --config my_overrides.json
  python generate_q45_synthetic_dataset.py --q45-source path/to/q45_simulation.py   # contract check
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:  # optional speed-up only
    from scipy.signal import lfilter
except Exception:  # pragma: no cover
    lfilter = None

# --------------------------------------------------------------------------------------
# Model contract (taken from the request; verify with --q45-source against the real file)
# --------------------------------------------------------------------------------------
FEATURE_COLUMNS = [
    "temperature_c",
    "x_rms_velocity", "y_rms_velocity", "z_rms_velocity",
    "x_hf_acceleration", "y_hf_acceleration", "z_hf_acceleration",
    "x_crest_factor", "y_crest_factor", "z_crest_factor",
]
ID_COLUMNS = ["timestamp", "pump_id", "reading_idx", "split"]
LABEL_COLUMNS = [  # evaluation-only metadata: NEVER model inputs
    "operating_mode", "simulated_fault_type", "simulated_fault_severity", "fault_phase",
    "is_fault", "is_benign_transient", "is_sensor_glitch", "glitch_type", "event_id",
]
ALL_COLUMNS = ID_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS
ROUND_DECIMALS = [2, 3, 3, 3, 4, 4, 4, 3, 3, 3]  # per feature column
GLITCH_GROUPS = {  # indices into FEATURE_COLUMNS
    "temperature": [0], "velocity_all": [1, 2, 3], "hf_all": [4, 5, 6],
    "axis_x": [1, 4, 7], "axis_y": [2, 5, 8], "axis_z": [3, 6, 9],
}

# --------------------------------------------------------------------------------------
# Default configuration (everything can be overridden via --config JSON or CLI flags)
# --------------------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "seed": 42,
    "n_pumps": 20,
    "n_readings": 5000,            # per pump
    "sample_interval_s": 60,       # one-minute readings by default
    "start_time": "2026-01-05 00:00:00",   # naive timestamps, UTC assumed
    "split_fractions": {"train": 0.60, "calibration": 0.15, "test": 0.25},
    "healthy_control_test_pumps": 1,       # test pumps that get NO fault episodes
    "fault_types": ["bearing_wear", "imbalance", "misalignment", "cavitation", "overheating", "looseness"],
    "episodes_per_fault_type": 3,          # across all fault-bearing test pumps
    # peak-severity bands cycled per episode of a type: subtle, moderate, severe
    "severity_bands": [[0.10, 0.25], [0.30, 0.55], [0.65, 1.00]],
    "label_min_severity": 0.05,            # is_fault=1 only while severity >= this
    "maintenance_recovery_prob": 0.7,      # else gradual recovery
    "onset_minutes": [90, 240],
    "persist_minutes": [120, 300],
    "maintenance_stop_minutes": [20, 45],
    "gradual_recovery_minutes": [40, 90],
    "shutdown_ramp_min": 5,
    "startup_ramp_min": 12,
    "min_healthy_before_min": 400,
    "min_gap_between_events_min": 250,
    "min_healthy_after_min": 300,
    "event_margin_min": 30,
    "random_stops_per_pump": 1.5,          # Poisson mean, at least 1 placed
    "random_stop_minutes": [30, 180],
    "transients_per_pump": 6,              # Poisson mean, at least 2 placed (healthy, benign)
    "glitches_per_pump_in_glitch_splits": 20,
    "glitch_splits": ["test"],             # train/calibration stay free of glitches by default
    "glitch_type_probs": {"spike": 0.5, "dropout": 0.25, "stuck": 0.25},
    "mode_thresholds": [0.665, 0.875],     # load -> running_low / running_normal / running_high
    "load_levels": [0.55, 0.78, 0.97],
    "pump_baseline": {                     # per-pump baselines are drawn from these (synthetic)
        "ambient_c_mean": 24.0, "ambient_c_sd": 2.0,
        "temp_rise_full_load_c": [30.0, 42.0],
        "thermal_tau_min": [18.0, 40.0],
        "rms_velocity_mm_s_x_full_load": 1.6, "rms_velocity_log_sd": 0.25,
        "hf_acceleration_g_x_full_load": 0.35, "hf_acceleration_log_sd": 0.30,
        "crest_factor_range": [3.0, 3.8],
    },
    # ---- SYNTHETIC ASSUMPTIONS, NOT VALIDATED Q45 PHYSICS ----
    # Effects at severity=1 and full load. Arrays are [x, y, z].
    # vel/hf:   channel *= 1 + gain * s_eff       crest: channel += crest_add * s_eff
    # temp_add_c: steady-state temperature target is raised by this much (thermal lag applies)
    # s_eff = severity * load**load_exponent * intermittency_gate * running_gate
    "fault_profiles": {
        "bearing_wear": {"temp_add_c": 6.0, "vel_gain": [0.30, 0.30, 0.10], "hf_gain": [2.5, 2.2, 0.8],
                         "crest_add": [1.8, 1.5, 0.5], "load_exponent": 0.5, "intermittency": 0.10,
                         "extra_noise_hf": 0.10, "extra_noise_vel": 0.0},
        "imbalance": {"temp_add_c": 1.0, "vel_gain": [1.6, 1.4, 0.15], "hf_gain": [0.10, 0.10, 0.0],
                      "crest_add": [-0.3, -0.3, 0.0], "load_exponent": 2.0, "intermittency": 0.0,
                      "extra_noise_hf": 0.0, "extra_noise_vel": 0.0},
        "misalignment": {"temp_add_c": 9.0, "vel_gain": [0.5, 0.5, 1.8], "hf_gain": [0.4, 0.4, 0.6],
                         "crest_add": [0.2, 0.2, 0.4], "load_exponent": 1.0, "intermittency": 0.0,
                         "extra_noise_hf": 0.0, "extra_noise_vel": 0.0},
        "cavitation": {"temp_add_c": 0.5, "vel_gain": [0.2, 0.2, 0.2], "hf_gain": [2.5, 2.5, 2.0],
                       "crest_add": [1.0, 1.0, 0.8], "load_exponent": 2.0, "intermittency": 0.5,
                       "extra_noise_hf": 0.25, "extra_noise_vel": 0.0},
        "overheating": {"temp_add_c": 28.0, "vel_gain": [0.10, 0.10, 0.05], "hf_gain": [0.3, 0.3, 0.2],
                        "crest_add": [0.0, 0.0, 0.0], "load_exponent": 1.0, "intermittency": 0.0,
                        "extra_noise_hf": 0.0, "extra_noise_vel": 0.0},
        "looseness": {"temp_add_c": 1.5, "vel_gain": [0.9, 0.9, 0.7], "hf_gain": [0.8, 0.8, 0.5],
                      "crest_add": [1.2, 1.2, 1.0], "load_exponent": 0.5, "intermittency": 0.3,
                      "extra_noise_hf": 0.0, "extra_noise_vel": 0.15},
    },
}


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smooth(x, k):
    if k <= 1:
        return x
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def ar1(n, tau_samples, sd, rng):
    """Stationary AR(1) with marginal std `sd` and correlation time `tau_samples`."""
    phi = math.exp(-1.0 / max(tau_samples, 1e-6))
    e = rng.normal(0.0, sd * math.sqrt(max(1.0 - phi * phi, 1e-12)), n)
    e[0] = rng.normal(0.0, sd)
    if lfilter is not None:
        return lfilter([1.0], [1.0, -phi], e)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def validate_config(cfg):
    if cfg["sample_interval_s"] <= 0:
        raise ValueError("sample_interval_s must be > 0")
    if cfg["n_pumps"] < 3:
        raise ValueError("need at least 3 pumps (train, calibration, test)")
    unknown = [f for f in cfg["fault_types"] if f not in cfg["fault_profiles"]]
    if unknown:
        raise ValueError(f"fault_types without a profile: {unknown}")
    fr = cfg["split_fractions"]
    if abs(sum(fr.values()) - 1.0) > 1e-6:
        raise ValueError("split_fractions must sum to 1")


# --------------------------------------------------------------------------------------
# Optional contract check against the real model source
# --------------------------------------------------------------------------------------
def check_model_source(path: str) -> bool:
    """Look for a list literal in `path` that contains the feature names; compare order."""
    text = Path(path).read_text(errors="ignore")
    found_any = False
    for m in re.finditer(r"\[[^\]]*\]", text, flags=re.S):
        names = re.findall(r"""["']([A-Za-z0-9_]+)["']""", m.group(0))
        hits = [x for x in names if x in FEATURE_COLUMNS]
        if len(hits) >= 5:
            found_any = True
            if names == FEATURE_COLUMNS:
                print(f"[contract] OK: exact feature list/order found in {path}")
                return True
            print(f"[contract] WARNING: a feature-like list in {path} differs from FEATURE_COLUMNS:\n"
                  f"  found   : {names}\n  expected: {FEATURE_COLUMNS}")
    if not found_any:
        missing = [c for c in FEATURE_COLUMNS if c not in text]
        print(f"[contract] WARNING: no feature list found in {path}; missing names: {missing or 'none'}")
    return False


# --------------------------------------------------------------------------------------
# Planning (splits, fault episodes, per-pump events)
# --------------------------------------------------------------------------------------
def assign_splits(cfg, rng):
    n = cfg["n_pumps"]
    ids = [f"PUMP_{i + 1:02d}" for i in range(n)]
    fr = cfg["split_fractions"]
    n_test = max(1, round(n * fr["test"]))
    n_cal = max(1, round(n * fr["calibration"]))
    n_train = n - n_test - n_cal
    if n_train < 1:
        raise ValueError("split fractions leave no train pumps")
    perm = rng.permutation(n)
    split_of = {}
    for k, i in enumerate(perm):
        split_of[ids[i]] = "train" if k < n_train else ("calibration" if k < n_train + n_cal else "test")
    test_ids = sorted(p for p, s in split_of.items() if s == "test")
    n_ctrl = min(cfg["healthy_control_test_pumps"], max(0, len(test_ids) - 1))
    control = set()
    if n_ctrl:
        control = {str(x) for x in rng.choice(test_ids, n_ctrl, replace=False)}
    return ids, split_of, control


def plan_faults(cfg, fault_pumps, n, rng, ms):
    """Assign episodes to fault pumps and place them with healthy gaps before/between/after."""
    bands = cfg["severity_bands"]
    eps = []
    for ft in cfg["fault_types"]:
        for j in range(cfg["episodes_per_fault_type"]):
            lo, hi = bands[j % len(bands)]
            eps.append({
                "fault_type": ft,
                "peak": round(float(rng.uniform(lo, hi)), 3),
                "shape": float(rng.choice([1.0, 1.5, 2.0])),
                "recovery": "maintenance" if rng.random() < cfg["maintenance_recovery_prob"] else "gradual",
            })
    if not eps:
        return {}
    if not fault_pumps:
        raise ValueError("fault episodes requested but there are no fault-bearing test pumps")
    order = rng.permutation(len(eps))
    eps = [eps[i] for i in order]
    by_pump = {p: [] for p in fault_pumps}
    for i, e in enumerate(eps):
        by_pump[fault_pumps[i % len(fault_pumps)]].append(e)

    rd, ru = ms(cfg["shutdown_ramp_min"]), ms(cfg["startup_ramp_min"])
    lead, between, after = (ms(cfg["min_healthy_before_min"]), ms(cfg["min_gap_between_events_min"]),
                            ms(cfg["min_healthy_after_min"]))
    plans = {}
    for pump, lst in by_pump.items():
        if not lst:
            continue
        for attempt in range(500):
            drawn = []
            for e in lst:
                d = dict(e)
                d["onset"] = ms(rng.uniform(*cfg["onset_minutes"]))
                d["persist"] = ms(rng.uniform(*cfg["persist_minutes"]))
                if d["recovery"] == "maintenance":
                    d["stop_len"] = ms(rng.uniform(*cfg["maintenance_stop_minutes"]))
                    d["tail"] = rd + d["stop_len"] + ru
                else:
                    d["rec_len"] = ms(rng.uniform(*cfg["gradual_recovery_minutes"]))
                    d["tail"] = d["rec_len"]
                d["span"] = d["onset"] + d["persist"] + d["tail"]
                drawn.append(d)
            required = lead + sum(d["span"] for d in drawn) + (len(drawn) - 1) * between + after
            if required <= n:
                break
        else:
            raise ValueError(f"cannot fit {len(lst)} fault episodes into {n} readings for {pump}; "
                             f"increase n_readings, reduce episodes_per_fault_type, or add test pumps")
        slack = n - required
        extra = (rng.dirichlet(np.ones(len(drawn) + 1)) * slack).astype(int)
        cursor = lead + int(extra[0])
        for i, d in enumerate(drawn):
            d["start"] = cursor
            d["o1"] = d["start"] + d["onset"]
            d["p1"] = d["o1"] + d["persist"]
            d["end"] = d["start"] + d["span"]          # exclusive
            cursor = d["end"] + between + int(extra[i + 1])
        plans[pump] = drawn
    return plans


def _free(occ, lo, hi):
    lo, hi = max(0, lo), min(len(occ), hi)
    return not occ[lo:hi].any()


def _place(rng, occ, length, margin, tries=80):
    n = len(occ)
    hi = n - length - margin
    if hi <= margin:
        return None
    for _ in range(tries):
        s = int(rng.integers(margin, hi))
        if _free(occ, s - margin, s + length + margin):
            occ[max(0, s - margin):min(n, s + length + margin)] = True
            return s
    return None


# --------------------------------------------------------------------------------------
# Per-pump simulation
# --------------------------------------------------------------------------------------
def sample_pump_params(cfg, rng):
    b = cfg["pump_baseline"]
    lv = np.array(cfg["load_levels"]) + rng.normal(0, 0.02, 3)
    return {
        "amb_mean": b["ambient_c_mean"] + rng.normal(0, b["ambient_c_sd"]),
        "amb_amp": rng.uniform(1.5, 4.0), "amb_phase": rng.uniform(0, 2 * math.pi),
        "temp_rise": rng.uniform(*b["temp_rise_full_load_c"]),
        "tau_th": rng.uniform(*b["thermal_tau_min"]),
        "v0": b["rms_velocity_mm_s_x_full_load"] * math.exp(rng.normal(0, b["rms_velocity_log_sd"]))
              * np.array([1.0, rng.uniform(0.7, 1.0), rng.uniform(0.4, 0.7)]),
        "h0": b["hf_acceleration_g_x_full_load"] * math.exp(rng.normal(0, b["hf_acceleration_log_sd"]))
              * np.array([1.0, rng.uniform(0.8, 1.1), rng.uniform(0.6, 0.9)]),
        "cf0": rng.uniform(*b["crest_factor_range"]) + rng.normal(0, 0.1, 3),
        "load_levels": np.clip(lv, 0.4, 1.0),
        "noise_v": rng.uniform(0.03, 0.06), "noise_h": rng.uniform(0.05, 0.10),
        "noise_cf": rng.uniform(0.08, 0.16), "noise_t": rng.uniform(0.10, 0.25),
        "common_v": rng.uniform(0.03, 0.06),
    }


def build_load(n, P, rng, ms):
    levels = P["load_levels"]
    trans = np.array([[0.0, 0.7, 0.3], [0.35, 0.0, 0.65], [0.3, 0.7, 0.0]])
    L = np.empty(n)
    i, cur = 0, int(rng.choice(3, p=[0.2, 0.55, 0.25]))
    while i < n:
        dwell = ms(rng.uniform(120, 600))
        L[i:i + dwell] = levels[cur]
        i += dwell
        cur = int(rng.choice(3, p=trans[cur]))
    L = smooth(L, ms(12)) + ar1(n, ms(300), 0.015, rng)
    return np.clip(L, 0.35, 1.05)


def build_activity(n, stops, rd, ru, ms):
    """a(t) in [0,1] plus state codes: 0 running, 1 shutdown, 2 stopped, 3 startup; and startup overshoot."""
    a = np.ones(n)
    state = np.zeros(n, dtype=np.int8)
    ov = np.zeros(n)
    for st in stops:
        s0 = st["start"]
        r0 = min(n, s0 + rd)
        r1 = min(n, r0 + st["stop_len"])
        r2 = min(n, r1 + ru)
        if r0 > s0:
            x = (np.arange(r0 - s0) + 1) / (r0 - s0)
            a[s0:r0] = 1 - smoothstep(x)
            state[s0:r0] = 1
        a[r0:r1] = 0.0
        state[r0:r1] = 2
        if r2 > r1:
            x = (np.arange(r2 - r1) + 1) / (r2 - r1)
            a[r1:r2] = smoothstep(x)
            state[r1:r2] = 3
            ov[r1:r2] = np.exp(-np.arange(r2 - r1) / ms(5))
    return a, state, ov


def gate_series(n, q, rng, ms):
    if q <= 0:
        return np.ones(n)
    u = (ar1(n, ms(25), 1.0, rng) > 0).astype(float)
    return 1.0 - q * smooth(u, ms(4))


def simulate_pump(cfg, pid, split, episodes, rng, ms, is_control):
    n = cfg["n_readings"]
    dt_min = cfg["sample_interval_s"] / 60.0
    pshort = "P" + pid.split("_")[1]
    rd, ru = ms(cfg["shutdown_ramp_min"]), ms(cfg["startup_ramp_min"])
    thr = cfg["label_min_severity"]
    P = sample_pump_params(cfg, rng)

    # ---------------- event planning ----------------
    occ = np.zeros(n, dtype=bool)
    edge = ms(30)
    occ[:edge] = True
    occ[n - edge:] = True
    margin = ms(cfg["event_margin_min"])
    stops = []
    for j, ep in enumerate(episodes):
        ep["event_id"] = f"{pshort}_F{j + 1:02d}_{ep['fault_type']}"
        occ[max(0, ep["start"] - margin):min(n, ep["end"] + margin)] = True
        if ep["recovery"] == "maintenance":
            stops.append({"start": ep["p1"], "stop_len": ep["stop_len"], "kind": "maintenance"})
    for _ in range(max(1, int(rng.poisson(cfg["random_stops_per_pump"])))):
        stop_len = ms(rng.uniform(*cfg["random_stop_minutes"]))
        total = rd + stop_len + ru
        s = _place(rng, occ, total, margin)
        if s is not None:
            stops.append({"start": s, "stop_len": stop_len, "kind": "scheduled"})
    transients = []
    for j in range(max(2, int(rng.poisson(cfg["transients_per_pump"])))):
        dur = ms(rng.uniform(5, 15))
        s = _place(rng, occ, dur, ms(20))
        if s is None:
            continue
        k = int(rng.integers(1, 4))
        axes = rng.choice(3, k, replace=False)
        vg, hg, ca = np.zeros(3), np.zeros(3), np.zeros(3)
        vg[axes] = rng.uniform(0.3, 1.2, k)
        if rng.random() < 0.5:
            hg[axes] = rng.uniform(0.2, 0.8, k)
        ca[axes] = rng.uniform(0.2, 0.7, k)
        transients.append({"event_id": f"{pshort}_T{len(transients) + 1:02d}", "start": s, "dur": dur,
                           "tau": dur / 3.0, "vel_gain": vg, "hf_gain": hg, "crest_add": ca,
                           "dT": float(rng.uniform(0.3, 2.0))})
    glitches = []
    if split in cfg["glitch_splits"]:
        gt = list(cfg["glitch_type_probs"].keys())
        gp = np.array(list(cfg["glitch_type_probs"].values()), dtype=float)
        gp = gp / gp.sum()
        for _ in range(cfg["glitches_per_pump_in_glitch_splits"]):
            kind = str(rng.choice(gt, p=gp))
            if kind == "spike":
                length, cols = 1, [int(rng.integers(0, 10))]
            elif kind == "dropout":
                length = int(rng.integers(1, 4))
                cols = GLITCH_GROUPS[str(rng.choice(list(GLITCH_GROUPS)))]
            else:
                length, cols = int(rng.integers(6, 21)), [int(rng.integers(0, 10))]
            s = _place(rng, occ, length, 5)
            if s is None:
                continue
            glitches.append({"event_id": f"{pshort}_G{len(glitches) + 1:02d}", "kind": kind, "start": s,
                             "len": length, "cols": cols, "mult": float(rng.uniform(4, 10)),
                             "add_c": float(rng.uniform(15, 40))})

    # ---------------- operating schedule ----------------
    L = build_load(n, P, rng, ms)
    a, state, ov = build_activity(n, stops, rd, ru, ms)
    lo_t, hi_t = cfg["mode_thresholds"]
    mode = np.where(L < lo_t, "running_low", np.where(L < hi_t, "running_normal", "running_high")).astype(object)
    mode[state == 1] = "shutdown"
    mode[state == 2] = "stopped"
    mode[state == 3] = "startup"
    run = np.clip((a - 0.3) / 0.7, 0, 1)

    # ---------------- fault severity series ----------------
    sev_by_type = {}
    phase = np.full(n, "none", dtype=object)
    ftype = np.full(n, "none", dtype=object)
    sev_label = np.zeros(n)
    event_id = np.full(n, "none", dtype=object)
    fault_events = []
    for ep in episodes:
        s = np.zeros(n)
        o0, o1, p1 = ep["start"], ep["o1"], ep["p1"]
        x = (np.arange(o1 - o0) + 1) / (o1 - o0)
        s[o0:o1] = ep["peak"] * x ** ep["shape"]
        slow = ar1(p1 - o1, ms(120), 0.05, rng)
        s[o1:p1] = np.clip(ep["peak"] * (1 + slow), 0, 1)
        if ep["recovery"] == "gradual":
            r = ep["rec_len"]
            xr = (np.arange(r) + 1) / r
            s[p1:p1 + r] = s[p1 - 1] * (1 - smoothstep(xr))
        sev_by_type[ep["fault_type"]] = sev_by_type.get(ep["fault_type"], np.zeros(n)) + s
        labeled = s >= thr
        for name, lo, hi in (("onset", o0, o1), ("persist", o1, p1),
                             ("recovery", p1, ep["end"] if ep["recovery"] == "gradual" else p1)):
            m = np.zeros(n, dtype=bool)
            m[lo:hi] = True
            m &= labeled
            phase[m] = name
            ftype[m] = ep["fault_type"]
            sev_label[m] = s[m]
        if ep["recovery"] == "maintenance":
            phase[p1:ep["end"]] = "maintenance"
        event_id[ep["start"]:ep["end"]] = ep["event_id"]
        idx = np.where(labeled & (ftype == ep["fault_type"]) & (event_id == ep["event_id"]))[0]
        fault_events.append({
            "event_id": ep["event_id"], "event_type": "fault", "subtype": ep["fault_type"],
            "start_idx": int(idx.min()), "end_idx": int(idx.max()), "peak_severity": ep["peak"],
            "details": {"planned_start_idx": ep["start"], "planned_end_idx_exclusive": ep["end"],
                        "onset_end_idx": ep["o1"], "persist_end_idx": ep["p1"], "onset_shape_exponent": ep["shape"],
                        "recovery": ep["recovery"]},
        })

    # ---------------- healthy signals ----------------
    dv = a * (0.35 + 0.65 * L)
    dh = a * (0.2 + 0.8 * L) ** 1.5
    common = ar1(n, ms(90), 1.0, rng)
    vel, hf, cf = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3))
    for k in range(3):
        vel[:, k] = (P["v0"][k] * dv * (1 + 0.35 * ov) *
                     np.exp(P["common_v"] * common + ar1(n, ms(40), 0.02, rng) + rng.normal(0, P["noise_v"], n)))
        hf[:, k] = (P["h0"][k] * dh * (1 + 0.6 * ov) *
                    np.exp(0.7 * P["common_v"] * common + ar1(n, ms(40), 0.03, rng) + rng.normal(0, P["noise_h"], n)))
        cf[:, k] = (P["cf0"][k] + 0.25 * (0.78 - L) + ar1(n, ms(60), 0.06, rng)
                    + rng.normal(0, 1, n) * P["noise_cf"] * (1 + 2.5 * (1 - np.clip(a, 0, 1))))
    vel += 0.02 * (1 + 0.3 * np.abs(rng.normal(size=(n, 3))))   # sensor noise floor
    hf += 0.01 * (1 + 0.3 * np.abs(rng.normal(size=(n, 3))))

    # ---------------- fault effects (SYNTHETIC ASSUMPTIONS) ----------------
    heat = np.zeros(n)
    for ft, sev in sev_by_type.items():
        prof = cfg["fault_profiles"][ft]
        s_eff = sev * (np.clip(L, 0.01, None) ** prof["load_exponent"]) * run
        sg = s_eff * gate_series(n, prof["intermittency"], rng, ms)
        vel *= 1 + np.array(prof["vel_gain"])[None, :] * sg[:, None]
        hf *= 1 + np.array(prof["hf_gain"])[None, :] * sg[:, None]
        cf += np.array(prof["crest_add"])[None, :] * sg[:, None]
        if prof["extra_noise_hf"] > 0:
            hf *= np.exp(prof["extra_noise_hf"] * sg[:, None] * rng.normal(size=(n, 3)))
        if prof["extra_noise_vel"] > 0:
            vel *= np.exp(prof["extra_noise_vel"] * sg[:, None] * rng.normal(size=(n, 3)))
        heat += prof["temp_add_c"] * s_eff

    # ---------------- temperature (first-order thermal model) ----------------
    tmin = np.arange(n) * dt_min
    amb = (P["amb_mean"] + P["amb_amp"] * np.sin(2 * math.pi * tmin / 1440 + P["amb_phase"])
           + ar1(n, ms(300), 0.3, rng))
    target = amb + P["temp_rise"] * (0.3 + 0.7 * L) * a + heat
    alpha = 1 - math.exp(-dt_min / P["tau_th"])
    T = np.empty(n)
    T[0] = target[0]
    for i in range(1, n):
        T[i] = T[i - 1] + alpha * (target[i] - T[i - 1])
    T += rng.normal(0, P["noise_t"], n) + ar1(n, ms(20), 0.08, rng)

    # ---------------- benign transients ----------------
    is_trans = np.zeros(n, dtype=bool)
    trans_events = []
    for t in transients:
        sl = slice(t["start"], t["start"] + t["dur"])
        k = np.arange(t["dur"])
        shape = np.exp(-k / t["tau"])
        vel[sl] *= 1 + t["vel_gain"][None, :] * shape[:, None]
        hf[sl] *= 1 + t["hf_gain"][None, :] * shape[:, None]
        cf[sl] += t["crest_add"][None, :] * shape[:, None]
        T[sl] += t["dT"] * shape * (1 - np.exp(-(k + 1) / 3.0))
        is_trans[sl] = True
        event_id[sl] = t["event_id"]
        trans_events.append({
            "event_id": t["event_id"], "event_type": "benign_transient", "subtype": "load_or_process_bump",
            "start_idx": t["start"], "end_idx": t["start"] + t["dur"] - 1, "peak_severity": np.nan,
            "details": {"velocity_gain": t["vel_gain"].round(3).tolist(), "hf_gain": t["hf_gain"].round(3).tolist(),
                        "delta_temp_c": round(t["dT"], 3)}})

    # ---------------- assemble features in the EXACT model order ----------------
    vel = np.clip(vel, 0.0, None)
    hf = np.clip(hf, 0.0, None)
    cf = np.clip(cf, 1.0, None)
    X = np.column_stack([T, vel, hf, cf])
    assert X.shape[1] == len(FEATURE_COLUMNS)

    # ---------------- sensor glitches (applied last; labels kept separately) ----------------
    is_gl = np.zeros(n, dtype=bool)
    gl_type = np.full(n, "none", dtype=object)
    gl_events = []
    for g in glitches:
        s, e = g["start"], g["start"] + g["len"]
        if g["kind"] == "spike":
            c = g["cols"][0]
            X[s, c] = X[s, c] + g["add_c"] if c == 0 else X[s, c] * g["mult"]
        elif g["kind"] == "dropout":
            X[s:e, g["cols"]] = 0.0
        else:  # stuck
            c = g["cols"][0]
            X[s:e, c] = X[s - 1, c]
        is_gl[s:e] = True
        gl_type[s:e] = g["kind"]
        event_id[s:e] = g["event_id"]
        gl_events.append({"event_id": g["event_id"], "event_type": "sensor_glitch", "subtype": g["kind"],
                          "start_idx": s, "end_idx": e - 1, "peak_severity": np.nan,
                          "details": {"channels": [FEATURE_COLUMNS[c] for c in g["cols"]]}})
    for c, d in enumerate(ROUND_DECIMALS):
        X[:, c] = np.round(X[:, c], d)

    # ---------------- frame ----------------
    ts = pd.date_range(cfg["start_time"], periods=n, freq=f"{cfg['sample_interval_s']}s")
    df = pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "pump_id": pid,
                       "reading_idx": np.arange(n), "split": split})
    for c, name in enumerate(FEATURE_COLUMNS):
        df[name] = X[:, c]
    df["operating_mode"] = mode
    df["simulated_fault_type"] = ftype
    df["simulated_fault_severity"] = np.round(sev_label, 4)
    df["fault_phase"] = phase
    df["is_fault"] = (ftype != "none").astype(int)
    df["is_benign_transient"] = is_trans.astype(int)
    df["is_sensor_glitch"] = is_gl.astype(int)
    df["glitch_type"] = gl_type
    df["event_id"] = event_id
    df = df[ALL_COLUMNS]

    cat = []
    for ev in fault_events + trans_events + gl_events:
        ev["pump_id"], ev["split"] = pid, split
        ev["start_time"] = ts[ev["start_idx"]].strftime("%Y-%m-%d %H:%M:%S")
        ev["end_time"] = ts[ev["end_idx"]].strftime("%Y-%m-%d %H:%M:%S")
        ev["details"] = json.dumps(ev["details"])
        cat.append(ev)
    for st in stops:
        cat.append({"event_id": f"{pshort}_S{len(cat):02d}", "event_type": "operating_stop", "subtype": st["kind"],
                    "start_idx": st["start"], "end_idx": min(n - 1, st["start"] + rd + st["stop_len"] + ru - 1),
                    "peak_severity": np.nan, "pump_id": pid, "split": split,
                    "start_time": ts[st["start"]].strftime("%Y-%m-%d %H:%M:%S"),
                    "end_time": ts[min(n - 1, st["start"] + rd + st["stop_len"] + ru - 1)].strftime("%Y-%m-%d %H:%M:%S"),
                    "details": json.dumps({"shutdown_ramp_samples": rd, "stopped_samples": st["stop_len"],
                                           "startup_ramp_samples": ru})})
    return df, cat


# --------------------------------------------------------------------------------------
# Orchestration / output
# --------------------------------------------------------------------------------------
def generate(cfg):
    validate_config(cfg)
    n = cfg["n_readings"]
    spm = 60.0 / cfg["sample_interval_s"]

    def ms(minutes):
        return max(1, int(round(minutes * spm)))

    ss = np.random.SeedSequence(cfg["seed"])
    plan_ss, pump_ss = ss.spawn(2)
    plan_rng = np.random.default_rng(plan_ss)
    pump_rngs = [np.random.default_rng(s) for s in pump_ss.spawn(cfg["n_pumps"])]

    ids, split_of, control = assign_splits(cfg, plan_rng)
    fault_pumps = [p for p in ids if split_of[p] == "test" and p not in control]
    fault_plan = plan_faults(cfg, fault_pumps, n, plan_rng, ms)

    frames, catalog = [], []
    for i, pid in enumerate(ids):
        df, cat = simulate_pump(cfg, pid, split_of[pid], fault_plan.get(pid, []), pump_rngs[i], ms, pid in control)
        frames.append(df)
        catalog.extend(cat)
    combined = pd.concat(frames, ignore_index=True)
    catalog = pd.DataFrame(catalog)
    cols = ["event_id", "pump_id", "split", "event_type", "subtype", "start_idx", "end_idx", "start_time",
            "end_time", "peak_severity", "details"]
    catalog = catalog[cols].sort_values(["pump_id", "start_idx"]).reset_index(drop=True)
    manifest = {
        "pumps": {p: {"split": split_of[p],
                      "role": ("healthy_control" if p in control else
                               "fault_episodes" if split_of[p] == "test" else "healthy_only")} for p in ids},
    }
    return combined, catalog, manifest


def write_outputs(cfg, combined, catalog, manifest, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"all": "synthetic_pumps_all.csv"}
    combined.to_csv(out_dir / names["all"], index=False)
    for sp in ("train", "calibration", "test"):
        combined[combined["split"] == sp].to_csv(out_dir / f"synthetic_pumps_{sp}.csv", index=False)
    catalog.to_csv(out_dir / "event_catalog.csv", index=False)
    manifest["feature_columns_model_input"] = FEATURE_COLUMNS
    manifest["evaluation_only_columns"] = LABEL_COLUMNS
    manifest["identifier_columns"] = ID_COLUMNS
    manifest["dataset_sha256"] = hashlib.sha256((out_dir / names["all"]).read_bytes()).hexdigest()
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "generation_config.json").write_text(json.dumps(cfg, indent=2))


def build_config(args):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config:
        deep_update(cfg, json.loads(Path(args.config).read_text()))
    for key, val in (("seed", args.seed), ("n_pumps", args.n_pumps), ("n_readings", args.n_readings),
                     ("sample_interval_s", args.sample_interval_s), ("start_time", args.start_time),
                     ("episodes_per_fault_type", args.episodes_per_fault_type),
                     ("glitches_per_pump_in_glitch_splits", args.glitches_per_pump)):
        if val is not None:
            cfg[key] = val
    if args.fault_types:
        cfg["fault_types"] = [s.strip() for s in args.fault_types.split(",") if s.strip()]
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "output"))
    ap.add_argument("--config", help="JSON file whose keys override DEFAULT_CONFIG (deep-merged)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n-pumps", type=int)
    ap.add_argument("--n-readings", type=int, help="readings per pump")
    ap.add_argument("--sample-interval-s", type=float, help="seconds between readings (default 60)")
    ap.add_argument("--start-time")
    ap.add_argument("--fault-types", help="comma list, subset of the keys in fault_profiles")
    ap.add_argument("--episodes-per-fault-type", type=int)
    ap.add_argument("--glitches-per-pump", type=int, help="sensor glitches per pump in glitch_splits")
    ap.add_argument("--q45-source", help="path to q45_simulation.py: check the feature list/order matches")
    ap.add_argument("--skip-report", action="store_true", help="skip validation report and plots")
    args = ap.parse_args(argv)

    if args.q45_source:
        check_model_source(args.q45_source)
    cfg = build_config(args)
    out_dir = Path(args.out_dir)
    combined, catalog, manifest = generate(cfg)
    write_outputs(cfg, combined, catalog, manifest, out_dir)
    print(f"wrote {len(combined):,} rows for {cfg['n_pumps']} pumps to {out_dir}")
    if not args.skip_report:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import validate_and_plot
        ok = validate_and_plot.run(out_dir)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
