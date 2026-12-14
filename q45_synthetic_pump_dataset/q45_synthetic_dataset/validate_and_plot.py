#!/usr/bin/env python3
"""
Validate a generated synthetic pump dataset and write validation_report.md,
validation_summary.json and plots/*.png into the dataset directory.

  python validate_and_plot.py output/
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_q45_synthetic_dataset as gen
import replay_csv
from generate_q45_synthetic_dataset import ALL_COLUMNS, FEATURE_COLUMNS, ID_COLUMNS, LABEL_COLUMNS

FAULT_COLORS = {"bearing_wear": "#E69F00", "imbalance": "#56B4E9", "misalignment": "#009E73",
                "cavitation": "#0072B2", "overheating": "#D55E00", "looseness": "#CC79A7"}
MODE_COLORS = {"running_low": "#c6dbef", "running_normal": "#6baed6", "running_high": "#08519c",
               "stopped": "#bdbdbd", "startup": "#fdae6b", "shutdown": "#e6550d"}
VEL, HF, CF = FEATURE_COLUMNS[1:4], FEATURE_COLUMNS[4:7], FEATURE_COLUMNS[7:10]
AXIS_COLORS = ["#1b9e77", "#7570b3", "#e7298a"]


# ======================================================================================
# Checks
# ======================================================================================
def signature_z(df):
    """Per-feature z of fault readings vs the same pump's healthy readings in the same mode."""
    d = df[(df.is_sensor_glitch == 0) & df.operating_mode.str.startswith("running")].copy()
    for c in VEL + HF:
        d[c] = np.log(d[c].clip(lower=1e-3))
    healthy = d[(d.is_fault == 0) & (d.event_id == "none")]
    st = healthy.groupby(["pump_id", "operating_mode"])[FEATURE_COLUMNS].agg(["mean", "std"])
    mu = st.xs("mean", axis=1, level=1).add_suffix("__mu")
    sd = st.xs("std", axis=1, level=1).add_suffix("__sd")
    f = d[(d.is_fault == 1) & (d.fault_phase == "persist")].join(mu, on=["pump_id", "operating_mode"]) \
                                                            .join(sd, on=["pump_id", "operating_mode"])
    for c in FEATURE_COLUMNS:
        f[c + "__z"] = (f[c] - f[c + "__mu"]) / f[c + "__sd"]
    return f


def run_checks(out_dir, cfg):
    names = {"all": "synthetic_pumps_all.csv", "train": "synthetic_pumps_train.csv",
             "calibration": "synthetic_pumps_calibration.csv", "test": "synthetic_pumps_test.csv"}
    allf = pd.read_csv(out_dir / names["all"])
    parts = {k: pd.read_csv(out_dir / v) for k, v in names.items() if k != "all"}
    cat = pd.read_csv(out_dir / "event_catalog.csv")
    interval = cfg["sample_interval_s"]
    spm = 60.0 / interval
    ms = lambda m: max(1, int(round(m * spm)))
    checks = []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    # 1 schema / feature order
    chk("columns match schema (all files)", all(list(d.columns) == ALL_COLUMNS for d in [allf, *parts.values()]))
    chk("model feature columns are exactly the 10 expected, in order",
        list(allf.columns[len(ID_COLUMNS):len(ID_COLUMNS) + 10]) == FEATURE_COLUMNS, ", ".join(FEATURE_COLUMNS))
    # 2 finite
    feat = allf[FEATURE_COLUMNS].to_numpy(dtype=float)
    chk("features finite numeric (no NaN/inf)", np.isfinite(feat).all() and not allf.isna().any().any())
    # 3 chronology
    bad = []
    ts = pd.to_datetime(allf.timestamp)
    for pid, g in allf.groupby("pump_id", sort=False):
        t = pd.to_datetime(g.timestamp)
        if not ((t.diff().dropna().dt.total_seconds() == interval).all()
                and (g.reading_idx.to_numpy() == np.arange(len(g))).all()):
            bad.append(pid)
    runs = (allf.pump_id != allf.pump_id.shift()).sum()
    chk("per-pump chronological, constant interval, contiguous rows", not bad and runs == allf.pump_id.nunique(),
        f"bad pumps: {bad}" if bad else f"interval={interval}s, {allf.pump_id.nunique()} pumps")
    chk("readings per pump == config", (allf.groupby("pump_id").size() == cfg["n_readings"]).all(),
        f"{cfg['n_readings']} per pump")
    # 5 splits
    sets = {k: set(d.pump_id) for k, d in parts.items()}
    disjoint = all(sets[a].isdisjoint(sets[b]) for a in sets for b in sets if a < b)
    chk("no pump appears in more than one split", disjoint and allf.groupby("pump_id").split.nunique().max() == 1,
        "; ".join(f"{k}={len(v)}" for k, v in sets.items()))
    chk("split files together equal the combined file",
        sum(len(d) for d in parts.values()) == len(allf) and all((d.split == k).all() for k, d in parts.items()))
    # 6 healthy-only train/cal
    for sp in ("train", "calibration"):
        d = parts[sp]
        ok = ((d.is_fault == 0).all() and (d.simulated_fault_type == "none").all()
              and (d.simulated_fault_severity == 0).all() and (d.is_sensor_glitch == 0).all()
              and not d.event_id.str.contains("_F").any())
        chk(f"{sp} split is healthy-only (no fault, no sensor glitch)", ok, f"{len(d):,} rows")
    # 7 leakage guards
    chk("no label/id column is a model feature", set(FEATURE_COLUMNS).isdisjoint(LABEL_COLUMNS + ID_COLUMNS))
    # 8 label consistency
    cons = ((allf.is_fault == (allf.simulated_fault_type != "none").astype(int)).all()
            and (allf.is_sensor_glitch == (allf.glitch_type != "none").astype(int)).all()
            and (allf[allf.is_fault == 1].simulated_fault_severity >= cfg["label_min_severity"]).all()
            and (allf[allf.is_fault == 0].simulated_fault_severity == 0).all()
            and allf[allf.is_benign_transient == 1].event_id.str.contains("_T").all()
            and allf[allf.is_sensor_glitch == 1].event_id.str.contains("_G").all()
            and ((allf.is_fault == 0) | allf.event_id.str.contains("_F")).all())
    chk("label columns internally consistent", cons)
    chk("glitches only in configured splits",
        set(allf[allf.is_sensor_glitch == 1].split.unique()) <= set(cfg["glitch_splits"]))
    # 9 test content
    t = parts["test"]
    chk("test split has healthy and fault readings", (t.is_fault == 0).any() and (t.is_fault == 1).any(),
        f"healthy={int((t.is_fault == 0).sum()):,}, fault={int((t.is_fault == 1).sum()):,}")
    faults = cat[cat.event_type == "fault"].copy()
    faults["details"] = faults.details.apply(json.loads)
    per_type = faults.groupby("subtype").size().to_dict()
    want = cfg["episodes_per_fault_type"]
    chk("every configured fault type has the requested number of episodes",
        all(per_type.get(f, 0) == want for f in cfg["fault_types"]), str(per_type))
    sev = faults.groupby("subtype").peak_severity.agg(["min", "max"])
    lo_b, hi_b = cfg["severity_bands"][0][1], cfg["severity_bands"][-1][0]
    chk("each fault type spans subtle and severe severities",
        want < len(cfg["severity_bands"]) or ((sev["min"] <= lo_b).all() and (sev["max"] >= hi_b).all()),
        sev.round(2).to_dict("index").__str__())
    chk("all fault events are in test split only", set(faults.split) <= {"test"})
    # 11/12 healthy before/after and separation
    ok_ba, ok_sep, worst_sep = True, True, 10**9
    for pid, g in faults.groupby("pump_id"):
        pr = allf[allf.pump_id == pid].reset_index(drop=True)
        g = g.assign(ps=g.details.apply(lambda d: d["planned_start_idx"]),
                     pe=g.details.apply(lambda d: d["planned_end_idx_exclusive"])).sort_values("ps")
        for _, r in g.iterrows():
            before = (pr.loc[:r.ps - 1, "is_fault"] == 0).sum()
            after = (pr.loc[r.pe:, "is_fault"] == 0).sum()
            ok_ba &= before >= ms(cfg["min_healthy_before_min"]) and after >= ms(cfg["min_healthy_after_min"])
        gaps = g.ps.to_numpy()[1:] - g.pe.to_numpy()[:-1]
        if len(gaps):
            worst_sep = min(worst_sep, gaps.min())
            ok_sep &= (gaps >= ms(cfg["min_gap_between_events_min"])).all()
    chk("healthy readings exist before and after every fault episode", ok_ba)
    chk("fault episodes separated by the configured minimum gap", ok_sep,
        f"smallest gap = {worst_sep if worst_sep < 10**9 else 'n/a'} readings")
    chk("test split contains a healthy control pump with no faults",
        any(g.is_fault.sum() == 0 for _, g in t.groupby("pump_id")) or cfg["healthy_control_test_pumps"] == 0)
    # 13 ranges (non-glitch rows)
    ng = allf[allf.is_sensor_glitch == 0]
    rng_ok = ((ng[VEL + HF] >= 0).all().all() and (ng[CF] >= 1.0).all().all()
              and ng.temperature_c.between(5, 130).all())
    chk("physical-range sanity on non-glitch rows (vel/hf>=0, crest>=1, 5<=T<=130 C)", rng_ok)
    # 14 mode coverage
    modes = allf.operating_mode.value_counts()
    no_cycle = [p for p, g in allf.groupby("pump_id") if not (g.operating_mode == "startup").any()]
    chk("all operating modes present; every pump has a stop/startup cycle",
        set(modes.index) == set(MODE_COLORS) and not no_cycle, str(modes.to_dict()))
    n_tr = cat[cat.event_type == "benign_transient"].groupby("split").size().to_dict()
    chk("benign transients present in every split", set(n_tr) == {"train", "calibration", "test"}, str(n_tr))
    # replay windows never cross pumps
    ok_win = True
    for pid, X, meta in replay_csv.iter_windows(parts["test"], 20, stride=7):
        ok_win &= X.shape == (20, 10) and meta["pump_id"] == pid
    chk("replay windows are (window,10), built per pump only", ok_win)
    # signature spread
    sig = signature_z(t)
    med = sig.groupby("simulated_fault_type")[[c + "__z" for c in FEATURE_COLUMNS]].median()
    med.columns = FEATURE_COLUMNS
    chk("no fault type shifts all 10 channels by |z|>2 (faults not trivially visible everywhere)",
        ((med.abs() > 2).sum(axis=1) < 10).all(), f"channels with |median z|>2 per type: {(med.abs() > 2).sum(axis=1).to_dict()}")
    # determinism
    again, _, _ = gen.generate(cfg)
    sha_new = hashlib.sha256(again.to_csv(index=False).encode()).hexdigest()
    sha_old = hashlib.sha256((out_dir / names["all"]).read_bytes()).hexdigest()
    chk("re-running the generator with the saved config reproduces the CSV byte-for-byte", sha_new == sha_old,
        sha_old[:16] + "...")
    return checks, allf, parts, cat, faults, sig, med


# ======================================================================================
# Plots
# ======================================================================================
def _hours(d, cfg):
    return d.reading_idx.to_numpy() * cfg["sample_interval_s"] / 3600.0


def _segments(values):
    """Contiguous runs of equal values -> (start_idx, end_idx_exclusive, value)."""
    v = np.asarray(values, dtype=object)
    out, s = [], 0
    for i in range(1, len(v) + 1):
        if i == len(v) or v[i] != v[s]:
            out.append((s, i, v[s]))
            s = i
    return out


def _panels(fig_h=9.5):
    fig, ax = plt.subplots(5, 1, figsize=(13, fig_h), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1.3, 1.3, 1.3, 0.25]})
    return fig, ax


def _draw_signals(ax, d, x):
    ax[0].plot(x, d.temperature_c, lw=0.7, color="#444")
    ax[0].set_ylabel("temperature_c")
    for a, cols, lab in ((ax[1], VEL, "rms velocity (mm/s)"), (ax[2], HF, "hf accel (g)"), (ax[3], CF, "crest factor")):
        for c, col in zip(cols, AXIS_COLORS):
            a.plot(x, d[c], lw=0.6, color=col, label=c[0])
        a.set_ylabel(lab)
    from matplotlib.lines import Line2D
    ax[1].legend(handles=[Line2D([], [], color=col, lw=2, label=f"{a} axis") for a, col in zip("xyz", AXIS_COLORS)],
                 ncol=3, loc="upper right", fontsize=8, frameon=False)
    # scale y to NON-glitch readings so spikes/dropouts do not flatten the real signal
    ok = d.is_sensor_glitch.to_numpy() == 0
    for a, cols in zip(ax[:4], ([FEATURE_COLUMNS[0]], VEL, HF, CF)):
        v = d.loc[ok, cols].to_numpy()
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        pad = 0.08 * (hi - lo if hi > lo else 1.0)
        a.set_ylim(lo - pad, hi + pad)
    dt = (x[1] - x[0]) if len(x) > 1 else 1
    for s, e, v in _segments(d.operating_mode.to_numpy()):
        ax[4].axvspan(x[s], x[min(e, len(x) - 1)] + (dt if e == len(x) else 0), color=MODE_COLORS[v], lw=0)
        if v in ("stopped", "startup", "shutdown"):
            for a in ax[:4]:
                a.axvspan(x[s], x[min(e, len(x) - 1)], color=MODE_COLORS[v], alpha=0.18, lw=0)
    ax[4].set_yticks([])
    ax[4].set_ylabel("mode", rotation=0, labelpad=22)
    ax[4].set_xlabel("hours since start")


def _mode_legend(fig):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=m) for m, c in MODE_COLORS.items()], loc="lower center",
               ncol=6, fontsize=8, frameon=False)


def plot_normal(d, cfg, path):
    fig, ax = _panels()
    x = _hours(d, cfg)
    _draw_signals(ax, d, x)
    for s, e, v in _segments(d.is_benign_transient.to_numpy()):
        if v == 1:
            for a in ax[:4]:
                a.axvspan(x[s], x[e - 1], color="#2ca25f", alpha=0.45, lw=0)
    fig.suptitle(f"{d.pump_id.iloc[0]} ({d.split.iloc[0]}): normal running, load/mode changes, stop-startup, "
                 "benign transients (green)", fontsize=11)
    _mode_legend(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_test_pump(d, cat, cfg, path):
    fig, ax = _panels()
    x = _hours(d, cfg)
    _draw_signals(ax, d, x)
    ev = cat[(cat.pump_id == d.pump_id.iloc[0]) & (cat.event_type == "fault")]
    for _, r in ev.iterrows():
        det = json.loads(r.details)
        c = FAULT_COLORS[r.subtype]
        for a in ax[:4]:
            a.axvspan(x[r.start_idx], x[r.end_idx], color=c, alpha=0.22, lw=0)
            a.axvline(x[det["planned_start_idx"]], color=c, lw=0.8, ls=":")
        ax[0].text(x[r.start_idx], ax[0].get_ylim()[1], f" {r.subtype}\n peak sev {r.peak_severity:.2f}",
                   fontsize=7, va="top", color=c)
    for s, e, v in _segments(d.is_benign_transient.to_numpy()):
        if v == 1:
            for a in ax[:4]:
                a.axvspan(x[s], x[e - 1], color="#2ca25f", alpha=0.45, lw=0)
    gl = d[d.is_sensor_glitch == 1]
    for a in ax[:4]:
        a.plot(_hours(gl, cfg), np.full(len(gl), a.get_ylim()[1]), "v", color="k", ms=3, clip_on=False)
    fig.suptitle(f"{d.pump_id.iloc[0]} (test): fault episodes (colored, dotted = planned start), benign transients (green), "
                 "sensor glitches (black triangles)", fontsize=10)
    _mode_legend(fig)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_timeline(allf, cat, cfg, path):
    order = (allf.groupby("pump_id").split.first().map({"train": 0, "calibration": 1, "test": 2})
             .reset_index().sort_values(["split", "pump_id"]))
    fig, ax = plt.subplots(figsize=(13, 0.32 * len(order) + 2))
    h = cfg["n_readings"] * cfg["sample_interval_s"] / 3600.0
    for row, (_, r) in enumerate(order.iterrows()):
        y = len(order) - 1 - row
        ax.broken_barh([(0, h)], (y - 0.35, 0.7), color="#f0f0f0", lw=0)
        for _, e in cat[cat.pump_id == r.pump_id].iterrows():
            x0 = e.start_idx * cfg["sample_interval_s"] / 3600.0
            w = max((e.end_idx - e.start_idx + 1) * cfg["sample_interval_s"] / 3600.0, 0.05)
            if e.event_type == "fault":
                det = json.loads(e.details)
                px = det["planned_start_idx"] * cfg["sample_interval_s"] / 3600.0
                pw = (det["planned_end_idx_exclusive"] - det["planned_start_idx"]) * cfg["sample_interval_s"] / 3600.0
                ax.broken_barh([(px, pw)], (y - 0.35, 0.7), facecolor="none", edgecolor=FAULT_COLORS[e.subtype], lw=0.8)
                ax.broken_barh([(x0, w)], (y - 0.3, 0.6), color=FAULT_COLORS[e.subtype])
            elif e.event_type == "operating_stop":
                ax.broken_barh([(x0, w)], (y - 0.35, 0.7), color="#bdbdbd")
            elif e.event_type == "benign_transient":
                ax.plot([x0], [y], marker="^", color="#2ca25f", ms=4)
            else:
                ax.plot([x0], [y], marker="|", color="k", ms=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{p} [{['train', 'calib', 'test'][s]}]" for p, s in zip(order.pump_id[::-1], order.split[::-1])],
                       fontsize=8)
    ax.set_xlim(0, h)
    ax.set_xlabel("hours since start")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hand = [Patch(color=c, label=f) for f, c in FAULT_COLORS.items()] + [
        Patch(color="#bdbdbd", label="stop (scheduled/maintenance)"),
        Line2D([], [], marker="^", color="#2ca25f", ls="", label="benign transient"),
        Line2D([], [], marker="|", color="k", ls="", label="sensor glitch")]
    ax.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5, fontsize=8, frameon=False)
    ax.set_title("Event timeline per pump (fault outline = planned episode window incl. sub-threshold onset/maintenance)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_zoom(allf, cat, cfg, path):
    test = allf[allf.split == "test"]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
    axs = axs.ravel()
    sph = cfg["sample_interval_s"] / 60.0

    def show(a, pump, col, lo, hi, title, spans=()):
        d = allf[(allf.pump_id == pump)].iloc[max(lo, 0):hi]
        a.plot(d.reading_idx, d[col], lw=0.9, color="#333")
        for s, e, color in spans:
            a.axvspan(s, e, color=color, alpha=0.3, lw=0)
        a.set_title(title, fontsize=9)
        a.set_xlabel("reading_idx")
        a.set_ylabel(col, fontsize=8)

    panels = 0
    for kind in ("spike", "dropout", "stuck"):
        g = cat[(cat.event_type == "sensor_glitch") & (cat.subtype == kind)]
        if len(g):
            r = g.iloc[0]
            col = json.loads(r.details)["channels"][0]
            show(axs[panels], r.pump_id, col, r.start_idx - 40, r.end_idx + 40, f"sensor glitch: {kind}",
                 [(r.start_idx, r.end_idx + 1, "#d62728")])
            panels += 1
    tr = cat[cat.event_type == "benign_transient"]
    if len(tr):
        r = tr.iloc[0]
        det = json.loads(r.details)
        ax_i = int(np.argmax(det["velocity_gain"]))
        show(axs[panels], r.pump_id, VEL[ax_i], r.start_idx - 40, r.end_idx + 60, "benign transient (healthy)",
             [(r.start_idx, r.end_idx + 1, "#2ca25f")])
        panels += 1
    mt = cat[(cat.event_type == "operating_stop") & (cat.subtype == "maintenance")]
    if len(mt):
        r = mt.iloc[0]
        show(axs[panels], r.pump_id, "x_rms_velocity", r.start_idx - 120, r.end_idx + 120,
             "fault -> maintenance stop -> startup -> recovery", [(r.start_idx, r.end_idx + 1, "#bdbdbd")])
        panels += 1
    gr = cat[(cat.event_type == "fault") & (cat.subtype == "bearing_wear")]
    if len(gr):
        r = gr.sort_values("peak_severity").iloc[-1]
        det = json.loads(r.details)
        show(axs[panels], r.pump_id, "x_hf_acceleration", det["planned_start_idx"] - 150,
             det["planned_end_idx_exclusive"] + 150, f"bearing_wear onset (peak sev {r.peak_severity:.2f})",
             [(r.start_idx, r.end_idx + 1, FAULT_COLORS["bearing_wear"])])
        panels += 1
    for a in axs[panels:]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_heatmap(med, path):
    order = [f for f in FAULT_COLORS if f in med.index]
    if not order:
        return
    m = med.loc[order]
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(m) + 2.2))
    im = ax.imshow(np.clip(m.to_numpy(), -8, 8), cmap="RdBu_r", vmin=-8, vmax=8, aspect="auto")
    ax.set_xticks(range(len(m.columns)))
    ax.set_xticklabels(m.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels(m.index)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m.iat[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(m.iat[i, j]) > 5 else "black")
    fig.colorbar(im, ax=ax, label="median z vs same-pump healthy (same mode); color clipped at ±8")
    ax.set_title("Synthetic fault signatures per channel (persist phase; velocity/HF on log scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ======================================================================================
# Report
# ======================================================================================
def md_table(df, floatfmt=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def run(out_dir) -> bool:
    out_dir = Path(out_dir)
    cfg = json.loads((out_dir / "generation_config.json").read_text())
    checks, allf, parts, cat, faults, sig, med = run_checks(out_dir, cfg)
    plots = out_dir / "plots"
    plots.mkdir(exist_ok=True)

    train_pump = parts["train"].pump_id.iloc[0]
    fault_pumps = faults.groupby("pump_id").size().sort_values(ascending=False).index.tolist()[:2]
    plot_normal(allf[allf.pump_id == train_pump], cfg, plots / "01_normal_pump_modes.png")
    plot_timeline(allf, cat, cfg, plots / "02_event_timeline_all_pumps.png")
    for i, p in enumerate(fault_pumps):
        plot_test_pump(allf[allf.pump_id == p], cat, cfg, plots / f"03_test_pump_{i + 1}_{p}_events.png")
    plot_zoom(allf, cat, cfg, plots / "04_glitch_transient_recovery_zoom.png")
    plot_heatmap(med, plots / "05_fault_signature_heatmap.png")

    # ---- summaries
    split_tbl = allf.groupby("split").agg(pumps=("pump_id", "nunique"), rows=("pump_id", "size"),
                                          fault_rows=("is_fault", "sum"), glitch_rows=("is_sensor_glitch", "sum"),
                                          transient_rows=("is_benign_transient", "sum")).reset_index()
    split_tbl["fault_row_%"] = (100 * split_tbl.fault_rows / split_tbl.rows).round(1)
    ev_tbl = cat.groupby(["event_type", "split"]).size().unstack(fill_value=0).reset_index()
    f2 = faults.copy()
    f2["labeled_rows"] = f2.end_idx - f2.start_idx + 1
    f2["recovery"] = f2.details.apply(lambda d: d["recovery"])
    z = sig.groupby("event_id")[[c + "__z" for c in FEATURE_COLUMNS]].median()
    z.columns = FEATURE_COLUMNS
    f2["top_channel"] = f2.event_id.map(z.abs().idxmax(axis=1))
    f2["top_|z|"] = f2.event_id.map(z.abs().max(axis=1)).round(1)
    fault_tbl = f2[["event_id", "pump_id", "subtype", "peak_severity", "labeled_rows", "recovery", "top_channel",
                    "top_|z|"]].sort_values(["subtype", "peak_severity"])
    ep_tbl = fault_tbl.groupby("subtype").agg(episodes=("event_id", "size"), min_peak=("peak_severity", "min"),
                                              max_peak=("peak_severity", "max"),
                                              mean_labeled_rows=("labeled_rows", "mean")).reset_index()
    mode_tbl = (allf.operating_mode.value_counts(normalize=True) * 100).round(1).rename("percent_rows").reset_index()
    glitch_tbl = cat[cat.event_type == "sensor_glitch"].groupby("subtype").size().rename("events").reset_index()
    ok = all(c["pass"] for c in checks)

    lines = ["# Validation report", "",
             f"Overall: **{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}** "
             f"({sum(c['pass'] for c in checks)}/{len(checks)})", "",
             f"Rows: {len(allf):,} | pumps: {allf.pump_id.nunique()} | readings/pump: {cfg['n_readings']} | "
             f"interval: {cfg['sample_interval_s']} s | seed: {cfg['seed']}", "",
             "Synthetic data for pipeline testing only; fault-to-sensor relationships are configurable assumptions, "
             "not validated Q45 physics.", "", "## Checks", "",
             "| | check | detail |", "|---|---|---|"]
    lines += [f"| {'PASS' if c['pass'] else '**FAIL**'} | {c['check']} | {c['detail']} |" for c in checks]
    lines += ["", "## Splits (pump-level, no overlap)", "", md_table(split_tbl), "",
              "## Events by type and split", "", md_table(ev_tbl), "",
              "## Fault episodes per type", "", md_table(ep_tbl), "",
              "## Every fault episode (top_channel = channel with largest median |z| in persist phase)", "",
              md_table(fault_tbl), "",
              "## Median z-score by fault type and channel (persist phase)", "", md_table(med.round(1).reset_index()), "",
              "## Operating-mode share of rows", "", md_table(mode_tbl), "",
              "## Sensor-glitch events (test split)", "", md_table(glitch_tbl), "",
              "## Plots", ""] + [f"- plots/{p.name}" for p in sorted(plots.glob("*.png"))]
    (out_dir / "validation_report.md").write_text("\n".join(lines) + "\n")
    (out_dir / "validation_summary.json").write_text(json.dumps(
        {"all_passed": ok, "checks": checks, "rows": int(len(allf))}, indent=2))
    for c in checks:
        print(("PASS " if c["pass"] else "FAIL ") + c["check"])
    print("validation:", "ALL PASSED" if ok else "FAILURES")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "output") else 1)
