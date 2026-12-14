# Synthetic multi-pump dataset for testing a streaming LSTM anomaly pipeline

**This data is synthetic.** It exists to exercise replay/streaming, thresholding and false-alarm behaviour.
It is **not** evidence of real-world model accuracy. All fault-to-sensor relationships are invented,
configurable assumptions (`fault_profiles` in `generate_q45_synthetic_dataset.py` / `generation_config.json`).
They are **not validated Q45 physics and not real field failure signatures**, and need validation against
real sensor data and the Q45 documentation.

> **Feature contract not verified against the model source.** `q45_simulation.py` was not available when this was
> generated, so the 10 model features and their order come from the request. Verify with:
> `python generate_q45_synthetic_dataset.py --q45-source path/to/q45_simulation.py`
> (it compares the feature list in that file with `FEATURE_COLUMNS` and warns on any difference).
> Units below are assumptions to confirm against Q45 / the simulator.

## Model input vs evaluation-only columns

Model input, exact order (`FEATURE_COLUMNS`), nothing added or substituted:
`temperature_c, x_rms_velocity, y_rms_velocity, z_rms_velocity, x_hf_acceleration, y_hf_acceleration,
z_hf_acceleration, x_crest_factor, y_crest_factor, z_crest_factor`

Everything else is an identifier or **evaluation-only metadata and must never be a model feature**. Train the LSTM on
`synthetic_pumps_train.csv` (healthy only), set thresholds on `synthetic_pumps_calibration.csv` (healthy only), evaluate on
`synthetic_pumps_test.csv`.

## Quick start

```bash
python generate_q45_synthetic_dataset.py                  # 20 pumps x 5000 readings, seed 42 -> ./output  (+ validation, plots)
python generate_q45_synthetic_dataset.py --n-pumps 30 --n-readings 8000 --seed 7 --sample-interval-s 60 \
       --out-dir my_out --episodes-per-fault-type 4 --glitches-per-pump 15
python generate_q45_synthetic_dataset.py --config overrides.json   # deep-merged over DEFAULT_CONFIG (e.g. fault_profiles)
python validate_and_plot.py output                          # re-run checks, report and plots on an existing folder
python replay_csv.py --csv output/synthetic_pumps_test.csv --window 30 --interleave
```
Same seed + same config reproduces the CSV byte-for-byte (checked by the validator). Needs numpy, pandas, matplotlib (scipy optional).

## Files (default run, `output/`)

| File | Content |
|---|---|
| `synthetic_pumps_all.csv` | all 100,000 rows (20 pumps x 5000), grouped by pump, chronological within pump |
| `synthetic_pumps_train.csv` / `_calibration.csv` / `_test.csv` | 60,000 / 15,000 / 25,000 rows, same columns |
| `event_catalog.csv` | one row per fault episode, benign transient, sensor glitch, stop: ids, start/end index and time, subtype, peak severity, details (JSON) |
| `split_manifest.json` | pump -> split and role (`healthy_only`, `fault_episodes`, `healthy_control`) |
| `generation_config.json` | the fully resolved configuration used (re-run input) |
| `validation_report.md`, `validation_summary.json`, `plots/` | checks and figures |

## Splits (by pump, no pump in two splits)

| Split | Pumps | Content |
|---|---|---|
| train | 02 03 04 07 10 13 14 15 17 18 19 20 | healthy only; includes operating changes, stops/startups, benign transients |
| calibration | 01 05 16 | healthy only (same kinds of content, no faults, no glitches) |
| test | 06 08 11 12 (faults) and 09 (healthy control) | 18 fault episodes, benign transients, 100 sensor glitches; 6,330 fault rows of 25,000 |

Sensor glitches are only in the test split by default (`glitch_splits`), so train/calibration stay clean.

## Data dictionary

| Column | Type / unit (assumed) | Meaning |
|---|---|---|
| `timestamp` | `YYYY-MM-DD HH:MM:SS`, naive, UTC assumed | reading time; 60 s apart by default, all pumps share the same start |
| `pump_id` | `PUMP_01`... | pump identifier. Build windows **per pump** only |
| `reading_idx` | int | 0-based sequence number within the pump |
| `split` | train / calibration / test | pump-level split |
| `temperature_c` | °C | **feature.** First-order thermal lag toward ambient + load-dependent rise |
| `x/y/z_rms_velocity` | mm/s RMS | **features.** Scale with load, per-axis ratio differs by pump |
| `x/y/z_hf_acceleration` | g RMS (high-frequency band) | **features.** Rises faster with load than velocity |
| `x/y/z_crest_factor` | dimensionless (peak/RMS) | **features.** About 3-3.8 when healthy, noisier at low signal |
| `operating_mode` | `running_low/normal/high`, `startup`, `shutdown`, `stopped` | eval-only. Load level or start/stop state |
| `simulated_fault_type` | `none` or bearing_wear, imbalance, misalignment, cavitation, overheating, looseness | eval-only truth. Set only while severity >= `label_min_severity` (0.05) |
| `simulated_fault_severity` | 0-1 | eval-only. Instantaneous severity; 0 when not labeled as fault |
| `fault_phase` | none / onset / persist / recovery / maintenance | eval-only. `recovery` = gradual recovery; `maintenance` = shutdown/stop/startup window after a fix (pump looks healthy, `is_fault`=0) |
| `is_fault` | 0/1 | eval-only. 1 while `simulated_fault_type` is not `none` |
| `is_benign_transient` | 0/1 | eval-only. Short, healthy process/load bump (should not alarm) |
| `is_sensor_glitch` | 0/1 | eval-only. Spike, dropout (reads 0) or stuck value; not a pump fault |
| `glitch_type` | none / spike / dropout / stuck | eval-only |
| `event_id` | `none` or e.g. `P06_F02_bearing_wear`, `P06_T03`, `P06_G07` | eval-only. For faults it spans the whole planned episode incl. sub-threshold early onset and the maintenance window, so some rows have an `_F` id with `is_fault`=0 |

## How the data is generated (all assumptions)

- **Per-pump baselines** (ambient, thermal rise and time constant, velocity/HF level and axis ratios, crest factor, noise levels, load levels) are drawn independently for each pump, so test pumps differ from train pumps.
- **Normal behaviour:** load steps between three levels (dwell 2-10 h, smoothed), slow daily ambient swing, a shared slow disturbance that correlates axes, AR(1) plus white sensor noise, noise floor when stopped, 0.5-3 h stops with shutdown ramp, startup ramp and vibration overshoot.
- **Benign transients:** 5-15 min exponentially decaying bumps on 1-3 axes (plus small temperature bump). Present in all splits.
- **Faults (test fault pumps only):** each episode = gradual onset (1.5-4 h, shape exponent 1/1.5/2) -> persistence (2-5 h) -> recovery, either maintenance stop + restart (70%) or gradual recovery (30%). 3 episodes per fault type with subtle / moderate / severe peak severities. Healthy readings of at least 400 before, 250 between and 300 after episodes are enforced.
- **Fault signatures (synthetic):** per type, multipliers on velocity/HF per axis, crest-factor offsets, temperature target rise, load dependence and intermittency. They deliberately touch different channel subsets (e.g. imbalance = mainly x/y velocity; overheating = mainly temperature; bearing wear = mainly HF and crest). See `plots/05_fault_signature_heatmap.png`.
- **Sensor glitches:** single-sample spikes (x4-10, or +15-40 °C), 1-3 sample dropouts to 0 on a channel group, 6-20 sample stuck values. Placed only outside fault episodes, transients and stops.

## Replay

`replay_csv.py` is standalone and does not touch the existing simulator, model, training or dashboard.

```python
from replay_csv import load, iter_stream, PumpWindowBuffer
df = load("output/synthetic_pumps_test.csv")
buf = PumpWindowBuffer(window=30)                      # use the LSTM's real window length
for row in iter_stream(df, interleave=True):           # live-style: all pumps interleaved by timestamp
    w = buf.push(row["pump_id"], row["features"])      # (30, 10) float32, per pump; None until warmed up
    if w is not None:
        ...  # score w; compare with row["meta"]["is_fault"], ["is_sensor_glitch"], ["is_benign_transient"]
```
Suggested evaluation: label a window by its last row; report false alarms on healthy/control pumps, benign-transient windows and glitch windows separately from fault recall; use `event_catalog.csv` `start_idx` (first labeled fault row) for detection delay. Decide explicitly whether `stopped/startup/shutdown` rows are fed to the model (they are in train as normal data; filter on `operating_mode` if your pipeline gates them).

## Limitations

- Synthetic and idealised: stationary noise, smooth physics-like trends, fault effects independent of each other, one fault at a time, no gaps or missing timestamps, identical sampling for every pump.
- The 10 features and units are taken from the request, not confirmed against `q45_simulation.py` or Q45 documentation. Real feature scaling, window length and sampling may differ.
- Fault magnitudes (e.g. HF x4 at full severity) are arbitrary. Detectability here says nothing about detectability on real equipment.
- Faults appear only in 4 test pumps, 3 episodes per type: enough to demo behaviour, too few for statistical claims.
