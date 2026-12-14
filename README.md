# Q45 Pump Predictive-Maintenance Simulation

This is a local demo of the proposed data flow. It does not connect to a real Q45 radio, DXM, Modbus gateway or InfluxDB. Instead, it generates pump readings that look like Q45 outputs, feeds them one row at a time to an LSTM autoencoder, and prints live anomaly predictions.

## Flow

```text
Simulated pump → Q45-style parameters → 20-reading buffer → LSTM autoencoder
             → reconstruction error → learned threshold → NORMAL / ANOMALY
             → CSV stream for later InfluxDB ingestion
```

The demo collects 100 healthy baseline readings, standardizes each feature using that baseline, trains the LSTM on healthy windows, then freezes it. It calibrates a fixed threshold from 60 later healthy windows using the median of five consecutive reconstruction scores. Monitoring starts after calibration; the synthetic fault begins at `--fault-start` (default step 200), and vibration, high-frequency acceleration, crest factor, kurtosis and temperature drift upward. The simulated truth is shown only for demo evaluation; it is not passed into the model.

## Run

```bash
cd "/home/akshat/Documents/AI_Models/Wireless MultiHop Q45 3-Axis Vibration and Temperature Radios"
./run_demo.sh
```

Short run with enough time for baseline collection, training, calibration and fault monitoring:

```bash
./run_demo.sh --steps 190 --fault-start 183 --interval 0.05 --epochs 2
```

The output is saved at `outputs/q45_stream.csv`. `raw_anomaly_score` is the current window's reconstruction error; `anomaly_score` is its five-score rolling median and is used for classification. Neither score is a probability. The threshold is calibrated once from separate healthy windows and stays fixed during monitoring. Alerts require three consecutive smoothed scores above it. The model does not update during calibration or monitoring. Choose `--fault-start` at or after 183 so baseline collection and calibration finish first; the first usable score also requires a 20-reading window and five scores for smoothing.

## Synthetic multi-pump replay in the UI

Run `./run_ui.sh` and open the **Synthetic LSTM Replay** tab. It trains the LSTM on
the healthy train split, calibrates a fixed 99th-percentile threshold on the healthy
calibration split, and replays one held-out test pump at a time. The first 300
readings of each pump establish its baseline offset; these readings are not scored.
Only the 10 sensor features enter the model. Fault, transient, and glitch labels are
shown for evaluation and are never model inputs. The synthetic dataset is a pipeline
test, not evidence of real-pump accuracy.

## How this maps to the real system

Replace `reading()` in `q45_simulation.py` with a Q45/DXM/Modbus reader. Keep the same field names and units, then write rows to InfluxDB. Keep the 20-reading sequence and training/prediction service unchanged. In production, do not train continuously on every row without a controlled policy: use a normal-data baseline, validation threshold and approved retraining window so anomalies do not teach the model that failure is normal.

## Q45-style fields in this demo

Temperature, X/Y/Z RMS velocity, X/Y/Z high-frequency acceleration, X/Y/Z crest factor and motor run flag. The real Q45 manual also exposes kurtosis and peak-frequency fields. Add them after the gateway/register mapping has been verified.

## Windows launchers

From PowerShell:

```powershell
.\run_ui.ps1
```

From Command Prompt or by double-clicking:

```bat
run_ui.bat
```

The simulator can be started with `run_demo.ps1` or `run_demo.bat`. These launchers use `.venv\\Scripts\\python.exe` when available and otherwise fall back to `python` on `PATH`. If PowerShell blocks local scripts, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Important limitations

- This is a synthetic signal, not evidence of sensor accuracy or model production performance.
- It demonstrates anomaly detection, not fault diagnosis or RUL.
- A real deployment needs Q45 unit/register validation, operating-mode baselines, InfluxDB persistence, alert deduplication, engineer confirmation and maintenance labels.
- The model is trained online in the demo only during the known normal phase. Production retraining should be scheduled and reviewed.
