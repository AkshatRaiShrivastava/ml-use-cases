# Q45 Pump Monitor

Local Streamlit simulation dashboard. Start with:

```bash
cd "/home/akshat/Documents/AI_Models/Wireless MultiHop Q45 3-Axis Vibration and Temperature Radios"
bash run_ui.sh
```

Open http://127.0.0.1:8504.

1. Click **Start new run**. The simulator collects100 healthy readings.
2. The LSTM trains for the selected epochs. Each update shows its progress.
3. Separate healthy data supplies60 calibration windows. The99th percentile reconstruction error becomes the fixed threshold.
4. When Monitoring begins, choose **Bearing-like vibration** or **Heating**. Score and sensor trends rise. Three consecutive flagged windows raise an inspection alert.
5. Choose **Healthy** for recovery. A20-reading window contains recent history, so recovery takes time.
6. Pause/resume or stop and save. Download CSVs and inspect saved run history.

## Data flow and safeguards

Synthetic pump → Q45-style temperature, XYZ RMS velocity(mm/s), HF acceleration(g), crest factor and kurtosis → fixed training normalization →20-reading LSTM sequence → reconstruction error → persistent alert.

The baseline scaler uses only the initial healthy readings. Training finishes before a separate calibration stream sets the threshold. Monitoring freezes both model and threshold. Injected fault labels never enter model inputs. This avoids learning injected faults as normal and avoids mixing errors from different training epochs into one threshold.

Each run has a unique `runs/<timestamp_id>/` directory. CSV readings flush on each update. `status.json` updates atomically. After calibration, `model.pt` stores weights, feature order, scaler, threshold and sample interval. Do not load model files from untrusted sources.

The app runs on CPU using the existing AI_Models virtual environment (PyTorch, NumPy, Pandas, Streamlit). `engine.py` contains simulation/model logic; `app.py` contains UI; `run_ui.sh` starts the server. The previous terminal demo remains available through `run_demo.sh`; it uses the older demo training logic. Use this UI workflow for the improved calibration.

## Time and persistence

Default5 simulated minutes per reading follows the manual's default reporting interval. Display speed is accelerated:1,5 or10 simulation steps each UI update. A20-reading window has19 intervals between first and last timestamp. Training updates do not generate sensor readings. A fixed start time creates evenly spaced timestamps.

Pause/resume works within the current browser session. Reloading or closing the session can end streaming; saved data remains available. A new run starts fresh training. Model checkpoints are saved for reuse, but this version does not resume training from disk. Runs do not have a forced duration; stop them explicitly. Long sessions grow the in-memory chart history and CSV file.

## Scope

All readings and injected faults are synthetic. Scenario agreement is a demo metric and includes transition delays; it is not production accuracy. Real Q45/DXM/Modbus, InfluxDB integration, automatic background operation and production access control are not connected. The model produces an anomaly signal, not a verified bearing diagnosis or RUL.
