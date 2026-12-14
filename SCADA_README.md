# Pump Control Room

The default app is now monitoring-only. There is no UI training, synthetic fault
injection, what-if panel, or training metrics table. Existing model training code
and the old simulator remain on disk, but are not exposed in the operator UI.
app_before_scada.py preserves the prior tabbed app.

## Run
```bash
cd "/home/akshat/Documents/AI_Models/Wireless MultiHop Q45 3-Axis Vibration and Temperature Radios"
./run_ui.sh
```
Open http://127.0.0.1:8504/. Upload `datasets/pump_monitoring/pump_readings_unlabeled_balanced.csv` or click
the load-local-file button. Press Start / Resume. Pause and Reset control replay.
A new uploaded file resets the replay. Upload overrides the local file selection.
The rate is 1, 5, 10 or 25 existing rows per second, not a physical sampling rate.

## Processing
monitor_ui.parse_readings() validates six numeric feature columns and preserves
Pump_ID only for display. Fault labels, if present in an upload, are not inputs.
The model never trains on uploads. monitor_ui.live() consumes rows in file order
and diagnosis.infer() runs the pretrained Random Forest and Isolation Forest.
The dashboard shows pump ID, combined abnormal/fault status, independent statistical
anomaly status, possible fault types and each current fault probability. Multiple
faults may be flagged simultaneously. Out-of-range inputs generate a warning.
Recent events remain tagged by pump ID, without joining different pumps into a
single temporal signal. This is browser-session replay, not a background collector.

## Important limits
The balanced CSV has no timestamps or labels. Its name does not prove class balance.
No future failure probability or live accuracy can be measured from this file.
Displayed probabilities are uncalibrated CURRENT class estimates, not probabilities
of future events. Proper forecasting requires per-pump chronological readings and
confirmed future fault onsets, with a defined horizon. Statistical anomaly recall
on the earlier labelled test set was only about 16%; a NO does not mean healthy.
Label provenance/units remain unverified and real-machine deployment needs validation.

Model training remains an offline administrator task using diagnosis.py, unchanged.
