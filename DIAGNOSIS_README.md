# Labelled pump diagnosis lab

This is an additive tab in the existing Q45 Streamlit app. Original engine.py,
q45_simulation.py, run scripts and saved runs are untouched. app_before_diagnosis.py
backs up the original app; app.py only wraps the existing view in a tab and renders
the separate diagnosis view. Both simulations have independent session keys.

## Commands

```bash
cd "/home/akshat/Documents/AI_Models/Wireless MultiHop Q45 3-Axis Vibration and Temperature Radios"
# Train CPU models, tune thresholds, measure held-out results, export unlabelled replay:
/home/akshat/Documents/AI_Models/.venv/bin/python diagnosis.py
# Open the existing application, now with an extra tab:
./run_ui.sh
# Run diagnostic checks without changing the dataset:
/home/akshat/Documents/AI_Models/.venv/bin/python diagnosis_tests.py
```

If port 8504 is already running, refresh the browser. If imported code remains
cached, stop that server using Ctrl+C in its terminal and run ./run_ui.sh again.
Stopping the server ends any in-memory simulations; save existing runs first.

## Dataset: what it actually contains

`datasets/pump_diagnosis/pump_faults_labeled.csv` has 20,000 rows, 17 columns, 5 pump IDs, no missing values,
and 1,551 rows with multiple simultaneous fault flags. This is NOT the previously
downloaded Mendeley raw-vibration workbook dataset. Origin, physical units and
label-generation method have not been supplied. No timestamps or future outcomes
exist. Operational_Hours alone does not establish longitudinal trajectories.

Input columns: Temperature, Vibration, Pressure, Flow_Rate, RPM, Operational_Hours.
Target columns: Is_Overheating, Is_Bearing_Wear, Is_Cavitation, Is_Leakage,
Is_Blockage, Is_Impeller_Wear. Six independent binary labels allow multiple faults.
Fault_Type names only one condition, so it is not used as the multi-fault target.
Pump_ID, Maintenance_Flag, Fault_Type, Fault_Code, Fault_Count and all Is_* flags
are excluded from prediction inputs. Pump_ID is used only to split the data.

Audit caution: fitting shallow decision trees to inspect label structure reproduces
each flag exactly on the full supplied CSV. For example, overheating corresponds
to a Temperature split around 135. This suggests threshold-like labels; it does
not prove synthetic origin. These audit fits are NOT the reported test models.
Thresholds in the dataset are not validated physical safety limits.

## Code-wise flow

1. diagnosis.py: validate() selects only six input columns, parses numeric values
   and rejects empty/missing/nonfinite readings. train() checks binary flags,
   Fault_Count and Normal-label consistency.
2. train(): pump IDs 1/2/3 provide 11,971 training rows (59.855%); pump 4 provides
   4,036 validation rows (20.18%); pump 5 provides 3,993 test rows (19.965%).
   No pump ID is shared across partitions. This is not a future-time split.
3. RandomForestClassifier learns six outputs jointly using 180 trees, max depth
   14 and minimum leaf size 4. probabilities() extracts the positive-class vote
   estimate for each fault. Validation F1 chooses per-fault decision thresholds.
4. IsolationForest learns only normal TRAIN readings. Negative score_samples is
   the anomaly score: higher means more unusual. Its threshold is the 99th
   percentile of NORMAL VALIDATION scores. No test labels tune either model.
5. Metrics are measured independently on train, validation and test. Exact-match
   accuracy requires all six labels to match. Per-fault precision/recall/F1/AUC
   and Isolation Forest metrics prevent rare-fault performance being hidden.
6. infer(): accepts feature-only data, returns six uncalibrated model probabilities,
   likely fault names, anomaly score/flag and an outside-training-range warning.
   Inspection alert = any known fault OR anomaly OR outside-range input.
   No-fault output is not a guarantee of health; within-range novelty can be missed.
7. diagnosis_ui.py: render() loads the saved model and metrics. A separate Streamlit
   fragment emits 1/5/10/25 rows every second, predicts from a label-free file,
   displays the latest values/results and allows prediction download. Start,
   pause and reset are independent of the existing Q45 simulation controls.
   No retraining occurs during replay, avoiding adaptation to faults as normal.

## How to demo

Open http://127.0.0.1:8504/ and select Labelled pump diagnosis.
Review the split and evaluation table, then select Held-out pump 5 replay and Start.
The input is diagnosis_artifacts/unlabelled_replay.csv: all labels and IDs removed.
It is held-out data, not freshly collected real sensor data. Rows stream in supplied
order, which is not verified chronological order. Simulation runs while the app
session is open; it is not a durable background worker or InfluxDB connection.

Upload CSV accepts the same six column names. Extra columns, including labels,
are ignored. Missing required columns, missing values and infinities are rejected.
Match the source feature definitions/units before trying actual Q45 measurements.
Q45 alone does not supply all six inputs; pressure/flow/RPM need appropriate sources.

An anomaly flag and a fault flag may disagree: one measures unusual readings,
the other learns supplied fault labels. Test Isolation Forest recall is low (~16%),
so never use its NO result to suppress a known-fault warning.

## Future prediction: what is and is not implemented

The what-if panel changes one sensor value by a chosen percentage and classifies
the hypothetical reading. It is explicitly NOT a forecast and gives no chance
that this future scenario will occur. Forest probabilities are current class
estimates, uncalibrated and not event-risk percentages.

To train validated "fault in the next 30 minutes" predictions, collect timestamp,
pump ID, sensor history, confirmed fault type/onset and maintenance history,
including normal operation and sufficient independent failure events. Then build
future-horizon labels, split chronologically/by pump, calibrate probabilities and
measure precision, recall, false alarms and calibration on future held-out events.

## Saved outputs

- diagnosis_artifacts/models.joblib: RF, Isolation Forest, thresholds, feature
  limits and source SHA256. Only load trusted local joblib files.
- metrics.json: all three split metrics, per-fault results and anomaly results.
- unlabelled_replay.csv: held-out feature-only input.
- replay_truth_evaluation_only.csv: evaluation labels, never fed to inference.
- test_predictions.csv: held-out predictions.

Training rebuilds these diagnosis artifacts only. Original CSV and original
simulation runs are preserved. Changing the CSV triggers a rebuild warning.
