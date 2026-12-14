"""Synthetic multi-pump replay and evaluation for the Q45 LSTM demo."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import torch

from q45_simulation import FEATURES, Q45Autoencoder, WINDOW

DATA_DIR = Path(__file__).resolve().parent / "datasets" / "q45_synthetic"
TRAIN_FILE = DATA_DIR / "synthetic_pumps_train.csv"
CALIBRATION_FILE = DATA_DIR / "synthetic_pumps_calibration.csv"
TEST_FILE = DATA_DIR / "synthetic_pumps_test.csv"
SMOOTHING_WINDOW = 5
BASELINE_ROWS = 300


def _pump_baselines(frame):
    means = {}
    for pump_id, group in frame.groupby("pump_id", sort=True):
        group = group.sort_values("reading_idx")
        baseline = group[FEATURES].iloc[:BASELINE_ROWS].to_numpy(dtype=np.float32)
        if len(baseline) < BASELINE_ROWS:
            raise ValueError(f"Pump {pump_id} needs at least {BASELINE_ROWS} baseline readings")
        means[pump_id] = baseline.mean(axis=0)
    return means


def _shared_scales(frame, means):
    centered = [
        group[FEATURES].to_numpy(dtype=np.float32) - means[pump_id]
        for pump_id, group in frame.groupby("pump_id", sort=True)
    ]
    return np.concatenate(centered).std(axis=0).clip(0.01)


def _scalers(means, shared_scale):
    return {pump_id: (mean, shared_scale) for pump_id, mean in means.items()}


def _windows(frame, scalers):
    sequences = []
    metadata = []
    for pump_id, group in frame.groupby("pump_id", sort=True):
        group = group.sort_values("reading_idx").reset_index(drop=True)
        mean, scale = scalers[pump_id]
        values = (group[FEATURES].to_numpy(dtype=np.float32) - mean) / scale
        first_end = max(WINDOW - 1, BASELINE_ROWS - 1)
        for end in range(first_end, len(group)):
            sequences.append(values[end - WINDOW + 1:end + 1])
            metadata.append((pump_id, end))
    return np.asarray(sequences, dtype=np.float32), metadata


def _score_windows(model, sequences):
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(sequences), 256):
            batch = torch.tensor(sequences[start:start + 256], dtype=torch.float32)
            scores.extend(((model(batch) - batch) ** 2).mean(dim=(1, 2)).cpu().numpy())
    return np.asarray(scores, dtype=np.float32)


def _attach_scores(model, frame, sequences, metadata, threshold=None):
    scores = _score_windows(model, sequences)
    result = frame.copy().reset_index(drop=True)
    result["raw_anomaly_score"] = np.nan
    score_positions = {}
    for score, (pump_id, end) in zip(scores, metadata):
        score_positions[(pump_id, end)] = float(score)
    for pump_id, group in result.groupby("pump_id", sort=False):
        indices = group.sort_values("reading_idx").index
        raw = [score_positions.get((pump_id, position)) for position in range(len(indices))]
        result.loc[indices, "raw_anomaly_score"] = np.asarray(raw, dtype=np.float32)
    result["smoothed_score"] = np.nan
    result["threshold"] = threshold
    result["prediction"] = "WARM-UP"
    result["alert"] = False
    for _, group in result.groupby("pump_id", sort=False):
        indices = group.sort_values("reading_idx").index
        smoothed = result.loc[indices, "raw_anomaly_score"].rolling(
            SMOOTHING_WINDOW, min_periods=SMOOTHING_WINDOW
        ).median()
        result.loc[indices, "smoothed_score"] = smoothed.to_numpy()
        if threshold is None:
            result.loc[indices[smoothed.notna()], "prediction"] = "CALIBRATING"
            continue
        ready = smoothed.notna()
        anomaly = smoothed > threshold
        result.loc[indices[ready], "prediction"] = np.where(anomaly[ready], "ANOMALY", "NORMAL")
        streak = 0
        alerts = []
        for flagged in anomaly.fillna(False):
            streak = streak + 1 if flagged else 0
            alerts.append(streak >= 3)
        result.loc[indices, "alert"] = alerts
    return result


@st.cache_data(show_spinner=False)
def train_and_calibrate(train_version, calibration_version, test_version, epochs=6, max_train_windows=6000):
    del train_version, calibration_version, test_version
    torch.set_num_threads(2)
    train = pd.read_csv(TRAIN_FILE)
    calibration = pd.read_csv(CALIBRATION_FILE)
    test = pd.read_csv(TEST_FILE)
    missing_features = set(FEATURES) - set(train.columns)
    if missing_features:
        raise ValueError(f"Dataset is missing LSTM features: {sorted(missing_features)}")
    if train["is_fault"].any() or calibration["is_fault"].any():
        raise ValueError("Training and calibration datasets must contain healthy readings only")

    train_means = _pump_baselines(train)
    shared_scale = _shared_scales(train, train_means)
    train_scalers = _scalers(train_means, shared_scale)
    train_sequences, _ = _windows(train, train_scalers)
    rng = np.random.default_rng(42)
    chosen = rng.choice(len(train_sequences), size=min(max_train_windows, len(train_sequences)), replace=False)
    train_x = torch.tensor(train_sequences[chosen], dtype=torch.float32)
    torch.manual_seed(42)
    model = Q45Autoencoder(len(FEATURES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    rng_torch = torch.Generator().manual_seed(42)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_x), batch_size=128, shuffle=True, generator=rng_torch
    )
    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = ((model(batch) - batch) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()

    calibration_scalers = _scalers(_pump_baselines(calibration), shared_scale)
    calibration_sequences, calibration_meta = _windows(calibration, calibration_scalers)
    calibration_scored = _attach_scores(model, calibration, calibration_sequences, calibration_meta)
    healthy_calibration_scores = calibration_scored["smoothed_score"].dropna().to_numpy()
    if not len(healthy_calibration_scores):
        raise ValueError("Calibration split has no complete smoothed windows")
    threshold = max(float(np.quantile(healthy_calibration_scores, 0.99)), 1e-6)

    test_scalers = _scalers(_pump_baselines(test), shared_scale)
    test_sequences, test_meta = _windows(test, test_scalers)
    predictions = _attach_scores(model, test, test_sequences, test_meta, threshold)
    scored = predictions[predictions["smoothed_score"].notna()]

    def rate(mask):
        rows = predictions.loc[mask & predictions["smoothed_score"].notna()]
        return float((rows["prediction"] == "ANOMALY").mean()) if len(rows) else 0.0

    metrics = {
        "threshold": threshold,
        "train_rows": len(train),
        "calibration_rows": len(calibration),
        "test_rows": len(test),
        "test_pumps": int(test["pump_id"].nunique()),
        "scored_windows": len(scored),
        "fault_detection_rate": rate(predictions["is_fault"].eq(1)),
        "healthy_false_alarm_rate": rate(predictions["is_fault"].eq(0) & predictions["is_sensor_glitch"].eq(0)),
        "benign_transient_alarm_rate": rate(predictions["is_benign_transient"].eq(1)),
        "sensor_glitch_alarm_rate": rate(predictions["is_sensor_glitch"].eq(1)),
        "epochs": epochs,
    }
    scored_mask = predictions["smoothed_score"].notna()
    actual_fault = predictions.loc[scored_mask, "is_fault"].to_numpy().astype(bool)
    predicted_fault = predictions.loc[scored_mask, "prediction"].eq("ANOMALY").to_numpy()
    tp = int((actual_fault & predicted_fault).sum())
    fp = int((~actual_fault & predicted_fault).sum())
    fn = int((actual_fault & ~predicted_fault).sum())
    tn = int((~actual_fault & ~predicted_fault).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    metrics["fault_detection_errors"] = {"true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn}
    metrics["fault_detection_accuracy"] = (tp + tn) / max(tp + fp + fn + tn, 1)
    metrics["fault_detection_precision"] = precision
    metrics["fault_detection_recall"] = recall
    metrics["fault_detection_f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics_path = Path(__file__).resolve().parent / "diagnosis_artifacts" / "lstm_metrics.json"
    metrics_path.parent.mkdir(exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return predictions, metrics


def render():
    st.header("Practice with Sample Data")
    st.caption("This computer-generated sample demonstrates the checking screen. It does not prove how a real pump will perform.")
    st.info("First, the system learns what normal readings look like. Then it checks separate sample readings. The first 300 readings from each pump are used to learn that pump's usual pattern.")
    required = (TRAIN_FILE, CALIBRATION_FILE, TEST_FILE)
    if not all(path.exists() for path in required):
        st.error(f"Practice sample files were not found: {DATA_DIR}")
        return

    versions = tuple(path.stat().st_mtime_ns for path in required)
    if st.button("Prepare the practice check", key="synthetic_train", type="primary"):
        train_and_calibrate.clear()
        st.session_state.synthetic_ready = True
    if not st.session_state.get("synthetic_ready"):
        st.info("Press the button to let the system learn from normal sample readings and set an alert limit. Then you can replay a test pump.")
        return

    try:
        with st.spinner("Learning from sample readings and preparing the check..."):
            predictions, metrics = train_and_calibrate(*versions)
    except Exception as exc:
        st.error(f"The practice check could not be prepared: {exc}")
        return

    st.warning(
        f'In this practice sample, the system marked only {metrics["fault_detection_rate"]:.1%} of fault-labeled readings as unusual. '
        "It may miss many sample faults, so do not rely on it to check a real pump."
    )
    st.caption(f'Checked {metrics["test_rows"]:,} readings from {metrics["test_pumps"]} sample pumps. This is generated practice data.')
    with st.expander("More about these results"):
        a, b = st.columns(2)
        a.metric("Fault readings marked unusual", f'{metrics["fault_detection_rate"]:.1%}', help="Of readings labeled as faults in the sample, how many the system marked as unusual.")
        b.metric("Normal readings flagged by mistake", f'{metrics["healthy_false_alarm_rate"]:.1%}', help="Of normal sample readings, how many the system incorrectly flagged.")
        c, d = st.columns(2)
        c.metric("Alert limit", f'{metrics["threshold"]:.2f}', help="An alert may appear when the reading stays above this limit. This number is not a fault probability.")
        d.metric("Readings checked", f'{metrics["scored_windows"]:,}')
        x, y = st.columns(2)
        x.metric("Temporary changes flagged", f'{metrics["benign_transient_alarm_rate"]:.1%}', help="These are short changes labeled as normal, not pump faults.")
        y.metric("Sensor glitches flagged", f'{metrics["sensor_glitch_alarm_rate"]:.1%}', help="These are bad sensor readings, not pump faults.")

    pump_ids = sorted(predictions["pump_id"].unique())
    pump_id = st.selectbox("Choose a sample pump", pump_ids, key="synthetic_pump")
    pump = predictions[predictions["pump_id"] == pump_id].sort_values("reading_idx").reset_index(drop=True)
    token = f"{pump_id}:{versions}"
    if st.session_state.get("synthetic_token") != token:
        st.session_state.update(synthetic_token=token, synthetic_cursor=0, synthetic_running=False)
    a, b, c, d = st.columns([1, 1, 1, 2])
    if a.button("Start / Continue", key="synthetic_start", type="primary", disabled=st.session_state.synthetic_cursor >= len(pump)):
        st.session_state.synthetic_running = True
    if b.button("Pause", key="synthetic_pause"):
        st.session_state.synthetic_running = False
    if c.button("Start over", key="synthetic_reset"):
        st.session_state.update(synthetic_cursor=0, synthetic_running=False)
    batch = d.selectbox("Readings to show per update", [1, 5, 10, 25], key="synthetic_batch")

    @st.fragment(run_every="1s")
    def replay():
        if st.session_state.synthetic_running:
            st.session_state.synthetic_cursor = min(len(pump), st.session_state.synthetic_cursor + batch)
            if st.session_state.synthetic_cursor == len(pump):
                st.session_state.synthetic_running = False
        n = st.session_state.synthetic_cursor
        state = "Complete" if n == len(pump) else ("Running" if st.session_state.synthetic_running else "Paused" if n else "Ready")
        st.progress(n / len(pump), text=f"{state} · {pump_id}: {n:,} of {len(pump):,} readings")
        if not n:
            st.info("Press Start / Continue to show this pump's readings.")
            return
        row = pump.iloc[n - 1]
        a, b, c, d = st.columns(4)
        a.metric("Reading number", f'{int(row.reading_idx) + 1:,}')
        b.metric("How unusual is it?", "Learning this pump's usual pattern" if pd.isna(row.smoothed_score) else f"{row.smoothed_score:.2f}", help="This shows how different the reading is from the usual pattern. It is not a fault percentage.")
        c.metric("Alert limit", f"{metrics['threshold']:.2f}", help="An alert may appear if the score stays above this limit for several readings.")
        output_text = {"WARM-UP": "Learning the usual pattern", "CALIBRATING": "Learning the usual pattern", "ANOMALY": "Different from usual", "NORMAL": "Looks usual"}.get(row.prediction, row.prediction)
        d.metric("Result for this reading", output_text)
        if row.is_fault:
            st.error(f"Sample label says: {row.simulated_fault_type.replace('_', ' ')}. This is a generated example, not a real diagnosis.")
        elif row.is_sensor_glitch:
            st.warning(f"The sample contains a sensor glitch ({row.glitch_type}); it is not labeled as a pump fault.")
        elif row.is_benign_transient:
            st.info("The sample contains a short temporary change, labeled as normal.")
        elif row.alert:
            st.error("Several readings have been unusually different. Check the pump and its sensor.")
        else:
            st.success("The sample does not label this reading as a fault.")
        recent = pump.iloc[max(0, n - 250):n]
        chart_rows = recent.dropna(subset=["smoothed_score"])
        if chart_rows.empty:
            st.info(f"Getting started: the first {BASELINE_ROWS} readings are used to learn this pump's usual pattern.")
        else:
            chart = chart_rows.set_index("reading_idx")[["smoothed_score"]].assign(threshold=metrics["threshold"])
            st.caption("One line shows how different readings are from usual; the other shows the alert limit. Readings above the limit may be unusual.")
            st.line_chart(chart)
        with st.expander("More details (sensor readings and sample labels)"):
            st.caption("This section shows sensor numbers and the answer already recorded in the sample. The system does not use those answers when checking readings.")
            detail = pd.DataFrame([{
                "Reading number": int(row.reading_idx) + 1,
                "Time": row.timestamp,
                "Sample says fault?": "Yes" if row.is_fault else "No",
                "Sample fault name": row.simulated_fault_type.replace("_", " "),
                "Sensor glitch?": "Yes" if row.is_sensor_glitch else "No",
                "Temporary change?": "Yes" if row.is_benign_transient else "No",
            }])
            st.dataframe(detail, hide_index=True)
            st.caption("Sensor readings")
            st.dataframe(pd.DataFrame([{name.replace('_', ' '): row[name] for name in FEATURES}]), hide_index=True)
            columns = ["reading_idx", "timestamp", "prediction", "alert", "simulated_fault_type",
                       "simulated_fault_severity", "is_benign_transient", "is_sensor_glitch", "glitch_type"]
            history = recent[columns].iloc[::-1].rename(columns={
                "reading_idx": "Reading number", "timestamp": "Time", "prediction": "System result",
                "alert": "Alert?", "simulated_fault_type": "Sample fault", "simulated_fault_severity": "Fault severity",
                "is_benign_transient": "Temporary change?", "is_sensor_glitch": "Sensor glitch?", "glitch_type": "Glitch type",
            })
            st.dataframe(history, hide_index=True)

    replay()
