"""Model Performance Dashboard - Shows accuracy, errors, and metrics for all models."""
import json
import pandas as pd
import streamlit as st
from pathlib import Path
import joblib
import numpy as np

DIAG_ARTIFACTS = Path(__file__).resolve().parent / 'diagnosis_artifacts'
SYNTHETIC_DIR = Path(__file__).resolve().parent / "datasets" / "q45_synthetic"

def load_diagnosis_metrics():
    """Load diagnosis model metrics from JSON."""
    metrics_path = DIAG_ARTIFACTS / 'metrics.json'
    if metrics_path.exists():
        return json.loads(metrics_path.read_text())
    return None

def load_synthetic_metrics():
    """Load synthetic/LSTM model metrics if available."""
    # This would be computed during the synthetic replay training
    # We'll compute fresh or load from a saved file
    return None

def render_diagnosis_performance():
    """Render diagnosis model (RandomForest + IsolationForest) performance."""
    st.header("Diagnosis Model Performance")
    st.caption("Results below use held-out labeled data. They do not measure accuracy on the CSV currently being replayed.")

    metrics = load_diagnosis_metrics()
    if not metrics:
        st.warning("No diagnosis metrics found. Train the model first in the 'Check Pump Readings' tab.")
        return

    st.subheader("Held-Out Test Results")
    test_metrics = metrics['test']
    exact_wrong_rows = round(test_metrics['rows'] * (1 - test_metrics['exact_match_accuracy']))
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("All six labels correct", f"{test_metrics['exact_match_accuracy']:.2%}", help="A row counts as correct only when all six fault labels match.")
    col2.metric("Rows with any label error", f"{exact_wrong_rows:,} / {test_metrics['rows']:,}")
    col3.metric("Faults found", f"{test_metrics['known_fault_detection']['recall']:.1%}", help="Recall: share of rows with one or more known faults that the classifier flagged.")
    col4.metric("False fault alerts", f"{1 - test_metrics['known_fault_detection']['precision']:.1%}", help="Share of fault alerts that were incorrect, calculated as 1 minus precision.")
    st.caption("Test set: held-out Pump 5, not used to fit the model or tune its decision thresholds.")
    st.warning("The source data's labels appear closely tied to sensor-value cutoffs, and their origin is unverified. These high test scores describe this dataset; they are not evidence of real-pump accuracy.")

    st.subheader("Overall Fault Detection Errors")
    truth_path = DIAG_ARTIFACTS / 'replay_truth_evaluation_only.csv'
    prediction_path = DIAG_ARTIFACTS / 'test_predictions.csv'
    model_path = DIAG_ARTIFACTS / 'models.joblib'
    if truth_path.exists() and prediction_path.exists() and model_path.exists():
        truth = pd.read_csv(truth_path)
        predictions = pd.read_csv(prediction_path)
        model = joblib.load(model_path)
        actual_fault = truth[[name for name in truth.columns if name.startswith('Is_')]].any(axis=1)
        predicted_fault = predictions['known_fault_detected'].astype(bool)
        actual_array = actual_fault.to_numpy()
        predicted_array = predicted_fault.to_numpy()
        tp = int((actual_array & predicted_array).sum())
        fp = int((~actual_array & predicted_array).sum())
        fn = int((actual_array & ~predicted_array).sum())
        tn = int((~actual_array & ~predicted_array).sum())
        error_frame = pd.DataFrame([
            {'Actual result': 'Fault present', 'Predicted fault': tp, 'Predicted no fault': fn},
            {'Actual result': 'No fault', 'Predicted fault': fp, 'Predicted no fault': tn},
        ]).set_index('Actual result')
        st.dataframe(error_frame, width='stretch')
        st.caption(f"True positives: {tp} · False alarms: {fp} · Missed fault rows: {fn} · Correct no-fault rows: {tn}")
    else:
        st.info("Error counts are unavailable. Rebuild the diagnosis model to regenerate held-out predictions and labels.")

    # Show split results separately; only the held-out test is a final generalization check.
    with st.expander("Training and validation split results"):
        split_df = pd.DataFrame([
        {
            'Split': k.capitalize(),
            'Rows': v['rows'],
            '% of Data': f"{v['percent']:.1f}%",
            'Exact Match Accuracy': f"{v['exact_match_accuracy']*100:.2f}%",
            'Macro F1': f"{v['macro_f1']:.4f}",
            'Fault Detection Recall': f"{v['known_fault_detection']['recall']*100:.1f}%",
            'Anomaly Recall': f"{v['anomaly']['recall']*100:.1f}%",
        }
        for k, v in metrics.items()
        ])
        st.dataframe(split_df, hide_index=True, width='stretch')

    st.subheader("Errors by Fault Type")
    test_faults = metrics['test']['faults']
    fault_rows = []
    if truth_path.exists() and prediction_path.exists() and model_path.exists():
        truth = pd.read_csv(truth_path)
        predictions = pd.read_csv(prediction_path)
        model = joblib.load(model_path)
        for i, (name, values) in enumerate(test_faults.items()):
            target = f'Is_{name}'
            probability = predictions[f'{name}_probability'].to_numpy()
            predicted = probability >= model['thresholds'][i]
            actual = truth[target].to_numpy().astype(bool)
            fault_rows.append({
                'Fault type': name.replace('_', ' '),
                'Correctly found': int((actual & predicted).sum()),
                'False alarms': int((~actual & predicted).sum()),
                'Missed': int((actual & ~predicted).sum()),
                'Precision': f"{values['precision']:.1%}",
                'Recall': f"{values['recall']:.1%}",
                'F1 score': f"{values['f1']:.1%}",
                'Actual fault rows': values['support'],
            })
        st.dataframe(pd.DataFrame(fault_rows), hide_index=True, width='stretch')
    else:
        st.info("Per-fault error counts are unavailable. Rebuild the diagnosis model to regenerate held-out artifacts.")

    st.subheader("Unusual-Reading Detector")
    anomaly = metrics['test']['anomaly']
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Accuracy", f"{anomaly['accuracy']*100:.1f}%")
    a2.metric("Precision", f"{anomaly['precision']*100:.1f}%")
    a3.metric("Recall", f"{anomaly['recall']*100:.1f}%")
    a4.metric("F1", f"{anomaly['f1']*100:.1f}%")

    if truth_path.exists() and prediction_path.exists():
        truth = pd.read_csv(truth_path)
        predictions = pd.read_csv(prediction_path)
        actual_unusual = truth[[name for name in truth.columns if name.startswith('Is_')]].any(axis=1).to_numpy()
        predicted_unusual = predictions['anomaly'].astype(bool).to_numpy()
        anomaly_errors = pd.DataFrame([
            {'Actual result': 'Labeled fault', 'Flagged unusual': int((actual_unusual & predicted_unusual).sum()), 'Not flagged': int((actual_unusual & ~predicted_unusual).sum())},
            {'Actual result': 'Normal row', 'Flagged unusual': int((~actual_unusual & predicted_unusual).sum()), 'Not flagged': int((~actual_unusual & ~predicted_unusual).sum())},
        ]).set_index('Actual result')
        st.dataframe(anomaly_errors, width='stretch')
    st.warning("This detector misses most labeled faults in the held-out test (about 84%). The known-fault classifier above is a separate model and has different results.")

    # Thresholds
    st.subheader("Decision limits")
    if model_path.exists():
        model = joblib.load(model_path)
        thresholds = model['thresholds']
        threshold_df = pd.DataFrame([
            {'Fault type': TARGETS[i].replace('Is_', '').replace('_', ' '), 'Limit (%)': f"{thresholds[i]*100:.1f}%"}
            for i in range(len(TARGETS))
        ])
        st.dataframe(threshold_df, hide_index=True, width='stretch')
        st.caption("These limits were selected using the validation pump. They decide when to flag a possible fault; they are not probability calibration.")

    with st.expander("Training data ranges"):
        if model_path.exists():
            model = joblib.load(model_path)
            ranges = pd.DataFrame({
                'Sensor input': model['features'],
                'Training minimum': model['minimum'],
                'Training maximum': model['maximum'],
            })
            st.dataframe(ranges, hide_index=True, width='stretch')

# Targets for diagnosis model
TARGETS = ['Is_Overheating', 'Is_Bearing_Wear', 'Is_Cavitation', 'Is_Leakage', 'Is_Blockage', 'Is_Impeller_Wear']

def render_lstm_performance():
    """Render LSTM Autoencoder performance from synthetic replay."""
    st.header("LSTM Performance (Synthetic Test)")
    st.caption("These results measure the synthetic practice dataset only, not real pump performance.")

    # Check if we have saved metrics
    metrics_path = Path(__file__).resolve().parent / 'diagnosis_artifacts' / 'lstm_metrics.json'

    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        _render_lstm_metrics(metrics)
    else:
        st.info("Open **Practice with Sample Data** and run the practice check. Its held-out results will appear here after evaluation finishes.")
        st.caption("The LSTM checks a window of readings and is evaluated only after its healthy baseline and alert limit are set.")

def _render_lstm_metrics(metrics):
    """Render LSTM metrics once computed."""
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test accuracy", f'{metrics.get("fault_detection_accuracy", 0):.1%}', help="Share of test windows correctly marked fault or no fault. High accuracy can be misleading when most rows are normal.")
    col2.metric("Fault recall", f'{metrics.get("fault_detection_recall", metrics["fault_detection_rate"]):.1%}', help="Share of fault-labeled windows the model detected.")
    col3.metric("Fault precision", f'{metrics.get("fault_detection_precision", 0):.1%}', help="Share of model fault alerts that match a fault label.")
    col4.metric("Fault F1", f'{metrics.get("fault_detection_f1", 0):.1%}', help="A combined measure of fault precision and recall.")

    errors = metrics.get("fault_detection_errors")
    if errors:
        st.subheader("Test errors")
        error_table = pd.DataFrame([
            {"Actual result": "Fault present", "Model said fault": errors["true_positive"], "Model said no fault": errors["false_negative"]},
            {"Actual result": "No fault", "Model said fault": errors["false_positive"], "Model said no fault": errors["true_negative"]},
        ]).set_index("Actual result")
        st.dataframe(error_table, width='stretch')
        st.caption(f"Missed faults: {errors['false_negative']} · False alarms: {errors['false_positive']} · Correct detections: {errors['true_positive']} · Correct normal readings: {errors['true_negative']}")

    st.subheader("Other sample cases")
    extra1, extra2 = st.columns(2)
    extra1.metric("Normal readings flagged", f'{metrics["healthy_false_alarm_rate"]:.1%}')
    extra2.metric("Sensor glitches flagged", f'{metrics["sensor_glitch_alarm_rate"]:.1%}')
    st.caption("Normal-reading false-alarm rate excludes labeled sensor glitches. Benign temporary-change alarm rate: "
               f'{metrics["benign_transient_alarm_rate"]:.1%} · Sensor-glitch alarm rate: {metrics["sensor_glitch_alarm_rate"]:.1%}.')

    st.subheader("Training details")
    d1, d2, d3 = st.columns(3)
    d1.metric("Training passes", metrics['epochs'])
    d2.metric("Alert limit", f'{metrics["threshold"]:.4f}')
    d3.metric("Test windows checked", f'{metrics["scored_windows"]:,}')

    st.warning("This LSTM uses generated sample data. Its fault patterns are assumptions, not validated Q45 behavior. These metrics do not establish real-world accuracy.")

def render_data_overview():
    """Show dataset overview and validation."""
    st.header("📁 Dataset Overview")

    # Diagnosis dataset
    st.subheader("Diagnosis Dataset (pump_faults_labeled.csv)")
    source_path = Path(__file__).resolve().parent / 'datasets' / 'pump_diagnosis' / 'pump_faults_labeled.csv'
    if source_path.exists():
        df = pd.read_csv(source_path)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", f"{len(df):,}")
        c2.metric("Unique Pumps", df['Pump_ID'].nunique() if 'Pump_ID' in df else "N/A")
        c3.metric("Fault Types", "6" if 'Fault_Type' in df else "N/A")

        if 'Fault_Type' in df:
            st.write("**Fault Type Distribution:**")
            fault_counts = df['Fault_Type'].value_counts()
            st.bar_chart(fault_counts)

    # Synthetic dataset validation
    st.subheader("Synthetic Q45 Dataset Validation")
    validation_path = Path(__file__).resolve().parent / 'validation_report.md'
    if validation_path.exists():
        with st.expander("View Full Validation Report (25 checks)"):
            st.markdown(validation_path.read_text())

def render():
    """Main render function for model performance tab."""
    st.title("📊 Model Performance Dashboard")
    st.caption("Accuracy, errors, thresholds, and metrics for all models in this project.")

    tab1, tab2, tab3 = st.tabs(["Diagnosis Model (RF+ISO)", "LSTM Autoencoder (Q45)", "Dataset Overview"])

    with tab1:
        render_diagnosis_performance()

    with tab2:
        render_lstm_performance()

    with tab3:
        render_data_overview()
