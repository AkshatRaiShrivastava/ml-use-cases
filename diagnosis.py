"""Independent labelled-pump lab. No dependency on the existing simulator."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'datasets' / 'pump_diagnosis' / 'pump_faults_labeled.csv'
OUT = ROOT / 'diagnosis_artifacts'
FEATURES = ['Temperature', 'Vibration', 'Pressure', 'Flow_Rate', 'RPM', 'Operational_Hours']
TARGETS = ['Is_Overheating', 'Is_Bearing_Wear', 'Is_Cavitation', 'Is_Leakage', 'Is_Blockage', 'Is_Impeller_Wear']

def validate(frame):
    missing = set(FEATURES) - set(frame)
    if missing:
        raise ValueError(f'Missing sensor columns: {sorted(missing)}')
    x = frame[FEATURES].apply(pd.to_numeric, errors='raise')
    if not len(x) or not np.isfinite(x.to_numpy()).all():
        raise ValueError('Readings must be nonempty, numeric and finite; missing values are not silently filled.')
    return x

def probabilities(model, x):
    result = []
    for classes, p in zip(model.classes_, model.predict_proba(x)):
        result.append(p[:, list(classes).index(1)] if 1 in classes else np.zeros(len(x)))
    return np.column_stack(result)

def binary_metrics(y, prediction):
    return dict(accuracy=float(accuracy_score(y, prediction)), precision=float(precision_score(y, prediction, zero_division=0)), recall=float(recall_score(y, prediction, zero_division=0)), f1=float(f1_score(y, prediction, zero_division=0)))

def train():
    d = pd.read_csv(SOURCE)
    x = validate(d)
    y = d[TARGETS]
    if not y.isin([0, 1]).all().all() or not (y.sum(axis=1) == d.Fault_Count).all():
        raise ValueError('Inconsistent fault flags/counts')
    if not ((y.sum(axis=1) == 0) == d.Fault_Type.eq('Normal')).all():
        raise ValueError('Normal label conflicts with fault flags')
    masks = {'train': d.Pump_ID.isin([1, 2, 3]), 'validation': d.Pump_ID.eq(4), 'test': d.Pump_ID.eq(5)}
    if not all(m.any() for m in masks.values()) or not np.all(sum(m.astype(int) for m in masks.values()) == 1):
        raise ValueError('Expected pump IDs 1–5 for disjoint pump split')
    tr, va, te = (masks[k] for k in ['train', 'validation', 'test'])
    rf = RandomForestClassifier(n_estimators=180, max_depth=14, min_samples_leaf=4, random_state=42, n_jobs=-1)
    rf.fit(x[tr], y[tr])
    pv = probabilities(rf, x[va])
    # Tune decision thresholds only on validation pump; test is untouched.
    thresholds = np.array([max(np.linspace(.1, .9, 17), key=lambda t: f1_score(y.loc[va, c], pv[:, j] >= t, zero_division=0)) for j, c in enumerate(TARGETS)])
    normal = y.sum(axis=1).eq(0)
    iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
    iso.fit(x[tr & normal])
    threshold = float(np.quantile(-iso.score_samples(x[va & normal]), .99))
    metrics = {}
    for name, mask in masks.items():
        p = probabilities(rf, x[mask]); pred = p >= thresholds
        details = {}
        for j, c in enumerate(TARGETS):
            details[c.removeprefix('Is_')] = {**binary_metrics(y.loc[mask, c], pred[:, j]), 'support': int(y.loc[mask, c].sum()), 'roc_auc': float(roc_auc_score(y.loc[mask, c], p[:, j])) if y.loc[mask, c].nunique() == 2 else None}
        metrics[name] = {'rows': int(mask.sum()), 'percent': float(mask.mean()*100), 'exact_match_accuracy': float(accuracy_score(y[mask], pred)), 'macro_f1': float(f1_score(y[mask], pred, average='macro', zero_division=0)), 'faults': details, 'known_fault_detection': binary_metrics(~normal[mask], pred.any(axis=1)), 'anomaly': binary_metrics(~normal[mask], -iso.score_samples(x[mask]) > threshold)}
    bundle = {'rf': rf, 'iso': iso, 'thresholds': thresholds, 'anomaly_threshold': threshold, 'minimum': x[tr].min(), 'maximum': x[tr].max(), 'features': FEATURES, 'targets': TARGETS, 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
    OUT.mkdir(exist_ok=True)
    joblib.dump(bundle, OUT / 'models.joblib')
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    # Rows remain in supplied order, not a claimed chronological trajectory.
    x[te].to_csv(OUT / 'unlabelled_replay.csv', index=False)
    d.loc[te, ['Pump_ID'] + TARGETS].to_csv(OUT / 'replay_truth_evaluation_only.csv', index=False)
    prediction = infer(bundle, x[te])
    prediction.to_csv(OUT / 'test_predictions.csv', index=False)
    print(json.dumps(metrics, indent=2))
    return bundle, metrics

def infer(bundle, frame):
    x = validate(frame)
    p = probabilities(bundle['rf'], x)
    flags = p >= bundle['thresholds']
    scores = -bundle['iso'].score_samples(x)
    out = pd.DataFrame({'anomaly_score': scores, 'anomaly': scores > bundle['anomaly_threshold']})
    out['outside_training_range'] = ((x < bundle['minimum']) | (x > bundle['maximum'])).any(axis=1).to_numpy()
    names = [c.removeprefix('Is_') for c in TARGETS]
    out['likely_faults'] = [', '.join(n for n, flag in zip(names, row) if flag) or 'No known fault flagged' for row in flags]
    out['known_fault_detected'] = flags.any(axis=1)
    out['inspection_alert'] = out['anomaly'] | out['known_fault_detected'] | out['outside_training_range']
    for j, name in enumerate(names): out[name + '_probability'] = p[:, j]
    return out

if __name__ == '__main__':
    train()
