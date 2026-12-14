from pathlib import Path
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from diagnosis import ROOT, SOURCE, OUT, FEATURES, TARGETS, train, infer, validate

@st.cache_resource
def load_models(version):
    return joblib.load(OUT / 'models.joblib')

def render():
    st.header('Pump fault diagnosis & unlabelled replay')
    st.write('Detect unusual readings and identify possible current faults. This lab is separate from the Q45 LSTM simulator.')
    st.warning('No timestamps or future failure outcomes exist in this CSV. Current fault probabilities are NOT chances of failure tomorrow. Dataset provenance and sensor units have not been verified.')
    st.info('Data audit: depth-3 decision trees reproduce all six supplied fault flags on this CSV exactly. Labels appear consistent with simple sensor thresholds; high accuracy may reflect learning those rules, not physical diagnosis validation.')
    st.caption(f'Source: {SOURCE} • 20,000 rows • 6 sensor/operating inputs • 6 independent fault labels • CPU training')
    if st.button('Train / rebuild diagnosis models', key='diag_train'):
        with st.spinner('Training on pumps 1–3; tuning on pump 4; evaluating on pump 5…'):
            train()
        load_models.clear()
        st.session_state.diag_running = False
        st.session_state.diag_cursor = 0
        st.success('Models and separate test metrics saved.')
    if not (OUT / 'models.joblib').exists():
        st.info('Train the models to enable evaluation and replay. Existing simulator is unaffected.')
        return
    model = load_models((OUT / 'models.joblib').stat().st_mtime_ns)
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != model['source_sha256']:
        st.error('Dataset changed since training. Rebuild models before using this lab.'); return
    metrics = json.loads((OUT / 'metrics.json').read_text())
    with st.expander('Training / validation / testing and measured accuracy', expanded=True):
        st.dataframe(pd.DataFrame([{ 'split': k, 'rows': v['rows'], 'percent': v['percent'], 'all_faults_exact_match_%': 100*v['exact_match_accuracy'], 'macro_F1': v['macro_f1'], 'anomaly_recall': v['anomaly']['recall'], 'anomaly_precision': v['anomaly']['precision']} for k,v in metrics.items()]), hide_index=True)
        st.caption('Train: pump IDs 1,2,3. Validation: pump 4. Test: pump 5. Exact match requires all six fault flags to be correct. Unknown data origin means these scores do not establish real-world performance.')
        st.dataframe(pd.DataFrame(metrics['test']['faults']).T)
        st.caption('Isolation Forest learns normal training rows only; threshold = 99th percentile of normal validation anomaly scores. Fault probabilities are uncalibrated forest estimates, not guaranteed percentages.')
        st.warning(f"Isolation Forest detects only {metrics['test']['anomaly']['recall']:.1%} of labelled test faults. A NO anomaly result does not mean no fault. The fault classifier runs independently.")
    source = st.radio('Unlabelled readings source', ['Held-out pump 5 replay', 'Upload CSV'], key='diag_source')
    uploaded = st.file_uploader('Upload sensor readings; labels are ignored', type='csv', key='diag_upload') if source == 'Upload CSV' else None
    try:
        if source == 'Upload CSV' and uploaded is None: return
        raw = uploaded.getvalue() if uploaded else (OUT / 'unlabelled_replay.csv').read_bytes()
        import io
        df = pd.read_csv(io.BytesIO(raw))
        x = validate(df)
        if set(df) - set(FEATURES): st.info('Only the six sensor/operating columns are used. IDs and all labels are excluded.')
    except Exception as exc:
        st.error(f'Invalid readings: {exc}'); return
    token = hashlib.sha256(raw).hexdigest()
    if st.session_state.get('diag_token') != token:
        st.session_state.update(diag_token=token, diag_cursor=0, diag_running=False)
    st.caption('Replay emits existing rows at wall-clock intervals. File order is not verified physical time; this is not a real sensor connection or a temporal forecasting benchmark.')
    a,b,c = st.columns(3)
    if a.button('Start / resume replay', key='diag_start'): st.session_state.diag_running=True
    if b.button('Pause replay', key='diag_pause'): st.session_state.diag_running=False
    if c.button('Reset replay', key='diag_reset'): st.session_state.update(diag_cursor=0, diag_running=False)
    batch = st.select_slider('Rows per second', [1,5,10,25], value=5, key='diag_speed')
    st.download_button('Download label-free replay CSV', x.to_csv(index=False), 'pump_unlabelled_readings.csv', key='diag_csv')

    @st.fragment(run_every='1s')
    def replay():
        if st.session_state.get('diag_running'):
            st.session_state.diag_cursor=min(len(x), st.session_state.diag_cursor+batch)
            if st.session_state.diag_cursor == len(x): st.session_state.diag_running=False
        n=st.session_state.get('diag_cursor',0)
        st.progress(n/len(x), text=f'{n}/{len(x)} rows processed')
        if not n: st.info('Start replay to see sensor readings and model predictions.'); return
        recent=x.iloc[max(0,n-100):n]
        pred=infer(model,recent)
        last=pred.iloc[-1]
        a,b,c=st.columns(3)
        a.metric('Anomaly', 'YES' if last.anomaly else 'NO')
        b.metric('Anomaly score',f'{last.anomaly_score:.4f}')
        c.metric('Threshold',f'{model["anomaly_threshold"]:.4f}')
        st.subheader('Possible current faults: '+last.likely_faults.replace('_',' '))
        if last.inspection_alert: st.warning('Inspection alert: known fault, unusual reading, or outside-range input detected. This is not a confirmed physical diagnosis.')
        else: st.success('No known fault or statistical anomaly detected in this reading; not a safety guarantee.')
        if last.outside_training_range: st.warning('Outside training feature range: diagnosis may be unreliable. Inspection required.')
        if last.anomaly and last.likely_faults == 'No known fault flagged': st.warning('Unusual reading without a known fault match; investigate rather than assume healthy.')
        st.dataframe(pd.DataFrame({'fault':[t.removeprefix('Is_') for t in TARGETS], 'model_probability_%':[100*last[t.removeprefix('Is_')+'_probability'] for t in TARGETS], 'decision_threshold_%':100*model['thresholds']}), hide_index=True)
        st.dataframe(recent.tail(1), hide_index=True)
        st.line_chart(pred[['anomaly_score']].assign(threshold=model['anomaly_threshold']))
        with st.expander('Recent predictions and export'):
            st.dataframe(pred)
            st.download_button('Export processed predictions',pd.concat([x.iloc[:n].reset_index(drop=True),infer(model,x.iloc[:n])],axis=1).to_csv(index=False),'pump_predictions.csv',key='diag_predictions')
    replay()
    with st.expander('Future: explicit what-if scenario — NOT a forecast'):
        st.write('Choose a hypothetical sensor change from the last replayed reading. The classifier evaluates that assumed future reading. There are no future-event labels to validate a true forecast or failure probability.')
        feature=st.selectbox('Sensor to change',FEATURES,key='diag_whatif_feature')
        change=st.slider('Hypothetical change (%)',-50,100,20,key='diag_whatif_change')
        if st.button('Evaluate hypothetical reading',key='diag_whatif'):
            n=max(1,st.session_state.get('diag_cursor',0))
            row=x.iloc[[min(n-1,len(x)-1)]].copy()
            row[feature]*=1+change/100
            st.dataframe(row)
            st.dataframe(infer(model,row))
            st.caption('Conditional model output only. No probability that this hypothetical scenario will occur is estimated.')
