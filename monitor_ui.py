"""Read-only operator interface: uploaded readings never train the models."""
import hashlib
import io
import joblib
import pandas as pd
import streamlit as st
from diagnosis import ROOT, OUT, FEATURES, TARGETS, validate, infer

DEFAULT = ROOT / 'datasets' / 'pump_monitoring' / 'pump_readings_unlabeled_balanced.csv'

def parse_readings(raw):
    frame = pd.read_csv(io.BytesIO(raw))
    x = validate(frame).reset_index(drop=True)
    ids = frame['Pump_ID'].fillna('Unknown').astype(str).reset_index(drop=True) if 'Pump_ID' in frame else pd.Series(['Unknown']*len(x))
    return x, ids

@st.cache_resource
def load_model(version):
    return joblib.load(OUT / 'models.joblib')

def render():
    st.title('Check Pump Readings')
    st.caption('Review the readings in a CSV file one step at a time.')
    path = OUT / 'models.joblib'
    if not path.exists():
        st.error('The checking system is not ready. Please contact the administrator.'); return
    try:
        version=path.stat().st_mtime_ns
        model=load_model(version)
    except Exception as exc:
        st.error(f'The checking system could not be loaded: {exc}'); return
    with st.container(border=True):
        st.markdown('**Choose the sample file or upload a CSV of your pump readings.**')
        uploaded=st.file_uploader('Upload a CSV of pump readings', type=['csv'], key='scada_upload')
        if st.button('Use the sample file', disabled=not DEFAULT.exists()):
            st.session_state.scada_local=True
        if uploaded is not None:
            raw=uploaded.getvalue(); name=uploaded.name
        elif st.session_state.get('scada_local',False):
            raw=DEFAULT.read_bytes(); name=DEFAULT.name
        else:
            st.info('No file selected yet. Upload a CSV above or choose the sample file.'); return
        try:
            x,ids=parse_readings(raw)
        except Exception as exc:
            st.session_state.scada_running=False
            st.error(f'This CSV could not be read: {exc}'); return
        token=hashlib.sha256(raw).hexdigest()+str(version)
        if st.session_state.get('scada_token') != token:
            st.session_state.update(scada_token=token,scada_cursor=0,scada_running=False)
        st.caption(f'File: {name} · Readings: {len(x):,} · Pumps: {ids.nunique()}')
        a,b,c,d=st.columns([1,1,1,2])
        if a.button('Start / Continue',key='scada_start',type='primary',disabled=st.session_state.scada_cursor>=len(x)):
            st.session_state.scada_running=True
        if b.button('Pause',key='scada_pause'): st.session_state.scada_running=False
        if c.button('Start over',key='scada_reset'): st.session_state.update(scada_running=False,scada_cursor=0)
        batch=d.selectbox('Readings to check per update', [1,5,10,25],key='scada_batch')
        decision_mode=st.radio('How should the result be decided?', ['Group recent readings', 'Latest reading'], horizontal=True, key='scada_decision_mode')
        decision_batch_size=1
        if decision_mode == 'Group recent readings':
            decision_batch_size=st.selectbox('Readings in each group', [5,10,20], index=0, key='scada_decision_batch_size')
    st.info('This checks each reading for signs of a current fault. It does not predict future breakdowns. Percentages are estimates, not confirmed diagnoses.')
    if decision_mode == 'Group recent readings':
        st.caption('Group mode is selected by default. It uses the latest rows for the same pump, in CSV order. A result is shown when most readings agree. This may reduce flicker, but does not guarantee better accuracy and may miss short faults. Check timestamps and row order before relying on a batch.')

    @st.fragment(run_every='1s')
    def live():
        if st.session_state.scada_running:
            st.session_state.scada_cursor=min(len(x),st.session_state.scada_cursor+batch)
            if st.session_state.scada_cursor==len(x): st.session_state.scada_running=False
        n=st.session_state.scada_cursor
        state='Complete' if n==len(x) else ('Running' if st.session_state.scada_running else 'Paused' if n else 'Ready')
        st.progress(n/len(x),text=f'{state} · {n:,} of {len(x):,} readings')
        if not n:
            st.info('The file is ready. Press Start / Continue to begin checking.'); return
        start=max(0,n-100)
        recent=x.iloc[start:n]
        current_pump=ids.iloc[n-1]
        if decision_mode == 'Group recent readings':
            same_pump_positions=ids.iloc[:n][ids.iloc[:n].eq(current_pump)].index[-decision_batch_size:]
        else:
            same_pump_positions=pd.Index([n-1])
        decision_x=x.iloc[same_pump_positions]
        decision_count=len(decision_x)
        if decision_mode == 'Group recent readings' and decision_count < decision_batch_size:
            a,b=st.columns(2)
            a.metric('Pump',current_pump)
            b.metric('Readings collected for this group',f'{decision_count} of {decision_batch_size}')
            st.info('Waiting for more readings from this pump. A group result will appear when the batch is full.')
            return
        decision_results=infer(model,decision_x)
        decision_count=len(decision_results)
        mean_probabilities=decision_results[[name.removeprefix('Is_')+'_probability' for name in TARGETS]].mean()
        per_reading_flags=decision_results[[name.removeprefix('Is_')+'_probability' for name in TARGETS]].to_numpy() >= model['thresholds']
        fault_votes=per_reading_flags.mean(axis=0)
        batch_fault_flags=fault_votes >= 0.5
        known_fault_detected=bool(batch_fault_flags.any())
        names=[t.removeprefix('Is_') for t in TARGETS]
        likely_faults=', '.join(name for name, flagged in zip(names,batch_fault_flags) if flagged) or 'No likely fault match'
        anomaly_votes=float(decision_results.anomaly.mean())
        anomaly=anomaly_votes >= 0.5
        outside_training_range=bool(decision_results.outside_training_range.any())
        abnormal=bool(anomaly or known_fault_detected or outside_training_range)
        a,b,c=st.columns(3)
        a.metric('Pump',current_pump)
        b.metric('Possible issue?', 'Yes' if abnormal else 'No')
        c.metric('Readings used', decision_count)
        if known_fault_detected: st.error('Most readings show possible signs of: '+likely_faults+'. Please check this pump.')
        elif anomaly: st.warning('Most readings look different from usual. The reason is unknown; please check the pump.')
        elif outside_training_range: st.warning('At least one reading is very different from the sample data, so the result may not be reliable.')
        else: st.success('Most readings show no clear issue. This does not guarantee that the pump is healthy.')
        if outside_training_range and abnormal: st.warning('One or more readings are outside the range the system has seen before, so estimates may be wrong.')
        st.subheader('Possible fault matches')
        st.caption('Percentage is the average match across the readings shown. “Worth checking?” means at least half the readings crossed the model’s alert line. These are estimates, not confirmed diagnoses.')
        table=pd.DataFrame({'Possible issue':[t.replace('_',' ') for t in names], 'Average match (%)':[round(float(mean_probabilities[name+'_probability'])*100,2) for name in names], 'Worth checking?':[bool(flag) for flag in batch_fault_flags]})
        st.dataframe(table,hide_index=True,width='stretch',column_config={'Average match (%)':st.column_config.ProgressColumn(min_value=0,max_value=100,format='%.2f%%')})
        with st.expander('Reading details'):
            st.caption('Sensor values are shown here. You can ignore this section if you do not need the technical details.')
            st.dataframe(recent.tail(1).round(3),hide_index=True)
            events=decision_results[['likely_faults','anomaly','outside_training_range']].copy()
            events.insert(0,'Pump ID',ids.iloc[same_pump_positions].to_numpy())
            events.insert(0,'CSV row',same_pump_positions.to_numpy()+1)
            st.dataframe(events.iloc[::-1],hide_index=True, column_config={'likely_faults':'Possible issue','anomaly':'Different from usual?','outside_training_range':'Outside familiar range?'})
    live()
