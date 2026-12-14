from pathlib import Path
import json
import pandas as pd
import streamlit as st
from engine import Simulation, FEATURES

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Q45 Pump Monitor',page_icon='⚙️',layout='wide')
legacy_tab, diagnosis_tab = st.tabs(['Existing Q45 simulation', 'Labelled pump diagnosis'])
with legacy_tab:
    st.title('Q45 Pump Monitor')
    st.caption('Simulation lab • Synthetic sensor readings • LSTM anomaly detection')
    st.info('Pump → Q45-style vibration & temperature → sequence buffer → LSTM → anomaly alert → saved run')
    with st.sidebar:
        st.header('Simulation controls')
        speed=st.select_slider('Readings per screen update',[1,5,10],value=5)
        sample=st.selectbox('Simulated minutes per reading',[1,5,15],index=1)
        epochs=st.slider('Training epochs',10,60,25)
        if st.button('Start new run',type='primary',disabled=st.session_state.get('running',False)):
            old=st.session_state.get('sim')
            if old and not old.closed: old.stop()
            try:
                st.session_state.sim=Simulation(ROOT/'runs',epochs=epochs,sample_minutes=sample)
                st.session_state.running=True
            except Exception as e: st.error(f'Could not start: {e}')
        sim=st.session_state.get('sim')
        if sim:
            if st.button('Pause / Resume',disabled=sim.closed): st.session_state.running=not st.session_state.get('running',False)
            if st.button('Stop & save',disabled=sim.closed):
                sim.stop(); st.session_state.running=False
            scenario=st.selectbox('Pump scenario',['Healthy','Bearing-like vibration','Heating'],disabled=sim.phase!='Monitoring' or sim.closed)
            sim.scenario=scenario
        st.caption('Fault controls activate after normal-baseline training and calibration. One display update happens each second while this page is open.')
        st.caption('Training uses CPU. Screen speed accelerates simulation time; it does not represent the physical sensor reporting speed.')
    
    @st.fragment(run_every='1s')
    def live():
        sim=st.session_state.get('sim')
        if sim is None:
            st.subheader('Start a run to watch the pump learn its normal behaviour')
            st.write('The dashboard first collects healthy readings, trains the LSTM, calibrates an alert threshold, then begins monitoring. You can then inject a vibration or heating scenario.')
            return
        if st.session_state.get('running',False) and not sim.closed:
            previous=sim.phase
            try:
                for _ in range(speed):
                    sim.tick()
                    if sim.phase!=previous: break
            except Exception as e:
                st.session_state.running=False; st.error(f'Run paused after an error: {e}'); return
            if sim.phase!=previous: st.rerun()
        cols=st.columns(4)
        cols[0].metric('Stage',sim.phase)
        cols[1].metric('Readings saved',len(sim.rows))
        cols[2].metric('Training epochs',f'{sim.epoch}/{sim.epochs}')
        cols[3].metric('Run state','Stopped' if sim.closed else ('Running' if st.session_state.get('running') else 'Paused'))
        if sim.phase=='Collecting baseline': st.progress(min(len(sim.rows)/100,1),text='Collecting 100 healthy baseline readings')
        elif sim.phase=='Training': st.progress(sim.epoch/sim.epochs,text='Learning the normal sequence pattern')
        elif sim.phase=='Calibrating': st.progress(len(sim.calibration)/60,text='Measuring 60 separate healthy validation windows')
        else: st.success('Monitoring ready. Use the scenario selector to inject a fault or restore healthy operation.')
        if not sim.rows: return
        frame=pd.DataFrame(sim.rows); row=sim.rows[-1]
        cols=st.columns(4)
        cols[0].metric('Temperature',f"{row['temperature_c']:.1f} °C")
        cols[1].metric('X vibration RMS',f"{row['x_rms_velocity']:.3f} mm/s")
        cols[2].metric('Anomaly score','—' if row['score'] is None else f"{row['score']:.3f}")
        cols[3].metric('Threshold','Calibrating' if sim.threshold is None else f'{sim.threshold:.3f}')
        if row['alert']: st.error('Inspect pump behaviour — 3 or more consecutive anomalous windows')
        elif row['prediction']=='ANOMALY': st.warning('Unusual window detected — waiting for persistent evidence')
        elif row['prediction']=='NORMAL': st.success('Current window is within the learned normal range')
        else: st.info(f"Prediction status: {row['prediction']}")
        st.caption(f"Simulated scenario: {row['scenario']}. This is demo ground truth; it is not passed to the model. A flag does not identify a confirmed fault type.")
        left,right=st.columns(2)
        with left:
            st.subheader('Vibration trend (mm/s)')
            st.line_chart(frame.tail(300).set_index('timestamp')[[f'{a}_rms_velocity' for a in 'xyz']])
        with right:
            st.subheader('Score versus threshold')
            st.line_chart(frame.tail(300).set_index('timestamp')[['score','threshold']])
        with st.expander('Temperature, training loss and sensor readings'):
            st.line_chart(frame.tail(300).set_index('timestamp')[['temperature_c']])
            if sim.losses: st.line_chart(pd.DataFrame({'Training reconstruction loss':sim.losses}))
            st.dataframe(frame.tail(100),hide_index=True)
        scored=frame[(frame.phase=='Monitoring')&frame.prediction.isin(['NORMAL','ANOMALY'])]
        if len(scored):
            truth=scored.scenario.ne('Healthy'); predicted=scored.prediction.eq('ANOMALY')
            st.caption(f'Synthetic scenario agreement: {(truth==predicted).mean()*100:.1f}% over {len(scored)} scored rows. Scenario changes and 20-reading windows cause transition delays. This is not real-machine accuracy.')
        st.download_button('Download this run CSV',frame.to_csv(index=False),f'{sim.root.name}.csv',key=f'download_{sim.root.name}')
        st.caption(f'Run folder: {sim.root} • {sim.window} readings per window • {sim.sample_minutes} simulated minutes per reading')
    live()
    
    with st.expander('Saved run history'):
        paths=sorted((ROOT/'runs').glob('*/status.json'),reverse=True) if (ROOT/'runs').exists() else []
        if paths:
            selected=st.selectbox('Saved run',[str(p.parent) for p in paths])
            path=Path(selected)
            try:
                st.json(json.loads((path/'status.json').read_text()))
                st.download_button('Download saved CSV',(path/'readings.csv').read_bytes(),f'{path.name}.csv',key='history_download')
            except (OSError,ValueError) as e: st.warning(f'Could not read this run: {e}')
        else: st.write('Completed and paused runs will be saved here. Refresh the page to reload the list.')
    
with diagnosis_tab:
    from diagnosis_ui import render
    render()

