from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
HYD = ROOT / 'datasets' / 'hydraulic_condition'
ARTIFACTS = Path('/home/akshat/Documents/AI_Models/5 dec 2026/industrial_condition_dashboard/artifacts/hydraulic')
ART = ARTIFACTS
LABELS = {'cooler': {3:'Close to failure',20:'Reduced efficiency',100:'Full efficiency'}, 'valve': {73:'Close to failure',80:'Severe lag',90:'Small lag',100:'Optimal'}, 'pump_leakage': {0:'No leakage',1:'Weak leakage',2:'Severe leakage'}, 'accumulator': {90:'Close to failure',100:'Severely reduced pressure',115:'Slightly reduced pressure',130:'Optimal pressure'}}

def render():
    st.header('Hydraulic condition monitoring — DS-29')
    st.caption('Multi-component asset health • Random Forest • 70 statistical features from 14 sensor signals')
    meta=json.loads((ART/'metadata.json').read_text()); bundle=joblib.load(ART/'models.joblib'); metrics=json.loads((ART/'metrics.json').read_text())
    st.info('Goal: identify which hydraulic component needs attention from one complete 60-second cycle. This is condition classification, not remaining-life prediction.')
    st.caption(f"Dataset: {meta['dataset']} • {meta['rows']:,} cycles • {meta['split_counts']['train']:,} train / {meta['split_counts']['validation']:,} validation / {meta['split_counts']['test']:,} test")
    with st.expander('Measured test accuracy',expanded=True):
        st.dataframe(pd.DataFrame([{'Component':c.replace('_',' ').title(),'Test accuracy %':round(v['test']['accuracy']*100,2),'Macro F1':round(v['test']['macro_f1'],4),'Test cycles':v['test']['rows']} for c,v in metrics.items()]),hide_index=True)
        st.warning('Random cycle split from one test rig; scores do not prove performance on a new machine. Labels are category conditions, not failure dates.')
    source=st.radio('Prediction source',['Held-out test cycles','Upload extracted feature CSV'],horizontal=True,key='hyd_source_q45')
    if source=='Held-out test cycles':
        result=pd.read_csv(ART/'predictions.csv'); result=result[result['split'].eq('test')].copy(); cycle=st.selectbox('Select test cycle',result['cycle'].tolist(),key='hyd_cycle_q45'); row=result[result['cycle'].eq(cycle)].iloc[0]
        st.subheader(f'Cycle {cycle} — component health assessment')
        display=[]
        for comp,mapping in LABELS.items():
            actual=mapping[int(row[f'{comp}_actual'])]; predicted=mapping[int(row[f'{comp}_predicted'])]; display.append({'Component':comp.replace('_',' ').title(),'Predicted condition':predicted,'Dataset condition':actual,'Match':'YES' if actual==predicted else 'NO'})
        st.dataframe(pd.DataFrame(display),hide_index=True); st.caption('Prediction source: held-out DS-29 test cycles.')
        st.download_button('Download hydraulic test predictions',result.to_csv(index=False),'hydraulic_test_predictions.csv',key='hyd_test_download')
    else:
        features=bundle['features']; st.caption('Upload one row per cycle containing the 70 extracted feature columns. Raw sensor waveform files need feature extraction first.')
        st.download_button('Download feature template',pd.read_csv(ART/'features.csv').drop(columns=['split']).head(2).to_csv(index=False),'hydraulic_feature_template.csv',key='hyd_template')
        upload=st.file_uploader('Extracted hydraulic feature CSV',type='csv',key='hyd_upload_q45')
        if upload is None: return
        try:
            data=pd.read_csv(upload); missing=sorted(set(features)-set(data.columns))
            if missing: raise ValueError(f'Missing {len(missing)} feature columns; download the template.')
            pred=pd.DataFrame({comp:bundle['models'][comp].predict(data[features]) for comp in LABELS})
            if 'cycle' in data: pred.insert(0,'cycle',data['cycle'])
            pretty=[]
            for i,r in pred.iterrows():
                item={'cycle':r.get('cycle',i+1)}
                for comp in LABELS: item[comp.replace('_',' ')]=LABELS[comp][int(r[comp])]
                pretty.append(item)
            st.subheader('Predicted component conditions'); st.dataframe(pd.DataFrame(pretty),hide_index=True)
            st.download_button('Download hydraulic predictions',pred.to_csv(index=False),'hydraulic_predictions.csv',key='hyd_pred_download')
        except Exception as exc: st.error(f'Feature CSV rejected: {exc}')
