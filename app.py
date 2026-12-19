import streamlit as st
from monitor_ui import render
from synthetic_replay_ui import render as render_synthetic_replay
from model_performance_ui import render as render_model_performance
from hydraulic_condition_ui import render as render_hydraulic
from energy_forecasting_ui import render as render_energy_forecasting

st.set_page_config(page_title='Pump Readings Check',page_icon='⚙️',layout='wide')
control_room, hydraulic, synthetic_replay, model_performance, energy = st.tabs(['Check Pump Readings', 'Hydraulic Condition (DS-29)', 'Practice with Sample Data', 'Model Performance', 'Energy Forecasting'])
with control_room:
    render()
with hydraulic:
    render_hydraulic()
with synthetic_replay:
    render_synthetic_replay()
with model_performance:
    render_model_performance()
with energy:
    render_energy_forecasting()
