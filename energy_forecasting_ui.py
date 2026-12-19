from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "energy_forecasting_outputs"
DATA = ROOT / "datasets"

def metric_block(title, metrics):
    st.markdown(f"#### {title}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"{metrics['rmse']:.2f}")
    c2.metric("MAE", f"{metrics['mae']:.2f}")
    c3.metric("MAPE", f"{metrics['mape_percent']:.2f}%")
    c4.metric("Accuracy-like", f"{max(0, 100-metrics['mape_percent']):.2f}%")

def render():
    st.title("Energy Demand Forecasting")
    st.caption("Regression forecasting: displayed accuracy-like value is 100 − MAPE; RMSE/MAE/MAPE are the proper error metrics.")
    metrics_path = OUT / "metrics.json"
    if not metrics_path.exists():
        st.error("Training outputs not found. Run: python energy_forecasting.py")
        return
    result = json.loads(metrics_path.read_text())
    data21, data22 = result["DS-21"], result["DS-22"]
    tab21, tab22 = st.tabs(["DS-21 • PJM Energy", "DS-22 • Appliances Energy"])
    with tab21:
        st.subheader("DS-21 — Hourly Energy Consumption")
        st.info("This dataset records hourly electricity demand in MW for a PJM region. The model learns daily/weekly demand patterns and forecasts the next 168 hours (7 days). It helps with peak-load planning and load shifting.")
        st.write(f"**Dataset:** `{DATA/'hourly_energy_consumption'/'AEP_hourly.csv'}`")
        st.write("**Target:** AEP_MW (hourly megawatt demand)  |  **Rows used:** 5,000  |  **Test:** 168 hours (last 7 days)  |  **Train:** 4,832 hours")
        st.write("**Baseline:** SARIMA (seasonal time-series model)  |  **Advanced:** LightGBM (lag, rolling and calendar features)")
        c1,c2=st.columns(2); c1.metric("Train rows", "4,832"); c2.metric("Test rows", "168")
        metric_block("SARIMA baseline", data21["baseline_metrics"])
        metric_block("LightGBM advanced", data21["advanced_metrics"])
        pred = pd.read_csv(OUT/"ds21_predictions.csv", index_col=0, parse_dates=True)
        pred.index.name = "Datetime"
        st.line_chart(pred[["actual_mw","sarima_pred_mw","lightgbm_pred_mw"]])
        st.dataframe(pred.tail(20), use_container_width=True)
    with tab22:
        st.subheader("DS-22 — Appliances Energy Prediction")
        st.info("This dataset contains 10-minute household energy consumption along with indoor/outdoor temperature, humidity, lighting and weather variables. The model predicts appliance energy use from these environmental and time signals.")
        st.write(f"**Dataset:** `{DATA/'appliances+energy+prediction'/'energydata_complete.csv'}`")
        st.write("**Target:** Appliances (Wh)  |  **Rows:** 19,735  |  **Train:** 17,762 rows (90%)  |  **Test:** 1,973 rows (10%)")
        st.write("**Baseline:** Random Forest Regressor  |  **Advanced:** LightGBM Regressor with sensor + calendar features")
        c1,c2=st.columns(2); c1.metric("Train rows", "17,762"); c2.metric("Test rows", "1,973")
        metric_block("Random Forest baseline", data22["baseline_metrics"])
        metric_block("LightGBM advanced", data22["advanced_metrics"])
        pred = pd.read_csv(OUT/"ds22_predictions.csv", index_col=0, parse_dates=True)
        pred.index.name = "date"
        st.line_chart(pred[["actual_wh","random_forest_pred_wh","lightgbm_pred_wh"]])
        st.dataframe(pred.tail(20), use_container_width=True)
