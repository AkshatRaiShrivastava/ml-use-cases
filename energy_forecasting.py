"""Train DS-21 and DS-22 energy forecasting baselines and advanced models."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from lightgbm import LGBMRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
OUT = ROOT / "energy_forecasting_outputs"
OUT.mkdir(exist_ok=True)

def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mae": float(mean_absolute_error(y, p)),
            "mape_percent": float(np.mean(np.abs((y-p) / np.maximum(np.abs(y), 1e-6))) * 100)}

def ds21():
    path = DATA / "hourly_energy_consumption" / "AEP_hourly.csv"
    df = pd.read_csv(path, parse_dates=["Datetime"]).sort_values("Datetime")
    y = (df.groupby("Datetime", as_index=True)["AEP_MW"].mean()
           .sort_index().asfreq("h").interpolate())
    # Keep the baseline practical on a laptop while retaining a long seasonal history.
    if len(y) > 5000:
        y = y.iloc[-5000:]
    n_test = min(168, max(24, len(y)//10)); train, test = y.iloc[:-n_test], y.iloc[-n_test:]
    # Baseline: seasonal ARIMA with daily seasonality.
    sarima = SARIMAX(train, order=(1,1,1), seasonal_order=(1,0,1,24), trend="n").fit(disp=False, maxiter=30)
    p_base = sarima.forecast(n_test)
    # Advanced: gradient boosting over calendar and lag/rolling features.
    all_y = y.copy(); f = pd.DataFrame(index=all_y.index)
    for lag in [1,2,3,24,48,168]: f[f"lag_{lag}"] = all_y.shift(lag)
    f["roll_24"] = all_y.shift(1).rolling(24).mean(); f["roll_168"] = all_y.shift(1).rolling(168).mean()
    f["hour"] = f.index.hour; f["dow"] = f.index.dayofweek; f["month"] = f.index.month
    f = f.dropna(); tr, te = f.loc[f.index.intersection(train.index)], f.loc[f.index.intersection(test.index)]
    model = LGBMRegressor(n_estimators=500, learning_rate=.04, num_leaves=31, verbosity=-1, random_state=42)
    model.fit(tr, train.loc[tr.index]); p_adv = pd.Series(model.predict(te), index=te.index)
    actual_adv = test.loc[te.index]
    pred = pd.DataFrame({"actual_mw": test, "sarima_pred_mw": p_base}).join(p_adv.rename("lightgbm_pred_mw"))
    pred.to_csv(OUT / "ds21_predictions.csv"); return {"dataset":"DS-21 PJM AEP hourly", "rows":len(y), "test_rows":n_test, "baseline":"SARIMA", "advanced":"LightGBM", "baseline_metrics":scores(test,p_base), "advanced_metrics":scores(actual_adv,p_adv)}

def ds22():
    path = DATA / "appliances+energy+prediction" / "energydata_complete.csv"
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").set_index("date")
    target = "Appliances"; n_test = max(1000, len(df)//10); train, test = df.iloc[:-n_test], df.iloc[-n_test:]
    cols = [c for c in df.columns if c != target]
    Xtr, Xte = train[cols].fillna(0), test[cols].fillna(0)
    rf = RandomForestRegressor(n_estimators=250, min_samples_leaf=2, n_jobs=-1, random_state=42)
    rf.fit(Xtr, train[target]); p_base = rf.predict(Xte)
    # Advanced: LightGBM uses the same exogenous sensors plus calendar signals.
    def add_time(x):
        x=x.copy(); x["hour"]=x.index.hour; x["dow"]=x.index.dayofweek; x["month"]=x.index.month; return x
    Xtr2, Xte2 = add_time(Xtr), add_time(Xte)
    lgb = LGBMRegressor(n_estimators=600, learning_rate=.03, num_leaves=31, verbosity=-1, random_state=42)
    lgb.fit(Xtr2, train[target]); p_adv = lgb.predict(Xte2)
    pred = pd.DataFrame({"actual_wh":test[target], "random_forest_pred_wh":p_base, "lightgbm_pred_wh":p_adv})
    pred.to_csv(OUT / "ds22_predictions.csv"); return {"dataset":"DS-22 Appliances Energy", "rows":len(df), "test_rows":n_test, "baseline":"Random Forest", "advanced":"LightGBM", "baseline_metrics":scores(test[target],p_base), "advanced_metrics":scores(test[target],p_adv)}

if __name__ == "__main__":
    result={"DS-21":ds21(), "DS-22":ds22()}
    (OUT/"metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
