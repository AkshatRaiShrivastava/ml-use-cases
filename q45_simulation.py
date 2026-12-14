"""Q45 + pump streaming simulation with an online LSTM autoencoder."""
from __future__ import annotations
import argparse, csv, math, time
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import torch
from torch import nn

FEATURES = ["temperature_c", "x_rms_velocity", "y_rms_velocity", "z_rms_velocity",
            "x_hf_acceleration", "y_hf_acceleration", "z_hf_acceleration",
            "x_crest_factor", "y_crest_factor", "z_crest_factor"]
WINDOW = 20
BASELINE_ROWS = 100
CALIBRATION_SCORES = 60
SMOOTHING_WINDOW = 5

class Q45Autoencoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder = nn.LSTM(n_features, 32, batch_first=True)
        self.decoder = nn.LSTM(32, 32, batch_first=True)
        self.output = nn.Linear(32, n_features)
    def forward(self, x):
        _, (h, _) = self.encoder(x)
        z = h[-1].unsqueeze(1).expand(-1, x.shape[1], -1)
        y, _ = self.decoder(z)
        return self.output(y)

def reading(i: int, fault_start: int, rng: np.random.Generator):
    fault = i >= fault_start
    load = 1.0 + .08 * math.sin(i / 9)
    vibration = .55 + .04 * math.sin(i / 7)
    if fault:
        progress = min(1.0, (i-fault_start+1) / 25)
        vibration += 1.5 * progress
        temp = 46 + .08*i + 13*progress
        crest = 3.2 + 3.8*progress
        kurt = 3.0 + 5.0*progress
    else:
        temp = 46 + .03*math.sin(i/11)
        crest = 3.1; kurt = 3.0
    return {
        "timestamp": (datetime.now(timezone.utc) + timedelta(minutes=i)).isoformat(),
        "device_id": "q45-pump-01", "source": "SIMULATED_PUMP",
        "temperature_c": temp + rng.normal(0,.25),
        "x_rms_velocity": vibration*load + rng.normal(0,.025),
        "y_rms_velocity": vibration*.92*load + rng.normal(0,.025),
        "z_rms_velocity": vibration*1.08*load + rng.normal(0,.025),
        "x_hf_acceleration": .12 + (.35 if fault else 0)*min(1,(i-fault_start+1)/25) + rng.normal(0,.01),
        "y_hf_acceleration": .11 + (.30 if fault else 0)*min(1,(i-fault_start+1)/25) + rng.normal(0,.01),
        "z_hf_acceleration": .13 + (.40 if fault else 0)*min(1,(i-fault_start+1)/25) + rng.normal(0,.01),
        "x_crest_factor": crest + rng.normal(0,.05), "y_crest_factor": crest + rng.normal(0,.05),
        "z_crest_factor": crest + rng.normal(0,.05), "motor_run_flag": 1,
        "simulated_truth": "FAULT_INJECTED" if fault else "NORMAL",
    }

def main():
    ap=argparse.ArgumentParser()
    minimum_fault_start=BASELINE_ROWS+WINDOW+SMOOTHING_WINDOW-2+CALIBRATION_SCORES
    ap.add_argument("--steps",type=int,default=240); ap.add_argument("--fault-start",type=int,default=200)
    ap.add_argument("--interval",type=float,default=.15); ap.add_argument("--output",default="outputs/q45_stream.csv")
    ap.add_argument("--epochs",type=int,default=25); args=ap.parse_args()
    if args.fault_start < minimum_fault_start:
        ap.error(f"--fault-start must be at least {minimum_fault_start} to finish baseline training and calibration")
    if args.steps <= args.fault_start:
        ap.error("--steps must be greater than --fault-start so the injected fault is observed")
    if args.epochs < 1:
        ap.error("--epochs must be at least 1")
    rng=np.random.default_rng(42); torch.manual_seed(42); torch.set_num_threads(2)
    model=Q45Autoencoder(len(FEATURES)); opt=torch.optim.AdamW(model.parameters(),lr=2e-3)
    baseline=[]; window=deque(maxlen=WINDOW); recent_scores=deque(maxlen=SMOOTHING_WINDOW)
    calibration_scores=[]; threshold=None; streak=0
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=["timestamp","device_id","source",*FEATURES,"motor_run_flag","simulated_truth","phase","raw_anomaly_score","anomaly_score","threshold","prediction","alert"]); writer.writeheader()
        for i in range(args.steps):
            row=reading(i,args.fault_start,rng); x=np.array([row[f] for f in FEATURES],dtype=np.float32)
            raw_score=np.nan; score=np.nan; threshold_display=threshold; pred="BASELINE"; alert=False
            if i < BASELINE_ROWS:
                baseline.append(x)
                if len(baseline)==BASELINE_ROWS:
                    baseline_array=np.stack(baseline)
                    mean=baseline_array.mean(axis=0)
                    scale=baseline_array.std(axis=0).clip(.01)
                    normalized=(baseline_array-mean)/scale
                    train_windows=np.stack([normalized[j-WINDOW:j] for j in range(WINDOW,len(normalized)+1)])
                    train_x=torch.tensor(train_windows,dtype=torch.float32)
                    model.train()
                    for _ in range(args.epochs):
                        loss=((model(train_x)-train_x)**2).mean()
                        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
                    model.eval()
            else:
                phase="CALIBRATING" if threshold is None else "MONITORING"
                pred=phase
                window.append((x-mean)/scale)
                if len(window)==WINDOW:
                    seq=torch.tensor(np.array(window)[None,:,:],dtype=torch.float32)
                    with torch.no_grad(): raw_score=float(((model(seq)-seq)**2).mean())
                    recent_scores.append(raw_score)
                    if len(recent_scores)==SMOOTHING_WINDOW:
                        score=float(np.median(recent_scores))
                        if threshold is None:
                            calibration_scores.append(score)
                            if len(calibration_scores)==CALIBRATION_SCORES:
                                threshold=max(float(np.quantile(calibration_scores,.99)),1e-6)
                        else:
                            pred="ANOMALY" if score>threshold else "NORMAL"
                            streak=streak+1 if pred=="ANOMALY" else 0
                            alert=streak>=3
                        threshold_display=threshold
            row.update(phase=("BASELINE" if i<BASELINE_ROWS else phase),raw_anomaly_score=raw_score,
                       anomaly_score=score,threshold=threshold_display,prediction=pred,alert=alert)
            writer.writerow(row); fh.flush()
            marker="!!" if alert else "  "
            raw_text=f"{raw_score:.5f}" if np.isfinite(raw_score) else "—"
            score_text=f"{score:.5f}" if np.isfinite(score) else "—"
            threshold_text=f"{threshold_display:.5f}" if threshold_display is not None else "--"
            print(f"{marker} {i+1:03d} [{row['phase']}] {row['simulated_truth']:<13} | temp={row['temperature_c']:5.1f}C | vib={row['x_rms_velocity']:.3f} | raw={raw_text} | smooth={score_text} | thr={threshold_text} | {pred}",flush=True)
            time.sleep(args.interval)
    print(f"\nSaved stream and predictions to {out.resolve()}")
    print("The model was frozen after baseline training; the alert threshold was calibrated on separate healthy windows.")
    print("The synthetic fault starts at step",args.fault_start,"; this demonstrates the pipeline, not real-machine performance.")

if __name__=='__main__': main()
