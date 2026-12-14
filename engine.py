"""Deterministic streaming simulation with separate learning/calibration/monitoring."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv, json, uuid
import numpy as np
import torch
from torch import nn

FEATURES=['temperature_c']+[f'{axis}_{metric}' for metric in ['rms_velocity','hf_acceleration','crest_factor','kurtosis'] for axis in 'xyz']
torch.set_num_threads(2)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.LSTM(len(FEATURES),24,batch_first=True)
        self.decoder=nn.LSTM(24,24,batch_first=True)
        self.head=nn.Linear(24,len(FEATURES))
    def forward(self,x):
        _,(h,_)=self.encoder(x)
        y,_=self.decoder(h[-1].unsqueeze(1).expand(-1,x.shape[1],-1))
        return self.head(y)

class Simulation:
    window=20
    def __init__(self,root,seed=42,epochs=25,sample_minutes=5):
        self.root=Path(root)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:6])
        self.root.mkdir(parents=True)
        self.seed=seed; self.epochs=epochs; self.sample_minutes=sample_minutes
        self.rng=np.random.default_rng(seed); torch.manual_seed(seed)
        self.model=Autoencoder(); self.optimizer=torch.optim.Adam(self.model.parameters(),lr=.003)
        self.phase='Collecting baseline'; self.rows=[]; self.losses=[]; self.buffer=[]; self.calibration=[]
        self.start=datetime.now(timezone.utc); self.threshold=None; self.epoch=0; self.scenario='Healthy'
        self.severity=0.; self.streak=0; self.monitor_steps=0; self.closed=False
        self.writer_fields=['timestamp','phase','scenario',*FEATURES,'motor_run_flag','score','threshold','prediction','alert']
        with (self.root/'readings.csv').open('w',newline='') as f: csv.DictWriter(f,self.writer_fields).writeheader()
        self.save()
    def signal(self):
        target={'Healthy':0.,'Bearing-like vibration':1.,'Heating':.7}[self.scenario] if self.phase=='Monitoring' else 0.
        self.severity+=np.clip(target-self.severity,-.08,.08)
        i=len(self.rows); load=.04*np.sin(i/8)
        r={'temperature_c':46+.25*np.sin(i/10)+self.rng.normal(0,.15)+12*self.severity,
           'motor_run_flag':1}
        for j,a in enumerate('xyz'):
            s=self.severity*(1 if self.scenario!='Heating' else .1)
            r[a+'_rms_velocity']=.55+j*.04+load+self.rng.normal(0,.015)+1.4*s
            r[a+'_hf_acceleration']=.12+j*.01+self.rng.normal(0,.006)+.4*s
            r[a+'_crest_factor']=3.1+self.rng.normal(0,.05)+3*s
            r[a+'_kurtosis']=3.+self.rng.normal(0,.08)+5*s
        return r
    def sequences(self,x):
        return torch.tensor(np.stack([x[i-self.window:i] for i in range(self.window,len(x)+1)]),dtype=torch.float32)
    def tick(self):
        if self.closed: return
        if self.phase=='Training':
            self.model.train(); self.optimizer.zero_grad()
            loss=((self.model(self.train_x)-self.train_x)**2).mean()
            loss.backward(); nn.utils.clip_grad_norm_(self.model.parameters(),1); self.optimizer.step()
            self.losses.append(float(loss.detach())); self.epoch+=1
            if self.epoch>=self.epochs:
                self.model.eval(); self.phase='Calibrating'; self.buffer=[]
            self.save(); return
        r=self.signal(); phase=self.phase
        r.update(timestamp=(self.start+timedelta(minutes=len(self.rows)*self.sample_minutes)).isoformat(),
                 phase=phase,scenario=self.scenario if phase=='Monitoring' else 'Healthy',score=None,threshold=self.threshold,prediction=phase,alert=False)
        x=np.array([r[k] for k in FEATURES],dtype=np.float32)
        self.buffer.append(x); self.buffer=self.buffer[-self.window:]
        if phase=='Collecting baseline' and len(self.rows)==99:
            baseline=np.array([[v[k] for k in FEATURES] for v in self.rows]+[x.tolist()],dtype=np.float32)
            self.mean=baseline.mean(0); self.scale=baseline.std(0).clip(.01)
            self.train_x=self.sequences((baseline-self.mean)/self.scale)
            self.phase='Training'
        elif phase in ['Calibrating','Monitoring'] and len(self.buffer)==self.window:
            seq=torch.tensor(((np.array(self.buffer)-self.mean)/self.scale)[None],dtype=torch.float32)
            with torch.no_grad(): score=float(((self.model(seq)-seq)**2).mean())
            r['score']=score
            if phase=='Calibrating':
                self.calibration.append(score)
                if len(self.calibration)==60:
                    self.threshold=max(float(np.quantile(self.calibration,.99)),1e-6)
                    self.phase='Monitoring'; self.buffer=[]
                    torch.save({'weights':self.model.state_dict(),'features':FEATURES,'mean':self.mean.tolist(),
                                'scale':self.scale.tolist(),'threshold':self.threshold,'sample_minutes':self.sample_minutes},self.root/'model.pt')
            else:
                r['prediction']='ANOMALY' if score>self.threshold else 'NORMAL'
                self.streak=self.streak+1 if r['prediction']=='ANOMALY' else 0
                r['alert']=self.streak>=3
        if phase=='Monitoring':
            self.monitor_steps+=1
            if len(self.buffer)<self.window: r['prediction']='Window warm-up'
        self.rows.append(r)
        with (self.root/'readings.csv').open('a',newline='') as f: csv.DictWriter(f,self.writer_fields).writerow(r)
        self.save()
    def save(self):
        state={'phase':self.phase,'closed':self.closed,'rows':len(self.rows),'epochs':self.epoch,
               'training_loss':self.losses,'threshold':self.threshold,'seed':self.seed,'sample_minutes':self.sample_minutes,
               'source':'Synthetic Q45-style features; no hardware, Modbus or InfluxDB connection',
               'policy':'100 healthy baseline rows, fixed scaler; train; 60 separate healthy calibration windows; frozen model and threshold during monitoring. Alert after 3 consecutive flags.'}
        tmp=self.root/'status.tmp'; tmp.write_text(json.dumps(state,indent=2)); tmp.replace(self.root/'status.json')
    def stop(self): self.closed=True; self.save()
