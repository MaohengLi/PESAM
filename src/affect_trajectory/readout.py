"""Fit a regression head to real cached four-view distributions."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .evidence import sse28
from .train import metrics
from .data import write_json

def fit_readout(cache,out,variant='sse28',learner='ridge'):
    c=np.load(cache,allow_pickle=False);p=c['probabilities'];split=c['split'].astype(str);y=c['labels'];ids=c['sample_ids'].astype(str)
    if len(set(ids))!=len(ids):raise ValueError('Duplicate sample IDs')
    z=sse28(p) if variant=='sse28' else (p.reshape(-1,20) if variant=='prob20' else p[:,3,:])
    best=None;best_mae=float('inf')
    if learner=='catboost':
        from catboost import CatBoostRegressor
        models=[CatBoostRegressor(depth=d,learning_rate=lr,l2_leaf_reg=l2,iterations=500,loss_function='RMSE',random_seed=42,verbose=False,allow_writing_files=False) for d in (4,6,8) for lr in (.03,.1) for l2 in (3,10)]
    else:models=[make_pipeline(StandardScaler(),Ridge(alpha=alpha)) for alpha in (.01,.1,1,10,100,1000)]
    for model in models:
        model.fit(z[split=='train'],y[split=='train']);score=metrics(y[split=='valid'],model.predict(z[split=='valid']))
        if score['mae']<best_mae:best_mae=score['mae'];best=model
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pred=best.predict(z[split=='test']);score=metrics(y[split=='test'],pred);joblib.dump(best,out/'readout.joblib');write_json(out/'metrics.json',dict(variant=variant,**score));return score
