import copy,hashlib,json,random,re,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from .data import write_json
from .metrics import metrics
from .model import TrajectoryRegressor
def _pseudo_clip_key(row):
    """Return a deterministic weak order key for SIMS2.0 clip IDs.

    SIMS2.0 does not ship timestamps.  The explicit pseudo trajectory mode is
    therefore allowed to use the numeric clip stem and an optional ``_n``
    suffix, but it must remain distinguishable from verified chronology.
    """
    if row.get('trajectory_index') is not None:
        try:
            return (int(row['trajectory_index']),)
        except (TypeError, ValueError):
            pass
    sample_id = str(row.get('sample_id', ''))
    clip_id = sample_id.split('$_$', 1)[1] if '$_$' in sample_id else ''
    match = re.fullmatch(r'(\d+)(?:_(\d+))?', clip_id)
    if match is None:
        return None
    suffix = int(match.group(2)) if match.group(2) is not None else -1
    return (int(match.group(1)), suffix, clip_id)


def history_indices(rows, window, trajectory_mode='verified', history_scope='same_split'):
    """Build causal histories without silently inferring chronology.

    ``verified`` requires real start/end intervals.  The ``pseudo_*`` modes are
    deliberately separate SIMS2.0 baselines that use an explicit metadata
    order and are reported as weak/pseudo chronology.  Histories default to
    the same split so the random clip-level split does not import another
    split's target sequence into a sample.
    """
    groups = {}
    out = []
    mode = str(trajectory_mode or 'verified')
    scope = str(history_scope or 'same_split')
    if scope not in {'same_split', 'source'}:
        raise ValueError(f'Unsupported history_scope={scope!r}')
    for i, r in enumerate(rows):
        key = r['source_id'] if scope == 'source' else (r['split'], r['source_id'])
        groups.setdefault(key, []).append(i)
    for i, r in enumerate(rows):
        key = r['source_id'] if scope == 'source' else (r['split'], r['source_id'])
        past = []
        if window and r.get('chronology_verified'):
            past = [
                j for j in groups[key]
                if rows[j].get('chronology_verified')
                and rows[j].get('end') is not None
                and rows[j].get('start') is not None
                and rows[j]['end'] <= r['start']
                and rows[j]['start'] < r['start']
            ]
            past = sorted(past, key=lambda j: (rows[j]['start'], rows[j]['end'], rows[j]['sample_id']))[-window:]
        elif window and mode in {'pseudo_clip_id', 'pseudo_meta_order'}:
            current_key = _pseudo_clip_key(r)
            if current_key is not None:
                candidates = []
                for j in groups[key]:
                    if j == i:
                        continue
                    candidate_key = _pseudo_clip_key(rows[j])
                    if candidate_key is not None and candidate_key < current_key:
                        candidates.append(j)
                past = sorted(candidates, key=lambda j: (_pseudo_clip_key(rows[j]), rows[j]['sample_id']))[-window:]
        out.append(past + [i])
    return out
class Samples(Dataset):
    def __init__(self,indices,history,x,mask,y):self.indices=indices;self.history=history;self.x=x;self.mask=mask;self.y=y
    def __len__(self):return len(self.indices)
    def __getitem__(self,k):
        i=self.indices[k];h=self.history[i];return self.x[h],self.mask[h],self.y[i],i

def collate(batch):
    n=max(len(a[0]) for a in batch);d=batch[0][0].shape[-1];modalities=batch[0][1].shape[-1];x=torch.zeros(len(batch),n,d);m=torch.zeros(len(batch),n,modalities);lengths=[]
    for i,(a,b,_,_) in enumerate(batch):x[i,:len(a)]=torch.as_tensor(a);m[i,:len(a)]=torch.as_tensor(b);lengths.append(len(a))
    return x,m,torch.tensor(lengths),torch.tensor([a[2] for a in batch],dtype=torch.float32),[a[3] for a in batch]
def fit(cfg,out,limit=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);cache=Path(cfg['cache']);rows=[json.loads(s) for s in (cache/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    meta=json.loads((cache/'metadata.json').read_text());npz=np.load(cache/'features.npz');x=npz['features'];mask=npz['masks'];y=np.asarray([r['label'] for r in rows],np.float32)
    if cfg.get('qwen_cache') and cfg.get('qwen_hidden_cache'):
        raise ValueError('Use either qwen_cache or qwen_hidden_cache, not both')
    if cfg.get('qwen_cache'):
        with np.load(cfg['qwen_cache']) as q:
            probabilities=q['probabilities'].astype(np.float32)
            sample_ids=q['sample_ids'].tolist()
        if sample_ids!=[r['sample_id'] for r in rows]:raise ValueError('Qwen cache IDs/order do not match manifest')
        if probabilities.shape!=(len(rows),5) or not np.isfinite(probabilities).all() or np.any(probabilities<0) or not np.allclose(probabilities.sum(1),1,atol=1e-4):
            raise ValueError('Invalid full Qwen probability cache')
        x=np.concatenate([x,probabilities],axis=1)
        mask=np.concatenate([mask,np.ones((len(rows),1),bool)],axis=1)
        meta['dims']=list(meta['dims'])+[5]
    if cfg.get('qwen_hidden_cache'):
        with np.load(cfg['qwen_hidden_cache']) as q:
            if 'features' in q.files:
                hidden=q['features'].astype(np.float32)
            elif 'hidden_states' in q.files:
                hidden=q['hidden_states'].astype(np.float32)
            else:
                raise ValueError('Qwen hidden cache must contain features or hidden_states')
            sample_ids=q['sample_ids'].tolist()
        if sample_ids!=[r['sample_id'] for r in rows]:raise ValueError('Qwen hidden cache IDs/order do not match manifest')
        if hidden.ndim!=2 or hidden.shape[0]!=len(rows) or not np.isfinite(hidden).all():
            raise ValueError(f'Invalid full Qwen hidden cache shape={hidden.shape}')
        x=np.concatenate([x,hidden],axis=1)
        mask=np.concatenate([mask,np.ones((len(rows),1),bool)],axis=1)
        meta['dims']=list(meta['dims'])+[int(hidden.shape[1])]
    seed=cfg.get('seed',42);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    ids={s:[i for i,r in enumerate(rows) if r['split']==s] for s in ('train','valid','test')}
    if limit:ids={s:v[:limit] for s,v in ids.items()}
    # Normalization is fitted strictly on the participating training samples.
    train=ids['train'];mean=x[train].mean(0);scale=x[train].std(0);scale=np.maximum(scale,1e-5);x=((x-mean)/scale).astype(np.float32)
    history=history_indices(rows,cfg.get('history_window',0),cfg.get('trajectory_mode','verified'),cfg.get('history_scope','same_split'))
    # Limited smoke uses only selected rows as historical context.
    if limit:
        allowed=set(sum(ids.values(),[]));history=[[j for j in h if j in allowed] for h in history]
    for s in ids:
        if not ids[s]:raise ValueError(f'Empty {s} split')
    loaders={s:DataLoader(Samples(v,history,x,mask,y),batch_size=cfg.get('batch_size',32),shuffle=s=='train',collate_fn=collate) for s,v in ids.items()}
    device='cuda' if torch.cuda.is_available() else 'cpu';model=TrajectoryRegressor(meta['dims'],cfg.get('hidden',64)).to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg.get('lr',.001));scale_y=cfg.get('label_scale',1.);best=float('inf');stale=0;log=[];start=time.perf_counter()
    def evaluate(split):
        model.eval();yy=[];pp=[];indices=[]
        with torch.no_grad():
            for a,b,n,t,i in loaders[split]:
                p=model(a.to(device),b.to(device),n.to(device))*scale_y
                if cfg.get('clip_predictions',False):p=p.clamp(-scale_y,scale_y)
                yy.extend(t.tolist());pp.extend(p.cpu().tolist());indices.extend(i)
        return metrics(yy,pp),[dict(sample_id=rows[i]['sample_id'],label=v,prediction=p) for i,v,p in zip(indices,yy,pp)]
    for epoch in range(cfg.get('epochs',20)):
        model.train()
        for a,b,n,t,_ in loaders['train']:
            opt.zero_grad();p=model(a.to(device),b.to(device),n.to(device));loss=torch.nn.functional.smooth_l1_loss(p,t.to(device)/scale_y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        score,_=evaluate('valid');log.append(dict(epoch=epoch+1,**score));print('epoch',epoch+1,score,flush=True)
        if score['mae']<best:best=score['mae'];stale=0;torch.save(dict(model=model.state_dict(),dims=meta['dims'],config=cfg,mean=mean,scale=scale),out/'best.pt')
        else:stale+=1
        if stale>=cfg.get('patience',5):break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=False)['model']);score,preds=evaluate('test');write_json(out/'metrics.json',dict(dataset=cfg['dataset'],split='test',seed=seed,limited_run=bool(limit),history_window=cfg.get('history_window',0),**score));write_json(out/'valid_history.json',log);write_json(out/'predictions.json',preds);write_json(out/'config.json',cfg)
    write_json(out/'provenance.json',dict(cache=str(cache.resolve()),manifest_sha256=hashlib.sha256((cache/'manifest.jsonl').read_bytes()).hexdigest(),qwen_cache=str(Path(cfg['qwen_cache']).resolve()) if cfg.get('qwen_cache') else None,qwen_cache_sha256=hashlib.sha256(Path(cfg['qwen_cache']).read_bytes()).hexdigest() if cfg.get('qwen_cache') else None,qwen_hidden_cache=str(Path(cfg['qwen_hidden_cache']).resolve()) if cfg.get('qwen_hidden_cache') else None,qwen_hidden_cache_sha256=hashlib.sha256(Path(cfg['qwen_hidden_cache']).read_bytes()).hexdigest() if cfg.get('qwen_hidden_cache') else None,elapsed_seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()),model='precomputed_feature_causal_regressor with frozen Qwen text hidden features' if cfg.get('qwen_hidden_cache') else ('precomputed_feature_causal_regressor with frozen Qwen text probabilities' if cfg.get('qwen_cache') else 'precomputed_feature_causal_regressor; no LLM'),normalization='train only'))
    return score
