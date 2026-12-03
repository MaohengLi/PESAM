"""Local adapters. Never infer chronology from dataset row order."""
import ast,csv,hashlib,json,pickle
from pathlib import Path
import h5py
import numpy as np

def write_json(path,x):Path(path).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def csd(file):
    f=h5py.File(file,'r');return f,f[next(iter(f))]['data']
def pooled(x,length=None):
    x=np.asarray(x,dtype=np.float32)
    if length is not None:x=x[:int(length)]
    if x.ndim!=2:raise ValueError(f'Expected sequence matrix, got {x.shape}')
    valid=np.isfinite(x).all(1)&np.any(x!=0,axis=1);x=x[valid]
    return (x.mean(0) if len(x) else np.zeros(x.shape[-1],np.float32)),bool(len(x))
def prepare_sims(cfg):
    root=Path(cfg['root']);p=root/cfg['features'];meta={};video_positions={}
    with (root/'meta.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            sid=r['video_id']+'$_$'+r['clip_id']
            if sid in meta:raise ValueError(f'Duplicate metadata ID {sid}')
            # The official meta file lists each source video in utterance
            # order.  Keep this as an explicit weak order because SIMS2.0 has
            # no timestamps; clip IDs contain _0/_1 variants in a few videos.
            order=video_positions.get(r['video_id'],0)
            video_positions[r['video_id']]=order+1
            r=dict(r);r['_trajectory_index']=order
            meta[sid]=r
    with p.open('rb') as f:raw=pickle.load(f)
    rows=[];features=[];masks=[];conflicts=[]
    for sp,items in raw.items():
        if sp not in ('train','valid','test'):continue
        for i,s in enumerate(items['id']):
            sid=str(s);m=meta[sid]; y=float(items['regression_labels'][i])
            if m['mode']!=sp:raise ValueError(f'{sid}: metadata split mismatch')
            if not np.isclose(float(m['label']),y,atol=1e-5):conflicts.append(dict(sample_id=sid,pickle_label=y,csv_label=float(m['label'])))
            if cfg.get('label_source') not in ('pickle','csv'):raise ValueError('Explicit label_source required: local CSV and PKL may differ')
            if cfg['label_source']=='csv':y=float(m['label'])
            parts=[];mask=[]
            for key in ('text','audio','vision'):
                if key=='text' and 'text_bert' in items:length=int(items['text_bert'][i,1].sum())
                else:length=items.get(key+'_lengths',[None]*len(items['id']))[i]
                v,ok=pooled(items[key][i],length);parts.append(v);mask.append(ok)
            features.append(np.concatenate(parts));masks.append(mask)
            rows.append(dict(sample_id=sid,source_id=m['video_id'],split=sp,text=m['text'],label=y,start=None,end=None,speaker=None,chronology_verified=False,trajectory_index=int(m['_trajectory_index']),trajectory_order_source='meta.csv row order'))
    return rows,np.asarray(features,np.float32),np.asarray(masks,bool),{'dims':[raw['train'][k].shape[-1] for k in ('text','audio','vision')],'text_encoder':'provided BERT features; exact checkpoint unverified','source':str(p),'label_source':cfg['label_source'],'label_conflicts':conflicts,'trajectory_order_source':'meta.csv row order (weak; no timestamps)','trajectory_index_unique_per_source':True}

def load_folds(path):
    # Parse literal lists only; do not execute downloaded source.
    tree=ast.parse(Path(path).read_text(encoding='utf-8'));names={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id.startswith('standard_'):
            names[n.targets[0].id]=ast.literal_eval(n.value)
    return {s:set(names['standard_'+k+'_fold']) for s,k in [('train','train'),('valid','valid'),('test','test')]}
def window_pool(group,video,start,end,d):
    if video not in group:return np.zeros(d,np.float32),False
    g=group[video];t=g['intervals'][:];idx=(t[:,1]>start)&(t[:,0]<end)
    return pooled(g['features'][:][idx])
def prepare_mosei(cfg):
    root=Path(cfg['root']);folds=load_folds(cfg['folds']);labels_f,labels=csd(root/'labels/CMU_MOSEI_Labels.csd')
    audio_f,audio=csd(root/'acoustics/CMU_MOSEI_COVAREP.csd');video_f,video=csd(root/'visuals/CMU_MOSEI_VisualOpenFace2.csd');words_f,words=csd(root/'languages/CMU_MOSEI_TimestampedWords.csd')
    rows=[];parts=[];masks=[];excluded=[]
    try:
        for vid in labels:
            split=[s for s,ids in folds.items() if vid in ids]
            if not split:excluded.append(vid);continue
            if len(split)!=1:raise ValueError('Official source split overlaps')
            intervals=labels[vid]['intervals'][:];ys=labels[vid]['features'][:]
            ag=audio.get(vid);vg=video.get(vid);wg=words.get(vid)
            # Read each video once, then take genuinely timestamped utterance windows.
            def cache(g):return None if g is None else (g['intervals'][:],g['features'][:])
            ac,vc,wc=cache(ag),cache(vg),cache(wg)
            def cut(c,a,b,d):
                if c is None:return np.zeros(d,np.float32),False
                t,x=c;return pooled(x[(t[:,1]>a)&(t[:,0]<b)])
            for index in np.argsort(intervals[:,0],kind='stable'):
                a,b=map(float,intervals[index]);av,am=cut(ac,a,b,74);vd=vg['features'].shape[-1] if vg is not None else cfg.get('video_dim',709);vv,vm=cut(vc,a,b,vd)
                tokens=[]
                if wc is not None:
                    t,w=wc
                    for v in w[(t[:,1]>a)&(t[:,0]<b)].reshape(-1):
                        text=v.decode('utf-8') if isinstance(v,bytes) else str(v)
                        if text not in ('sp','<unk>'):tokens.append(text)
                text=' '.join(tokens)
                rows.append(dict(sample_id=f'{vid}[{index}]',source_id=vid,split=split[0],text=text,label=float(ys[index,0]),start=a,end=b,speaker=None,chronology_verified=True))
                parts.append(np.concatenate([av,vv]));masks.append([bool(text),am,vm])
        # BERT is mandatory for the text stream; no silent GloVe substitution.
        text=bert_encode([r['text'] for r in rows],cfg['bert_model'],cfg.get('batch_size',32))
        dims=[text.shape[1],74,len(parts[0])-74]
        return rows,np.concatenate((text,np.asarray(parts)),axis=1),np.asarray(masks,bool),dict(dims=dims,text_encoder=cfg['bert_model'],excluded_source_ids=excluded,source=str(root))
    finally:
        for f in (labels_f,audio_f,video_f,words_f):f.close()
def bert_encode(texts,model_id,batch_size):
    import torch
    from transformers import AutoTokenizer,AutoModel
    device='cuda' if torch.cuda.is_available() else 'cpu';tok=AutoTokenizer.from_pretrained(model_id,local_files_only=True);model=AutoModel.from_pretrained(model_id,local_files_only=True).to(device).eval();out=[];truncated=0
    for i in range(0,len(texts),batch_size):
        batch=texts[i:i+batch_size];truncated+=sum(len(tok.encode(t))>128 for t in batch)
        x=tok(batch,padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
        with torch.no_grad():h=model(**x).last_hidden_state;mask=x['attention_mask'][...,None];v=(h*mask).sum(1)/mask.sum(1)
        v=v.cpu().numpy().astype(np.float32)
        for j,t in enumerate(batch):
            if not t.strip():v[j]=0
        out.append(v)
        if i%640==0:print('BERT',i,len(texts),flush=True)
    print('BERT truncated texts',truncated,flush=True)
    return np.concatenate(out)
def audit(rows,x,mask,meta):
    ids=[r['sample_id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate sample IDs')
    if not np.isfinite(x).all():raise ValueError('Nonfinite features')
    if any(not np.isfinite(r['label']) for r in rows):raise ValueError('Nonfinite labels')
    if sum(meta['dims'])!=x.shape[-1] or mask.shape!=(len(rows),3):raise ValueError('Feature/mask shape mismatch')
    for r in rows:
        if r['chronology_verified'] and (r['start'] is None or r['end'] is None or r['start']>=r['end']):raise ValueError('Invalid verified timestamp interval')
    source={s:set(r['source_id'] for r in rows if r['split']==s) for s in ('train','valid','test')}
    return dict(rows=len(rows),splits={s:sum(r['split']==s for r in rows) for s in source},source_overlaps={a+'/'+b:len(source[a]&source[b]) for a,b in [('train','valid'),('train','test'),('valid','test')]},available=mask.sum(0).tolist(),dims=meta['dims'],label_range=[min(r['label'] for r in rows),max(r['label'] for r in rows)],verified_chronology=sum(r['chronology_verified'] for r in rows))
def prepare(cfg,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows,x,mask,meta=prepare_sims(cfg) if cfg['name']=='sims' else prepare_mosei(cfg)
    report=audit(rows,x,mask,meta);np.savez_compressed(out/'features.npz',features=x,masks=mask)
    with (out/'manifest.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write_json(out/'metadata.json',meta);write_json(out/'audit.json',report);return report
