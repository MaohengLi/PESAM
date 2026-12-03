import json
from pathlib import Path
import numpy as np
from .llm import QwenTrajectoryScorer
from .train import history_indices
from .data import write_json
from .lora_model import build_trajectory_prompt, load_qwen_tokenizer, trajectory_tokenizer_kwargs

def cache_qwen(cfg,out,limit=8):
    root=Path(cfg['cache']);rows=[json.loads(s) for s in (root/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    h=history_indices(rows,cfg.get('history_window',0),cfg.get('trajectory_mode','verified'),cfg.get('history_scope','same_split'));indices=list(range(min(limit,len(rows)))) if limit else list(range(len(rows)))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=out/'qwen_text_prob5.npz';progress=out/'progress.json';backend=cfg.get('qwen_model','Qwen/Qwen3-0.6B')
    ids=[rows[i]['sample_id'] for i in indices];prob=np.zeros((len(indices),5),np.float32);start=0
    if progress.exists():
        saved=json.loads(progress.read_text(encoding='utf-8'))
        if saved['backend']!=backend or saved['sample_ids']!=ids:raise ValueError('Existing Qwen cache belongs to different inputs')
        with np.load(path) as z:prob[:]=z['probabilities']
        start=saved['next_index']
    model=QwenTrajectoryScorer(backend)
    def save(next_index):
        tmp=out/'qwen_text_prob5.tmp.npz'
        np.savez_compressed(tmp,probabilities=prob,sample_ids=np.asarray(ids))
        tmp.replace(path)
        p=progress.with_suffix('.tmp')
        p.write_text(json.dumps(dict(backend=backend,sample_ids=ids,next_index=next_index)),encoding='utf-8')
        p.replace(progress)
    for position in range(start,len(indices)):
        i=indices[position];prob[position]=model.score(rows[i],[rows[j] for j in h[i][:-1]])
        if (position+1)%100==0 or position+1==len(indices):
            save(position+1);print('Qwen text trajectory',position+1,len(indices),flush=True)
    write_json(out/'metadata.json',dict(backend=backend,input='transcript and verified historical transcripts only; no raw audio/video or labels',feature_kind='single text trajectory distribution; NOT four-view SSE',limited_run=bool(limit),samples=len(indices)))


def _dtype(name):
    import torch
    value = (name or 'bfloat16').lower()
    if value in {'bfloat16', 'bf16'}:
        return torch.bfloat16
    if value in {'float16', 'fp16'}:
        return torch.float16
    if value in {'float32', 'fp32'}:
        return torch.float32
    raise ValueError(f'Unsupported torch_dtype={name!r}')


def cache_qwen_hidden(cfg, out, limit=8):
    """Cache frozen Qwen hidden features for a direct feature baseline.

    This path performs no supervised fine-tuning.  Qwen3-8B receives the same
    label-free transcript trajectory prompt used by the LoRA model, and the
    last non-padding hidden state is saved as a fixed feature vector.  The
    downstream ``fit`` command can then append this vector as a fourth tower
    beside the provided BERT/audio/vision features.
    """
    import torch
    from transformers import AutoModel

    root = Path(cfg['cache'])
    rows = [json.loads(s) for s in (root / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    history = history_indices(rows, int(cfg.get('history_window', 0)), cfg.get('trajectory_mode', 'verified'), cfg.get('history_scope', 'same_split'))
    indices = list(range(min(int(limit), len(rows)))) if limit else list(range(len(rows)))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'qwen_text_hidden.npz'
    progress = out / 'progress.json'
    backend = cfg.get('qwen_model', 'Qwen/Qwen3-0.6B')
    ids = [rows[i]['sample_id'] for i in indices]
    max_length = int(cfg.get('qwen_hidden_max_length', cfg.get('max_length', 256)))
    batch_size = max(1, int(cfg.get('qwen_hidden_batch_size', 1)))
    local_only = bool(cfg.get('local_files_only', True))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    compute_dtype = _dtype(cfg.get('torch_dtype', 'bfloat16'))
    if device.type != 'cuda' and compute_dtype in {torch.float16, torch.bfloat16}:
        compute_dtype = torch.float32

    tokenizer = load_qwen_tokenizer(backend, local_files_only=local_only)
    load_kwargs = {
        'local_files_only': local_only,
        'trust_remote_code': False,
        'low_cpu_mem_usage': True,
        'torch_dtype': compute_dtype,
        # Dispatch the frozen transformer body directly to logical CUDA 0.
        # This avoids the transient CPU/GPU duplicate created by model.to().
        'device_map': {'': 0} if device.type == 'cuda' else None,
    }
    load_kwargs = {key: value for key, value in load_kwargs.items() if value is not None}
    try:
        model = AutoModel.from_pretrained(backend, **load_kwargs)
    except (KeyError, ValueError, AttributeError):
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(backend, **load_kwargs)
    if device.type != 'cuda':
        model = model.to(device)
    model = model.eval()

    hidden_size = int(getattr(model.config, 'hidden_size', 0) or getattr(model.config, 'd_model', 0))
    if hidden_size <= 0:
        raise ValueError('Cannot determine Qwen hidden size from model config')
    hidden = np.zeros((len(indices), hidden_size), dtype=np.float32)
    start = 0
    if progress.exists() and path.exists():
        saved = json.loads(progress.read_text(encoding='utf-8'))
        if (
            saved.get('backend') != backend
            or saved.get('sample_ids') != ids
            or int(saved.get('max_length', max_length)) != max_length
        ):
            raise ValueError('Existing Qwen hidden cache belongs to different inputs')
        with np.load(path) as z:
            values = z['features']
            if values.shape != hidden.shape:
                raise ValueError(f'Existing hidden cache has shape {values.shape}, expected {hidden.shape}')
            hidden[:] = values
        start = int(saved.get('next_index', 0))

    def save(next_index):
        tmp = out / 'qwen_text_hidden.tmp.npz'
        np.savez_compressed(tmp, features=hidden, sample_ids=np.asarray(ids))
        tmp.replace(path)
        p = progress.with_suffix('.tmp')
        p.write_text(
            json.dumps(
                dict(
                    backend=backend,
                    sample_ids=ids,
                    next_index=next_index,
                    hidden_size=hidden_size,
                    max_length=max_length,
                    batch_size=batch_size,
                )
            ),
            encoding='utf-8',
        )
        p.replace(progress)

    prompts = {
        i: build_trajectory_prompt([rows[j] for j in history[i]], tokenizer)
        for i in indices
    }
    for batch_start in range(start, len(indices), batch_size):
        batch_indices = indices[batch_start : batch_start + batch_size]
        batch_prompts = [prompts[i] for i in batch_indices]
        encoded = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
            **trajectory_tokenizer_kwargs(tokenizer),
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(
                **encoded,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            states = getattr(output, 'hidden_states', None)
            if not states:
                raise RuntimeError('Qwen forward did not return hidden states')
            token_hidden = states[-1]
            last = encoded['attention_mask'].long().sum(-1).clamp_min(1) - 1
            vectors = token_hidden[torch.arange(token_hidden.shape[0], device=device), last]
            vectors = vectors.float().cpu().numpy()
        hidden[batch_start : batch_start + len(batch_indices)] = vectors
        next_index = batch_start + len(batch_indices)
        if next_index % 100 == 0 or next_index == len(indices):
            save(next_index)
            print('Qwen hidden trajectory', next_index, len(indices), flush=True)

    write_json(
        out / 'metadata.json',
        dict(
            backend=backend,
            input='transcript and verified historical transcripts only; no raw audio/video or labels',
            feature_kind='frozen last non-padding Qwen hidden state',
            hidden_size=hidden_size,
            max_length=max_length,
            batch_size=batch_size,
            limited_run=bool(limit),
            samples=len(indices),
        ),
    )
