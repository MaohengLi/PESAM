import argparse,json
from pathlib import Path
import yaml

def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','audit','fit','smoke','sse-readout','qwen-cache','qwen-hidden-cache','fit-lora','fit-lora-v2','qwen-lora-fit','lora-smoke','v2-audit']);ap.add_argument('--config');ap.add_argument('--out');ap.add_argument('--limit',type=int,default=None);ap.add_argument('--probability-cache');ap.add_argument('--learner',default='ridge',choices=['ridge','catboost']);ap.add_argument('--variant',default='sse28',choices=['sse28','prob20','joint5']);a=ap.parse_args()
    if a.command=='sse-readout':
        from .readout import fit_readout
        print(fit_readout(a.probability_cache,a.out,a.variant,a.learner));return
    cfg=yaml.safe_load(Path(a.config).read_text(encoding='utf-8'))
    if a.command == 'v2-audit':
        from .train import history_indices
        from .v2_pipeline import audit_history, write_stage_record
        cache = Path(cfg['cache'])
        rows = [json.loads(line) for line in (cache / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
        history = history_indices(rows, int(cfg.get('history_window', 16)), cfg.get('trajectory_mode', 'pseudo_meta_order'), cfg.get('history_scope', 'same_split'))
        report = audit_history(rows, history)
        out = Path(a.out or 'results/v2'); out.mkdir(parents=True, exist_ok=True)
        (out / 'leakage_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        write_stage_record(out / '01_v1_locked.json', stage='v1_locked', status='pending_data_run', base_stage='v1', reason='Audit completed; run parity after cache is mounted.')
        print(json.dumps(report, indent=2)); return
    if a.command=='qwen-cache':
        from .qwen_cache import cache_qwen
        cache_qwen(cfg,a.out or 'runs/qwen_text_cache',8 if a.limit is None else a.limit);return
    if a.command=='qwen-hidden-cache':
        from .qwen_cache import cache_qwen_hidden
        cache_qwen_hidden(cfg,a.out or 'runs/qwen_text_hidden_cache',8 if a.limit is None else a.limit);return
    if a.command in ('fit-lora','fit-lora-v2','qwen-lora-fit','lora-smoke'):
        from .train_lora import fit_lora
        if a.command == 'fit-lora-v2':
            cfg['model_version'] = 'v2_soft_prefix'
        if a.command == 'lora-smoke':
            cfg['epochs'] = 1
        limit = (8 if a.limit is None else a.limit) if a.command == 'lora-smoke' else a.limit
        print(fit_lora(cfg,a.out or cfg.get('out','runs/qwen3_8b_lora'),limit));return
    if a.command=='prepare':
        from .data import prepare
        print(json.dumps(prepare(cfg['data'],a.out or cfg['cache']),indent=2));return
    if a.command=='audit':print((Path(cfg['cache'])/'audit.json').read_text());return
    from .train import fit
    if a.command=='smoke':cfg['epochs']=1
    print(fit(cfg,a.out or cfg['out'],8 if a.limit is None and a.command=='smoke' else (a.limit if a.command=='smoke' else None)))
if __name__=='__main__':main()
