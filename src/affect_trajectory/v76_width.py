"""1024-wide task network with explicit Qwen-only V6 initialization."""
import torch
import math


def load_wide_continuation(model, checkpoint):
    """Restore every trainable wide-network tensor, including the Qwen adapter."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = saved['state_dict']
    required = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != set(required):
        raise ValueError('Continuation requires exact trainable parameter coverage')
    if any(state[n].shape != p.shape or not torch.isfinite(state[n]).all()
           for n, p in required.items()):
        raise ValueError('Invalid continuation tensor shape or nonfinite weights')
    model.load_state_dict(state, strict=False)
    return set(state), dict(mode='full_wide_weights_fresh_optimizer',
        source_epoch=saved['epoch'], source_valid=saved['valid'],
        loaded_tensors=len(state), optimizer_restored=False,
        note='Source checkpoint has no optimizer/RNG state; continuation epochs are relative.')


def continuation_multiplier(step, total_updates, minimum):
    if total_updates < 1 or not 0 < minimum <= 1:
        raise ValueError('Invalid continuation schedule')
    progress = min(1.0, max(0.0, step / total_updates))
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def load_qwen_only(model, checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
    own = model.state_dict()
    required = {n for n,p in model.named_parameters() if p.requires_grad and n.startswith('qwen.')}
    selected = {n:v for n,v in saved.items() if n.startswith('qwen.')}
    if not required or required - selected.keys():
        raise ValueError('V6 checkpoint missing trained Qwen adapters')
    if any(n not in own or own[n].shape != v.shape for n,v in selected.items()):
        raise ValueError('Incompatible Qwen checkpoint')
    model.load_state_dict(selected, strict=False)
    return set(selected), dict(mode='qwen_only_task_network_reinitialized',
        loaded_parameters=sorted(selected), omitted_v6_task_parameters=sorted(set(saved)-set(selected)),
        new_hidden=model.hidden, original_task_hidden=128,
        note='No 128d task heads are loaded, including shape-compatible biases/norms.')


def width_parameter_groups(model, cfg):
    grouped={'lora': [], 'task': []};names={k:[] for k in grouped}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        key='lora' if name.startswith('qwen.') and 'lora_' in name else 'task'
        if name.startswith('qwen.') and key!='lora':raise ValueError('Unexpected trainable Qwen base')
        grouped[key].append(p);names[key].append(name)
    assert all(grouped.values())
    assert len({id(p) for ps in grouped.values() for p in ps}) == sum(map(len,grouped.values()))
    rates={'lora':float(cfg['lora_lr']), 'task':float(cfg['head_lr'])}
    return [dict(name=k,params=v,lr=rates[k]) for k,v in grouped.items()], {
        k:dict(names=names[k],parameters=sum(p.numel() for p in v),lr=rates[k]) for k,v in grouped.items()}
