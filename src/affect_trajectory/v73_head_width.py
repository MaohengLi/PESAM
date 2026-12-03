"""Optional final-head widening; the V7.3 default remains 384->128->1."""
from pathlib import Path
import torch
from torch import nn

HEAD_KEYS = {'reg_head.' + suffix for suffix in
             ('0.weight', '0.bias', '1.weight', '1.bias', '4.weight', '4.bias')}


def make_head(input_dim, hidden, dropout):
    if hidden <= 0:
        raise ValueError('regression_hidden must be positive')
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden),
                         nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))


def expand_state(state, own, required):
    """Repeat hidden units and divide output weights; eval function is preserved."""
    unexpected = set(state) - set(own)
    missing = (set(required) | HEAD_KEYS) - set(state)
    if unexpected or missing:
        raise RuntimeError(f'Incompatible initialization: unexpected={unexpected}, missing={missing}')
    source = state['reg_head.0.weight'].shape[0]
    target = own['reg_head.0.weight'].shape[0]
    if target < source or target % source:
        raise ValueError(f'Head width must be an integer expansion: {source}->{target}')
    factor = target // source
    result = dict(state)
    for name in ('0.weight', '0.bias', '1.weight', '1.bias'):
        key = 'reg_head.' + name
        repeats = (factor,) + (1,) * (state[key].ndim - 1)
        result[key] = state[key].repeat(*repeats)
    result['reg_head.4.weight'] = state['reg_head.4.weight'].repeat(1, factor) / factor
    bad = [k for k, value in result.items()
           if value.shape != own[k].shape or not torch.isfinite(value).all()]
    if bad:
        raise RuntimeError(f'Incompatible/nonfinite checkpoint tensors: {bad}')
    return result, dict(source_width=source, target_width=target, replication_factor=factor,
        method='duplicate hidden/LN units; divide repeated output weights by factor',
        preservation='eval mode, up to floating-point tolerance; training dropout remains independent',
        loaded_tensors=len(result), optimizer_restored=False)


def load_expanded_head(model, checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
    required = {n for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith('graph.')}
    expanded, report = expand_state(state, model.state_dict(), required)
    model.load_state_dict(expanded, strict=False)
    report['source_checkpoint'] = str(Path(checkpoint))
    return set(expanded), report
