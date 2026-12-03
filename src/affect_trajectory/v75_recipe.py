"""Isolated V7.5 engineering recipe; original V7.3 defaults stay intact."""
from __future__ import annotations

import math


def accumulation_divisor(batch_index, total_batches, accumulation):
    start = (batch_index // accumulation) * accumulation
    return min(accumulation, total_batches - start)


def lr_multiplier(step, warmup_updates, decay_updates, minimum=0.1):
    if warmup_updates < 1 or decay_updates <= warmup_updates or not 0 < minimum <= 1:
        raise ValueError('Invalid V7.5 schedule')
    if step < warmup_updates:
        return (step + 1) / warmup_updates
    progress = min(1.0, max(0.0, (step - warmup_updates) / (decay_updates - warmup_updates)))
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def parameter_groups(model, loaded_keys, cfg):
    rates = {'lora': float(cfg['lora_lr']), 'inherited': float(cfg['inherited_lr']),
             'history': float(cfg['history_lr'])}
    grouped = {name: [] for name in rates}
    names = {name: [] for name in rates}
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            raise ValueError(f'Duplicate optimizer parameter: {name}')
        seen.add(id(parameter))
        if 'lora_' in name:
            if name not in loaded_keys:
                raise ValueError(f'LoRA parameter not initialized from V6: {name}')
            group = 'lora'
        elif name in loaded_keys:
            group = 'inherited'
        elif name.startswith('graph.'):
            group = 'history'
        else:
            raise ValueError(f'Unclassified new parameter: {name}')
        grouped[group].append(parameter)
        names[group].append(name)
    if any(not values for values in grouped.values()):
        raise ValueError('Expected three nonempty optimizer groups')
    groups = [dict(params=grouped[name], lr=rates[name], name=name) for name in rates]
    report = {name: dict(lr=rates[name], names=names[name],
                         parameters=sum(p.numel() for p in grouped[name])) for name in rates}
    return groups, report
