"""V7.4 ChangeSequence with independent peak-end selection for text, audio and vision."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .backbone_identity import validate_warmstart_identity
from .lora_model_v74 import V74ChangeSequenceRegressor
from .text_route_cache import file_sha256
from .tri_model_pe_router import select_tri_modal_history


class V74TriModelPERegressor(V74ChangeSequenceRegressor):
    """Retain the V7.4 prediction network and replace its history selection."""

    supported_history_selections = {'tri_modal_pe'}

    def __init__(self, dims, cfg, device):
        if int(cfg.get('ordinal_bins', 11)) != 11:
            raise ValueError('TriModel_PE expects 11 sentiment state bins for each modality')
        if int(cfg.get('c2_history_budget', 2)) != 2 or int(cfg.get('c2_preceding_steps', 0)) != 0:
            raise ValueError('TriModel_PE selects only the peak and end of each modality')
        super().__init__(dims, {**cfg, 'history_selection': cfg.get('history_selection', 'tri_modal_pe'),
                               'c2_preceding_steps': 0}, device)

    def _route_history(self, routing_logits, masks, lengths):
        if routing_logits is None:
            raise ValueError('TriModel_PE requires feature-aligned text, audio and vision ordinal logits')
        return select_tri_modal_history(
            routing_logits, masks, lengths, tie_epsilon=self.route_tie_epsilon,
            peak_score_mode=self.peak_score_mode,
        )


def restore_v74_parent(model, cfg):
    """Restore the warm-start before overlaying the compact V7.4 checkpoint."""
    parent_path = Path(cfg['init_checkpoint'])
    warm_path = Path(cfg['routing_teacher_checkpoint'])
    fit_path = Path(cfg['tri_parent_fit_config'])
    parent_fit = json.loads(fit_path.read_text(encoding='utf-8'))
    if parent_fit.get('model_version') != 'v7_4_change_sequence':
        raise ValueError('TriModel_PE requires a fitted V7.4 ChangeSequence parent')
    if int(parent_fit.get('seed', -1)) != int(cfg['seed']):
        raise ValueError('The V7.4 parent seed does not match TriModel_PE')
    warm_sha = file_sha256(warm_path)
    if parent_fit.get('init_checkpoint_sha256') != warm_sha:
        raise ValueError('Warm-start does not match the fitted V7.4 parent')
    if Path(parent_fit['out']).resolve() != parent_path.parent.parent.resolve():
        raise ValueError('Parent checkpoint and fit configuration belong to different runs')

    parent_cfg = cfg
    if cfg.get('tri_parent_feature_cache'):
        source, target = Path(cfg['tri_parent_feature_cache']).resolve(), Path(cfg['cache']).resolve()
        lineage = json.loads((target / 'visual_subset_audit.json').read_text(encoding='utf-8'))
        if (
            lineage.get('selection') != 'native_visual_mask'
            or lineage.get('source_cache') != str(source)
            or lineage.get('output_cache') != str(target)
            or Path(parent_fit['cache']).resolve() != source
            or lineage.get('split_counts') != cfg.get('full_split_expected_counts')
        ):
            raise ValueError('The TriModel_PE visual subset does not match the declared V7.4 parent cache')
        for name in ('manifest.jsonl', 'metadata.json', 'features.npz'):
            if (lineage['source_sha256'][name] != file_sha256(source / name)
                    or lineage['output_sha256'][name] != file_sha256(target / name)):
                raise ValueError(f'TriModel_PE visual subset lineage mismatch for {name}')
        # Only the existing checkpoints use the source cache identity.
        parent_cfg = {**cfg, 'cache': parent_fit['cache']}

    warm = torch.load(warm_path, map_location='cpu', weights_only=False)
    parent = torch.load(parent_path, map_location='cpu', weights_only=False)
    validate_warmstart_identity(warm, parent_cfg)
    validate_warmstart_identity(parent, parent_cfg)
    parent_state = parent['state_dict']
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(parent_state) != trainable:
        raise ValueError('The compact V7.4 parent does not match the TriModel_PE trainable parameters')
    if not model.is_dual_audio:
        frozen_audio = {name for name, _ in model.named_parameters() if name.startswith('enc.1.')}
        if frozen_audio - warm['state_dict'].keys():
            raise ValueError('The warm-start is missing the frozen audio input encoder')
    state = {**warm['state_dict'], **parent_state}
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f'Unexpected V7.4 parent parameters: {result.unexpected_keys}')
    return {
        'parent_checkpoint': str(parent_path),
        'parent_checkpoint_sha256': file_sha256(parent_path),
        'parent_epoch': parent.get('epoch'),
        'parent_feature_cache': parent_cfg['cache'],
        'training_feature_cache': cfg['cache'],
        'warmstart_checkpoint': str(warm_path),
        'warmstart_checkpoint_sha256': warm_sha,
    }
