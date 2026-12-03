"""Build constrained evidence records using the same V7.5 routes and transcripts."""
from functools import lru_cache

import torch

from .atomic_evidence_fields import (
    FIELD_NAMES, combination_atoms, combination_signature, field_choices, modality_prompt,
    operator_span_compat,
)
from .pesh_v75_prompt import SYSTEM_PROMPT, make_evidence_prompt_encoder


ATOMIC_INSTRUCTION = (
    " Ground the assessment in four short evidence fields: quoted wording, "
    "its operators, agreement or conflict among available modalities, and a "
    "reference to selected history. Use unknown or none when evidence is missing. "
    "The modality estimates are fallible model predictions. Assess the current utterance."
)


def make_atomic_encoder(tokenizer, max_length, rows, history, transcript_history,
                        route_logits, cfg, records, *, training):
    suffix = tokenizer.encode(" Sentiment assessment:", add_special_tokens=False)
    ceiling = int(cfg.get("atomic_record_budget", 96))
    if not suffix or not 0 < ceiling <= 96:
        raise ValueError("A nonempty score suffix and a record budget in [1, 96] are required")
    special_ids = frozenset(tokenizer.all_special_ids)

    @lru_cache(maxsize=16384)
    def option_ids(option):
        ids = tokenizer.encode(" " + option.strip() + "\n", add_special_tokens=False)
        if not ids or any(i in special_ids for i in ids):
            raise ValueError(f"Invalid evidence choice {option!r}")
        return tuple(ids)

    @lru_cache(maxsize=len(rows))
    def pack_choices(index, sources):
        record = records[rows[index]["sample_id"]]
        options, targets = field_choices(record, sources)
        if len(options) != len(FIELD_NAMES) or any(not values for values in options):
            raise ValueError(f"Missing field or fallback for {rows[index]['sample_id']}")
        # Remove whole options only. Reindex the weak target after pruning. An
        # unavailable weak target contributes no CE. Its text never enters the prompt.
        groups = [[(original, text, option_ids(text)) for original, text in enumerate(values)]
                  for values in options]
        def budget():
            return len(suffix) + sum(max(len(option[2]) for option in group) for group in groups)
        while budget() > ceiling:
            lengths = [max(len(option[2]) for option in group) for group in groups]
            removable = [(len(option[2]), f, i) for f, group in enumerate(groups)
                         for i, option in enumerate(group) if i and len(option[2]) == lengths[f]]
            if not removable:
                raise ValueError(f"Fallback records exceed token budget for {rows[index]['sample_id']}")
            _, f, i = max(removable)
            del groups[f][i]
        retained = [[entry[1] for entry in group] for group in groups]
        compatibility = operator_span_compat(retained)
        selected = [next((i for i, entry in enumerate(group) if entry[0] == t), -100)
                    for group, t in zip(groups, targets)]
        return [[entry[2] for entry in group] for group in groups], selected, compatibility, budget()

    packed = []
    def evidence_fields(index, sources):
        packed.append(pack_choices(index, tuple(sources)))
        return dict(system_prompt=SYSTEM_PROMPT + ATOMIC_INSTRUCTION,
                    extra_evidence=modality_prompt(records[rows[index]["sample_id"]]),
                    readout_suffix=" Evidence record:")

    prompt_encoder = make_evidence_prompt_encoder(tokenizer, max_length, rows, history,
        transcript_history, route_logits, cfg, evidence_fields=evidence_fields)

    def encode(prompts, masks, lengths, indices):
        packed.clear()
        encoded = prompt_encoder(prompts, masks, lengths, indices)
        count = len(indices)
        fields = len(FIELD_NAMES)
        options_count = max(len(group) for groups, _, _, _ in packed for group in groups)
        width = max(len(option) for groups, _, _, _ in packed for group in groups for option in group)
        options = torch.full((count, fields, options_count, width), -1, dtype=torch.long)
        sizes = torch.zeros((count, fields, options_count), dtype=torch.long)
        compatible = torch.zeros((count, options_count, options_count), dtype=torch.bool)
        for b, (groups, _, scope, record_budget) in enumerate(packed):
            prompt_length = int(encoded["attention_mask"][b].sum())
            if prompt_length + record_budget > max_length:
                sid = rows[indices[b]]["sample_id"]
                raise ValueError(f"{sid}: full prompt {prompt_length} + evidence {record_budget} exceeds {max_length}")
            for f, group in enumerate(groups):
                for i, ids in enumerate(group):
                    options[b, f, i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                    sizes[b, f, i] = len(ids)
            compatible[b, :len(groups[0]), :len(groups[1])] = torch.as_tensor(scope, dtype=torch.bool)
        encoded.update(atom_options=options, atom_option_lengths=sizes, atom_scope_compat=compatible,
                       atom_score_ids=torch.tensor(suffix, dtype=torch.long).expand(count, -1))
        if training:
            encoded["atom_targets"] = torch.tensor([targets for _, targets, _, _ in packed], dtype=torch.long)
        return encoded

    return encode


def prediction_evidence(outputs, encoded, b, tokenizer, record):
    choices = outputs["atomic_choices"][b].tolist()
    fields = {}
    for f, (name, index) in enumerate(zip(FIELD_NAMES, choices)):
        if not 0 <= index < encoded["atom_option_lengths"].shape[-1]:
            raise ValueError(f"Invalid selected evidence field {name}: {index}")
        n = int(encoded["atom_option_lengths"][b, f, index])
        if n <= 0:
            raise ValueError(f"Model selected unavailable option for {name}")
        ids = encoded["atom_options"][b, f, index, :n].tolist()
        fields[name] = tokenizer.decode(ids, skip_special_tokens=False).strip()
    if not bool(encoded["atom_scope_compat"][b, choices[0], choices[1]]):
        raise ValueError("Selected operator outside the cited span's scope")
    available = (encoded["atom_option_lengths"][b] > 0).sum(dim=1).tolist()
    return dict(atomic_fields=fields, atomic_choices=dict(zip(FIELD_NAMES, choices)),
                atomic_candidate_counts=dict(zip(FIELD_NAMES, available)),
                atomic_score_position=int(outputs["atomic_score_positions"][b]),
                atomic_record_tokens=int(outputs["atomic_record_lengths"][b]),
                combination_atoms=list(combination_atoms(record)),
                combination_group=record["combination_group"],
                combination_signature=combination_signature(record))
