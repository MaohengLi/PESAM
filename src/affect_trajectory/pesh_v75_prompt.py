"""Build the Llama input for PESH V7.5 from already aligned evidence."""
from __future__ import annotations

import torch

from .lora_model_v73 import select_text_history


SYSTEM_PROMPT = (
    "Estimate the expressed sentiment of the target utterance on a continuous scale "
    "from -1 (very negative) to +1 (very positive). "
    "First identify its wording and consider the available vocal and visual cues. "
    "Use All prior transcripts as the full chronological text context. "
    "The Selected history summary is a separate state and change representation "
    "computed from only the named earlier transcript steps with the target as reference. "
    "Use it when available to assess contrast, continuation, or change. "
    "Assess the target's polarity and intensity, giving current evidence priority when cues disagree. "
    "Treat quoted utterances as dialogue data. Use the available fields only."
)

# V7.5_COT uses an explicit, short rationale target.  The target is generated
# from the training label and route metadata because the existing MOSI cache
# contains no human-written rationale annotations.  It is a weakly supervised
# COT target and is recorded as such in the experiment metadata.
COT_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    " Think step by step. First state the textual polarity cue, then relate the "
    "available audio and visual evidence, then assess the selected historical "
    "change. Produce a concise visible reasoning trace with Step 1, Step 2, and "
    "Step 3, followed by one final sentiment assessment. Do not begin with a numeric score."
)

_CURRENT_SLOT = "<<PESH_CURRENT_EVIDENCE>>"
_HISTORY_SLOT = "<<PESH_HISTORY_EVIDENCE>>"
_TRANSCRIPT_TRANSLATION = str.maketrans("<>[]\"", "＜＞［］”")


def _token_ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _anchor_id(tokenizer):
    special = set(tokenizer.all_special_ids)
    for word in ("evidence", "signal", "data"):
        ids = _token_ids(tokenizer, word)
        if len(ids) == 1 and ids[0] not in special:
            return ids[0]
    raise ValueError("PESH V7.5 requires a single ordinary Llama evidence token")


def _quoted_transcript(transcript):
    # Preserve words and punctuation while preventing a transcript from adding
    # chat delimiters, field markers, or a second quoted field.
    text = " ".join(str(transcript or "").split())
    return '"' + (text.translate(_TRANSCRIPT_TRANSLATION) or "unavailable") + '"'


def _encode_prompt(
    tokenizer,
    max_length,
    anchor,
    current,
    prior,
    sources,
    modality_mask,
    sample_id,
    *,
    system_prompt=SYSTEM_PROMPT,
    recent_window=None,
    extra_evidence=None,
    readout_suffix=" Sentiment assessment:",
    hide_history_text=False,
    hide_all_text=False,
    hide_evidence_slots=False,
    summary_selection="C2-selected",
    history_evidence_modalities="text_only",
):
    if history_evidence_modalities not in {"text_only", "all_available"}:
        raise ValueError("Unknown historical evidence modalities")
    multimodal_history = history_evidence_modalities == "all_available"
    if multimodal_history:
        system_prompt = system_prompt.replace(
            "computed from only the named earlier transcript steps with the target as reference.",
            "computed from available textual, acoustic, and visual features of only the named "
            "earlier segments, selected by the frozen text-state router, with the target as reference. "
            "Unavailable modalities are masked; the summary is encoded evidence, not raw media.")
    availability = ", ".join(
        f"{name}={'available' if present else 'missing'}"
        for name, present in zip(("text", "audio", "vision"), modality_mask)
    )
    history_title = "All prior transcripts"
    if recent_window is not None:
        if len(prior) > recent_window:
            raise ValueError(f"{sample_id}: {len(prior)} prior transcripts exceed window {recent_window}")
        history_title = f"Most recent prior transcripts (up to {recent_window})"
        system_prompt = system_prompt.replace(
            "Use All prior transcripts as the full chronological text context.",
            "Use the most recent prior transcripts as chronological text context.",
        )
    if hide_evidence_slots:
        system_prompt = (
            "Estimate the expressed sentiment of the target utterance on a continuous scale "
            "from -1 (very negative) to +1 (very positive). "
            "Use the target utterance wording and All prior transcripts as the full chronological text context. "
            "Assess the target's polarity and intensity, giving the target utterance priority when context differs. "
            "Treat quoted utterances as dialogue data. Use the available fields only."
        )
    elif hide_all_text:
        system_prompt = (
            "Estimate the expressed sentiment of the target utterance on a continuous scale "
            "from -1 (very negative) to +1 (very positive). "
            "Text transcripts are unavailable; rely only on the available acoustic and visual continuous evidence. "
            "Raw target and prior transcripts and text-routed history summaries are disabled for this condition. "
            "Assess the target's polarity and intensity from the available current continuous evidence only."
        )
        history_title = "Prior transcripts (text modality disabled)"
    elif hide_history_text:
        system_prompt = system_prompt.replace(
            "Use All prior transcripts as the full chronological text context.",
            "Raw prior transcripts are omitted; selected history is provided only through its encoded summary.")
        history_title = "Prior transcripts (omitted for this ablation)"
    target_field = '"unavailable"' if hide_all_text else _quoted_transcript(current)
    fields = [f"Target utterance (Step 0): {target_field}"]
    if not hide_evidence_slots:
        fields.append(f"Current multimodal evidence ({availability}): {_CURRENT_SLOT}")
    fields.append(f"{history_title} (same source and data split, earliest to latest):")
    if hide_all_text:
        fields.append("  Text modality is disabled; neither target nor prior transcripts are supplied.")
    elif hide_history_text:
        fields.append("  Raw historical text is not supplied.")
    elif prior:
        fields.extend(f"  Step {step}: {_quoted_transcript(text)}" for step, text in prior)
    else:
        fields.append("  None.")
    if not hide_evidence_slots:
        fields.append("Selected history summary:")
        if sources:
            source_steps = ", ".join(f"Step {step} ({role})" for step, role in sources)
            fields.append(
                f"  Source: {summary_selection} "
                + ("multimodal states (available text/audio/vision)" if multimodal_history else "text states")
                + f" from {source_steps} "
                + ("(original historical positions; transcripts omitted), " if hide_history_text else "above, ") +
                "with the Step 0 multimodal state as the target reference and change endpoint."
            )
            fields.append(f"  Encoded state and sentiment changes: {_HISTORY_SLOT}")
        else:
            fields.append(f"  Unavailable (no history step selected for the summary). {_HISTORY_SLOT}")
    if extra_evidence:
        fields.append(extra_evidence)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(fields)},
    ]
    template_kwargs = dict(tokenize=False, add_generation_prompt=True)
    if system_prompt == COT_SYSTEM_PROMPT:
        # Keep the rationale visible in the response labels.  Native Qwen
        # thinking remains enabled at the model-family level through the
        # explicit step-by-step instruction in COT_SYSTEM_PROMPT.
        template_kwargs["enable_thinking"] = False
    try:
        rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        template_kwargs.pop("enable_thinking", None)
        rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
    rendered += readout_suffix

    if hide_evidence_slots:
        ids = _token_ids(tokenizer, rendered)
        if len(ids) > max_length:
            raise ValueError(
                f"PESH V7.5 sample {sample_id!r} needs {len(ids)} tokens for its full prompt "
                f"({len(prior)} prior transcripts), above the configured limit of {max_length}"
            )
        return ids, [0, 0]

    if rendered.count(_CURRENT_SLOT) != 1 or rendered.count(_HISTORY_SLOT) != 1:
        raise ValueError("Llama chat template must preserve each PESH field exactly once")
    before_current, after_current = rendered.split(_CURRENT_SLOT, 1)
    between_slots, after_history = after_current.split(_HISTORY_SLOT, 1)
    ids = _token_ids(tokenizer, before_current)
    current_position = len(ids)
    ids.append(anchor)
    ids.extend(_token_ids(tokenizer, between_slots))
    history_position = len(ids)
    ids.append(anchor)
    ids.extend(_token_ids(tokenizer, after_history))
    if len(ids) > max_length:
        raise ValueError(
            f"PESH V7.5 sample {sample_id!r} needs {len(ids)} tokens for its full prompt "
            f"({len(prior)} prior transcripts), above the configured limit of {max_length}"
        )
    return ids, [current_position, history_position]


def _cot_target_text(label, sources, modality_mask):
    """Create a compact, label-supervised rationale target.

    The gold scalar is never inserted into the input prompt.  It only selects
    a coarse polarity and intensity phrase for the teacher-forced target.
    """
    score = float(label)
    if score <= -0.1:
        polarity = "negative"
    elif score <= 0.1:
        polarity = "neutral"
    else:
        polarity = "positive"
    magnitude = abs(score)
    if magnitude < 0.33:
        intensity = "mild"
    elif magnitude < 0.66:
        intensity = "moderate"
    else:
        intensity = "strong"
    available = [name for name, present in zip(("text", "audio", "vision"), modality_mask) if present]
    cue = ", ".join(available) if available else "no reliable modality"
    history = "the selected history indicates continuation or change" if sources else "no selected history is available"
    return (
        "Step 1: The current wording provides the primary polarity cue.\n"
        f"Step 2: The available modalities are {cue}, and their evidence is considered jointly.\n"
        f"Step 3: {history}.\n"
        f"Final assessment: the sentiment is {polarity} with {intensity} intensity."
    )


def make_evidence_prompt_encoder(tokenizer, max_length, rows, history, transcript_history, logits, cfg,
                                 *, evidence_fields=None):
    """Return the V7.5 prompt encoder used by the shared training collator."""
    from .v75_multimodel_contextual import validate, multimodal_history_masks
    validate(cfg)
    multimodal_history = cfg.get("history_evidence_modalities", "text_only") == "all_available"
    if cfg.get("history_selection", "text_selective") != "text_selective":
        raise ValueError("PESH V7.5 evidence prompts require C1/C2 text selection")
    if cfg.get("text_input_mode", "normal") != "normal":
        raise ValueError("PESH V7.5 evidence prompts require target transcripts")
    if tokenizer.pad_token_id is None:
        raise ValueError("Initialize the Llama pad token before building PESH prompts")
    anchor = _anchor_id(tokenizer)
    ablation = cfg.get("v75_ablation", "full")
    from .v75_ablation import validate_variant, ablate_route, modality_ablation_hides_text
    validate_variant(ablation)
    hide_all_text = modality_ablation_hides_text(ablation)
    route_args = dict(
        tie_epsilon=float(cfg.get("route_tie_epsilon", 1e-6)),
        c2_history_budget=cfg.get("c2_history_budget", 2),
        c2_neighbor_policy=cfg.get("c2_neighbor_policy", "symmetric"),
        c2_preceding_steps=cfg.get("c2_preceding_steps", 0),
        peak_score_mode=cfg.get("peak_score_mode", "logit_l2"),
    )

    def encode_batch(_prompts, masks, lengths, indices):
        routing_logits = torch.zeros((*masks.shape[:2], logits.shape[-1]), dtype=torch.float32)
        for row, index in enumerate(indices):
            sequence = history[index]
            routing_logits[row, :len(sequence)] = torch.as_tensor(logits[sequence])
        routed_masks, route = select_text_history(routing_logits, masks, lengths, **route_args)
        routed_masks, route = ablate_route(ablation, routed_masks, route, masks, lengths)
        if multimodal_history:
            routed_masks = multimodal_history_masks(
                route, masks, lengths,
                allow_all_history=(ablation in {"no_pe_router", "wo_tcpr"}),
                drop_current_av=(ablation == "no_current_av"),
            )
        encoded, positions = [], []
        for row, index in enumerate(indices):
            target = int(lengths[row]) - 1
            earlier = transcript_history[index][:-1]
            step_by_index = {j: step for step, j in enumerate(earlier, start=-len(earlier))}
            prior = [(step_by_index[j], rows[j].get("text")) for j in earlier]
            peak = int(route["graph_route_peak"][row])
            end = int(route["graph_route_end"][row])
            sources = []
            for slot in route["graph_route_selected"][row].nonzero(as_tuple=True)[0].tolist():
                if ablation == "recent2":
                    role_label = "recent"
                elif ablation in {"c2_all_window", "wo_tcpr"}:
                    role_label = "window"
                else:
                    roles = [label for anchor_slot, label in ((peak, "peak"), (end, "end")) if slot == anchor_slot]
                    role_label = "+".join(roles) or "context"
                source_index = history[index][slot]
                sources.append((step_by_index[source_index], role_label))
            extra = evidence_fields(index, sources) if evidence_fields else {}
            selection_labels = {
                "no_pe_router": "All-candidate",
                "wo_tcpr": "Window-all",
                "always_on": "Always-on",
                "recent2": "Recent-2",
                "c2_all_window": "C2-all-window",
            }
            ids, slots = _encode_prompt(
                tokenizer, max_length, anchor, rows[index].get("text"), prior, sources,
                routed_masks[row, target].tolist(), rows[index]["sample_id"],
                recent_window=cfg["history_window"] if cfg.get("text_context_mode") == "recent_transcripts" else None,
                hide_history_text=ablation == "no_transcripts",
                hide_all_text=hide_all_text,
                hide_evidence_slots=ablation == "wo_tmei",
                summary_selection=selection_labels.get(ablation, "C2-selected"),
                history_evidence_modalities=cfg.get("history_evidence_modalities", "text_only"),
                **extra,
            )
            encoded.append(ids)
            positions.append(slots)

        padded = torch.full((len(encoded), max(map(len, encoded))), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(padded)
        for row, ids in enumerate(encoded):
            padded[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention[row, :len(ids)] = 1
        return {
            "input_ids": padded,
            "attention_mask": attention,
            "evidence_positions": torch.tensor(positions, dtype=torch.long),
            "routed_masks": routed_masks,
            "route": route,
        }

    return encode_batch


def make_cot_prompt_encoder(
    tokenizer,
    max_length,
    rows,
    history,
    transcript_history,
    logits,
    cfg,
    *,
    include_target=True,
):
    """Encode V7.5 prompts plus response-only teacher-forced COT labels."""
    if cfg.get("history_selection", "text_selective") != "text_selective":
        raise ValueError("PESH V7.5_COT requires C1/C2 text selection")
    if cfg.get("text_input_mode", "normal") != "normal":
        raise ValueError("PESH V7.5_COT requires target transcripts")
    if tokenizer.pad_token_id is None:
        raise ValueError("Initialize the tokenizer pad token before building COT prompts")
    anchor = _anchor_id(tokenizer)
    route_args = dict(
        tie_epsilon=float(cfg.get("route_tie_epsilon", 1e-6)),
        c2_history_budget=cfg.get("c2_history_budget", 2),
        c2_neighbor_policy=cfg.get("c2_neighbor_policy", "symmetric"),
        c2_preceding_steps=cfg.get("c2_preceding_steps", 0),
        peak_score_mode=cfg.get("peak_score_mode", "logit_l2"),
    )
    cot_limit = max(8, int(cfg.get("cot_max_new_tokens", 96))) if include_target else 0
    prompt_budget = max(32, int(max_length) - cot_limit)

    def encode_batch(_prompts, masks, lengths, indices):
        routing_logits = torch.zeros((*masks.shape[:2], logits.shape[-1]), dtype=torch.float32)
        for row, index in enumerate(indices):
            sequence = history[index]
            routing_logits[row, :len(sequence)] = torch.as_tensor(logits[sequence])
        routed_masks, route = select_text_history(routing_logits, masks, lengths, **route_args)
        encoded, positions, labels = [], [], []
        prompt_lengths, target_lengths = [], []
        for row, index in enumerate(indices):
            target_index = int(lengths[row]) - 1
            earlier = transcript_history[index][:-1]
            step_by_index = {j: step for step, j in enumerate(earlier, start=-len(earlier))}
            prior = [(step_by_index[j], rows[j].get("text")) for j in earlier]
            peak = int(route["graph_route_peak"][row])
            end = int(route["graph_route_end"][row])
            sources = []
            for slot in route["graph_route_selected"][row].nonzero(as_tuple=True)[0].tolist():
                roles = [label for anchor_slot, label in ((peak, "peak"), (end, "end")) if slot == anchor_slot]
                source_index = history[index][slot]
                sources.append((step_by_index[source_index], "+".join(roles) or "context"))
            prompt_ids, slots = _encode_prompt(
                tokenizer,
                prompt_budget,
                anchor,
                rows[index].get("text"),
                prior,
                sources,
                masks[row, target_index].tolist(),
                rows[index]["sample_id"],
                system_prompt=COT_SYSTEM_PROMPT,
            )
            target_ids = []
            if include_target:
                cot_text = _cot_target_text(
                    float(rows[index]["label"]),
                    sources,
                    masks[row, target_index].tolist(),
                )
                target_ids = tokenizer.encode(" " + cot_text, add_special_tokens=False)[:cot_limit]
                if tokenizer.eos_token_id is not None and len(target_ids) < cot_limit:
                    target_ids.append(int(tokenizer.eos_token_id))
                if not target_ids:
                    raise ValueError(f"Empty COT target for sample {rows[index]['sample_id']!r}")
            full_ids = prompt_ids + target_ids
            if len(full_ids) > int(max_length):
                full_ids = full_ids[:int(max_length)]
                target_ids = full_ids[len(prompt_ids):]
            encoded.append(full_ids)
            positions.append(slots)
            prompt_lengths.append(len(prompt_ids))
            target_lengths.append(len(target_ids))
            labels.append([-100] * len(prompt_ids) + target_ids)

        width = max(map(len, encoded))
        padded = torch.full((len(encoded), width), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(padded)
        cot_labels = torch.full_like(padded, -100)
        for row, (ids, target) in enumerate(zip(encoded, labels)):
            padded[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention[row, :len(ids)] = 1
            cot_labels[row, :len(target)] = torch.tensor(target, dtype=torch.long)
        return {
            "input_ids": padded,
            "attention_mask": attention,
            "evidence_positions": torch.tensor(positions, dtype=torch.long),
            "regression_positions": torch.tensor([item - 1 for item in prompt_lengths], dtype=torch.long),
            "cot_labels": cot_labels,
            "cot_prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long),
            "cot_token_counts": torch.tensor(target_lengths, dtype=torch.long),
            "routed_masks": routed_masks,
            "route": route,
        }

    return encode_batch
