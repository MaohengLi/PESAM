"""Extract frozen Phase-I 11-class ordinal text states for peak-end routing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from affect_trajectory.backbone_identity import backbone_identity, validate_warmstart_identity
from affect_trajectory.lora_model import (
    build_trajectory_prompt,
    load_qwen_tokenizer,
    trajectory_tokenizer_kwargs,
)
from affect_trajectory.lora_model_v3_pf import V5AlignedMAELoRATrajectoryRegressor
from affect_trajectory.text_route_cache import file_sha256, text_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to Phase-II PESAM YAML config.")
    parser.add_argument("--out", help="Optional override path for output .npz routing cache.")
    parser.add_argument(
        "--limit-per-split",
        type=int,
        help="Optional per-split sample cap for smoke testing only.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for extraction (default: cuda if available).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out or cfg["routing_logits_cache"])
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(f"Refusing to overwrite existing routing cache: {out}")

    cache = Path(cfg["cache"])
    rows = [
        json.loads(line)
        for line in (cache / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    teacher_cache = Path(cfg.get("routing_teacher_cache", cfg["cache"]))
    metadata = json.loads((teacher_cache / "metadata.json").read_text(encoding="utf-8"))
    teacher_cfg = dict(cfg)
    teacher_cfg["cache"] = str(teacher_cache)
    if "audio_legacy_dim" not in teacher_cfg and int(metadata["dims"][1]) > 768:
        teacher_cfg["audio_legacy_dim"] = int(
            metadata.get("audio_legacy_dim", int(metadata["dims"][1]) - 768)
        )

    selected: list[int] = []
    for split in ("train", "valid", "test"):
        ids = [i for i, r in enumerate(rows) if r["split"] == split]
        selected.extend(ids if args.limit_per_split is None else ids[: args.limit_per_split])
    target_count = len(selected)
    if args.limit_per_split is not None:
        if args.limit_per_split <= 0:
            raise ValueError("--limit-per-split must be positive")
        from affect_trajectory.train import history_indices

        history = history_indices(
            rows,
            int(cfg.get("history_window", 0)),
            cfg.get("trajectory_mode", "pseudo_clip_id"),
            cfg.get("history_scope", "same_split"),
        )
        selected = sorted({j for index in selected for j in history[index]})
    if not selected:
        raise ValueError("No utterances selected for state extraction")

    device = torch.device(args.device)
    torch.manual_seed(int(cfg.get("seed", 42)))
    model = V5AlignedMAELoRATrajectoryRegressor(metadata["dims"], teacher_cfg, device)
    payload = torch.load(
        cfg["routing_teacher_checkpoint"], map_location="cpu", weights_only=False
    )
    validate_warmstart_identity(payload, teacher_cfg)
    saved = payload["state_dict"]
    required = {
        n
        for n, p in model.named_parameters()
        if p.requires_grad
        and (n.startswith("qwen.") or n.startswith("qwen_proj.") or n.startswith("ordinal_head."))
    }
    if required - set(saved):
        raise ValueError("Phase-I checkpoint is missing trained text-branch parameters")
    model.load_state_dict(saved, strict=False)
    model.requires_grad_(False).to(device).eval()

    tokenizer = load_qwen_tokenizer(
        cfg["qwen_model"], local_files_only=bool(cfg.get("local_files_only", True))
    )
    max_len = int(cfg.get("routing_max_length", cfg.get("max_length", 256)))
    logits = np.zeros((len(rows), int(cfg.get("ordinal_bins", 11))), dtype=np.float32)
    present = np.zeros(len(rows), dtype=bool)

    with torch.inference_mode():
        for step, index in enumerate(selected):
            row = {"text": rows[index].get("text", ""), "sample_id": rows[index]["sample_id"]}
            prompt = build_trajectory_prompt([row], tokenizer)
            encoded = tokenizer(
                [prompt],
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
                **trajectory_tokenizer_kwargs(tokenizer),
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            output = model.qwen(
                **encoded, output_hidden_states=True, use_cache=False, return_dict=True
            )
            hidden = model._last_hidden(output)
            pooled = hidden[
                torch.arange(1, device=device), encoded["attention_mask"].sum(-1) - 1
            ].float()
            logits[index] = model.ordinal_head(model.qwen_proj(pooled))[0].float().cpu().numpy()
            present[index] = True
            if (step + 1) % 128 == 0 or step + 1 == len(selected):
                print(f"Extracted ordinal text states: {step + 1}/{len(selected)}", flush=True)

    if not np.isfinite(logits).all():
        raise RuntimeError("Non-finite ordinal logits encountered during extraction")

    identity = backbone_identity(teacher_cfg)
    provenance = dict(
        input_modalities=["text"],
        text_context_mode="current_only",
        representation="frozen_llm_text_branch_ordinal_logits",
        class_count=int(logits.shape[1]),
        teacher_checkpoint=str(cfg["routing_teacher_checkpoint"]),
        teacher_checkpoint_sha256=file_sha256(cfg["routing_teacher_checkpoint"]),
        teacher_training_note=(
            "Phase-I history-free model was jointly trained; extraction evaluates "
            "only its frozen text branch without labels or nonverbal features."
        ),
        qwen_model=str(cfg["qwen_model"]),
        max_length=max_len,
        text_fingerprint=text_fingerprint(rows),
        rows=len(rows),
        cached_rows=int(present.sum()),
        complete=bool(present.all()) and args.limit_per_split is None,
        smoke_only=args.limit_per_split is not None,
        target_rows=target_count,
        history_closure_rows=len(selected),
        limit_per_split=args.limit_per_split,
        labels_used=False,
        audio_vision_features_loaded=False,
        backbone_identity=identity,
        **identity,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez_compressed(
            stream,
            logits=logits,
            present=present,
            sample_ids=np.array([str(r["sample_id"]) for r in rows]),
        )
    out.with_suffix(".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
