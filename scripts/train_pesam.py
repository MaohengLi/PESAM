"""Train Phase-I initialization, full contextual PESAM, or audited ablations."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from affect_trajectory.v75_ablation import (
    FIVE_MODULE_ABLATION_VARIANTS,
    MODALITY_SUBSET_VARIANTS,
    WHEN_WHICH_VARIANTS,
)
from affect_trajectory.v75_multimodel_contextual import (
    FIVE_MODULE_ABLATION_VERSION,
    MODALITY_SUBSET_VERSION,
    VERSION,
    WHEN_WHICH_VERSION,
    validate,
)
from affect_trajectory.v75_no_warmstart import fresh_initialization_allowed

VARIANT_SPECS = {
    "wo_hfi": dict(
        paper_short="w/o HFI",
        paper_label="w/o History-Free Initialization",
        section_ref="III-A",
        overrides={
            "init_checkpoint": None,
            "allow_v75_fresh_initialization": True,
        },
        drop_keys=("init_checkpoint_sha256",),
    ),
    "wo_tcpr": dict(
        paper_short="w/o TCPR",
        paper_label="w/o Target-Conditioned Peak-End Routing",
        section_ref="III-B",
        overrides={},
        drop_keys=(),
    ),
    "wo_ast": dict(
        paper_short="w/o AST",
        paper_label="w/o Affective States and Transitions",
        section_ref="III-C",
        overrides={
            "graph_node_weight": 0.0,
            "graph_delta_weight": 0.0,
        },
        drop_keys=(),
    ),
    "wo_tmei": dict(
        paper_short="w/o TMEI",
        paper_label="w/o Transcript and Multimodal Evidence Integration",
        section_ref="III-D",
        overrides={},
        drop_keys=(),
    ),
    "wo_aux_losses": dict(
        paper_short="w/o Aux. Losses",
        paper_label="w/o Auxiliary Supervision Losses",
        section_ref="III-E",
        overrides={
            "aux_loss_weight": 0.0,
            "text_loss_weight": 0.0,
            "ordinal_loss_weight": 0.0,
            "graph_node_weight": 0.0,
            "graph_delta_weight": 0.0,
        },
        drop_keys=(),
    ),
}


def make_ablation_config(base: dict, variant: str, output: Path) -> dict:
    """Build a strictly validated single-factor ablation config from PESAM Full."""
    if base.get("experiment_version") != VERSION:
        raise ValueError(f"Expected base PESAM experiment_version={VERSION!r}")
    if variant in VARIANT_SPECS:
        spec = VARIANT_SPECS[variant]
        overrides = dict(spec["overrides"])
        cfg = dict(
            base,
            experiment_version=FIVE_MODULE_ABLATION_VERSION,
            experiment_name=f"{FIVE_MODULE_ABLATION_VERSION}_{variant}",
            v75_ablation=variant,
            out=str(output),
            **overrides,
        )
        for key in spec.get("drop_keys", ()):
            cfg.pop(key, None)
        validate(cfg)
        if variant == "wo_hfi" and not fresh_initialization_allowed(cfg):
            raise ValueError("wo_hfi failed fresh_initialization_allowed check")
        if variant != "wo_hfi" and fresh_initialization_allowed(cfg):
            raise ValueError(f"{variant} must not enable fresh initialization")
        all_keys = set(cfg) | set(base)
        changed = {k for k in all_keys if cfg.get(k) != base.get(k)}
        expected = {
            "experiment_version",
            "experiment_name",
            "v75_ablation",
            "out",
            *overrides.keys(),
            *spec.get("drop_keys", ()),
        }
        if not changed.issubset(expected):
            raise ValueError(
                f"Unexpected config keys changed for {variant}: {changed - expected}"
            )
        return cfg

    if variant in WHEN_WHICH_VARIANTS:
        cfg = dict(
            base,
            experiment_version=WHEN_WHICH_VERSION,
            experiment_name=f"{WHEN_WHICH_VERSION}_{variant}",
            v75_ablation=variant,
            out=str(output),
        )
        validate(cfg)
        return cfg

    if variant in MODALITY_SUBSET_VARIANTS:
        cfg = dict(
            base,
            experiment_version=MODALITY_SUBSET_VERSION,
            experiment_name=f"{MODALITY_SUBSET_VERSION}_{variant}",
            v75_ablation=variant,
            out=str(output),
        )
        validate(cfg)
        return cfg

    raise ValueError(f"Unknown PESAM ablation variant: {variant!r}")


def main() -> None:
    all_ablations = (
        *FIVE_MODULE_ABLATION_VARIANTS,
        *WHEN_WHICH_VARIANTS,
        *MODALITY_SUBSET_VARIANTS,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to Phase-I or PESAM YAML config.")
    parser.add_argument("--seed", type=int, help="Optional random seed override (e.g., 42, 43, 45, 46).")
    parser.add_argument(
        "--ablation",
        choices=all_ablations,
        help="Optional single-factor component, routing, or modality ablation variant.",
    )
    parser.add_argument("--out", help="Optional output directory override.")
    parser.add_argument("--smoke-limit", type=int, help="Optional sample limit for smoke check.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
        if args.out is None:
            default_out = Path(cfg["out"])
            cfg["out"] = str(default_out.with_name(f"{default_out.name}_seed{args.seed}"))

    target_out = Path(args.out) if args.out else Path(cfg["out"])
    if args.ablation is not None:
        if args.out is None:
            target_out = target_out.with_name(f"{target_out.name}_{args.ablation}")
        cfg = make_ablation_config(cfg, args.ablation, target_out)
    else:
        cfg["out"] = str(target_out)
        if cfg.get("model_version") == "v7_5_evidence_prompt":
            validate(cfg)

    target_out.mkdir(parents=True, exist_ok=True)
    resolved_cfg_path = target_out / "resolved_train.yaml"
    resolved_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    from affect_trajectory.train_lora import fit_lora_trajectory

    result = fit_lora_trajectory(str(resolved_cfg_path), limit=args.smoke_limit)
    print(f"Completed run at {target_out}: valid/test summary saved.", flush=True)
    if isinstance(result, dict) and "best_epoch" in result:
        print(f"Best epoch (valid MAE): {result['best_epoch']}", flush=True)


if __name__ == "__main__":
    main()
