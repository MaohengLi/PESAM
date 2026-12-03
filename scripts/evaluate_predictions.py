"""Evaluate single-seed or multi-seed PESAM test predictions on native label scales."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from affect_trajectory.metrics import (
    SIMS_CLASSIFICATION_PROTOCOL,
    accuracy_score,
    f1_score,
    metrics,
    regression_metrics,
)


def evaluate_single_run(
    manifest_rows: list[dict],
    predictions: list[dict],
    *,
    scale: float = 3.0,
    clip_eval: bool = False,
) -> dict:
    """Compute exact benchmark regression and classification metrics on test targets."""
    targets = {
        str(row["sample_id"]): float(row["label_native"])
        for row in manifest_rows
        if row["split"] == "test"
    }
    ids = [str(row["sample_id"]) for row in predictions]
    if len(ids) != len(set(ids)) or set(ids) != set(targets):
        raise ValueError("Test prediction IDs are incomplete, duplicated, or mismatched.")

    truth = np.asarray([targets[idx] for idx in ids], dtype=np.float64)
    pred = np.asarray([float(row["prediction"]) for row in predictions], dtype=np.float64) * scale

    if scale == 1.0:
        out = dict(
            metrics(truth, pred, clip_to=1.0 if clip_eval else None),
            n_test=len(ids),
            native_label_scale=1.0,
            classification_protocol=SIMS_CLASSIFICATION_PROTOCOL,
        )
        return out

    if scale != 3.0:
        raise ValueError(f"Unsupported native label scale: {scale}")

    result = dict(regression_metrics(truth, pred, clip_to=None))
    result["acc7"] = 100.0 * float(
        accuracy_score(np.rint(np.clip(truth, -3.0, 3.0)), np.rint(np.clip(pred, -3.0, 3.0)))
    )
    for suffix, keep in [("has0", np.ones(truth.size, dtype=bool)), ("non0", truth != 0.0)]:
        result["n_" + suffix] = int(keep.sum())
        labels, decisions = truth[keep] >= 0.0, pred[keep] >= 0.0
        result["acc2_" + suffix] = 100.0 * float(accuracy_score(labels, decisions))
        result["f1_" + suffix] = 100.0 * float(
            f1_score(labels, decisions, average="weighted", zero_division=0)
        )
    result["n_test"] = len(ids)
    result["native_label_scale"] = 3.0
    return result


def load_predictions(path: Path) -> list[dict]:
    if path.is_dir():
        for name in ("predictions.json", "predictions.jsonl"):
            candidate = path / name
            if candidate.is_file():
                path = candidate
                break
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Path to dataset manifest.jsonl.")
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="One or more run directories or predictions.json(l) files.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=3.0,
        choices=(1.0, 3.0),
        help="Native label scale: 3.0 for CMU-MOSI/CMU-MOSEI, 1.0 for CH-SIMS.",
    )
    parser.add_argument("--clip-eval", action="store_true", help="Clip predictions to [-1, 1] on CH-SIMS.")
    args = parser.parse_args()

    manifest_rows = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    per_run = [
        evaluate_single_run(
            manifest_rows,
            load_predictions(Path(p)),
            scale=args.scale,
            clip_eval=args.clip_eval,
        )
        for p in args.predictions
    ]

    if len(per_run) == 1:
        print(json.dumps(per_run[0], indent=2))
        return

    keys = (
        ("mae", "rmse", "pearson", "ccc", "acc3", "acc2", "f1")
        if args.scale == 1.0
        else ("mae", "rmse", "pearson", "ccc", "acc7", "acc2_has0", "acc2_non0", "f1_has0", "f1_non0")
    )
    summary = {"n_runs": len(per_run), "metrics_mean_std": {}}
    for key in keys:
        vals = np.asarray([float(r[key]) for r in per_run], dtype=np.float64)
        summary["metrics_mean_std"][key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
