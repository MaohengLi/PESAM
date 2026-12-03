"""Validation-only scalar calibration of one network's two readouts."""
from __future__ import annotations

import numpy as np

from .metrics import metrics
from .pesh_score_fusion import fit_mae_alpha, fuse_scores


def fit_validation_alpha(predictions, rows, cfg, *, split: str, epoch: int):
    """Fit joint weight on the complete validation split, never on test.

    Both head outputs were collected in the same model forward. This function
    performs no model call and cannot update network parameters. Predictions
    and training metrics remain normalized; native MAE is recorded separately.
    """
    if split != "valid":
        raise ValueError("V7.5_AF alpha may only be fitted on validation")
    if cfg.get("model_version") != "v7_5_af" or bool(cfg.get("clip_eval", False)):
        raise ValueError("V7.5_AF calibration requires un-clipped single-network outputs")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1:
        raise ValueError("Calibrate after a complete training epoch")
    validation_rows = [row for row in rows if row["split"] == "valid"]
    expected = {str(row["sample_id"]): row for row in validation_rows}
    observed = [str(row["sample_id"]) for row in predictions]
    count = cfg.get("full_split_expected_counts", {}).get("valid")
    if (not expected or len(expected) != len(validation_rows)
            or len(set(observed)) != len(observed) or set(observed) != set(expected)
            or (count is not None and len(observed) != int(count))):
        raise ValueError("Alpha calibration requires each full validation sample exactly once")
    for row, sid in zip(predictions, observed):
        if (row.get("split", "valid") != "valid" or
                row.get("source_id", expected[sid].get("source_id")) != expected[sid].get("source_id")):
            raise ValueError("Calibration prediction split or source does not match validation")
    y = np.asarray([row["label"] for row in predictions], dtype=np.float64)
    truth = np.asarray([expected[sid]["label"] for sid in observed], dtype=np.float64)
    joint = np.asarray([row["prediction_joint"] for row in predictions], dtype=np.float64)
    concat = np.asarray([row["prediction_concat"] for row in predictions], dtype=np.float64)
    if (not np.isfinite(np.stack([y, truth, joint, concat])).all()
            or not np.allclose(y, truth, rtol=0, atol=1e-6)):
        raise ValueError("Validation labels or readout predictions are invalid or misaligned")
    scale = float(cfg.get("native_label_scale", 1.0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid native label scale")
    fitted = fit_mae_alpha(y * scale, concat * scale, joint * scale)
    alpha = float(fitted["alpha"])
    fused = fuse_scores(concat, joint, alpha)
    updated = [dict(row, prediction=float(value), fusion_alpha=alpha,
                    alpha_joint_weight=alpha) for row, value in zip(predictions, fused)]
    score = metrics(y, fused, clip_to=None)
    record = dict(epoch=epoch, split="valid", samples=len(updated),
        alpha_joint_weight=alpha, alpha_concat_weight=1.0-alpha,
        alpha_train=0.5, native_label_scale=scale,
        formula="alpha_joint*prediction_joint + (1-alpha_joint)*prediction_concat",
        minimizer_interval=fitted["minimizer_interval"],
        informative_count=fitted["informative_count"],
        valid_mae_normalized=float(score["mae"]),
        valid_mae_native=float(fitted["valid_mae"]),
        joint_mae_native=float(np.abs(y-joint).mean()*scale),
        concat_mae_native=float(np.abs(y-concat).mean()*scale),
        calibration_source="full_validation_predictions_one_shared_forward",
        checkpoint_rule="minimum fused validation MAE; save model parameters and alpha together",
        next_training_alpha=0.5,
        test_policy="load selected model parameters and alpha; no test fitting")
    return score, updated, record
