"""Metrics and uncertainty utilities for continuous CH-SIMS evaluation.

The public benchmark reports continuous sentiment together with discretized
Acc-2, Acc-3 and weighted F1 values.  The functions in this module keep the
continuous values in their native units (MAE/RMSE/Corr/CCC) and report the
classification values as percentages so they can be compared directly with
the CH-SIMS-v2 tables.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

try:  # Optional convenience dependency; GPU training does not require it.
    from sklearn.metrics import accuracy_score, f1_score
except ImportError:  # pragma: no cover - exercised in minimal runtime environments
    def accuracy_score(y_true, y_pred):
        truth = np.asarray(y_true).reshape(-1)
        pred = np.asarray(y_pred).reshape(-1)
        if truth.shape != pred.shape or truth.size == 0:
            raise ValueError("accuracy_score requires equally sized nonempty arrays")
        return float(np.mean(truth == pred))

    def f1_score(y_true, y_pred, *, average="weighted", zero_division=0):
        truth = np.asarray(y_true).reshape(-1)
        pred = np.asarray(y_pred).reshape(-1)
        if truth.shape != pred.shape or truth.size == 0:
            raise ValueError("f1_score requires equally sized nonempty arrays")
        labels = np.unique(np.concatenate([truth, pred]))
        f1_values = []
        supports = []
        for label in labels:
            tp = float(np.sum((truth == label) & (pred == label)))
            fp = float(np.sum((truth != label) & (pred == label)))
            fn = float(np.sum((truth == label) & (pred != label)))
            denom = 2.0 * tp + fp + fn
            f1_values.append(0.0 if denom == 0.0 else 2.0 * tp / denom)
            supports.append(float(np.sum(truth == label)))
        values = np.asarray(f1_values, dtype=np.float64)
        supports = np.asarray(supports, dtype=np.float64)
        if average == "macro":
            return float(values.mean()) if values.size else 0.0
        if average == "weighted":
            total = float(supports.sum())
            return float(np.dot(values, supports) / total) if total else 0.0
        raise ValueError(f"unsupported fallback f1 average={average!r}")


# This is deliberately explicit and is written into every new run's metrics
# file by the training code.  It avoids silently mixing incompatible
# negative/non-negative and negative/positive conventions.
SIMS_CLASSIFICATION_PROTOCOL: dict[str, Any] = {
    "label_scale": "[-1, 1]",
    "clipping": "labels and predictions are clipped to [-1, 1] for classification",
    "acc2_mmsa_zero_negative": {
        "negative": "score <= 0",
        "positive": "score > 0",
        "zero_class": "negative",
    },
    "acc2_cica_zero_positive": {
        "negative": "score < 0",
        "positive": "score >= 0",
        "zero_class": "positive",
    },
    "acc3_mmsa_thresholds": {
        "negative": "score <= -0.1",
        "neutral": "-0.1 < score <= 0.1",
        "positive": "score > 0.1",
    },
    "f1": {
        "mmsa": "weighted and macro F1 over Acc-2 zero-negative classes",
        "cica": "weighted and macro F1 over Acc-2 zero-positive classes",
    },
    "reported_scale": "percent",
}


def _arrays(y: Sequence[float] | np.ndarray, p: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y, dtype=np.float64).reshape(-1)
    pred = np.asarray(p, dtype=np.float64).reshape(-1)
    if truth.shape != pred.shape:
        raise ValueError(f"y and prediction shapes differ: {truth.shape} vs {pred.shape}")
    if truth.size == 0:
        raise ValueError("metrics require at least one sample")
    if not np.isfinite(truth).all() or not np.isfinite(pred).all():
        raise ValueError("metrics require finite labels and predictions")
    return truth, pred


def regression_metrics(
    y: Sequence[float] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    *,
    clip_to: float | None = None,
) -> dict[str, float | None]:
    """Return MAE, RMSE, Pearson and CCC in the original label units."""
    truth, pred = _arrays(y, p)
    if clip_to is not None:
        limit = float(clip_to)
        truth = np.clip(truth, -limit, limit)
        pred = np.clip(pred, -limit, limit)
    cov = float(np.mean((truth - truth.mean()) * (pred - pred.mean())))
    denominator = float(truth.var() + pred.var() + (truth.mean() - pred.mean()) ** 2)
    if truth.size > 1 and truth.std() > 0.0 and pred.std() > 0.0:
        pearson: float | None = float(np.corrcoef(truth, pred)[0, 1])
    else:
        pearson = None
    return {
        "mae": float(np.mean(np.abs(truth - pred))),
        "rmse": float(np.sqrt(np.mean((truth - pred) ** 2))),
        "pearson": pearson,
        "ccc": float(2.0 * cov / denominator) if denominator > 0.0 else None,
    }


def _classification_targets(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return MMSA binary, CICA binary and standard SIMS three-class labels.

    The official MMSA implementation assigns zero to the negative class for
    Acc-2/F1 and uses [-0.1, 0.1] boundaries for Acc-3.  CICA's CH-SIMS
    description assigns zero to the positive/non-negative class.  Both are
    retained so comparisons do not silently mix conventions.
    """
    mmsa_binary = (values > 0.0).astype(np.int64)
    cica_binary = (values >= 0.0).astype(np.int64)
    three = np.where(values <= -0.1, 0, np.where(values <= 0.1, 1, 2)).astype(np.int64)
    return mmsa_binary, cica_binary, three


def classification_metrics(
    y: Sequence[float] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    *,
    clip_to: float = 1.0,
) -> dict[str, float]:
    """Return both binary protocols plus Acc-3 and F1 as percentages."""
    truth, pred = _arrays(y, p)
    limit = float(clip_to)
    truth = np.clip(truth, -limit, limit)
    pred = np.clip(pred, -limit, limit)
    truth_mmsa, truth_cica, truth3 = _classification_targets(truth)
    pred_mmsa, pred_cica, pred3 = _classification_targets(pred)
    mmsa_weighted = f1_score(truth_mmsa, pred_mmsa, average="weighted", zero_division=0)
    mmsa_macro = f1_score(truth_mmsa, pred_mmsa, average="macro", zero_division=0)
    cica_weighted = f1_score(truth_cica, pred_cica, average="weighted", zero_division=0)
    cica_macro = f1_score(truth_cica, pred_cica, average="macro", zero_division=0)
    return {
        # Percentages match the convention used in the CH-SIMS-v2 tables.
        # The short aliases use CICA's zero-positive convention because the
        # current paper comparison is against CICA; both full names are also
        # emitted to make the protocol explicit.
        "acc2": float(100.0 * accuracy_score(truth_cica, pred_cica)),
        "acc3": float(100.0 * accuracy_score(truth3, pred3)),
        "f1": float(100.0 * cica_weighted),
        "f1_weighted": float(100.0 * cica_weighted),
        "f1_macro": float(100.0 * cica_macro),
        "acc2_mmsa_zero_negative": float(100.0 * accuracy_score(truth_mmsa, pred_mmsa)),
        "f1_mmsa": float(100.0 * mmsa_weighted),
        "f1_mmsa_macro": float(100.0 * mmsa_macro),
        "acc2_cica_zero_positive": float(100.0 * accuracy_score(truth_cica, pred_cica)),
        "f1_cica": float(100.0 * cica_weighted),
        "f1_cica_macro": float(100.0 * cica_macro),
    }


def metrics(
    y: Sequence[float] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    *,
    clip_to: float | None = None,
) -> dict[str, float | None]:
    """Return the full continuous and discretized metric set.

    ``clip_to`` controls only MAE/RMSE/Pearson/CCC.  Classification metrics
    always use the CH-SIMS clipping rule, so the old continuous baseline
    values remain reproducible when this argument is omitted.
    """
    result: dict[str, float | None] = regression_metrics(y, p, clip_to=clip_to)
    result.update(classification_metrics(y, p))
    return result


def bootstrap_metric_ci(
    y: Sequence[float] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
    chunk_size: int = 256,
    clip_to: float | None = None,
) -> dict[str, list[float | None]]:
    """Percentile bootstrap confidence intervals over test examples.

    Resampling is performed over rows, preserving the paired label/prediction
    relationship.  The implementation uses chunks to keep memory bounded for
    a 1,034-row SIMS test split and 5,000 bootstrap draws.
    """
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    truth, pred = _arrays(y, p)
    names = list(metrics(truth, pred, clip_to=clip_to).keys())
    draws: dict[str, list[float]] = {name: [] for name in names}
    rng = np.random.default_rng(seed)
    for start in range(0, int(n_bootstrap), int(chunk_size)):
        count = min(int(chunk_size), int(n_bootstrap) - start)
        indices = rng.integers(0, truth.size, size=(count, truth.size), endpoint=False)
        for row in indices:
            values = metrics(truth[row], pred[row], clip_to=clip_to)
            for name in names:
                value = values[name]
                if value is not None and np.isfinite(value):
                    draws[name].append(float(value))
    lower = 100.0 * alpha / 2.0
    upper = 100.0 * (1.0 - alpha / 2.0)
    result: dict[str, list[float | None]] = {}
    for name, values in draws.items():
        if not values:
            result[name] = [None, None]
        else:
            result[name] = [
                float(np.percentile(values, lower)),
                float(np.percentile(values, upper)),
            ]
    return result


def seed_mean_ci(values: Sequence[float], *, alpha: float = 0.05) -> dict[str, Any]:
    """Summarize variation across random seeds with a small-sample t CI."""
    array = np.asarray([float(v) for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "mean": None, "std": None, "ci95": [None, None]}
    mean = float(array.mean())
    if array.size == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci95": [mean, mean]}
    std = float(array.std(ddof=1))
    # Two-sided Student-t critical values for the common 2-10 seed cases.
    t_values = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    }
    critical = t_values.get(int(array.size - 1), 1.96)
    half_width = float(critical * std / np.sqrt(array.size))
    return {
        "n": int(array.size),
        "mean": mean,
        "std": std,
        "ci95": [mean - half_width, mean + half_width],
    }

