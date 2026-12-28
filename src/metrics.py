"""Metrics for residue-level binding prediction (README §8).

Rules this module enforces by construction:

- **Accuracy is never a headline** (§8.3). PDNA-41 is 5.0% positive, so predicting
  all-negative scores 95.0%. It is reported only alongside MCC and AUPR, and
  `all_negative_baseline()` gives the floor to print beside it.
- **Thresholds are tuned on validation, never on test** (§8.4). `tune_threshold`
  returns the grid and flags a threshold that landed on a grid boundary, which is
  the symptom §8.4 warns about.
- **Bootstrap resamples proteins, not residues** (§8.2), because residues within a
  protein are correlated and residue-level CIs are therefore too narrow.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

__all__ = ["Scores", "score", "tune_threshold", "bootstrap_ci", "all_negative_baseline"]


@dataclass
class Scores:
    mcc: float
    aupr: float
    auc: float
    sensitivity: float
    specificity: float
    accuracy: float
    precision: float
    f1: float
    threshold: float
    n_residues: int
    n_positive: int
    n_predicted_positive: int

    def as_dict(self) -> dict:
        return asdict(self)


def score(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Scores:
    """Full metric set at one threshold.

    `y_prob` are probabilities (or any monotone score — AUC and AUPR are
    rank-based, but the threshold is applied to `y_prob` directly).
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_prob.shape}")

    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0

    both_classes = len(np.unique(y_true)) > 1
    return Scores(
        mcc=float(matthews_corrcoef(y_true, y_pred)),
        aupr=float(average_precision_score(y_true, y_prob)) if both_classes else float("nan"),
        auc=float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        sensitivity=float(sens),
        specificity=float(spec),
        accuracy=float((tp + tn) / len(y_true)),
        precision=float(prec),
        f1=float(f1),
        threshold=float(threshold),
        n_residues=int(len(y_true)),
        n_positive=int(y_true.sum()),
        n_predicted_positive=int(y_pred.sum()),
    )


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray, *, metric: str = "mcc",
                   grid: np.ndarray | None = None) -> dict:
    """Pick the threshold maximising `metric`. **Validation data only** (§8.4).

    Reports whether the winner sits on the edge of the grid: §8.4 notes the
    preliminary students did exactly that, which means they are badly calibrated
    and must not be used at 0.5.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if grid is None:
        grid = np.round(np.arange(0.05, 1.00, 0.01), 3)

    values = []
    for t in grid:
        pred = (y_prob >= t).astype(int)
        if metric == "mcc":
            values.append(matthews_corrcoef(y_true, pred))
        elif metric == "f1":
            tp = ((pred == 1) & (y_true == 1)).sum()
            fp = ((pred == 1) & (y_true == 0)).sum()
            fn = ((pred == 0) & (y_true == 1)).sum()
            values.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        else:
            raise ValueError(f"unknown metric {metric!r}")

    values = np.asarray(values)
    best = int(values.argmax())
    at_edge = best in (0, len(grid) - 1)
    return {
        "threshold": float(grid[best]),
        "value": float(values[best]),
        "metric": metric,
        "at_grid_boundary": bool(at_edge),
        "grid": (float(grid[0]), float(grid[-1])),
        "warning": ("tuned threshold hit a grid boundary — the model is badly calibrated "
                    "and must not be used at 0.5 (§8.4)") if at_edge else None,
    }


def bootstrap_ci(y_true_per_protein: list[np.ndarray], y_prob_per_protein: list[np.ndarray],
                 *, threshold: float = 0.5, metric: str = "mcc", n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> dict:
    """Bootstrap CI resampling **proteins** with replacement (§8.2).

    Residues inside a protein are correlated, so resampling residues would give a
    CI that is too narrow and a seed SD that understates uncertainty.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true_per_protein)
    if n != len(y_prob_per_protein):
        raise ValueError("different number of proteins in labels and predictions")

    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = np.concatenate([y_true_per_protein[i] for i in idx])
        yp = np.concatenate([y_prob_per_protein[i] for i in idx])
        if len(np.unique(yt)) < 2:
            continue
        if metric == "mcc":
            stats.append(matthews_corrcoef(yt, (yp >= threshold).astype(int)))
        elif metric == "aupr":
            stats.append(average_precision_score(yt, yp))
        elif metric == "auc":
            stats.append(roc_auc_score(yt, yp))
        else:
            raise ValueError(f"unknown metric {metric!r}")

    stats = np.asarray(stats)
    return {
        "metric": metric,
        "mean": float(stats.mean()),
        "std": float(stats.std()),
        "lo": float(np.percentile(stats, 100 * alpha / 2)),
        "hi": float(np.percentile(stats, 100 * (1 - alpha / 2))),
        "n_boot": int(len(stats)),
        "level": 1 - alpha,
    }


def all_negative_baseline(y_true: np.ndarray) -> dict:
    """The floor every table needs (§8.3): MCC 0, AUPR = prevalence, high accuracy."""
    y_true = np.asarray(y_true).astype(int).ravel()
    prevalence = float(y_true.mean())
    return {
        "mcc": 0.0,
        "aupr": prevalence,
        "auc": 0.5,
        "sensitivity": 0.0,
        "specificity": 1.0,
        "accuracy": 1.0 - prevalence,
        "note": f"predicting all-negative scores {100 * (1 - prevalence):.1f}% accuracy",
    }
