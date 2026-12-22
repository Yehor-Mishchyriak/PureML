"""Evaluation helpers for PureML models.

Provides accuracy, confusion matrices, precision and F1 over a Dataset via DataLoader batching, respecting model
train/eval mode toggles, using `no_grad`, and handling logits/probs (argmax) or class-index
outputs as well as one-hot targets."""
from __future__ import annotations

from collections.abc import Sequence
import warnings
from numbers import Integral

import numpy as np

from .base import BaseModel
from .training_utils import Dataset, DataLoader
from .machinery import no_grad, Tensor

def accuracy(mdl: BaseModel, test_set: Dataset, batch_size: int = 32) -> float:
    """
    Top-1 accuracy over `test_set`.

    - If model outputs logits/probs (B, C), we use argmax over the last axis.
    - If model outputs class indices (B,), we use them directly.
    - If targets Y are one-hot (B, C), we argmax them; if indices (B,), we use them.
    """
    # remember & set eval mode (so Dropout/BN behave)
    prev_mode = getattr(mdl, "training", None)
    if hasattr(mdl, "eval"):
        mdl.eval()

    total = 0
    correct = 0

    def _to_indices(t: Tensor) -> Tensor:
        # (B,) -> indices already; (B, C) -> argmax over classes
        return t if t.data.ndim == 1 else t.argmax(axis=-1)

    with no_grad():
        for X, Y in DataLoader(test_set, batch_size=batch_size):
            Y_hat = mdl(X)
            pred_idx = _to_indices(Y_hat)
            true_idx = _to_indices(Y)
            mask = pred_idx.eq(true_idx)
            batch = mask.data.shape[0] if mask.data.ndim >= 1 else 1
            total += batch
            correct += int(mask.data.sum())

    # restore previous mode
    if prev_mode is not None:
        if prev_mode and hasattr(mdl, "train"):
            mdl.train()
        elif (prev_mode is False) and hasattr(mdl, "eval"):
            mdl.eval()

    return correct / max(total, 1)


def confusion_matrix(
    mdl: BaseModel,
    test_set: Dataset,
    classes: Sequence[int],
    batch_size: int = 32,
) -> np.ndarray:
    """Count predictions by true class (rows) and predicted class (columns).

    Both axes follow the supplied, non-empty sequence of distinct integer class
    labels. Unobserved classes have zero counts. Labels outside ``classes`` raise
    ``ValueError`` instead of silently losing samples.

    Like :func:`accuracy`, accepts class-index outputs/targets (B,) or scores and
    one-hot targets (B, C), which are converted with argmax. For scores, class
    labels are the original column indices; ``classes`` only orders the matrix.
    Evaluation disables gradients and restores the model's prior mode, even when
    prediction or validation fails.
    """
    if not len(classes) or any(not isinstance(label, Integral) for label in classes):
        raise ValueError("classes must be a non-empty sequence of integer labels")
    positions = {label: i for i, label in enumerate(classes)}
    if len(positions) != len(classes):
        raise ValueError("classes must contain distinct labels")
    counts = np.zeros((len(classes), len(classes)), dtype=np.int64)

    def indices(t: Tensor) -> np.ndarray:
        if t.data.ndim == 1:
            return t.data
        if t.data.ndim == 2:
            return t.data.argmax(axis=-1)
        raise ValueError("expected class indices (B,) or class scores (B, C)")

    prev_mode = getattr(mdl, "training", None)
    try:
        if hasattr(mdl, "eval"):
            mdl.eval()
        with no_grad():
            for X, Y in DataLoader(test_set, batch_size=batch_size):
                pred_idx = indices(mdl(X))
                true_idx = indices(Y)
                if pred_idx.shape != true_idx.shape:
                    raise ValueError("prediction and target shapes must match")
                try:
                    rows = np.fromiter((positions[label] for label in true_idx), dtype=np.intp)
                    cols = np.fromiter((positions[label] for label in pred_idx), dtype=np.intp)
                except KeyError as exc:
                    raise ValueError(f"label {exc.args[0]!r} is not in classes") from exc
                # Repeated true/predicted pairs must accumulate, even within a batch.
                np.add.at(counts, (rows, cols), 1)
    finally:
        if prev_mode is not None:
            if prev_mode and hasattr(mdl, "train"):
                mdl.train()
            elif prev_mode is False and hasattr(mdl, "eval"):
                mdl.eval()
    return counts


def _validate_metric_options(zero_division: float | str, average: str | None) -> float:
    """Validate options before inference and return the numeric fallback."""
    if zero_division not in (0.0, 1.0, "warn"):
        raise ValueError("zero_division must be 0.0, 1.0, or 'warn'")
    if average not in (None, "micro", "macro", "weighted"):
        raise ValueError("average must be None, 'micro', 'macro', or 'weighted'")
    return 1.0 if zero_division == 1.0 else 0.0


def precision(
    mdl: BaseModel,
    test_set: Dataset,
    classes: Sequence[int],
    zero_division: float | str = 0.0,
    average: str | None = None,
    batch_size: int = 32,
) -> float | np.ndarray:
    """Compute precision per class, or an aggregate across all classes.

    A class's precision is its true-positive count divided by the number of
    times it was predicted; both are read directly from the confusion matrix's
    diagonal and column sums. A class with no predictions has ill-defined
    precision and takes ``zero_division``.

    ``average=None`` returns a per-class array ordered like the supplied
    ``classes``, so entry ``i`` is the precision of ``classes[i]``. ``"micro"``
    aggregates true positives and predicted counts over all classes into a
    single float. ``"macro"`` is the unweighted mean of the per-class
    precisions. ``"weighted"`` weights each per-class precision by its support
    (the number of true instances); an empty dataset has undefined weighted
    precision and returns ``zero_division``.

    ``zero_division`` may be ``0.0``, ``1.0``, or ``"warn"``; ``"warn"``
    behaves like ``0.0`` and additionally emits a ``RuntimeWarning``. It is
    applied whenever a class has no predictions or the dataset is empty.
    """

    zero_division_val = _validate_metric_options(zero_division, average)
    cm = confusion_matrix(mdl, test_set, classes, batch_size=batch_size)

    tp_per_class = np.diag(cm)
    predicted_per_class = np.sum(cm, axis=0)

    if average == "micro":
        total_tp = np.sum(tp_per_class)
        total_predicted = np.sum(predicted_per_class)
        if total_predicted == 0:
            if zero_division == "warn":
                warnings.warn(
                    "Precision is ill-defined and being set to 0.0 due to no positive predictions.",
                    RuntimeWarning,
                )
            return zero_division_val
        return total_tp / total_predicted

    precisions = np.zeros(len(classes), dtype=np.float64)
    for i in range(len(classes)):
        if predicted_per_class[i] == 0:
            if zero_division == "warn":
                warnings.warn(
                    f"Precision for class {classes[i]} is ill-defined and "
                    "being set to 0.0 due to no positive predictions.",
                    RuntimeWarning,
                )
            precisions[i] = zero_division_val
        else:
            precisions[i] = tp_per_class[i] / predicted_per_class[i]
    if average is None:
        return precisions
    elif average == "macro":
        return np.mean(precisions)
    elif average == "weighted":
        support = np.sum(cm, axis=1)
        total_support = np.sum(support)
        if total_support == 0:
            return zero_division_val
        return float(np.sum(precisions * support) / total_support)


def f1(
    mdl: BaseModel,
    test_set: Dataset,
    classes: Sequence[int],
    zero_division: float | str = 0.0,
    average: str | None = None,
    batch_size: int = 32,
) -> float | np.ndarray:
    """Compute F1 for single-label classification in one pass over the data.

    Each score is twice the true positives divided by the sum of the true
    and predicted counts. With no averaging, scores follow the supplied
    ``classes`` order. See :func:`confusion_matrix` for accepted inputs.

    ``"micro"`` pools counts before scoring, ``"macro"`` averages scores equally,
    and ``"weighted"`` weights each score by its true class count.

    A class absent from both targets and predictions has undefined F1.
    ``zero_division`` sets its score to 0.0 (default), 1.0, or 0.0 with a
    RuntimeWarning (``"warn"``). The same fallback applies to empty datasets.
    """
    fallback = _validate_metric_options(zero_division, average)
    cm = confusion_matrix(mdl, test_set, classes, batch_size=batch_size)
    support = cm.sum(axis=1)
    numerator = 2 * np.diag(cm)
    denominator = support + cm.sum(axis=0)

    if average == "micro":
        # Pool before checking for missing classes, so only an empty set is undefined.
        total = denominator.sum()
        if total:
            return float(numerator.sum() / total)
        if zero_division == "warn":
            warnings.warn("F1 is undefined for an empty dataset. Using 0.0.", RuntimeWarning)
        return fallback

    defined = denominator != 0
    if zero_division == "warn" and not defined.all():
        warnings.warn(
            "F1 is undefined for classes with no true or predicted samples. Using 0.0.",
            RuntimeWarning,
        )
    scores = np.full(len(classes), fallback)
    np.divide(numerator, denominator, out=scores, where=defined)
    if average == "macro":
        return float(scores.mean())
    if average == "weighted":
        return float(np.average(scores, weights=support)) if support.sum() else fallback
    return scores


__all__ = [
    "accuracy", "confusion_matrix", "precision", "f1"
]

if __name__ == "__main__":
    pass
