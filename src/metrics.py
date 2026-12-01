"""Metrics for single-label multiclass classification (no training)."""
import numpy as np


def classification_metrics(logits, labels, n_bins=15):
    """Return metrics, probabilities and equal-width top-label calibration bins.

    Accuracy is in percent; ECE and Brier are unscaled. Brier sums squared
    probability errors across classes, then averages across examples.
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    if logits.ndim != 2 or not len(logits) or labels.shape != (len(logits),):
        raise ValueError("Expected nonempty logits [N,C] and labels [N]")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be integer class indices")
    n, c = logits.shape
    if n_bins < 1 or not np.isfinite(logits).all() or np.any((labels < 0) | (labels >= c)):
        raise ValueError("Invalid logits, labels or bin count")
    # Stable log-softmax: do not clip small probabilities for NLL.
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    probs = np.exp(log_probs)
    pred = probs.argmax(axis=1)
    correct = pred == labels
    confidence = probs.max(axis=1)
    one_hot = np.eye(c)[labels]
    confusion = np.zeros((c, c), dtype=np.int64)
    np.add.at(confusion, (labels, pred), 1)
    counts = confusion.sum(axis=1)
    per_class = [float(100 * confusion[i, i] / counts[i]) if counts[i] else None
                 for i in range(c)]
    # Bins [0,1/B), ..., [(B-1)/B,1], so confidence=1 is included.
    ids = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    bins = []
    ece = 0.0
    for i in range(n_bins):
        mask = ids == i
        count = int(mask.sum())
        acc = float(correct[mask].mean()) if count else None
        conf = float(confidence[mask].mean()) if count else None
        if count:
            ece += count / n * abs(acc - conf)
        bins.append(dict(lower=i/n_bins, upper=(i+1)/n_bins, count=count,
                         accuracy=acc, confidence=conf))
    metrics = dict(n_samples=n, accuracy_pct=float(100 * correct.mean()),
                   nll=float(-log_probs[np.arange(n), labels].mean()),
                   ece=float(ece), brier=float(((probs-one_hot)**2).sum(axis=1).mean()),
                   per_class_accuracy_pct=per_class, confusion_matrix=confusion.tolist())
    return metrics, probs, bins
