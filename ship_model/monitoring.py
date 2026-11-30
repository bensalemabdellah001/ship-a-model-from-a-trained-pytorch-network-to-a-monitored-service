"""Drift detection and shadow deployment comparison."""

import numpy as np


def drift_report(reference, live, names, bins=10, threshold=0.2):
    """PSI per column and the columns above threshold."""
    reference = np.asarray(reference)
    live = np.asarray(live)
    psi, drifted = {}, []
    for j, name in enumerate(names):
        ref, liv = reference[:, j], live[:, j]
        values = np.unique(ref)
        if len(values) <= bins:
            ref_counts = [np.sum(ref == v) for v in values] + [0]
            live_counts = [np.sum(liv == v) for v in values]
            live_counts.append(len(liv) - sum(live_counts))
        else:
            edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
            inner = edges[1:-1]
            ref_counts = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(inner) + 1)
            live_counts = np.bincount(np.searchsorted(inner, liv, side="right"), minlength=len(inner) + 1)
        r = np.maximum(np.asarray(ref_counts, dtype=float) / len(ref), 1e-6)
        p = np.maximum(np.asarray(live_counts, dtype=float) / len(liv), 1e-6)
        value = float(np.sum((p - r) * np.log(p / r)))
        psi[name] = round(value, 4)
        if value > threshold:
            drifted.append(name)
    return {"psi": psi, "drifted": drifted}


def shadow_compare(prod_probs, cand_probs, labels, min_labeled=200, min_gain=0.01, threshold=0.5):
    """Agreement, accuracies on labeled requests, and promote / hold / reject."""
    prod_pred = np.asarray(prod_probs, dtype=float) >= threshold
    cand_pred = np.asarray(cand_probs, dtype=float) >= threshold
    labels = np.asarray(labels, dtype=float)

    known = ~np.isnan(labels)
    labeled = int(known.sum())
    agreement = float(np.mean(prod_pred == cand_pred)) if len(labels) else None

    if labeled < min_labeled:
        return {"agreement": agreement, "labeled": labeled,
                "prod_accuracy": None, "cand_accuracy": None, "decision": "hold"}

    truth = labels[known] == 1.0
    prod_acc = float(np.mean(prod_pred[known] == truth))
    cand_acc = float(np.mean(cand_pred[known] == truth))
    promote = cand_acc - prod_acc >= min_gain - 1e-12
    return {"agreement": agreement, "labeled": labeled,
            "prod_accuracy": prod_acc, "cand_accuracy": cand_acc,
            "decision": "promote" if promote else "reject"}
