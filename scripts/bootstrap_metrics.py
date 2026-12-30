"""Paired track-cluster bootstrap of saved corrected out-of-fold predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from generate_figures import FILES, MODELS, calculate, read_predictions


def auc_function(y, p):
    """Prepare a tie-aware weighted ROC-AUC calculation."""
    _, bins = np.unique(p, return_inverse=True)
    n = int(bins.max() + 1)

    def evaluate(weights):
        pos = np.bincount(bins, weights=weights * y, minlength=n)
        neg = np.bincount(bins, weights=weights * (1 - y), minlength=n)
        den = pos.sum() * neg.sum()
        return np.sum(pos * (np.cumsum(neg) - .5 * neg)) / den if den else np.nan

    return evaluate


def bootstrap(records, seed=42, repeats=2000):
    keys = sorted(records[0])
    for model in records[1:]:
        if set(model) != set(keys) or any(model[k][:2] != records[0][k][:2] for k in keys):
            raise ValueError("Models must share window keys, folds and labels")
    tracks = [(k[0], k[1]) for k in keys]
    _, group = np.unique(np.array([str(t) for t in tracks]), return_inverse=True)
    n = int(group.max() + 1)
    setups = []
    for model in records:
        a = np.array([model[k] for k in keys])
        _, y, p, threshold = a.T
        z = p >= threshold
        counts = [np.bincount(group, weights=v, minlength=n)
                  for v in [(y == 1) & z, (y == 0) & z, (y == 1) & ~z]]
        setups.append((auc_function(y, p), counts))
    rng = np.random.default_rng(seed)
    values = np.full((repeats, len(records), 2), np.nan)
    for b in range(repeats):
        mult = rng.multinomial(n, np.full(n, 1 / n))
        for j, (auc, counts) in enumerate(setups):
            tp, fp, fn = [np.dot(mult, c) for c in counts]
            den = 2 * tp + fp + fn
            values[b, j] = [auc(mult[group]), 2 * tp / den if den else np.nan]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = []
    for ds, names in FILES.items():
        records = [read_predictions(args.predictions / (n + ".csv")) for n in names]
        estimates = [calculate(r) for r in records]
        draws = bootstrap(records)
        for j, model in enumerate((*MODELS, "Fusion - Trajectory")):
            for k, metric in enumerate(("roc_auc", "f1")):
                sample = draws[:, j, k] if j < 3 else draws[:, 2, k] - draws[:, 0, k]
                sample = sample[np.isfinite(sample)]
                point = estimates[j][metric] if j < 3 else estimates[2][metric] - estimates[0][metric]
                lo, hi = np.quantile(sample, [.025, .975]) if len(sample) else (None, None)
                rows.append(dict(dataset=ds, comparison=model.lower(), metric=metric,
                                 estimate=point, ci_low=lo, ci_high=hi, valid_resamples=len(sample)))
    with args.output.open("x", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
