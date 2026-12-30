"""Recalculate pooled OOF metrics and render figures from saved predictions. No training."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics


FILES = {
    "jaad": ["jaad_none_cv_trajectory", "jaad_yolo_cv_pose", "jaad_yolo_cv_fusion"],
    "pie": ["pie_none_cv_trajectory", "pie_rtmpose_cv_pose", "pie_rtmpose_cv_fusion"],
}
MODELS = ("Trajectory", "Pose", "Fusion")
COLORS = ("#2864a0", "#c17425", "#237c66")


def read_predictions(path):
    """Read unique window records, retaining fold-specific decisions."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    records = {}
    thresholds = {}
    for row in rows:
        key = (row["video_id"], row["track_id"], int(row["frame"]))
        if key in records:
            raise ValueError(f"Duplicate window in {path.name}: {key}")
        fold, label = int(row["fold"]), int(row["label"])
        prob, threshold = float(row["probability"]), float(row["threshold"])
        if label not in (0, 1) or not (0 <= prob <= 1 and 0 <= threshold <= 1):
            raise ValueError(f"Invalid prediction in {path.name}")
        if fold in thresholds and thresholds[fold] != threshold:
            raise ValueError(f"Inconsistent threshold in fold {fold}")
        thresholds[fold] = threshold
        records[key] = (fold, label, prob, threshold)
    return records


def calculate(records):
    a = np.asarray(list(records.values()))
    if not len(a):
        raise ValueError("Empty prediction file")
    fold, y, p, threshold = a.T
    pred = p >= threshold
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(windows=len(y), positive=int(y.sum()), TP=int(tp), TN=int(tn),
                FP=int(fp), FN=int(fn), fpr=float(fp / (fp + tn)),
                fnr=float(fn / (fn + tp)), specificity=float(tn / (tn + fp)),
                precision=metrics.precision_score(y, pred, zero_division=0),
                recall=metrics.recall_score(y, pred, zero_division=0),
                f1=metrics.f1_score(y, pred, zero_division=0),
                balanced_accuracy=metrics.balanced_accuracy_score(y, pred),
                roc_auc=metrics.roc_auc_score(y, p),
                average_precision=metrics.average_precision_score(y, p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, names in FILES.items():
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
        baseline = None
        matrices = []
        for model, name, color in zip(MODELS, names, COLORS):
            records = read_predictions(args.predictions / (name + ".csv"))
            identity = {key: value[:2] for key, value in records.items()}
            if baseline is not None and identity != baseline:
                raise ValueError(f"Unaligned windows, labels or folds: {name}")
            baseline = identity
            result = calculate(records)
            rows.append(dict(dataset=dataset, model=model.lower(), **result))
            a = np.asarray(list(records.values()))
            y, p = a[:, 1], a[:, 2]
            fpr, tpr, _ = metrics.roc_curve(y, p)
            precision, recall, _ = metrics.precision_recall_curve(y, p)
            axes[0].plot(fpr, tpr, color=color, label=f"{model} ({result['roc_auc']:.3f})")
            axes[1].plot(recall, precision, color=color, label=f"{model} ({result['average_precision']:.3f})")
            matrices.append([[result["TN"], result["FP"]], [result["FN"], result["TP"]]])
        axes[0].plot([0, 1], [0, 1], "--", color="0.65", linewidth=1)
        axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
        axes[1].set(xlabel="Recall", ylabel="Precision", title="Precisionâ€“recall")
        for ax in axes:
            ax.set(xlim=(0, 1), ylim=(0, 1.02))
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle(dataset.upper() + " - pooled out-of-fold predictions")
        fig.savefig(args.output / f"{dataset}_curves.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(9, 3), constrained_layout=True)
        for ax, model, matrix in zip(axes, MODELS, matrices):
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(map(max, matrix)))
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i][j]), ha="center", va="center",
                            color="white" if matrix[i][j] > .55 * max(map(max, matrix)) else "black")
            ax.set(title=model, xlabel="Predicted", ylabel="Actual",
                   xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
        fig.suptitle(dataset.upper() + " - fold-selected thresholds")
        fig.savefig(args.output / f"{dataset}_confusion.png", dpi=180)
        plt.close(fig)
    with (args.output / "pooled_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
