"""Multi-class intrusion detection evaluation metrics and confusion matrix utilities."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

BENIGN_CLASS_NAMES = frozenset({"BENIGN", "Benign"})


@dataclass(frozen=True)
class EvaluationReport:
    """Validated classification metrics including Benign FAR and one-vs-rest FPRs."""

    target_column: str
    sampling_mode: str
    total_test_samples: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    benign_class_name: str
    benign_far: float
    benign_false_alarms: int
    benign_support: int
    macro_one_vs_rest_fpr: float
    per_class: dict[str, dict[str, Any]]
    confusion_matrix_labels: tuple[str, ...]
    confusion_matrix: list[list[int]]
    methodology_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_column": self.target_column,
            "sampling_mode": self.sampling_mode,
            "total_test_samples": self.total_test_samples,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "benign_class_name": self.benign_class_name,
            "benign_far": self.benign_far,
            "benign_false_alarms": self.benign_false_alarms,
            "benign_support": self.benign_support,
            "benign_far_definition": (
                "Fraction of true Benign test samples predicted as any non-Benign attack class "
                "(false_alarms / benign_support)."
            ),
            "macro_one_vs_rest_fpr": self.macro_one_vs_rest_fpr,
            "per_class": self.per_class,
            "confusion_matrix_labels": list(self.confusion_matrix_labels),
            "confusion_matrix": self.confusion_matrix,
            "methodology_note": self.methodology_note,
        }


def _find_benign_index(label_names: Sequence[str]) -> int:
    for idx, name in enumerate(label_names):
        if name in BENIGN_CLASS_NAMES or name.strip().lower() == "benign":
            return idx
    raise ValueError(
        f"Cannot compute Benign False Alarm Rate: no benign class present in label_names {list(label_names)!r}."
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Sequence[str],
    target_column: str,
    sampling_mode: str,
    methodology_note: str,
) -> EvaluationReport:
    """Compute exact Accuracy, Macro/Weighted F1, per-class precision/recall/F1, Benign FAR, and OVR FPR."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(f"y_true ({len(y_true_arr)}) and y_pred ({len(y_pred_arr)}) length mismatch.")
    if len(y_true_arr) == 0:
        raise ValueError("Cannot evaluate empty prediction vector.")

    n_classes = len(label_names)
    class_indices = list(range(n_classes))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=class_indices)
    total = int(cm.sum())

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=class_indices, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=class_indices, average="weighted", zero_division=0)
    )

    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=class_indices, average=None, zero_division=0
    )

    per_class: dict[str, dict[str, Any]] = {}
    fpr_values: list[float] = []
    for idx, name in enumerate(label_names):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(total - tp - fn - fp)
        denom = fp + tn
        ovr_fpr = float(fp / denom) if denom > 0 else 0.0
        fpr_values.append(ovr_fpr)
        per_class[name] = {
            "precision": round(float(precisions[idx]), 6),
            "recall": round(float(recalls[idx]), 6),
            "f1": round(float(f1s[idx]), 6),
            "support": int(supports[idx]),
            "one_vs_rest_fpr": round(ovr_fpr, 6),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

    benign_idx = _find_benign_index(label_names)
    benign_support = int(cm[benign_idx, :].sum())
    benign_correct = int(cm[benign_idx, benign_idx])
    benign_false_alarms = benign_support - benign_correct
    benign_far = float(benign_false_alarms / benign_support) if benign_support > 0 else 0.0

    return EvaluationReport(
        target_column=target_column,
        sampling_mode=sampling_mode,
        total_test_samples=total,
        accuracy=round(acc, 6),
        macro_f1=round(macro_f1, 6),
        weighted_f1=round(weighted_f1, 6),
        benign_class_name=str(label_names[benign_idx]),
        benign_far=round(benign_far, 6),
        benign_false_alarms=benign_false_alarms,
        benign_support=benign_support,
        macro_one_vs_rest_fpr=round(float(np.mean(fpr_values)), 6),
        per_class=per_class,
        confusion_matrix_labels=tuple(str(lbl) for lbl in label_names),
        confusion_matrix=[[int(val) for val in row] for row in cm.tolist()],
        methodology_note=methodology_note,
    )


def write_confusion_matrix_csv(
    output_path: Path,
    labels: Sequence[str],
    matrix: Sequence[Sequence[int]],
) -> None:
    """Persist labeled confusion matrix (rows=true, columns=predicted) as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\predicted", *labels])
        for label, row in zip(labels, matrix, strict=True):
            writer.writerow([label, *row])
