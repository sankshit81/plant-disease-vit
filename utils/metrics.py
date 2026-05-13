"""
Reusable classification metrics for binary and multi-class problems.
Consolidates the duplicated ROC/AUC and confusion-matrix logic from the original file.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(y_true, y_pred, categories, average="macro"):
    """
    Compute accuracy, precision, recall, F1, and per-class sensitivity/specificity.
    Returns a dict of scalar metrics plus the confusion matrix.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred) * 100,
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0)
        * 100,
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0) * 100,
        "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0) * 100,
    }

    cm = confusion_matrix(y_true, y_pred)
    num_classes = len(categories)

    sensitivities, specificities = [], []
    for i in range(num_classes):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - tp - fn - fp

        sens = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
        spec = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0
        sensitivities.append(sens)
        specificities.append(spec)

    metrics["sensitivity"] = float(np.mean(sensitivities))
    metrics["specificity"] = float(np.mean(specificities))
    metrics["confusion_matrix"] = cm
    return metrics


def compute_roc_auc(y_true, y_pred, y_scores=None, categories=None):
    """
    ROC-AUC for binary or multi-class (One-vs-Rest).
    If *y_scores* is unavailable, falls back to binarized hard predictions.
    Returns (auc_score, fpr_list, tpr_list).
    """
    num_classes = len(categories) if categories else len(np.unique(y_true))

    if num_classes > 2:
        y_test_bin = label_binarize(y_true, classes=range(num_classes))

        if y_scores is not None and y_scores.ndim == 2 and y_scores.shape[1] == num_classes:
            try:
                auc_score = roc_auc_score(
                    y_test_bin, y_scores, average="macro", multi_class="ovr"
                )
            except ValueError:
                auc_score = 0.0
            fpr_list, tpr_list = [], []
            for i in range(num_classes):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_scores[:, i])
                fpr_list.append(fpr)
                tpr_list.append(tpr)
            return auc_score * 100, fpr_list, tpr_list
        else:
            predict_bin = label_binarize(y_pred, classes=range(num_classes))
            try:
                auc_score = roc_auc_score(
                    y_test_bin, predict_bin, average="macro", multi_class="ovr"
                )
            except ValueError:
                auc_score = 0.0
            fpr_list, tpr_list = [], []
            for i in range(num_classes):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], predict_bin[:, i])
                fpr_list.append(fpr)
                tpr_list.append(tpr)
            return auc_score * 100, fpr_list, tpr_list
    else:
        if y_scores is not None:
            try:
                auc_score = roc_auc_score(y_true, y_scores)
                fpr, tpr, _ = roc_curve(y_true, y_scores)
            except ValueError:
                auc_score = 0.0
                fpr, tpr = np.array([0, 1]), np.array([0, 1])
        else:
            try:
                auc_score = roc_auc_score(y_true, y_pred)
                fpr, tpr, _ = roc_curve(y_true, y_pred)
            except ValueError:
                auc_score = 0.0
                fpr, tpr = np.array([0, 1]), np.array([0, 1])
        return auc_score * 100, [fpr], [tpr]


def format_classification_report(y_true, y_pred, categories):
    return classification_report(y_true, y_pred, target_names=categories, zero_division=0)