"""
Unified evaluation orchestrator.
Calls metrics computation and plotting from utils/ and optionally logs to the GUI.
"""

import os
from utils.metrics import (
    compute_classification_metrics,
    compute_roc_auc,
    format_classification_report,
)
from utils.plotting import plot_confusion_matrix, plot_roc_curves


def evaluate_classifier(
    y_true,
    y_pred,
    y_scores,
    algorithm_name,
    categories,
    text_widget=None,
    plot_dir=None,
    show_plots=True,
):
    """
    End-to-end evaluation: metrics, confusion matrix, ROC/AUC, classification report.
    Returns a flat result dictionary suitable for MetricsTracker.
    """

    def log(msg):
        if text_widget:
            text_widget.insert("end", msg + "\n")
            text_widget.see("end")
        else:
            print(msg)

    metrics = compute_classification_metrics(y_true, y_pred, categories)
    auc_score, fpr_list, tpr_list = compute_roc_auc(
        y_true, y_pred, y_scores, categories
    )

    log(f"\n{'=' * 50}")
    log(f"Algorithm : {algorithm_name}")
    log(f"{'=' * 50}")
    log(f"Accuracy    : {metrics['accuracy']:.2f}%")
    log(f"Precision   : {metrics['precision']:.2f}%")
    log(f"Recall      : {metrics['recall']:.2f}%")
    log(f"F1-Score    : {metrics['f1_score']:.2f}%")
    log(f"Sensitivity : {metrics['sensitivity']:.2f}%")
    log(f"Specificity : {metrics['specificity']:.2f}%")
    log(f"AUC Score   : {auc_score:.2f}%")
    log(f"\nClassification Report:\n")
    log(format_classification_report(y_true, y_pred, categories))

    # Save or display plots
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)
        cm_path = os.path.join(
            plot_dir, f"{algorithm_name.replace(' ', '_')}_cm.png"
        )
        roc_path = os.path.join(
            plot_dir, f"{algorithm_name.replace(' ', '_')}_roc.png"
        )
    else:
        cm_path = roc_path = None

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        categories,
        algorithm_name,
        save_path=cm_path,
        show=show_plots,
    )
    plot_roc_curves(
        fpr_list,
        tpr_list,
        auc_score,
        categories,
        algorithm_name,
        save_path=roc_path,
        show=show_plots,
    )

    return {
        "algorithm": algorithm_name,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "auc": auc_score,
        "confusion_matrix": metrics["confusion_matrix"],
    }