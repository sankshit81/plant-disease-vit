"""
Plotting utilities: confusion matrices, ROC curves, and comparative bar charts.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, categories, algorithm_name, save_path=None, show=True):
    plt.figure(figsize=(6, 6))
    ax = sns.heatmap(
        cm,
        xticklabels=categories,
        yticklabels=categories,
        annot=True,
        cmap="cubehelix",
        fmt="g",
    )
    ax.set_ylim([0, len(categories)])
    plt.title(f"{algorithm_name} Confusion Matrix")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


def plot_roc_curves(
    fpr_list, tpr_list, auc_score, categories, algorithm_name, save_path=None, show=True
):
    num_classes = len(categories) if categories else 1

    plt.figure(figsize=(8, 6))
    if num_classes > 2:
        for i in range(num_classes):
            plt.plot(fpr_list[i], tpr_list[i], label=f"Class {categories[i]}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.title(
            f"{algorithm_name} ROC Curve (Multi-class, AUC={auc_score:.2f})"
        )
    else:
        plt.plot(
            fpr_list[0],
            tpr_list[0],
            color="darkorange",
            lw=2,
            label=f"ROC curve (area = {auc_score / 100:.2f})",
        )
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        plt.title(f"{algorithm_name} ROC Curve")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


def plot_comparative_bar_chart(metrics_df, save_path=None, show=True):
    """
    Bar chart comparing Accuracy, Precision, Recall, and F1-Score across algorithms.
    """
    if metrics_df.empty:
        return

    cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
    df = metrics_df[["Algorithm"] + [c for c in cols if c in metrics_df.columns]].copy()

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(df))
    width = 0.2

    for i, col in enumerate(cols):
        if col in df.columns:
            ax.bar(x + i * width, df[col], width, label=col)

    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Score (%)")
    ax.set_title("Classifier Performance Comparison")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df["Algorithm"], rotation=15, ha="right")
    ax.legend()
    ax.set_ylim(0, 105)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()