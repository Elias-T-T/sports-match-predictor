# =============================================================================
# src/evaluator.py
# Generates all evaluation metrics and publication-quality plots.
# Every figure is saved to reports/figures/.
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
)
from sklearn.preprocessing import label_binarize

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (REPORTS_DIR, CLASSES, CLASS_NAMES,
                    PLOT_STYLE, PLOT_DPI, COLOR_PALETTE,
                    ALL_FEATURES)


# ── Setup ─────────────────────────────────────────────────────────────────────
os.makedirs(REPORTS_DIR, exist_ok=True)
try:
    plt.style.use(PLOT_STYLE)
except OSError:
    plt.style.use("ggplot")


def _save(fig: plt.Figure, filename: str):
    path = os.path.join(REPORTS_DIR, filename)
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [evaluator] Saved → {path}")


# ── Single Model Evaluation ───────────────────────────────────────────────────

def evaluate_model(model,
                   X_test  : np.ndarray,
                   y_test  : np.ndarray,
                   encoder,
                   name    : str = "model") -> dict:
    """
    Full evaluation of a single model on the test set.

    Produces:
      - Confusion matrix heatmap
      - ROC curves (one-vs-rest for each class)
      - Precision-Recall curves
      - Printed classification report

    Args:
        model  : Fitted sklearn-compatible classifier.
        X_test : Scaled test features.
        y_test : Encoded integer labels.
        encoder: Fitted LabelEncoder (to recover class names).
        name   : Model name used in plot titles and filenames.

    Returns:
        Dict of scalar metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)   # shape (n, 3)

    acc    = accuracy_score(y_test, y_pred)
    labels = list(encoder.classes_)        # ['A', 'D', 'H']

    print(f"\n  {'='*50}")
    print(f"  {name.replace('_', ' ').title()} — Test Results")
    print(f"  {'='*50}")
    print(f"  Accuracy : {acc:.4f}")
    print(classification_report(
        y_test, y_pred,
        target_names=[CLASS_NAMES[l] for l in labels]))

    # ── Confusion Matrix ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    cm      = confusion_matrix(y_test, y_pred)
    disp    = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[CLASS_NAMES[l] for l in labels])
    disp.plot(ax=ax, colorbar=True,
              cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — "
                 f"{name.replace('_', ' ').title()}",
                 fontsize=13, pad=12)
    _save(fig, f"{name}_confusion_matrix.png")

    # ── ROC Curves (one-vs-rest) ───────────────────────────────────────────
    y_bin  = label_binarize(y_test, classes=list(range(3)))
    fig, ax = plt.subplots(figsize=(8, 6))

    aucs = []
    for i, (label, color) in enumerate(
            zip(labels, COLOR_PALETTE)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        auc         = roc_auc_score(y_bin[:, i], y_prob[:, i])
        aucs.append(auc)
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{CLASS_NAMES[label]} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title(f"ROC Curves — "
                 f"{name.replace('_', ' ').title()}",
                 fontsize=13)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)
    _save(fig, f"{name}_roc_curves.png")

    # ── Precision-Recall Curves ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    aps = []
    for i, (label, color) in enumerate(
            zip(labels, COLOR_PALETTE)):
        prec, rec, _ = precision_recall_curve(
            y_bin[:, i], y_prob[:, i])
        ap = average_precision_score(y_bin[:, i], y_prob[:, i])
        aps.append(ap)
        ax.plot(rec, prec, lw=2, color=color,
                label=f"{CLASS_NAMES[label]} (AP={ap:.3f})")

    ax.set_xlabel("Recall",    fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curves — "
                 f"{name.replace('_', ' ').title()}",
                 fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    _save(fig, f"{name}_pr_curves.png")

    return {
        "accuracy"    : acc,
        "mean_auc"    : float(np.mean(aucs)),
        "mean_ap"     : float(np.mean(aps)),
    }


# ── Multi-Model Comparison ────────────────────────────────────────────────────

def compare_models(results   : dict,
                   train_summary: dict) -> pd.DataFrame:
    """
    Build a comparison table and bar chart for all trained models.

    Args:
        results      : {model_name: {accuracy, mean_auc, mean_ap}}
        train_summary: {model_name: {cv_score, val_accuracy, ...}}

    Returns:
        DataFrame comparison table.
    """
    rows = []
    for name in results:
        rows.append({
            "Model"        : name.replace("_", " ").title(),
            "CV Score"     : train_summary[name]["cv_score"],
            "Val Accuracy" : train_summary[name]["val_accuracy"],
            "Test Accuracy": results[name]["accuracy"],
            "Mean AUC"     : results[name]["mean_auc"],
            "Mean AP"      : results[name]["mean_ap"],
            "Train Time(s)": train_summary[name]["train_time_s"],
        })

    df_cmp = pd.DataFrame(rows).sort_values(
        "Test Accuracy", ascending=False).reset_index(drop=True)

    print("\n  " + "=" * 70)
    print("  MODEL COMPARISON")
    print("  " + "=" * 70)
    print(df_cmp.to_string(index=False, float_format="{:.4f}".format))

    # ── Bar Chart ─────────────────────────────────────────────────────────
    metrics = ["CV Score", "Val Accuracy", "Test Accuracy", "Mean AUC"]
    x       = np.arange(len(df_cmp))
    width   = 0.20

    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (metric, color) in enumerate(
            zip(metrics, COLOR_PALETTE)):
        ax.bar(x + i * width,
               df_cmp[metric],
               width=width,
               label=metric,
               color=color,
               alpha=0.85,
               edgecolor="white")

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(df_cmp["Model"], fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison — All Metrics", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    for i, (metric, color) in enumerate(
            zip(metrics, COLOR_PALETTE)):
        for j, val in enumerate(df_cmp[metric]):
            ax.text(j + i * width, val + 0.005,
                    f"{val:.3f}", ha="center",
                    va="bottom", fontsize=7.5,
                    color="black")

    _save(fig, "model_comparison.png")

    # Save CSV
    csv_path = os.path.join(
        os.path.dirname(REPORTS_DIR), "model_comparison.csv")
    df_cmp.to_csv(csv_path, index=False)
    print(f"  [evaluator] Saved comparison table → {csv_path}")

    return df_cmp


# ── Feature Importance Plot ───────────────────────────────────────────────────

def plot_feature_importance(model,
                             model_name: str,
                             top_n: int = 12):
    """
    Plot feature importances for tree-based models.
    Skips gracefully for models without feature_importances_.
    """
    if not hasattr(model, "feature_importances_"):
        print(f"  [evaluator] {model_name} has no "
              f"feature_importances_ — skipping.")
        return

    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:top_n]
    feat_names  = [ALL_FEATURES[i] for i in indices]
    feat_vals   = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(range(top_n), feat_vals[::-1],
                   color=COLOR_PALETTE[0], alpha=0.85,
                   edgecolor="white")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(feat_names[::-1], fontsize=11)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Feature Importance — "
                 f"{model_name.replace('_', ' ').title()}",
                 fontsize=13)

    for bar, val in zip(bars, feat_vals[::-1]):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)

    ax.grid(True, alpha=0.3, axis="x")
    _save(fig, f"{model_name}_feature_importance.png")
