from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    log_loss,
)

from src.utils.config import RESULTS_DIR


def compute_classification_metrics(y_true, y_pred, y_prob=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        metrics["roc_auc"] = auc(fpr, tpr)
        try:
            metrics["log_loss"] = log_loss(y_true, y_prob)
        except Exception:
            pass
    return metrics


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: Path = None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_roc_curve(y_true, y_prob, title: str, save_path: Path = None):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def save_metrics(metrics: dict, name: str, directory: Path = RESULTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}_metrics.txt"
    with path.open("w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n")
    return path


def error_analysis_df(X, y_true, y_pred, y_prob=None):
    df = X.copy()
    df["y_true"] = y_true.values if hasattr(y_true, "values") else y_true
    df["y_pred"] = y_pred
    if y_prob is not None:
        df["y_prob"] = y_prob
    df["error_type"] = "correct"
    df.loc[(df["y_true"] == 0) & (df["y_pred"] == 1), "error_type"] = "false_positive"
    df.loc[(df["y_true"] == 1) & (df["y_pred"] == 0), "error_type"] = "false_negative"
    return df


def plot_model_comparison(df, metric: str, title: str, save_path: Path):
    plt.figure(figsize=(7, 4))
    data = df.sort_values(metric, ascending=False)
    plt.bar(data["model"], data[metric])
    plt.title(title)
    plt.ylabel(metric)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
