from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve


def plot_learning_curve(
    estimator,
    X,
    y,
    scoring: str,
    title: str,
    save_path: Path,
    train_sizes=None,
):
    if train_sizes is None:
        train_sizes = np.linspace(0.2, 1.0, 5)
    sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        train_sizes=train_sizes,
        scoring=scoring,
        cv=5,
        n_jobs=-1,
    )
    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)
    if scoring.startswith("neg_"):
        train_mean = -train_mean
        val_mean = -val_mean

    plt.figure(figsize=(6, 4))
    plt.plot(sizes, train_mean, marker="o", label="train")
    plt.plot(sizes, val_mean, marker="o", label="val")
    plt.title(title)
    plt.xlabel("Training Samples")
    plt.ylabel(scoring)
    plt.legend()
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    return sizes, train_mean, val_mean
