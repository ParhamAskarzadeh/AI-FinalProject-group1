from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


def plot_missing_values(df, save_path: Path = None):
    plt.figure(figsize=(8, 5))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False)
    plt.title("Missing Values Heatmap")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_target_distribution(df, target_col="Survived", save_path: Path = None):
    plt.figure(figsize=(5, 4))
    sns.countplot(x=target_col, data=df)
    plt.title("Target Distribution")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_numeric_distributions(df, cols, save_path: Path = None):
    df[cols].hist(figsize=(10, 8), bins=20)
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_correlation_heatmap(df, save_path: Path = None):
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_feature_vs_target(df, feature, target_col="Survived", save_path: Path = None):
    plt.figure(figsize=(6, 4))
    sns.barplot(x=feature, y=target_col, data=df)
    plt.title(f"{feature} vs {target_col}")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()
