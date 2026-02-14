from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _get_feature_names(preprocessor) -> list:
    if hasattr(preprocessor, "get_feature_names_out"):
        try:
            return list(preprocessor.get_feature_names_out())
        except Exception:
            pass
    return None


def compute_feature_importance(pipeline, top_n: int = 20) -> pd.DataFrame:
    preprocessor = pipeline.named_steps.get("preprocess")
    model = pipeline.named_steps.get("model")

    feature_names = _get_feature_names(preprocessor)
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(getattr(model, "n_features_in_", 0))]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).ravel()
    else:
        raise ValueError("Model does not provide feature importances.")

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    return df


def plot_feature_importance(pipeline, title: str, save_path: Path, top_n: int = 20):
    df = compute_feature_importance(pipeline, top_n=top_n)
    plt.figure(figsize=(8, 6))
    plt.barh(df["feature"][::-1], df["importance"][::-1])
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    return df
