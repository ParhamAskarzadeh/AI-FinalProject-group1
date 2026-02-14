"""Train baseline and improved models for Titanic survival prediction."""
import sys
from pathlib import Path
import pandas as pd

# Ensure project root is on PYTHONPATH when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.utils.data import load_raw_titanic
from src.preprocessing.prepare import get_features_and_target, split_train_val_test
from src.models.factory import (
    get_logistic_regression,
    get_random_forest,
    get_svm,
    get_knn,
    get_xgboost,
)
from src.training.train import train_baseline, tune_model, save_model, save_metadata
from src.evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    save_metrics,
    error_analysis_df,
    plot_model_comparison,
)
from src.evaluation.training_curves import plot_learning_curve
from src.evaluation.feature_importance import plot_feature_importance
from src.utils.config import RESULTS_DIR, MODELS_DIR


def evaluate_model(model, X_split, y_split, name: str, split_label: str):
    y_pred = model.predict(X_split)
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_split)[:, 1]

    metrics = compute_classification_metrics(y_split, y_pred, y_prob)
    save_metrics(metrics, f"{name}_{split_label}")

    plot_confusion_matrix(
        y_split,
        y_pred,
        title=f"Confusion Matrix - {name} ({split_label})",
        save_path=RESULTS_DIR / f"{name}_{split_label}_confusion_matrix.png",
    )

    if y_prob is not None:
        plot_roc_curve(
            y_split,
            y_prob,
            title=f"ROC Curve - {name} ({split_label})",
            save_path=RESULTS_DIR / f"{name}_{split_label}_roc_curve.png",
        )

    error_df = error_analysis_df(X_split, y_split, y_pred, y_prob)
    error_df.to_csv(RESULTS_DIR / f"{name}_{split_label}_error_analysis.csv", index=False)

    return metrics


def build_model_tag(base: str, f1_score: float, version: str = "v1"):
    return f"{base}_{version}_f1-{f1_score:.3f}"


def main():
    df = load_raw_titanic()
    X, y = get_features_and_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(X, y)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results_rows = []
    hyperparams_rows = []

    # Baseline Logistic Regression
    lr_model = train_baseline(get_logistic_regression(), X_train, y_train)
    lr_val_metrics = evaluate_model(lr_model, X_val, y_val, "logistic_regression", "val")
    lr_test_metrics = evaluate_model(lr_model, X_test, y_test, "logistic_regression", "test")

    lr_tag = build_model_tag("logistic_regression", lr_val_metrics["f1"])
    save_model(lr_model, lr_tag)
    save_metadata(
        {
            "model": "Logistic Regression",
            "tag": lr_tag,
            "hyperparameters": lr_model.named_steps["model"].get_params(),
            "metrics_val": lr_val_metrics,
            "metrics_test": lr_test_metrics,
        },
        lr_tag,
    )
    hyperparams_rows.append({"model": "Logistic Regression", **lr_model.named_steps["model"].get_params()})

    plot_learning_curve(
        lr_model,
        X_train,
        y_train,
        scoring="neg_log_loss",
        title="Learning Curve (LogReg) - Log Loss",
        save_path=RESULTS_DIR / "logreg_learning_curve_loss.png",
    )
    plot_learning_curve(
        lr_model,
        X_train,
        y_train,
        scoring="f1",
        title="Learning Curve (LogReg) - F1",
        save_path=RESULTS_DIR / "logreg_learning_curve_f1.png",
    )
    try:
        fi_df = plot_feature_importance(
            lr_model,
            title="Feature Importance - Logistic Regression",
            save_path=RESULTS_DIR / "logreg_feature_importance.png",
            top_n=20,
        )
        fi_df.to_csv(RESULTS_DIR / "logreg_feature_importance.csv", index=False)
    except Exception:
        pass

    results_rows.append({"model": "Logistic Regression", **lr_val_metrics, "split": "val"})
    results_rows.append({"model": "Logistic Regression", **lr_test_metrics, "split": "test"})

    # SVM
    svm_model = train_baseline(get_svm(), X_train, y_train)
    svm_val_metrics = evaluate_model(svm_model, X_val, y_val, "svm", "val")
    svm_test_metrics = evaluate_model(svm_model, X_test, y_test, "svm", "test")
    svm_tag = build_model_tag("svm", svm_val_metrics["f1"])
    save_model(svm_model, svm_tag)
    save_metadata(
        {
            "model": "SVM (RBF)",
            "tag": svm_tag,
            "hyperparameters": svm_model.named_steps["model"].get_params(),
            "metrics_val": svm_val_metrics,
            "metrics_test": svm_test_metrics,
        },
        svm_tag,
    )
    hyperparams_rows.append({"model": "SVM (RBF)", **svm_model.named_steps["model"].get_params()})
    plot_learning_curve(
        svm_model,
        X_train,
        y_train,
        scoring="neg_log_loss",
        title="Learning Curve (SVM) - Log Loss",
        save_path=RESULTS_DIR / "svm_learning_curve_loss.png",
    )
    plot_learning_curve(
        svm_model,
        X_train,
        y_train,
        scoring="f1",
        title="Learning Curve (SVM) - F1",
        save_path=RESULTS_DIR / "svm_learning_curve_f1.png",
    )
    results_rows.append({"model": "SVM", **svm_val_metrics, "split": "val"})
    results_rows.append({"model": "SVM", **svm_test_metrics, "split": "test"})

    # KNN
    knn_model = train_baseline(get_knn(), X_train, y_train)
    knn_val_metrics = evaluate_model(knn_model, X_val, y_val, "knn", "val")
    knn_test_metrics = evaluate_model(knn_model, X_test, y_test, "knn", "test")
    knn_tag = build_model_tag("knn", knn_val_metrics["f1"])
    save_model(knn_model, knn_tag)
    save_metadata(
        {
            "model": "KNN",
            "tag": knn_tag,
            "hyperparameters": knn_model.named_steps["model"].get_params(),
            "metrics_val": knn_val_metrics,
            "metrics_test": knn_test_metrics,
        },
        knn_tag,
    )
    hyperparams_rows.append({"model": "KNN", **knn_model.named_steps["model"].get_params()})
    plot_learning_curve(
        knn_model,
        X_train,
        y_train,
        scoring="neg_log_loss",
        title="Learning Curve (KNN) - Log Loss",
        save_path=RESULTS_DIR / "knn_learning_curve_loss.png",
    )
    plot_learning_curve(
        knn_model,
        X_train,
        y_train,
        scoring="f1",
        title="Learning Curve (KNN) - F1",
        save_path=RESULTS_DIR / "knn_learning_curve_f1.png",
    )
    results_rows.append({"model": "KNN", **knn_val_metrics, "split": "val"})
    results_rows.append({"model": "KNN", **knn_test_metrics, "split": "test"})

    # Random Forest (tuned)
    rf_param_grid = {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 4, 6, 8],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }
    rf_model, rf_best_params = tune_model(get_random_forest(), X_train, y_train, rf_param_grid)
    rf_val_metrics = evaluate_model(rf_model, X_val, y_val, "random_forest_tuned", "val")
    rf_test_metrics = evaluate_model(rf_model, X_test, y_test, "random_forest_tuned", "test")
    rf_tag = build_model_tag("random_forest_tuned", rf_val_metrics["f1"])
    save_model(rf_model, rf_tag)
    save_metadata(
        {
            "model": "Random Forest (Tuned)",
            "tag": rf_tag,
            "hyperparameters": rf_best_params,
            "metrics_val": rf_val_metrics,
            "metrics_test": rf_test_metrics,
        },
        rf_tag,
    )
    hyperparams_rows.append({"model": "Random Forest (Tuned)", **rf_best_params})
    plot_learning_curve(
        rf_model,
        X_train,
        y_train,
        scoring="neg_log_loss",
        title="Learning Curve (RF) - Log Loss",
        save_path=RESULTS_DIR / "rf_learning_curve_loss.png",
    )
    plot_learning_curve(
        rf_model,
        X_train,
        y_train,
        scoring="f1",
        title="Learning Curve (RF) - F1",
        save_path=RESULTS_DIR / "rf_learning_curve_f1.png",
    )
    try:
        fi_df = plot_feature_importance(
            rf_model,
            title="Feature Importance - Random Forest",
            save_path=RESULTS_DIR / "rf_feature_importance.png",
            top_n=20,
        )
        fi_df.to_csv(RESULTS_DIR / "rf_feature_importance.csv", index=False)
    except Exception:
        pass
    results_rows.append({"model": "Random Forest (Tuned)", **rf_val_metrics, "split": "val"})
    results_rows.append({"model": "Random Forest (Tuned)", **rf_test_metrics, "split": "test"})

    # XGBoost (optional if installed)
    try:
        xgb_model = train_baseline(get_xgboost(), X_train, y_train)
        xgb_val_metrics = evaluate_model(xgb_model, X_val, y_val, "xgboost", "val")
        xgb_test_metrics = evaluate_model(xgb_model, X_test, y_test, "xgboost", "test")
        xgb_tag = build_model_tag("xgboost", xgb_val_metrics["f1"])
        save_model(xgb_model, xgb_tag)
        save_metadata(
            {
                "model": "XGBoost",
                "tag": xgb_tag,
                "hyperparameters": xgb_model.named_steps["model"].get_params(),
                "metrics_val": xgb_val_metrics,
                "metrics_test": xgb_test_metrics,
            },
            xgb_tag,
        )
        hyperparams_rows.append({"model": "XGBoost", **xgb_model.named_steps["model"].get_params()})
        plot_learning_curve(
            xgb_model,
            X_train,
            y_train,
            scoring="neg_log_loss",
            title="Learning Curve (XGBoost) - Log Loss",
            save_path=RESULTS_DIR / "xgb_learning_curve_loss.png",
        )
        plot_learning_curve(
            xgb_model,
            X_train,
            y_train,
            scoring="f1",
            title="Learning Curve (XGBoost) - F1",
            save_path=RESULTS_DIR / "xgb_learning_curve_f1.png",
        )
        try:
            fi_df = plot_feature_importance(
                xgb_model,
                title="Feature Importance - XGBoost",
                save_path=RESULTS_DIR / "xgb_feature_importance.png",
                top_n=20,
            )
            fi_df.to_csv(RESULTS_DIR / "xgb_feature_importance.csv", index=False)
        except Exception:
            pass
        results_rows.append({"model": "XGBoost", **xgb_val_metrics, "split": "val"})
        results_rows.append({"model": "XGBoost", **xgb_test_metrics, "split": "test"})
    except Exception as exc:
        with (RESULTS_DIR / "xgboost_skip.txt").open("w", encoding="utf-8") as f:
            f.write(f"XGBoost was not run. Reason: {exc}\n")

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)

    if hyperparams_rows:
        hyperparams_df = pd.DataFrame(hyperparams_rows)
        hyperparams_df.to_csv(RESULTS_DIR / "hyperparameters.csv", index=False)

    # Summary comparison (test split)
    comparison = results_df[results_df["split"] == "test"].copy()
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    if "f1" in comparison.columns:
        plot_model_comparison(
            comparison,
            metric="f1",
            title="Model Comparison (F1)",
            save_path=RESULTS_DIR / "model_comparison_f1.png",
        )
    if "accuracy" in comparison.columns:
        plot_model_comparison(
            comparison,
            metric="accuracy",
            title="Model Comparison (Accuracy)",
            save_path=RESULTS_DIR / "model_comparison_accuracy.png",
        )


if __name__ == "__main__":
    main()
