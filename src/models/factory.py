from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


def get_logistic_regression(random_state: int = 42) -> LogisticRegression:
    return LogisticRegression(max_iter=1000, random_state=random_state)


def get_random_forest(random_state: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=random_state,
        n_jobs=-1,
    )


def get_svm(random_state: int = 42) -> SVC:
    return SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=random_state,
    )


def get_knn() -> KNeighborsClassifier:
    return KNeighborsClassifier(
        n_neighbors=7,
        weights="distance",
        metric="minkowski",
    )


def get_xgboost(random_state: int = 42):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("xgboost is not installed. Please install it to use XGBoost.") from exc

    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
