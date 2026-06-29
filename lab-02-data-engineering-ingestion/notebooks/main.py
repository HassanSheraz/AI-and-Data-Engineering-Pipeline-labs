from pathlib import Path
import json
import numpy as np

import matplotlib.pyplot as plt
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard_2023.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "baseline_xgb.json"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def load_data(path: Path) -> pd.DataFrame:
    """Load the raw fraud dataset."""
    return pd.read_csv(path)


def explore_data(df: pd.DataFrame) -> None:
    """Print the core EDA outputs needed for the lab."""
    print("--- Shape ---")
    print(df.shape)
    print()

    print("--- Column Types ---")
    print(df.dtypes)
    print()

    print("--- Missing Values ---")
    print(df.isna().sum().sum())
    print()

    print("--- Class Balance ---")
    print(df["Class"].value_counts())
    print()

    print("--- Class Proportions ---")
    print(df["Class"].value_counts(normalize=True))
    print()

    print("--- Descriptive Statistics ---")
    print(df.describe())
    print()

    print("--- Correlation With Class ---")
    print(df.corr(numeric_only=True)["Class"].sort_values(ascending=False))


def plot_feature_distributions(df: pd.DataFrame, columns: list[str]) -> None:
    """Show boxplots for a few numeric features split by class."""
    for column in columns:
        df.boxplot(column=column, by="Class")
        plt.title(column)
        plt.suptitle("")
        plt.tight_layout()
        plt.show()


def prepare_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Drop leakage columns and build stratified train/validation/test splits."""
    cleaned = df.drop(columns=["id"])
    X = cleaned.drop(columns=["Class"])
    y = cleaned["Class"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.3,
        stratify=y,
        random_state=42,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=42,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def train_baseline_model(X_train: pd.DataFrame, y_train: pd.Series) -> xgb.XGBClassifier:
    """Train a baseline XGBoost classifier."""
    model = xgb.XGBClassifier(
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: xgb.XGBClassifier, X_val: pd.DataFrame, y_val: pd.Series) -> None:
    """Print validation metrics for the baseline model."""
    y_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    print("--- Validation Metrics ---")
    print("Accuracy:", round(accuracy_score(y_val, y_pred), 4))
    print("Precision:", round(precision_score(y_val, y_pred, zero_division=0), 4))
    print("Recall:", round(recall_score(y_val, y_pred, zero_division=0), 4))
    print("F1:", round(f1_score(y_val, y_pred, zero_division=0), 4))
    print("ROC-AUC:", round(roc_auc_score(y_val, y_proba), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_val, y_pred))


def choose_threshold(model: xgb.XGBClassifier, X_val: pd.DataFrame, y_val: pd.Series, min_recall: float = 0.95) -> float:
    """Choose a probability threshold from the validation PR curve."""
    y_proba = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_proba)

    valid_indices = [index for index, recall in enumerate(recalls[:-1]) if recall >= min_recall]
    if not valid_indices:
        return 0.5

    return float(thresholds[valid_indices[-1]])


def evaluate_with_threshold(
    model: xgb.XGBClassifier,
    X_data: pd.DataFrame,
    y_data: pd.Series,
    threshold: float,
    label: str,
) -> dict:
    """Evaluate a split using a custom probability threshold."""
    y_proba = model.predict_proba(X_data)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_data, y_pred)),
        "precision": float(precision_score(y_data, y_pred, zero_division=0)),
        "recall": float(recall_score(y_data, y_pred, zero_division=0)),
        "f1": float(f1_score(y_data, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_data, y_proba)),
        "pr_auc": float(average_precision_score(y_data, y_proba)),
        "confusion_matrix": confusion_matrix(y_data, y_pred).tolist(),
    }

    print(f"--- {label} Metrics @ threshold={threshold:.4f} ---")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        print(f"{key.upper()}:", round(metrics[key], 4))
    print("Confusion Matrix:\n", np.array(metrics["confusion_matrix"]))
    return metrics


def save_evaluation_artifacts(
    model: xgb.XGBClassifier,
    df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    threshold: float,
    validation_metrics: dict,
    test_metrics: dict,
) -> None:
    """Save split indices, threshold metadata, and evaluation plots for the dashboard/report."""
    processed_dir = BASE_DIR / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, obj in {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }.items():
        pd.DataFrame({"index": obj.index}).to_csv(processed_dir / f"{name}_indices.csv", index=False)

    y_proba = model.predict_proba(X_val)[:, 1]
    precisions, recalls, _ = precision_recall_curve(y_val, y_proba)
    fpr, tpr, _ = roc_curve(y_val, y_proba)

    plt.figure(figsize=(6, 4))
    plt.plot(recalls, precisions)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "precision_recall_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Validation ROC Curve")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "roc_curve.png", dpi=150)
    plt.close()

    metadata = {
        "dataset": {
            "source": "Kaggle: antonsruberts/fraud-detection-preprocesed",
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "target_column": "Class",
            "class_counts": {str(k): int(v) for k, v in df["Class"].value_counts().sort_index().items()},
            "class_proportions": {str(k): float(v) for k, v in df["Class"].value_counts(normalize=True).sort_index().items()},
            "missing_values_total": int(df.isna().sum().sum()),
            "dropped_columns": ["id"],
        },
        "splits": {
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "random_state": 42,
            "stratified": True,
        },
        "model": {"algorithm": "XGBoost classifier", "artifact": "models/baseline_xgb.json"},
        "threshold": {
            "chosen_threshold": float(threshold),
            "rule": "highest threshold that keeps validation recall at least 0.95",
        },
        "validation_chosen_threshold": validation_metrics,
        "test_chosen_threshold": test_metrics,
    }
    (ARTIFACTS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))


def save_model(model: xgb.XGBClassifier, path: Path) -> None:
    """Persist the trained model to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path.as_posix())


def build_shap_outputs(model: xgb.XGBClassifier, X_val: pd.DataFrame, threshold: float) -> None:
    """Create a small SHAP sample for global and local explanation."""
    sample_size = min(1000, len(X_val))
    sample = X_val.sample(n=sample_size, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(sample)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure()
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    predicted_proba = model.predict_proba(sample)[:, 1]
    sample = sample.assign(predicted_probability=predicted_proba)

    most_confident_positive = sample.iloc[predicted_proba.argmax()]
    most_confident_negative = sample.iloc[predicted_proba.argmin()]
    ambiguous_index = int(abs(predicted_proba - threshold).argmin())
    ambiguous_row = sample.iloc[ambiguous_index]

    for label, row in [
        ("positive", most_confident_positive),
        ("negative", most_confident_negative),
        ("ambiguous", ambiguous_row),
    ]:
        row_frame = pd.DataFrame([row.drop(labels=["predicted_probability"])])
        local_values = explainer(row_frame)
        plt.figure()
        shap.plots.waterfall(local_values[0], show=False)
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / f"shap_waterfall_{label}.png", dpi=150, bbox_inches="tight")
        plt.close()

    print("--- SHAP Artifacts ---")
    print(ARTIFACTS_DIR / "shap_beeswarm.png")
    print(ARTIFACTS_DIR / "shap_waterfall_positive.png")
    print(ARTIFACTS_DIR / "shap_waterfall_negative.png")
    print(ARTIFACTS_DIR / "shap_waterfall_ambiguous.png")


def main() -> None:
    df = load_data(DATA_PATH)
    explore_data(df)
    plot_feature_distributions(df, ["Amount", "V1", "V2", "V3"])

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_splits(df)

    print("--- Split Shapes ---")
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_val:", X_val.shape, "y_val:", y_val.shape)
    print("X_test:", X_test.shape, "y_test:", y_test.shape)

    model = train_baseline_model(X_train, y_train)
    evaluate_model(model, X_val, y_val)

    threshold = choose_threshold(model, X_val, y_val, min_recall=0.95)
    print("--- Chosen Threshold ---")
    print(round(threshold, 4))

    print()
    validation_metrics = evaluate_with_threshold(model, X_val, y_val, threshold, "Validation")
    test_metrics = evaluate_with_threshold(model, X_test, y_test, threshold, "Test")

    save_evaluation_artifacts(model, df, X_train, X_val, X_test, y_train, y_val, y_test, threshold, validation_metrics, test_metrics)
    build_shap_outputs(model, X_val, threshold)

    save_model(model, MODEL_PATH)
    print("--- Saved Model ---")
    print(MODEL_PATH)


if __name__ == "__main__":
    main()
