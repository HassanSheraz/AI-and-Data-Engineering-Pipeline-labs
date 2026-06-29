from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard_2023.csv"
MODEL_PATH = BASE_DIR / "models" / "baseline_xgb.json"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

st.set_page_config(page_title="Fraud Inspector", layout="wide")

FEATURE_LABELS = {
    "Amount": "Transaction amount",
    **{f"V{i}": f"Anonymous risk feature {i}" for i in range(1, 29)},
}


@st.cache_data
def load_data(data_path: str) -> pd.DataFrame:
    return pd.read_csv(data_path)


@st.cache_data
def load_metadata(metadata_path: str) -> dict:
    path = Path(metadata_path)
    if not path.exists():
        return {"threshold": {"chosen_threshold": 0.5}}
    return json.loads(path.read_text())


@st.cache_resource
def load_model(model_path: str) -> xgb.XGBClassifier | None:
    model_file = Path(model_path)
    if not model_file.exists():
        return None
    model = xgb.XGBClassifier()
    model.load_model(model_file.as_posix())
    return model


@st.cache_resource
def load_explainer(model: xgb.XGBClassifier) -> shap.TreeExplainer:
    return shap.TreeExplainer(model)


def score_transactions(model: xgb.XGBClassifier, features: pd.DataFrame, threshold: float) -> pd.DataFrame:
    scored = features.copy()
    scored["predicted_probability"] = model.predict_proba(features)[:, 1]
    scored["predicted_class"] = (scored["predicted_probability"] >= threshold).astype(int)
    return scored


def explain_prediction(local_values, features: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    values = pd.Series(local_values.values, index=features.columns)
    row = features.iloc[0]
    explanation = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS.get(col, col) for col in values.index],
            "Value": [row[col] for col in values.index],
            "SHAP impact": values.values,
            "Direction": ["Pushes risk up" if value > 0 else "Pushes risk down" for value in values.values],
        }
    ).assign(abs_impact=lambda frame: frame["SHAP impact"].abs())
    explanation = explanation.sort_values("abs_impact", ascending=False).drop(columns="abs_impact")

    top_up = explanation[explanation["SHAP impact"] > 0].head(3)["Feature"].tolist()
    top_down = explanation[explanation["SHAP impact"] < 0].head(3)["Feature"].tolist()

    if top_up and top_down:
        sentence = f"The model is mainly pushed toward fraud by {', '.join(top_up)}, while {', '.join(top_down)} lowers the risk score."
    elif top_up:
        sentence = f"The model is mainly pushed toward fraud by {', '.join(top_up)}."
    elif top_down:
        sentence = f"The model is mainly pushed away from fraud by {', '.join(top_down)}."
    else:
        sentence = "No single feature strongly changed this prediction."
    return sentence, explanation


def render_overview(scored_data: pd.DataFrame, threshold: float, metadata: dict) -> None:
    st.title("Fraud Detection Overview")
    st.write("This page summarizes model scores and the number of transactions that would be sent for review.")

    total_transactions = len(scored_data)
    flagged_transactions = int(scored_data["predicted_class"].sum())
    flag_rate = flagged_transactions / total_transactions if total_transactions else 0
    mean_probability = scored_data["predicted_probability"].mean() if total_transactions else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions Scored", f"{total_transactions:,}")
    col2.metric("Flagged for Review", f"{flagged_transactions:,}")
    col3.metric("Flag Rate", f"{flag_rate:.2%}")
    col4.metric("Decision Threshold", f"{threshold:.3f}")

    st.caption("A transaction is flagged when its fraud probability is greater than or equal to the chosen threshold.")

    st.subheader("Score Distribution")
    bins = pd.cut(scored_data["predicted_probability"], bins=10)
    chart_data = scored_data.groupby(bins, observed=False).size().reset_index(name="count")
    chart_data["risk_band"] = chart_data["predicted_probability"].astype(str)
    st.bar_chart(chart_data, x="risk_band", y="count")

    with st.expander("Model and data notes"):
        dataset = metadata.get("dataset", {})
        st.write(f"Rows: {dataset.get('rows', 'unknown'):,}" if isinstance(dataset.get("rows"), int) else "Rows: unknown")
        st.write("Target column: Class, where 1 means fraud and 0 means non-fraud.")
        st.write("The original id column was removed before modeling because it is an identifier, not customer behavior.")
        st.write("The Kaggle version used in this lab is balanced: 50% fraud and 50% non-fraud.")


def render_transaction_inspector(model: xgb.XGBClassifier, raw_data: pd.DataFrame, threshold: float) -> None:
    st.title("Transaction Inspector")
    st.write("Select a transaction to see the fraud score and a plain-English explanation.")

    search_id = st.number_input("Transaction id", min_value=int(raw_data["id"].min()), max_value=int(raw_data["id"].max()), value=int(raw_data["id"].iloc[0]), step=1)
    selected = raw_data[raw_data["id"] == search_id]
    if selected.empty:
        st.warning("No transaction found for that id.")
        return

    selected_row = selected.iloc[[0]]
    features = selected_row.drop(columns=["id", "Class"])
    probability = float(model.predict_proba(features)[:, 1][0])
    prediction = int(probability >= threshold)

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Fraud Probability", f"{probability:.2%}")
    col2.metric("Decision", "Flag for review" if prediction else "Not flagged")
    col3.metric("Actual Label", "Fraud" if int(selected_row["Class"].iloc[0]) == 1 else "Non-fraud")

    st.subheader("Selected Transaction")
    st.dataframe(selected_row.rename(columns=FEATURE_LABELS), use_container_width=True)

    explainer = load_explainer(model)
    shap_values = explainer(features)
    sentence, explanation = explain_prediction(shap_values[0], features)

    st.subheader("Plain-English Explanation")
    st.write(sentence)
    st.dataframe(explanation.head(8), use_container_width=True)

    st.subheader("Local SHAP Waterfall")
    fig = plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("What is SHAP?"):
        st.write("SHAP estimates how much each feature pushed this transaction's fraud score up or down compared with the model's average prediction.")


def render_model_health(metadata: dict) -> None:
    st.title("Model Health")
    st.write("This page shows validation/test metrics and global explanation artifacts generated after training.")

    threshold = metadata.get("threshold", {}).get("chosen_threshold", 0.5)
    st.metric("Chosen threshold", f"{threshold:.4f}")
    st.caption(metadata.get("threshold", {}).get("rule", "Threshold rule not recorded."))

    val_metrics = metadata.get("validation_chosen_threshold", {})
    test_metrics = metadata.get("test_chosen_threshold", {})
    metric_rows = []
    for split_name, metrics in [("Validation", val_metrics), ("Test", test_metrics)]:
        if metrics:
            metric_rows.append({
                "Split": split_name,
                "Accuracy": metrics.get("accuracy"),
                "Precision": metrics.get("precision"),
                "Recall": metrics.get("recall"),
                "F1": metrics.get("f1"),
                "ROC-AUC": metrics.get("roc_auc"),
                "PR-AUC": metrics.get("pr_auc"),
            })
    if metric_rows:
        st.dataframe(pd.DataFrame(metric_rows).round(4), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        pr_path = ARTIFACTS_DIR / "precision_recall_curve.png"
        if pr_path.exists():
            st.subheader("Precision-Recall Curve")
            st.image(pr_path.as_posix(), use_container_width=True)
    with col2:
        roc_path = ARTIFACTS_DIR / "roc_curve.png"
        if roc_path.exists():
            st.subheader("ROC Curve")
            st.image(roc_path.as_posix(), use_container_width=True)

    beeswarm_path = ARTIFACTS_DIR / "shap_beeswarm.png"
    if beeswarm_path.exists():
        st.subheader("Global SHAP Summary")
        st.write("The global SHAP plot shows which anonymized transaction features usually have the strongest influence on the fraud score.")
        st.image(beeswarm_path.as_posix(), use_container_width=True)
    else:
        st.info("Run the training script first to generate the SHAP summary image.")


def main() -> None:
    raw_data = load_data(DATA_PATH.as_posix())
    model = load_model(MODEL_PATH.as_posix())
    metadata = load_metadata(METADATA_PATH.as_posix())
    threshold = float(metadata.get("threshold", {}).get("chosen_threshold", 0.5))

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Overview", "Transaction Inspector", "Model Health"])

    if model is None:
        st.sidebar.error("Model not found. Run `python notebooks/main.py` first.")
        st.stop()

    model_features = raw_data.drop(columns=["id", "Class"])
    scored_data = score_transactions(model, model_features, threshold)

    if page == "Overview":
        render_overview(scored_data, threshold, metadata)
    elif page == "Transaction Inspector":
        render_transaction_inspector(model, raw_data, threshold)
    else:
        render_model_health(metadata)


if __name__ == "__main__":
    main()
