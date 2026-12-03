from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parent
CLASS_IDS = [0, 1, 2]
MODEL_NAMES = [
    "Multinomial Naive Bayes",
    "Logistic Regression",
    "Linear SVM",
]
METRIC_COLUMNS = ["Accuracy", "Macro precision", "Macro recall", "Macro F1"]


def load_dataset() -> dict[str, object]:
    """Load the repository's fixed train/test split and validate row alignment."""
    train_features = pd.read_csv(ROOT / "X_train.tsv", sep="\t")
    test_features = pd.read_csv(ROOT / "X_test.tsv", sep="\t")
    train_labels = pd.read_csv(ROOT / "y_train.tsv", sep="\t")["label"]
    test_labels = pd.read_csv(ROOT / "y_test.tsv", sep="\t")["label"]
    label_names = (
        pd.read_csv(ROOT / "label_text.tsv", header=None)[0]
        .astype(str)
        .str.strip()
        .str.title()
        .tolist()
    )

    if len(train_features) != len(train_labels) or len(test_features) != len(test_labels):
        raise ValueError("Feature and label row counts do not match.")
    if any("Tweet" not in frame.columns or "lang" not in frame.columns
           for frame in (train_features, test_features)):
        raise ValueError("Both feature files must contain 'Tweet' and 'lang' columns.")
    if train_features["Tweet"].isna().any() or test_features["Tweet"].isna().any():
        raise ValueError("Tweet text contains missing values; clean the data before training.")
    if len(label_names) != len(CLASS_IDS):
        raise ValueError("label_text.tsv must contain exactly three class names.")

    try:
        train_labels = pd.to_numeric(train_labels, errors="raise").astype(int)
        test_labels = pd.to_numeric(test_labels, errors="raise").astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sentiment labels must be integer class IDs 0, 1, and 2.") from exc

    if set(train_labels.unique()) != set(CLASS_IDS) or set(test_labels.unique()) != set(CLASS_IDS):
        raise ValueError("Expected sentiment class IDs 0, 1, and 2 in both data splits.")

    return {
        "x_train": train_features,
        "x_test": test_features,
        "y_train": train_labels,
        "y_test": test_labels,
        "label_names": label_names,
    }


def dataset_fingerprint() -> tuple[tuple[str, int, int], ...]:
    """Invalidate the cached model bundle when any source TSV changes."""
    filenames = ["X_train.tsv", "X_test.tsv", "y_train.tsv", "y_test.tsv", "label_text.tsv"]
    return tuple(
        (str(path), path.stat().st_size, path.stat().st_mtime_ns)
        for path in (ROOT / filename for filename in filenames)
    )


@st.cache_resource(show_spinner="Training and evaluating sentiment baselines...")
def train_and_evaluate(
    fingerprint: tuple[tuple[str, int, int], ...],
) -> dict[str, object]:
    """Fit the three TF-IDF baselines and evaluate them on the supplied test set."""
    data = load_dataset()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=25_000,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(data["x_train"]["Tweet"].astype(str))
    x_test = vectorizer.transform(data["x_test"]["Tweet"].astype(str))

    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(
            max_iter=1_000,
            C=1.0,
            random_state=42,
        ),
        "Linear SVM": LinearSVC(C=0.5, random_state=42),
    }
    predictions: dict[str, object] = {}
    metric_rows = []

    for name, model in models.items():
        model.fit(x_train, data["y_train"])
        predicted = model.predict(x_test)
        predictions[name] = predicted
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            data["y_test"],
            predicted,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0,
        )
        metric_rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(data["y_test"], predicted),
                "Macro precision": macro_precision,
                "Macro recall": macro_recall,
                "Macro F1": macro_f1,
            }
        )

    metrics = (
        pd.DataFrame(metric_rows)
        .sort_values("Macro F1", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "vectorizer": vectorizer,
        "models": models,
        "predictions": predictions,
        "metrics": metrics,
        "best_model": str(metrics.loc[0, "Model"]),
    }


def sentiment_name(label_id: int, label_names: list[str]) -> str:
    return label_names[int(label_id)]


def render_overview(data: dict[str, object], bundle: dict[str, object]) -> None:
    st.subheader("Project overview")
    st.caption(
        "A reproducible TF-IDF sentiment baseline for Urdu-English code-switched tweets. "
        "The language metadata is not used as a model feature."
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Training examples", f"{len(data['x_train']):,}")
    metric_columns[1].metric("Test examples", f"{len(data['x_test']):,}")
    metric_columns[2].metric("Best accuracy", f"{bundle['metrics']['Accuracy'].max():.1%}")
    metric_columns[3].metric(
        "Best macro F1",
        f"{bundle['metrics']['Macro F1'].max():.1%}",
        help="Macro F1 gives each sentiment class equal weight.",
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Benchmark comparison")
        st.dataframe(
            bundle["metrics"].style.format({column: "{:.4f}" for column in METRIC_COLUMNS}),
            hide_index=True,
            width="stretch",
        )
    with right:
        st.markdown("#### Metrics by model")
        chart_data = bundle["metrics"].set_index("Model")[METRIC_COLUMNS]
        st.bar_chart(chart_data, y=METRIC_COLUMNS)

    st.info(
        f"Highest macro F1: **{bundle['best_model']}** "
        f"({bundle['metrics'].loc[0, 'Macro F1']:.4f}). "
        "Logistic Regression has the highest accuracy in this dataset run."
    )


def render_diagnostics(data: dict[str, object], bundle: dict[str, object]) -> None:
    st.subheader("Model diagnostics")
    selected_model = st.selectbox("Model to inspect", MODEL_NAMES, index=MODEL_NAMES.index(bundle["best_model"]))
    predicted = bundle["predictions"][selected_model]
    label_names = data["label_names"]

    report = classification_report(
        data["y_test"],
        predicted,
        labels=CLASS_IDS,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    report_rows = [
        {
            "Sentiment": name,
            "Precision": report[name]["precision"],
            "Recall": report[name]["recall"],
            "F1-score": report[name]["f1-score"],
            "Support": int(report[name]["support"]),
        }
        for name in label_names
    ]
    report_rows.extend(
        {
            "Sentiment": average_name.title(),
            "Precision": report[average_name]["precision"],
            "Recall": report[average_name]["recall"],
            "F1-score": report[average_name]["f1-score"],
            "Support": int(report[average_name]["support"]),
        }
        for average_name in ("macro avg", "weighted avg")
    )

    left, right = st.columns([1, 1.2])
    with left:
        st.markdown("#### Per-class report")
        st.dataframe(
            pd.DataFrame(report_rows).style.format(
                {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}
            ),
            hide_index=True,
            width="stretch",
        )
    with right:
        st.markdown("#### Confusion matrix")
        matrix = confusion_matrix(data["y_test"], predicted, labels=CLASS_IDS)
        figure, axis = plt.subplots(figsize=(6, 4))
        image = axis.imshow(matrix, cmap="Blues")
        axis.set(
            xticks=range(len(label_names)),
            xticklabels=label_names,
            yticks=range(len(label_names)),
            yticklabels=label_names,
            xlabel="Predicted sentiment",
            ylabel="Actual sentiment",
        )
        axis.set_title(selected_model)
        figure.colorbar(image, ax=axis, label="Number of examples")
        threshold = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:,}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > threshold else "black",
                )
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    st.markdown("#### Download test-set predictions")
    prediction_export = data["x_test"][["Tweet", "lang"]].reset_index(drop=True).copy()
    prediction_export["Actual sentiment"] = data["y_test"].map(
        lambda value: sentiment_name(value, label_names)
    ).reset_index(drop=True)
    for name, model_predictions in bundle["predictions"].items():
        prediction_export[f"{name} prediction"] = [
            sentiment_name(value, label_names) for value in model_predictions
        ]
    st.download_button(
        "Download predictions as CSV",
        data=prediction_export.to_csv(index=False).encode("utf-8"),
        file_name="sentiment_test_predictions.csv",
        mime="text/csv",
    )


def render_prediction(data: dict[str, object], bundle: dict[str, object]) -> None:
    st.subheader("Try a sentiment prediction")
    st.caption(
        "Predictions are experimental and may be unreliable for ambiguous or unfamiliar text. "
        "They are not confidence scores."
    )
    model_name = st.selectbox(
        "Prediction model",
        MODEL_NAMES,
        index=MODEL_NAMES.index(bundle["best_model"]),
        key="prediction_model",
    )
    with st.form("sentiment_prediction_form"):
        text = st.text_area(
            "Enter a tweet",
            placeholder="Type an Urdu-English, Roman Urdu, or English tweet...",
            max_chars=5_000,
        )
        submitted = st.form_submit_button("Analyze sentiment", type="primary")

    if submitted:
        normalized_text = text.strip()
        if not normalized_text:
            st.warning("Enter some text before requesting a prediction.")
            return
        vector = bundle["vectorizer"].transform([normalized_text])
        predicted_id = bundle["models"][model_name].predict(vector)[0]
        st.success(f"Predicted sentiment: **{sentiment_name(predicted_id, data['label_names'])}**")
        st.caption(f"Model: {model_name} · TF-IDF word unigrams and bigrams")


def main() -> None:
    st.set_page_config(
        page_title="Urdu-English Sentiment Analysis",
        page_icon="📊",
        layout="wide",
    )
    st.title("Urdu-English Sentiment Analysis")
    st.caption("Model evaluation dashboard · TF-IDF baseline classifiers")

    with st.sidebar:
        st.header("Dashboard")
        st.markdown(
            "**Task:** three-class sentiment classification  \n"
            "**Labels:** negative · neutral · positive  \n"
            "**Evaluation:** supplied held-out test split"
        )
        st.divider()
        if st.button("Clear cached models"):
            train_and_evaluate.clear()
            st.rerun()

    try:
        data = load_dataset()
        fingerprint = dataset_fingerprint()
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f"Could not load or validate the repository dataset: {exc}")
        st.stop()

    bundle = train_and_evaluate(fingerprint)
    overview_tab, diagnostics_tab, prediction_tab, data_tab = st.tabs(
        ["Overview", "Diagnostics", "Try a prediction", "Dataset"]
    )

    with overview_tab:
        render_overview(data, bundle)
    with diagnostics_tab:
        render_diagnostics(data, bundle)
    with prediction_tab:
        render_prediction(data, bundle)
    with data_tab:
        st.subheader("Dataset overview")
        language_counts = pd.concat(
            [
                data["x_train"]["lang"].value_counts().rename("Train"),
                data["x_test"]["lang"].value_counts().rename("Test"),
            ],
            axis=1,
        ).fillna(0).astype(int)
        st.markdown("#### Language metadata by split")
        st.bar_chart(language_counts)

        sentiment_counts = pd.DataFrame(
            {
                "Train": data["y_train"].value_counts().reindex(CLASS_IDS, fill_value=0),
                "Test": data["y_test"].value_counts().reindex(CLASS_IDS, fill_value=0),
            },
            index=[sentiment_name(class_id, data["label_names"]) for class_id in CLASS_IDS],
        )
        st.markdown("#### Sentiment distribution")
        st.bar_chart(sentiment_counts)
        st.caption(
            "The `lang` field is shown for dataset context only; it is not passed to the classifiers."
        )


if __name__ == "__main__":
    main()
