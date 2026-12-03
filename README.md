# Urdu-English Code-Switching Sentiment Analysis

This repository contains a reproducible **three-class sentiment classification baseline** for Urdu-English code-switched social media text. The notebook reads the supplied train/test TSV files, trains TF-IDF text classifiers, and reports evaluation results on the provided test split.

> **Scope:** The model predicts sentiment (negative, neutral, or positive). The `lang` column is included for dataset description but is not used as a model feature. This notebook does not train a word-level Urdu/English language identifier or a transformer model.

## Repository contents

| File | Description |
| --- | --- |
| `language_model.ipynb` | Data checks, model training, comparison, and test-set results |
| `app.py` | Streamlit dashboard for metrics, diagnostics, data exploration, and interactive predictions |
| `requirements.txt` | Python dependencies for the notebook and dashboard |
| `X_train.tsv`, `X_test.tsv` | Tweets and their language metadata |
| `y_train.tsv`, `y_test.tsv` | Sentiment class IDs aligned row-by-row with the tweet files |
| `label_text.tsv` | Sentiment names in class-ID order: negative, neutral, positive |

The provided split contains 16,588 training examples and 4,147 test examples. The notebook checks row alignment before training and uses the class mapping `0 = negative`, `1 = neutral`, `2 = positive`.

## Setup

Use Python 3.9 or later. From the repository root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Streamlit dashboard

Start the app from the repository root:

```bash
python -m streamlit run app.py
```

The dashboard trains and evaluates the three baselines on the supplied split, then presents:

- Dataset size, sentiment and language distributions, and a model-metrics comparison chart.
- Per-class precision, recall, F1, and an interactive model selector for the confusion-matrix view.
- A CSV download of held-out test predictions from all three models.
- An interactive text form for trying a sentiment prediction with any of the trained baselines.

The first launch trains each model; subsequent Streamlit reruns reuse the cached models. The cache key includes the dataset file metadata. Use **Clear cached models** in the sidebar to force retraining.

## Run the notebook

To explore the analysis in Jupyter:

```bash
python -m jupyter notebook language_model.ipynb
```

Run all cells from top to bottom. The notebook locates the TSV files in the repository root, fits TF-IDF on the training text only, and evaluates on the supplied test set. It uses word-level unigrams and bigrams (`max_features=25,000`, sublinear term frequency) and compares Multinomial Naive Bayes, Logistic Regression, and Linear SVM.

## Test-set results

Results from the current notebook run:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 0.6911 | 0.7175 | 0.6205 | 0.6447 |
| Logistic Regression | **0.6971** | **0.7191** | 0.6247 | 0.6479 |
| Linear SVM | 0.6954 | 0.6964 | **0.6365** | **0.6550** |

Logistic Regression has the highest accuracy in this run, while Linear SVM has the highest macro F1. Macro F1 weights each sentiment class equally and is useful here because the test set has fewer neutral examples than negative or positive examples. The notebook prints per-class precision, recall, F1, a confusion matrix, and sample predictions so these results can be inspected beyond accuracy alone.

These are baseline results on the provided split, not a claim of state-of-the-art performance. Re-running with different library versions may cause small differences.

## Notes

- The dataset and its labels are provided as repository files; confirm their license and attribution requirements before redistribution.
- The notebook and dashboard do not download additional datasets or save a trained model artifact.
- Treat predictions as experimental: sentiment in code-switched text can be ambiguous, and performance—especially for the neutral class—needs further evaluation.
- The dashboard is a local research/demo app, not a production deployment. Before enterprise use, add authentication and authorization, privacy controls for submitted text, deployment and monitoring practices, and a model/version governance process appropriate to the data.
