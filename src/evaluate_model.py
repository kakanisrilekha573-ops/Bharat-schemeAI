"""Evaluate the Government Scheme Chatbot's intent-classification model.

Run from the project root with:
    python src/evaluate_model.py

The TF-IDF vectorizer is fitted inside each cross-validation fold through a
scikit-learn Pipeline, preventing information from validation folds leaking
into training folds.
"""

import sys
from pathlib import Path

# Allow running directly via `python src/evaluate_model.py` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from src.nlp_engine import GovtSchemeNLPEngine


def run_evaluation():
    """Train and evaluate the intent classifier using hold-out and CV metrics."""
    print("=" * 65)
    print("  GOVERNMENT SCHEMES NLP CHATBOT - MODEL EVALUATION REPORT")
    print("=" * 65)

    engine = GovtSchemeNLPEngine("data/schemes_dataset.json")
    X_texts, y_labels = engine._build_training_corpus()
    class_counts = {label: y_labels.count(label) for label in set(y_labels)}

    print(f"\nTotal Labeled Samples : {len(X_texts)}")
    print(f"Total Intent Classes  : {len(class_counts)}")
    print(f"Total Covered Schemes : {len(engine.schemes)}")

    # Keep the original 80/20 stratified hold-out evaluation.
    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        X_texts,
        y_labels,
        test_size=0.20,
        random_state=42,
        stratify=y_labels,
    )

    # Fit TF-IDF only on training data; the test set remains unseen.
    holdout_model = Pipeline(
        [
            ("tfidf", engine.intent_vectorizer),
            ("classifier", engine.intent_classifier),
        ]
    )
    holdout_model.fit(X_train_txt, y_train)
    y_pred = holdout_model.predict(X_test_txt)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print("\n--- Hold-Out Test Set Metrics (80% Train / 20% Test) ---")
    print(f"Accuracy          : {acc * 100:.2f}%")
    print(f"Macro Precision   : {prec * 100:.2f}%")
    print(f"Macro Recall      : {rec * 100:.2f}%")
    print(f"Macro F1-Score    : {f1 * 100:.2f}%")

    # Use the same complete text-to-classification pipeline in every fold.
    # This prevents TF-IDF vocabulary/IDF values from seeing validation data.
    min_class_samples = min(class_counts.values())
    n_splits = min(5, min_class_samples)

    print("\n--- Stratified Cross-Validation ---")
    if n_splits < 2:
        print(
            "Cross-validation skipped: every intent class needs at least "
            "2 labeled samples."
        )
    else:
        cv_model = Pipeline(
            [
                ("tfidf", TfidfVectorizer(**engine.intent_vectorizer.get_params(deep=False))),
                ("classifier", engine.intent_classifier),
            ]
        )
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            cv_model,
            X_texts,
            y_labels,
            cv=skf,
            scoring="f1_macro",
            error_score="raise",
        )
        print(f"Number of Folds    : {n_splits}")
        print(f"Fold F1-Scores     : {[round(float(s) * 100, 2) for s in cv_scores]}")
        print(
            f"Mean CV F1-Score   : {np.mean(cv_scores) * 100:.2f}% "
            f"(+/- {np.std(cv_scores) * 100:.2f}%)"
        )

    print("\n--- Detailed Classification Report ---")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("--- Confusion Matrix ---")
    labels_sorted = sorted(set(y_labels))
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    print("Classes:", labels_sorted)
    print(cm)


if __name__ == "__main__":
    run_evaluation()
