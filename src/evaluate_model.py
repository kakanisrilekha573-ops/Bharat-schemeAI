import sys
from pathlib import Path

# Allow running directly via `python src/evaluate_model.py`
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from src.nlp_engine import GovtSchemeNLPEngine


def run_evaluation():
    print("=" * 65)
    print("  GOVERNMENT SCHEMES NLP CHATBOT - MODEL EVALUATION REPORT")
    print("=" * 65)

    engine = GovtSchemeNLPEngine("data/schemes_dataset.json")
    X_texts, y_labels = engine._build_training_corpus()

    print(f"\nTotal Labeled Samples : {len(X_texts)}")
    print(f"Total Intent Classes  : {len(set(y_labels))}")
    print(f"Total Covered Schemes : {len(engine.schemes)}")

    # 80/20 Stratified Train-Test Split
    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        X_texts, y_labels, test_size=0.20, random_state=42, stratify=y_labels
    )

    X_train_vec = engine.intent_vectorizer.fit_transform(X_train_txt)
    X_test_vec = engine.intent_vectorizer.transform(X_test_txt)

    engine.intent_classifier.fit(X_train_vec, y_train)
    y_pred = engine.intent_classifier.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print("\n--- Hold-Out Test Set Metrics (80% Train / 20% Test) ---")
    print(f"Accuracy          : {acc * 100:.2f}%")
    print(f"Macro Precision   : {prec * 100:.2f}%")
    print(f"Macro Recall      : {rec * 100:.2f}%")
    print(f"Macro F1-Score    : {f1 * 100:.2f}%")

    # 5-Fold Stratified Cross-Validation
    X_all_vec = engine.intent_vectorizer.fit_transform(X_texts)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(engine.intent_classifier, X_all_vec, y_labels, cv=skf, scoring="f1_macro")

    print("\n--- 5-Fold Stratified Cross-Validation ---")
    print(f"Fold F1-Scores    : {[round(float(s) * 100, 2) for s in cv_scores]}")
    print(f"Mean CV F1-Score  : {np.mean(cv_scores) * 100:.2f}% (+/- {np.std(cv_scores) * 100:.2f}%)")

    print("\n--- Detailed Classification Report ---")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("--- Confusion Matrix ---")
    labels_sorted = sorted(list(set(y_labels)))
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    print("Classes:", labels_sorted)
    print(cm)


if __name__ == "__main__":
    run_evaluation()