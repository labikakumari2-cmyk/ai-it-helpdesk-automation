"""Train and compare ticket-classification models.

Compares three classic text classifiers on the synthetic dataset, evaluates them
on (a) a held-out 20% split and (b) a small HAND-WRITTEN test set that uses
different phrasing from the templates (a more honest estimate), then saves the
deployable model (Logistic Regression - it gives probabilities, which the bot
uses as a confidence score) to models/classifier.joblib.

Usage:  python train.py
"""
import csv
import json
import os

import joblib
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "tickets.csv")
MODEL_DIR = os.path.join(BASE, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "classifier.joblib")

# Written by hand with wording that does not appear in the generator templates.
HAND_WRITTEN = [
    ("can't get online on my laptop since this morning", "network"),
    ("vpn keeps dropping every few minutes", "network"),
    ("the internet in our lab is crawling", "network"),
    ("unable to open the intranet portal, page just times out", "network"),
    ("i can't remember my password", "account_access"),
    ("locked out of my account after typing wrong password thrice", "account_access"),
    ("otp is not arriving for login", "account_access"),
    ("my login credentials are rejected by the portal", "account_access"),
    ("excel crashes whenever i open a large file", "software"),
    ("need matlab installed for my project work", "software"),
    ("the teams app won't launch after update", "software"),
    ("my software license has run out", "software"),
    ("laptop won't power on even when plugged in", "hardware"),
    ("the display on my monitor goes black randomly", "hardware"),
    ("keyboard stopped typing some letters", "hardware"),
    ("battery only lasts twenty minutes now", "hardware"),
    ("outlook is not sending my mails", "email"),
    ("my inbox is full and i cannot receive new messages", "email"),
    ("calendar meetings not showing on my phone", "email"),
    ("emails are not coming from outside the company", "email"),
    ("the printer on our floor is offline", "printer"),
    ("my print is stuck and nothing comes out", "printer"),
    ("printer gives blank pages", "printer"),
    ("paper keeps jamming in the printer", "printer"),
    ("got a weird email asking for my bank details", "security"),
    ("my pc shows a message that files are locked and demands money", "security"),
    ("antivirus says trojan found on my computer", "security"),
    ("i lost my company laptop on the train", "security"),
]


def load_data():
    texts, labels = [], []
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            labels.append(row["category"])
    return texts, labels


def make_pipe(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", clf),
    ])


def main(verbose=True):
    if not os.path.exists(DATA_PATH):
        import generate_data
        generate_data.main()

    texts, labels = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42)
    hand_X, hand_y = zip(*HAND_WRITTEN)
    hand_X = list(hand_X)

    candidates = {
        "TF-IDF + Logistic Regression": LogisticRegression(C=10, max_iter=1000),
        "TF-IDF + Linear SVM": LinearSVC(C=1.0),
        "TF-IDF + Naive Bayes": MultinomialNB(alpha=0.1),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results, report_lines = {}, []
    for name, clf in candidates.items():
        pipe = make_pipe(clone(clf)).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        cv = cross_val_score(make_pipe(clone(clf)), texts, labels, cv=skf, scoring="f1_macro")
        results[name] = {
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
            "cv_macro_f1_mean": round(float(cv.mean()), 4),
            "cv_macro_f1_std": round(float(cv.std()), 4),
            "hand_written_accuracy": round(accuracy_score(hand_y, pipe.predict(hand_X)), 4),
        }
        if name.endswith("Logistic Regression"):
            classes = sorted(set(labels))
            report_lines.append(f"== {name}: classification report (20% test split) ==")
            report_lines.append(classification_report(y_test, pred, digits=3))
            report_lines.append("Confusion matrix (rows=true, cols=predicted)")
            report_lines.append("classes: " + ", ".join(classes))
            for cls, row in zip(classes, confusion_matrix(y_test, pred, labels=classes)):
                report_lines.append(f"{cls:>15}: {[int(x) for x in row]}")
            wrong = [(t, y, p) for t, y, p in zip(hand_X, hand_y, pipe.predict(hand_X)) if y != p]
            report_lines.append("\nHand-written tickets misclassified: " + (str(len(wrong)) if wrong else "none"))
            for t, y, p in wrong:
                report_lines.append(f"  '{t}' true={y} predicted={p}")

    # Final deployable model: Logistic Regression fitted on ALL synthetic data.
    final = make_pipe(LogisticRegression(C=10, max_iter=1000)).fit(texts, labels)
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(MODEL_DIR, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    if verbose:
        print(f"{'Model':<32}{'Acc':>7}{'F1':>7}{'CV F1':>14}{'Hand-written':>14}")
        for name, r in results.items():
            cv = f"{r['cv_macro_f1_mean']:.3f}+-{r['cv_macro_f1_std']:.3f}"
            print(f"{name:<32}{r['test_accuracy']:>7.3f}{r['test_macro_f1']:>7.3f}{cv:>14}{r['hand_written_accuracy']:>14.3f}")
        print("\n" + "\n".join(report_lines))
        print(f"\nSaved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
