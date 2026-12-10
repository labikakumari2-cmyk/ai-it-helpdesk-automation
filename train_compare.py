"""Compare ticket classifiers and produce report-ready evidence.

Models compared
  1. TF-IDF + Logistic Regression
  2. TF-IDF + Linear SVM (probability-calibrated)
  3. TF-IDF + Naive Bayes
  4. Sentence-Embeddings + Logistic Regression   (only if sentence-transformers is installed)

Outputs (folder results/)
  model_comparison.csv / .md      accuracy, macro-F1, CV F1, hand-written accuracy, timings
  confusion_matrix_<model>.png    confusion matrix of the best model
  threshold_experiment.csv / .png confidence threshold vs coverage / accuracy / escalation rate

Usage
  python train_compare.py                       # compare everything, do not touch the deployed model
  python train_compare.py --save best           # also deploy the best model (models/classifier.joblib)
  python train_compare.py --save tfidf_lr       # deploy a specific model
  python train_compare.py --data data/tickets.csv --hand-test data/hand_test.csv
"""
import argparse
import csv
import os
import time

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

import embedder  # noqa: E402
from train import HAND_WRITTEN  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_csv(path):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["text"].strip():
                texts.append(row["text"].strip())
                labels.append(row["category"].strip())
    return texts, labels


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)


def build_models(use_embeddings):
    models = {
        "tfidf_lr": lambda: Pipeline([("v", tfidf()), ("c", LogisticRegression(C=10, max_iter=2000))]),
        "tfidf_svm": lambda: Pipeline([("v", tfidf()), ("c", CalibratedClassifierCV(LinearSVC(C=1.0), cv=3))]),
        "tfidf_nb": lambda: Pipeline([("v", tfidf()), ("c", MultinomialNB(alpha=0.1))]),
    }
    if use_embeddings:
        models["embed_lr"] = lambda: Pipeline([
            ("v", embedder.EmbeddingVectorizer()), ("c", LogisticRegression(C=10, max_iter=2000))])
    return models


def threshold_table(proba, classes, y_true):
    """For each confidence threshold: how many tickets the bot answers itself and how often it is right."""
    y_true = np.asarray(y_true)
    pred = np.asarray(classes)[proba.argmax(1)]
    conf = proba.max(1)
    rows = []
    for t in THRESHOLDS:
        auto = conf >= t
        coverage = float(auto.mean())
        acc = float((pred[auto] == y_true[auto]).mean()) if auto.any() else float("nan")
        rows.append({"threshold": t, "auto_answered_pct": round(100 * coverage, 1),
                     "escalated_pct": round(100 * (1 - coverage), 1),
                     "accuracy_of_auto_answers_pct": round(100 * acc, 1) if auto.any() else ""})
    return rows


def plot_confusion(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_thresholds(series, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, rows in series.items():
        xs = [r["threshold"] for r in rows]
        axes[0].plot(xs, [r["escalated_pct"] for r in rows], marker="o", label=name)
        axes[1].plot(xs, [r["accuracy_of_auto_answers_pct"] or np.nan for r in rows], marker="o", label=name)
    axes[0].set(xlabel="Confidence threshold", ylabel="% escalated to human", title="Escalation rate")
    axes[1].set(xlabel="Confidence threshold", ylabel="% of auto-answers that are correct", title="Accuracy of auto-answers")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE, "data", "tickets.csv"))
    ap.add_argument("--hand-test", default=None, help="optional CSV (text,category) of your own realistic test tickets")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(BASE, "results"))
    ap.add_argument("--save", default=None, help="'best' or a model key to deploy as models/classifier.joblib")
    ap.add_argument("--no-embeddings", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    texts, labels = load_csv(args.data)
    classes = sorted(set(labels))
    print(f"Loaded {len(texts)} tickets, {len(classes)} categories: {classes}")

    if args.hand_test:
        hx, hy = load_csv(args.hand_test)
    else:
        hx, hy = [t for t, _ in HAND_WRITTEN], [c for _, c in HAND_WRITTEN]
    if not set(hy) <= set(classes):           # hand-written set only valid for the same categories
        print("Note: hand-written test set uses categories not in your data -> skipped.")
        hx, hy = [], []

    use_emb = embedder.embeddings_available() and not args.no_embeddings
    if not use_emb:
        print("Note: sentence-transformers not installed -> skipping the embedding model. "
              "Install it with: pip install sentence-transformers")
    models = build_models(use_emb)

    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.2, stratify=labels, random_state=42)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)

    results, probas = {}, {}
    for key, make in models.items():
        print(f"\n--- {key} ---")
        t0 = time.time()
        model = make().fit(X_tr, y_tr)
        train_s = time.time() - t0
        t0 = time.time()
        pred = model.predict(X_te)
        infer_ms = 1000 * (time.time() - t0) / len(X_te)
        cv = cross_val_score(make(), texts, labels, cv=skf, scoring="f1_macro")
        row = {
            "model": key,
            "test_accuracy": round(accuracy_score(y_te, pred), 4),
            "test_macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
            "cv_macro_f1": round(float(cv.mean()), 4),
            "cv_std": round(float(cv.std()), 4),
            "hand_written_accuracy": round(accuracy_score(hy, model.predict(hx)), 4) if hx else "",
            "train_seconds": round(train_s, 2),
            "ms_per_ticket": round(infer_ms, 2),
        }
        results[key] = row
        probas[key] = {"test": model.predict_proba(X_te), "hand": model.predict_proba(hx) if hx else None,
                       "classes": list(model.classes_), "pred": pred}
        print(row)

    # ---------- pick best: hand-written accuracy (realistic) if available, else CV F1
    score = (lambda r: (r["hand_written_accuracy"], r["cv_macro_f1"])) if hx else (lambda r: (r["cv_macro_f1"], 0))
    best = max(results, key=lambda k: score(results[k]))
    print(f"\nBest model: {best}")

    # ---------- comparison table
    cols = list(next(iter(results.values())).keys())
    with open(os.path.join(args.out, "model_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(results.values())
    with open(os.path.join(args.out, "model_comparison.md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in results.values():
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")

    # ---------- confusion matrix of best model
    cm = confusion_matrix(y_te, probas[best]["pred"], labels=classes)
    plot_confusion(cm, classes, f"Confusion matrix - {best} (20% test split)",
                   os.path.join(args.out, f"confusion_matrix_{best}.png"))

    # ---------- threshold experiment for best model
    series, all_rows = {}, []
    for label, key in (("test split", "test"), ("hand-written", "hand")):
        P = probas[best][key]
        if P is None:
            continue
        rows = threshold_table(P, probas[best]["classes"], y_te if key == "test" else hy)
        series[f"{best} / {label}"] = rows
        all_rows += [{"model": best, "dataset": label, **r} for r in rows]
    with open(os.path.join(args.out, "threshold_experiment.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    plot_thresholds(series, os.path.join(args.out, "threshold_experiment.png"))

    # ---------- optionally deploy
    if args.save:
        key = best if args.save == "best" else args.save
        if key not in models:
            raise SystemExit(f"Unknown model '{key}'. Choose from: {list(models)}")
        final = clone(models[key]()).fit(texts, labels)
        os.makedirs(os.path.join(BASE, "models"), exist_ok=True)
        joblib.dump(final, os.path.join(BASE, "models", "classifier.joblib"))
        print(f"Deployed '{key}' -> models/classifier.joblib  (restart app.py to use it)")
    else:
        print("Deployed model unchanged. Use --save best to deploy the winner.")

    print(f"\nReport files written to: {args.out}")


if __name__ == "__main__":
    main()
