"""Text branch: TF-IDF (word + character n-grams) + multinomial logistic regression.

Why this model for PBL-I?
-------------------------
* Strong, fast, and fully interpretable baseline for short, domain-specific notes.
* Gives calibrated-ish probabilities for late fusion.
* Character n-grams absorb typos and abbreviations without a spell checker.
* A transformer (DistilBERT) is planned for PBL-II; the fusion code only needs
  a `predict_proba(texts) -> (n, 6)` interface, so swapping it in is trivial.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion

from .config import (
    CLASSES,
    MODELS,
    TEXT_C_GRID,
    TEXT_MAX_FEATURES_CHAR,
    TEXT_MAX_FEATURES_WORD,
    TEXT_META,
    TEXT_MODEL,
    TEXT_VECTORIZER,
)
from .utils import json_dump


def build_vectorizer() -> FeatureUnion:
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        min_df=1,
        max_features=TEXT_MAX_FEATURES_WORD,
        sublinear_tf=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w[\w'\-]+\b",
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        min_df=1,
        max_features=TEXT_MAX_FEATURES_CHAR,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    return FeatureUnion([("word", word), ("char", char)])


def fit_text_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    c_grid: Tuple[float, ...] = TEXT_C_GRID,
    save: bool = True,
    verbose: bool = True,
) -> Tuple[FeatureUnion, LogisticRegression, Dict]:
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(train_df["note_text"])
    X_val = vectorizer.transform(val_df["note_text"])
    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()

    trials: List[Dict] = []
    best = None
    for c in c_grid:
        clf = LogisticRegression(
            C=float(c),
            max_iter=4000,
            solver="lbfgs",
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)
        val_proba = clf.predict_proba(X_val)
        acc = float(accuracy_score(y_val, val_pred))
        f1 = float(f1_score(y_val, val_pred, average="macro"))
        nll = float(-np.log(np.clip(val_proba[np.arange(len(y_val)), y_val], 1e-12, 1.0)).mean())
        trials.append({"C": float(c), "val_accuracy": acc, "val_macro_f1": f1, "val_nll": nll})
        if verbose:
            print(f"  C={c:<5} val acc {acc:.4f}  macro-F1 {f1:.4f}  NLL {nll:.4f}")
        # Primary criterion: macro-F1; NLL breaks ties.
        key = (round(f1, 6), -round(nll, 6))
        if best is None or key > best[0]:
            best = (key, c, clf, acc, f1, nll)

    _, best_c, best_clf, acc, f1, nll = best
    meta = {
        "model": "tfidf_word_char + logistic_regression",
        "best_C": float(best_c),
        "val_accuracy": acc,
        "val_macro_f1": f1,
        "val_nll": nll,
        "trials": trials,
        "n_features": int(X_train.shape[1]),
        "classes": CLASSES,
    }
    if save:
        joblib.dump(vectorizer, TEXT_VECTORIZER)
        joblib.dump(best_clf, TEXT_MODEL)
        json_dump(meta, TEXT_META)
        _save_top_features(vectorizer, best_clf)
        if verbose:
            print(f"saved text model (C={best_c}) -> {TEXT_MODEL}")
    return vectorizer, best_clf, meta


def _save_top_features(vectorizer: FeatureUnion, clf: LogisticRegression, top_k: int = 12) -> None:
    names = vectorizer.get_feature_names_out()
    out = {}
    for i, cls in enumerate(CLASSES):
        coef = clf.coef_[i]
        idx = np.argsort(coef)[-top_k:][::-1]
        out[cls] = [{"feature": str(names[j]), "weight": round(float(coef[j]), 4)} for j in idx]
    json_dump(out, MODELS / "text_top_features.json")


def load_text_model(
    vectorizer_path: Path = TEXT_VECTORIZER,
    model_path: Path = TEXT_MODEL,
):
    return joblib.load(vectorizer_path), joblib.load(model_path)


def predict_proba(vectorizer: FeatureUnion, clf: LogisticRegression, texts) -> np.ndarray:
    X = vectorizer.transform(texts)
    return clf.predict_proba(X)


def text_matrix(vectorizer: FeatureUnion, texts, dense: bool = True):
    X = vectorizer.transform(texts)
    return X.toarray().astype(np.float32) if dense else X
