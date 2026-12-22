"""Training and controlled model-comparison pipeline for ReviewSense AI.

Reads the original Women's E-Commerce Clothing Reviews CSV without modifying it,
maps 1-5 star ratings into three sentiment classes (Negative / Neutral / Positive),
deduplicates normalized review text before splitting to prevent data leakage,
runs a controlled 5-fold stratified cross-validation comparison STRICTLY on the
training set using only TfidfVectorizer + MultinomialNB, selects the best
configuration by CV Macro F1, evaluates once on the untouched 20% holdout test
set, and saves the trained model and metrics artifacts.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "Womens Clothing E-Commerce Reviews.csv"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "sentiment_classifier.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CLASS_LABELS = ["Negative", "Neutral", "Positive"]
RATING_MAP = {
    1: "Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Positive",
}

# Controlled hyperparameter grid (TfidfVectorizer + MultinomialNB only).
MAX_FEATURES_GRID: list[int | None] = [None, 10000, 20000]
ALPHA_GRID: list[float] = [0.1, 0.2, 0.5, 1.0]
FIT_PRIOR_GRID: list[bool] = [True, False]

BASELINE_CONFIG = {
    "max_features": None,
    "alpha": 1.0,
    "fit_prior": True,
}


def compute_sha256(file_path: Path) -> str:
    """Return the SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(series: pd.Series) -> pd.Series:
    """Normalize text via strip + lowercase for duplicate/overlap checks."""
    return series.astype(str).str.strip().str.lower()


def count_distribution(series: pd.Series, order: list[str] | None = None) -> dict:
    """Return ordered value counts and percentages for a categorical Series."""
    counts = series.value_counts()
    total = int(len(series))
    keys = order if order is not None else sorted(counts.index.tolist())
    distribution = {}
    for key in keys:
        count = int(counts.get(key, 0))
        distribution[str(key)] = {
            "count": count,
            "percent": round((count / total) * 100, 2) if total else 0.0,
        }
    return distribution


def load_and_prepare_dataset(dataset_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load the raw CSV, validate labels, drop missing/duplicate text, and return stats."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    original_rows = int(len(df))

    required_cols = {"Review Text", "Rating"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    # Coerce Rating safely before casting to int so missing/invalid values cannot crash.
    rating_numeric = pd.to_numeric(df["Rating"], errors="coerce")
    valid_rating_mask = rating_numeric.notna() & rating_numeric.isin([1, 2, 3, 4, 5])
    invalid_original_ratings = int((~valid_rating_mask).sum())
    rating_dist_original = count_distribution(
        rating_numeric.loc[valid_rating_mask].astype(int), order=[1, 2, 3, 4, 5]
    )

    valid_text_mask = (
        df["Review Text"].notna() & df["Review Text"].astype(str).str.strip().ne("")
    )
    dropped_missing_or_empty = int((~valid_text_mask).sum())
    df_clean = df.loc[valid_text_mask, ["Review Text"]].copy()
    df_clean["Rating"] = rating_numeric.loc[valid_text_mask]

    df_clean["Sentiment"] = df_clean["Rating"].map(RATING_MAP)
    unmapped_mask = df_clean["Sentiment"].isna()
    dropped_unmapped_rating = int(unmapped_mask.sum())
    if dropped_unmapped_rating > 0:
        df_clean = df_clean.loc[~unmapped_mask].copy()
    df_clean["Rating"] = df_clean["Rating"].astype(int)

    df_clean["normalized_text"] = normalize_text(df_clean["Review Text"])

    label_counts_per_text = df_clean.groupby("normalized_text")["Sentiment"].nunique()
    conflicting_texts = int((label_counts_per_text > 1).sum())
    if conflicting_texts > 0:
        raise ValueError(
            f"Found {conflicting_texts} normalized review texts with conflicting sentiment labels."
        )

    before_dedup = int(len(df_clean))
    df_clean = df_clean.drop_duplicates(subset=["normalized_text"], keep="first").copy()
    dropped_duplicates = before_dedup - int(len(df_clean))

    present_classes = set(df_clean["Sentiment"].unique())
    missing_classes = set(CLASS_LABELS) - present_classes
    if missing_classes:
        raise ValueError(
            f"Missing expected sentiment classes after cleaning: {sorted(missing_classes)}"
        )

    stats = {
        "original_rows": original_rows,
        "invalid_or_missing_original_ratings": invalid_original_ratings,
        "dropped_missing_or_empty": dropped_missing_or_empty,
        "dropped_unmapped_rating": dropped_unmapped_rating,
        "conflicting_normalized_texts": conflicting_texts,
        "dropped_duplicate_normalized_texts": dropped_duplicates,
        "total_rows_removed": original_rows - int(len(df_clean)),
        "cleaned_rows": int(len(df_clean)),
        "rating_distribution_original": rating_dist_original,
        "rating_distribution_cleaned": count_distribution(
            df_clean["Rating"].astype(int), order=[1, 2, 3, 4, 5]
        ),
        "class_distribution_cleaned": count_distribution(
            df_clean["Sentiment"], order=CLASS_LABELS
        ),
    }
    return df_clean, stats


def build_pipeline(
    max_features: int | None = None,
    alpha: float = 1.0,
    fit_prior: bool = True,
) -> Pipeline:
    """Create a TF-IDF + Multinomial Naive Bayes pipeline with given hyperparameters."""
    # stop_words=None preserves negation words (e.g., 'not good', 'never').
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=max_features,
                ),
            ),
            (
                "classifier",
                MultinomialNB(alpha=alpha, fit_prior=fit_prior),
            ),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_pred) -> dict:
    """Compute honest multi-class evaluation metrics, confusion matrix, and pred counts."""
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)

    per_class = {}
    predicted_counts = {}
    total_preds = int(len(y_pred))
    pred_series = pd.Series(y_pred)
    pred_vc = pred_series.value_counts()

    for idx, label in enumerate(CLASS_LABELS):
        per_class[label] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1_score": round(float(per_f1[idx]), 4),
            "support": int(per_support[idx]),
        }
        p_count = int(pred_vc.get(label, 0))
        predicted_counts[label] = {
            "count": p_count,
            "percent": round((p_count / total_preds) * 100, 2) if total_preds else 0.0,
        }

    return {
        "metrics": {
            "accuracy": round(accuracy, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(weighted_p), 4),
            "weighted_recall": round(float(weighted_r), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "per_class": per_class,
        },
        "confusion_matrix": {
            "labels": CLASS_LABELS,
            "matrix": cm.astype(int).tolist(),
        },
        "predicted_class_counts": predicted_counts,
        "predicts_all_three_classes": all(
            predicted_counts[label]["count"] > 0 for label in CLASS_LABELS
        ),
    }


def run_training_cv_comparison(
    X_train: pd.Series, y_train: pd.Series
) -> tuple[list[dict], dict, dict]:
    """Compare all controlled configurations strictly via StratifiedKFold on X_train."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "macro_precision": make_scorer(
            precision_score, labels=CLASS_LABELS, average="macro", zero_division=0
        ),
        "macro_recall": make_scorer(
            recall_score, labels=CLASS_LABELS, average="macro", zero_division=0
        ),
        "macro_f1": make_scorer(
            f1_score, labels=CLASS_LABELS, average="macro", zero_division=0
        ),
        "weighted_f1": make_scorer(
            f1_score, labels=CLASS_LABELS, average="weighted", zero_division=0
        ),
    }

    configs = list(itertools.product(MAX_FEATURES_GRID, ALPHA_GRID, FIT_PRIOR_GRID))
    results: list[dict] = []

    print(
        f"\nRunning {len(configs)} configurations with {CV_FOLDS}-fold stratified CV "
        f"on training set ({len(X_train)} rows)..."
    )

    for idx, (max_features, alpha, fit_prior) in enumerate(configs, start=1):
        is_baseline = (
            max_features == BASELINE_CONFIG["max_features"]
            and alpha == BASELINE_CONFIG["alpha"]
            and fit_prior == BASELINE_CONFIG["fit_prior"]
        )
        pipe = build_pipeline(
            max_features=max_features,
            alpha=alpha,
            fit_prior=fit_prior,
        )
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        entry = {
            "params": {
                "max_features": max_features,
                "alpha": alpha,
                "fit_prior": fit_prior,
            },
            "is_baseline": is_baseline,
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_macro_precision_mean": round(
                float(scores["test_macro_precision"].mean()), 4
            ),
            "cv_macro_recall_mean": round(float(scores["test_macro_recall"].mean()), 4),
            "cv_macro_f1_mean": round(float(scores["test_macro_f1"].mean()), 4),
            "cv_macro_f1_std": round(float(scores["test_macro_f1"].std()), 4),
            "cv_weighted_f1_mean": round(float(scores["test_weighted_f1"].mean()), 4),
        }
        results.append(entry)
        tag = " [baseline]" if is_baseline else ""
        print(
            f"  [{idx:2d}/{len(configs)}] max_features={str(max_features):>5s} "
            f"alpha={alpha:<3.1f} fit_prior={str(fit_prior):<5s} | "
            f"CV Macro F1={entry['cv_macro_f1_mean']:.4f} (+/-{entry['cv_macro_f1_std']:.4f})  "
            f"Acc={entry['cv_accuracy_mean']:.4f}{tag}"
        )

    # Sort descending by CV Macro F1 (primary criterion), then CV Weighted F1, then Accuracy.
    results_sorted = sorted(
        results,
        key=lambda r: (
            r["cv_macro_f1_mean"],
            r["cv_weighted_f1_mean"],
            r["cv_accuracy_mean"],
        ),
        reverse=True,
    )
    baseline_cv = next(r for r in results if r["is_baseline"])
    best_cv = results_sorted[0]
    return results_sorted, baseline_cv, best_cv


def pick_sample_reviews(test_df: pd.DataFrame) -> dict[str, dict]:
    """Select one genuine, concise review per class from the holdout test set."""
    samples: dict[str, dict] = {}
    for label in CLASS_LABELS:
        subset = test_df.loc[test_df["Sentiment"] == label].copy()
        subset["char_len"] = subset["Review Text"].astype(str).str.len()
        readable = subset.loc[(subset["char_len"] >= 120) & (subset["char_len"] <= 260)]
        chosen = (
            readable.iloc[0]
            if not readable.empty
            else subset.sort_values("char_len").iloc[0]
        )
        samples[label] = {
            "review_text": str(chosen["Review Text"]).strip(),
            "rating": int(chosen["Rating"]),
            "actual_sentiment": str(chosen["Sentiment"]),
            "source_split": "test",
        }
    return samples


def train_and_compare() -> None:
    """Run controlled CV comparison on train set, then evaluate once on holdout test set."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and preparing dataset...")
    dataset_sha256 = compute_sha256(DATASET_PATH)
    df_clean, dataset_stats = load_and_prepare_dataset(DATASET_PATH)

    # Exact same stratified 80/20 split with random_state=42.
    train_df, test_df = train_test_split(
        df_clean,
        test_size=TEST_SIZE,
        stratify=df_clean["Sentiment"],
        random_state=RANDOM_STATE,
    )

    overlap = set(train_df["normalized_text"]).intersection(
        set(test_df["normalized_text"])
    )
    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} overlapping normalized texts."
        )

    dataset_stats["train_size"] = int(len(train_df))
    dataset_stats["test_size"] = int(len(test_df))
    dataset_stats["train_test_overlap_count"] = int(len(overlap))
    dataset_stats["class_distribution_train"] = count_distribution(
        train_df["Sentiment"], order=CLASS_LABELS
    )
    dataset_stats["class_distribution_test"] = count_distribution(
        test_df["Sentiment"], order=CLASS_LABELS
    )

    X_train = train_df["Review Text"].astype(str)
    y_train = train_df["Sentiment"]
    X_test = test_df["Review Text"].astype(str)
    y_test = test_df["Sentiment"]

    # Step 1: Select model strictly via CV on training data (test set untouched).
    cv_results_sorted, baseline_cv, best_cv = run_training_cv_comparison(
        X_train, y_train
    )

    macro_f1_cv_gain = round(
        best_cv["cv_macro_f1_mean"] - baseline_cv["cv_macro_f1_mean"], 4
    )
    # Require a meaningful gain (> 0.01 Macro F1) over baseline; otherwise retain baseline.
    improved_over_baseline = macro_f1_cv_gain > 0.01
    selected_cv = best_cv if improved_over_baseline else baseline_cv
    selected_params = selected_cv["params"]

    print("\n=== CV Selection Result (training set only) ===")
    print(
        f"Baseline CV Macro F1: {baseline_cv['cv_macro_f1_mean']:.4f} "
        f"(params={baseline_cv['params']})"
    )
    print(
        f"Best CV Macro F1:     {best_cv['cv_macro_f1_mean']:.4f} "
        f"(params={best_cv['params']})"
    )
    print(f"CV Macro F1 delta:    {macro_f1_cv_gain:+.4f}")
    print(f"Retained config:      {selected_params}")

    # Step 2: Fit baseline and selected configuration on full training set,
    # then evaluate ONCE on the untouched holdout test set.
    baseline_pipe = build_pipeline(**BASELINE_CONFIG)
    baseline_pipe.fit(X_train, y_train)
    baseline_eval = evaluate_predictions(y_test, baseline_pipe.predict(X_test))

    if improved_over_baseline:
        selected_pipe = build_pipeline(**selected_params)
        selected_pipe.fit(X_train, y_train)
        selected_eval = evaluate_predictions(y_test, selected_pipe.predict(X_test))
    else:
        selected_pipe = baseline_pipe
        selected_eval = baseline_eval

    vocab_size = int(len(selected_pipe.named_steps["tfidf"].vocabulary_))
    model_classes = [str(c) for c in selected_pipe.named_steps["classifier"].classes_]

    # Save selected model artifact.
    joblib.dump(selected_pipe, MODEL_PATH)

    sample_reviews = pick_sample_reviews(test_df)

    metrics_payload = {
        "project": "ReviewSense AI – Customer Review Sentiment Analyzer",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "Step 2b: Controlled Model Comparison",
        "dataset": {
            "file_name": DATASET_PATH.name,
            "sha256": dataset_sha256,
            "source_note": (
                "Women's E-Commerce Clothing Reviews (rating-derived sentiment; "
                "not independently annotated)."
            ),
            "input_column": "Review Text",
            "rating_mapping": {
                "1-2": "Negative",
                "3": "Neutral",
                "4-5": "Positive",
            },
        },
        "split": {
            "method": "stratified train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_test_overlap_count": int(len(overlap)),
        },
        "model": {
            "pipeline_steps": ["TfidfVectorizer", "MultinomialNB"],
            "tfidf_params": {
                "lowercase": True,
                "ngram_range": [1, 2],
                "min_df": 2,
                "stop_words": None,
                "max_features": selected_params["max_features"],
            },
            "classifier_params": {
                "alpha": selected_params["alpha"],
                "fit_prior": selected_params["fit_prior"],
            },
            "selected_hyperparameters": selected_params,
            "selected_over_baseline": improved_over_baseline,
            "vocabulary_size": vocab_size,
            "sklearn_classes_order": model_classes,
            "model_file": MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
        },
        "library_versions": {
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "class_labels": CLASS_LABELS,
        "dataset_stats": dataset_stats,
        "model_comparison": {
            "selection_split": "training set only",
            "cv_method": f"StratifiedKFold(n_splits={CV_FOLDS}, shuffle=True, random_state={RANDOM_STATE})",
            "selection_criterion": "mean CV macro F1 (tie-break: weighted F1, accuracy)",
            "search_grid": {
                "max_features": MAX_FEATURES_GRID,
                "alpha": ALPHA_GRID,
                "fit_prior": FIT_PRIOR_GRID,
            },
            "total_configurations_evaluated": len(cv_results_sorted),
            "baseline_cv": baseline_cv,
            "best_cv": best_cv,
            "cv_macro_f1_gain_over_baseline": macro_f1_cv_gain,
            "baseline_test_evaluation": baseline_eval,
            "cv_results_ranked_by_macro_f1": cv_results_sorted,
        },
        "metrics": selected_eval["metrics"],
        "confusion_matrix": selected_eval["confusion_matrix"],
        "predicted_class_counts": selected_eval["predicted_class_counts"],
        "predicts_all_three_classes": selected_eval["predicts_all_three_classes"],
        "sample_reviews": sample_reviews,
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n=== Top 5 Configurations (by CV Macro F1 on train set) ===")
    for rank, r in enumerate(cv_results_sorted[:5], start=1):
        p = r["params"]
        print(
            f"  #{rank}: max_features={str(p['max_features']):>5s}, "
            f"alpha={p['alpha']}, fit_prior={p['fit_prior']} | "
            f"CV Macro F1={r['cv_macro_f1_mean']:.4f}, "
            f"CV Acc={r['cv_accuracy_mean']:.4f}, "
            f"CV Weighted F1={r['cv_weighted_f1_mean']:.4f}"
        )

    print("\n=== Final Holdout Test Set: Baseline vs Selected ===")
    bm = baseline_eval["metrics"]
    sm = selected_eval["metrics"]
    for key in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]:
        print(f"  {key:20s}: baseline={bm[key]:.4f}  selected={sm[key]:.4f}  delta={sm[key]-bm[key]:+.4f}")

    print("\n=== Selected Model Per-Class Metrics (Test Set) ===")
    for label in CLASS_LABELS:
        m = sm["per_class"][label]
        print(
            f"  {label:8s} | P={m['precision']:.4f}  R={m['recall']:.4f}  "
            f"F1={m['f1_score']:.4f}  Support={m['support']}"
        )

    print("\n=== Selected Model Confusion Matrix (rows=actual, cols=predicted) ===")
    print(f"Order: {CLASS_LABELS}")
    for label, row in zip(CLASS_LABELS, selected_eval["confusion_matrix"]["matrix"]):
        print(f"  {label:8s}: {row}")

    print("\n=== Predicted Class Counts (Test Set) ===")
    for label in CLASS_LABELS:
        pc = selected_eval["predicted_class_counts"][label]
        ac = dataset_stats["class_distribution_test"][label]
        print(
            f"  {label:8s}: predicted={pc['count']:4d} ({pc['percent']:5.2f}%)  "
            f"| actual={ac['count']:4d} ({ac['percent']:5.2f}%)"
        )
    print(
        f"Predicts all three classes: {selected_eval['predicts_all_three_classes']}"
    )
    print(f"Selected vocabulary size:   {vocab_size}")
    print(f"\nSaved model:   {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    train_and_compare()
