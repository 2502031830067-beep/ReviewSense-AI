"""ReviewSense AI – Customer Review Sentiment Analyzer.

Streamlit web application that loads the pre-trained TF-IDF + Multinomial Naive
Bayes pipeline and evaluation artifacts from disk to classify customer reviews
into Positive, Neutral, or Negative sentiment.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# Use a non-interactive backend so charts render safely on Streamlit worker threads.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "model" / "sentiment_classifier.joblib"
METRICS_PATH = PROJECT_ROOT / "model" / "metrics.json"

REQUIRED_METRICS_KEYS = {
    "class_labels",
    "dataset_stats",
    "metrics",
    "confusion_matrix",
    "model",
}

CLASS_ORDER = ["Negative", "Neutral", "Positive"]


def _require_keys(mapping: Any, required: set[str], section: str) -> None:
    """Validate that mapping is a dict containing all required keys."""
    if not isinstance(mapping, dict):
        raise ValueError(f"metrics.json section '{section}' must be a JSON object.")
    missing = sorted(required - set(mapping.keys()))
    if missing:
        raise ValueError(
            f"metrics.json section '{section}' is missing required keys: {missing}"
        )


def validate_metrics_schema(data: Any) -> dict[str, Any]:
    """Validate top-level and nested structure of metrics.json before rendering."""
    _require_keys(data, REQUIRED_METRICS_KEYS, "root")

    if not isinstance(data["class_labels"], list) or not data["class_labels"]:
        raise ValueError("metrics.json 'class_labels' must be a non-empty list.")

    dataset_stats = data["dataset_stats"]
    _require_keys(
        dataset_stats,
        {
            "original_rows",
            "cleaned_rows",
            "train_size",
            "test_size",
            "train_test_overlap_count",
            "total_rows_removed",
            "dropped_missing_or_empty",
            "dropped_duplicate_normalized_texts",
            "class_distribution_cleaned",
        },
        "dataset_stats",
    )
    class_dist = dataset_stats["class_distribution_cleaned"]
    if not isinstance(class_dist, dict):
        raise ValueError(
            "metrics.json 'dataset_stats.class_distribution_cleaned' must be an object."
        )
    for label, entry in class_dist.items():
        _require_keys(
            entry,
            {"count", "percent"},
            f"dataset_stats.class_distribution_cleaned.{label}",
        )

    metrics = data["metrics"]
    _require_keys(
        metrics,
        {
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
            "per_class",
        },
        "metrics",
    )
    per_class = metrics["per_class"]
    if not isinstance(per_class, dict):
        raise ValueError("metrics.json 'metrics.per_class' must be an object.")

    cm_info = data["confusion_matrix"]
    _require_keys(cm_info, {"labels", "matrix"}, "confusion_matrix")
    cm_labels = cm_info["labels"]
    cm_matrix = cm_info["matrix"]
    if not isinstance(cm_labels, list) or not cm_labels or not all(isinstance(lbl, str) for lbl in cm_labels):
        raise ValueError("metrics.json 'confusion_matrix.labels' must be a non-empty list of strings.")
    if set(cm_labels) != set(str(lbl) for lbl in data["class_labels"]):
        raise ValueError(
            "metrics.json 'confusion_matrix.labels' must match 'class_labels'."
        )
    if not isinstance(cm_matrix, list) or len(cm_matrix) != len(cm_labels):
        raise ValueError(
            "metrics.json 'confusion_matrix.matrix' row count must match label count."
        )
    for idx, row in enumerate(cm_matrix):
        if (
            not isinstance(row, list)
            or len(row) != len(cm_labels)
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in row)
        ):
            raise ValueError(
                f"metrics.json 'confusion_matrix.matrix' row {idx} must contain "
                f"{len(cm_labels)} numeric values."
            )

    for label in cm_labels:
        if label not in per_class:
            raise ValueError(
                f"metrics.json 'metrics.per_class' is missing label '{label}'."
            )
        _require_keys(
            per_class[label],
            {"precision", "recall", "f1_score", "support"},
            f"metrics.per_class.{label}",
        )

    _require_keys(data["model"], {"pipeline_steps"}, "model")
    if not isinstance(data["model"]["pipeline_steps"], list):
        raise ValueError("metrics.json 'model.pipeline_steps' must be a list.")

    comparison = data.get("model_comparison")
    if comparison is not None:
        if not isinstance(comparison, dict):
            raise ValueError("metrics.json 'model_comparison' must be an object.")
        baseline_eval = comparison.get("baseline_test_evaluation")
        if baseline_eval is not None:
            _require_keys(
                baseline_eval,
                {"metrics"},
                "model_comparison.baseline_test_evaluation",
            )
            _require_keys(
                baseline_eval["metrics"],
                {
                    "accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "weighted_precision",
                    "weighted_recall",
                    "weighted_f1",
                },
                "model_comparison.baseline_test_evaluation.metrics",
            )

    return data

SENTIMENT_STYLES = {
    "Positive": {
        "color": "#10B981",
        "bg": "rgba(16, 185, 129, 0.14)",
        "border": "rgba(16, 185, 129, 0.45)",
        "label": "Positive",
    },
    "Neutral": {
        "color": "#F59E0B",
        "bg": "rgba(245, 158, 11, 0.14)",
        "border": "rgba(245, 158, 11, 0.45)",
        "label": "Neutral",
    },
    "Negative": {
        "color": "#EF4444",
        "bg": "rgba(239, 68, 68, 0.14)",
        "border": "rgba(239, 68, 68, 0.45)",
        "label": "Negative",
    },
}

DEFAULT_STYLE = {
    "color": "#60A5FA",
    "bg": "rgba(96, 165, 250, 0.14)",
    "border": "rgba(96, 165, 250, 0.45)",
    "label": "Unknown",
}


def inject_custom_css() -> None:
    """Apply a clean, dark, responsive visual theme across the dashboard."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1120px;
            padding-top: 2.0rem;
            padding-bottom: 3.0rem;
        }
        .rs-hero {
            background: linear-gradient(135deg, #131C31 0%, #0F172A 100%);
            border: 1px solid #24324B;
            border-radius: 16px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.5rem;
        }
        .rs-title {
            font-size: 2.15rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .rs-subtitle {
            font-size: 1.08rem;
            font-weight: 500;
            color: #60A5FA;
            margin: 0.35rem 0 0.7rem 0;
        }
        .rs-desc {
            font-size: 0.96rem;
            color: #CBD5E1;
            margin: 0;
            max-width: 780px;
            line-height: 1.55;
        }
        .rs-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1.0rem;
        }
        .rs-badge {
            font-size: 0.78rem;
            color: #CBD5E1;
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid #2A3A56;
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
        }
        .rs-section-title {
            font-size: 1.25rem;
            font-weight: 600;
            color: #F1F5F9;
            margin: 1.6rem 0 0.25rem 0;
            letter-spacing: -0.01em;
        }
        .rs-section-sub {
            font-size: 0.88rem;
            color: #94A3B8;
            margin: 0 0 0.9rem 0;
        }
        .rs-kpi-card {
            background: #131C31;
            border: 1px solid #24324B;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .rs-kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }
        .rs-kpi-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .rs-kpi-foot {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.25rem;
        }
        .rs-result-card {
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-top: 0.9rem;
            margin-bottom: 0.75rem;
        }
        .rs-result-kicker {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #CBD5E1;
            margin-bottom: 0.25rem;
        }
        .rs-result-label {
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0;
            line-height: 1.2;
        }
        .rs-prob-row {
            margin-bottom: 0.72rem;
        }
        .rs-prob-head {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            color: #E2E8F0;
            margin-bottom: 0.28rem;
        }
        .rs-prob-track {
            width: 100%;
            height: 10px;
            background: #1E293B;
            border-radius: 999px;
            overflow: hidden;
        }
        .rs-prob-fill {
            height: 100%;
            border-radius: 999px;
        }
        .rs-note-box {
            background: #111827;
            border: 1px solid #24324B;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.86rem;
            color: #CBD5E1;
            line-height: 1.5;
            margin-top: 0.6rem;
        }
        .rs-footer {
            border-top: 1px solid #1E293B;
            margin-top: 2.2rem;
            padding-top: 1rem;
            font-size: 0.82rem;
            color: #64748B;
            text-align: center;
        }
        div[data-testid="stTextArea"] textarea {
            background-color: #0F172A !important;
            border: 1px solid #2A3A56 !important;
            border-radius: 10px !important;
            color: #F1F5F9 !important;
            font-size: 0.96rem !important;
            line-height: 1.5 !important;
        }
        @media (max-width: 768px) {
            .rs-hero { padding: 1.25rem 1.25rem; }
            .rs-title { font-size: 1.65rem; }
            .rs-kpi-value { font-size: 1.35rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_model(model_path: str) -> Any:
    """Load the saved scikit-learn Pipeline once and cache it across reruns."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{path}'. Run train_model.py first."
        )
    model = joblib.load(path)
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise ValueError("Loaded artifact does not expose predict() and predict_proba().")
    if not hasattr(model, "classes_"):
        raise ValueError("Loaded artifact is missing the classes_ attribute.")
    return model


@st.cache_data(show_spinner=False)
def load_metrics(metrics_path: str) -> dict[str, Any]:
    """Load and validate saved evaluation metrics from metrics.json."""
    path = Path(metrics_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Metrics file not found at '{path}'. Run train_model.py first."
        )
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return validate_metrics_schema(data)


def predict_review_sentiment(model: Any, text: str) -> tuple[str, dict[str, float]]:
    """Run prediction and map probabilities strictly by model.classes_ order."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Please enter a customer review before analyzing.")

    predicted_label = str(model.predict([cleaned])[0])
    raw_probs = model.predict_proba([cleaned])[0]
    classes = [str(c) for c in model.classes_]

    if len(raw_probs) != len(classes):
        raise ValueError("Probability output length does not match model classes.")

    # Map strictly using the actual class order returned by the saved model.
    prob_map = {cls: float(prob) for cls, prob in zip(classes, raw_probs)}
    return predicted_label, prob_map


def render_kpi_card(label: str, value: str, footnote: str = "") -> str:
    """Return HTML markup for a compact dashboard KPI card."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    foot_html = (
        f'<div class="rs-kpi-foot">{html.escape(str(footnote))}</div>'
        if footnote
        else ""
    )
    return (
        f'<div class="rs-kpi-card">'
        f'<div class="rs-kpi-label">{safe_label}</div>'
        f'<div class="rs-kpi-value">{safe_value}</div>'
        f"{foot_html}"
        f"</div>"
    )


def render_probability_bars(prob_map: dict[str, float], predicted_label: str) -> None:
    """Render class probability estimates as semantic progress bars."""
    display_order = [label for label in CLASS_ORDER if label in prob_map]
    for label in prob_map:
        if label not in display_order:
            display_order.append(label)

    rows_html = []
    for label in display_order:
        prob = prob_map[label]
        pct = prob * 100
        style = SENTIMENT_STYLES.get(label, DEFAULT_STYLE)
        safe_label = html.escape(str(label))
        marker = " (Predicted)" if label == predicted_label else ""
        rows_html.append(
            f'<div class="rs-prob-row">'
            f'  <div class="rs-prob-head">'
            f'    <span style="font-weight:600;color:{style["color"]};">{safe_label}{marker}</span>'
            f'    <span style="font-variant-numeric:tabular-nums;">{pct:.1f}%</span>'
            f"  </div>"
            f'  <div class="rs-prob-track">'
            f'    <div class="rs-prob-fill" style="width:{max(pct, 0.4):.2f}%;background:{style["color"]};"></div>'
            f"  </div>"
            f"</div>"
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def build_class_distribution_chart(class_dist: dict[str, dict[str, Any]]) -> plt.Figure:
    """Create a dark-themed bar chart of cleaned sentiment class counts."""
    ordered_labels = [
        label for label in ["Negative", "Neutral", "Positive"] if label in class_dist
    ]
    counts = [class_dist[label]["count"] for label in ordered_labels]
    percents = [class_dist[label]["percent"] for label in ordered_labels]
    colors = [SENTIMENT_STYLES.get(label, DEFAULT_STYLE)["color"] for label in ordered_labels]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    fig.patch.set_facecolor("#131C31")
    ax.set_facecolor("#131C31")

    bars = ax.bar(ordered_labels, counts, color=colors, width=0.58, edgecolor="#0B1120")
    max_count = max(counts) if counts else 1
    ax.set_ylim(0, max_count * 1.22)

    for bar, count, pct in zip(bars, counts, percents):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_count * 0.03,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            color="#E2E8F0",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_title("Cleaned Dataset Class Distribution", color="#F1F5F9", fontsize=11, pad=12)
    ax.set_ylabel("Number of Reviews", color="#94A3B8", fontsize=9)
    ax.tick_params(axis="x", colors="#E2E8F0", labelsize=9.5)
    ax.tick_params(axis="y", colors="#94A3B8", labelsize=8.5)
    ax.yaxis.grid(True, color="#24324B", linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#24324B")

    fig.tight_layout()
    return fig


def build_confusion_matrix_chart(labels: list[str], matrix: list[list[int]]) -> plt.Figure:
    """Create a dark-themed Seaborn heatmap for the holdout confusion matrix."""
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    fig.patch.set_facecolor("#131C31")
    ax.set_facecolor("#131C31")

    cmap = sns.color_palette("Blues", as_cmap=True)
    hm = sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        linewidths=1.0,
        linecolor="#0B1120",
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    cbar = hm.collections[0].colorbar
    cbar.ax.tick_params(colors="#94A3B8", labelsize=8)

    ax.set_title("Holdout Test Confusion Matrix", color="#F1F5F9", fontsize=11, pad=12)
    ax.set_xlabel("Predicted Sentiment", color="#CBD5E1", fontsize=9.5, labelpad=8)
    ax.set_ylabel("Actual Sentiment", color="#CBD5E1", fontsize=9.5, labelpad=8)
    ax.tick_params(axis="x", colors="#E2E8F0", labelsize=9)
    ax.tick_params(axis="y", colors="#E2E8F0", labelsize=9, rotation=0)

    fig.tight_layout()
    return fig


def set_sample_review(text: str, note: str) -> None:
    """Callback to populate the text area with a selected sample review."""
    st.session_state["review_input"] = text
    st.session_state["sample_note"] = note
    st.session_state["prediction_result"] = None
    st.session_state["input_warning"] = ""


def clear_sample_note() -> None:
    """Callback to clear the sample review caption after manual text edits."""
    st.session_state["sample_note"] = ""


def clear_review_state() -> None:
    """Callback to reset the review input and clear previous prediction output."""
    st.session_state["review_input"] = ""
    st.session_state["sample_note"] = ""
    st.session_state["prediction_result"] = None
    st.session_state["input_warning"] = ""


def init_session_state() -> None:
    """Initialize required Streamlit session state keys cleanly."""
    defaults = {
        "review_input": "",
        "sample_note": "",
        "prediction_result": None,
        "input_warning": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    """Render the ReviewSense AI Streamlit application."""
    st.set_page_config(
        page_title="ReviewSense AI",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    init_session_state()

    # Load model and evaluation artifacts once with clear error handling.
    try:
        model = load_model(str(MODEL_PATH))
        metrics_data = load_metrics(str(METRICS_PATH))
    except Exception as exc:
        st.markdown(
            '<div class="rs-hero">'
            '<h1 class="rs-title">ReviewSense AI</h1>'
            '<p class="rs-subtitle">AI-Powered Customer Review Sentiment Analysis</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.error(
            f"Unable to load the required model artifacts. Please ensure "
            f"`model/sentiment_classifier.joblib` and `model/metrics.json` exist and are valid.\n\n"
            f"**Details:** {exc}"
        )
        st.stop()

    dataset_stats = metrics_data["dataset_stats"]
    test_metrics = metrics_data["metrics"]
    model_info = metrics_data["model"]
    cm_info = metrics_data["confusion_matrix"]
    sample_reviews = metrics_data.get("sample_reviews", {})

    selected_params = model_info.get("selected_hyperparameters", {})
    safe_accuracy_pct = html.escape(f"{test_metrics['accuracy'] * 100:.2f}%")
    safe_cleaned_rows = html.escape(f"{dataset_stats['cleaned_rows']:,}")

    # ── A. Header ──────────────────────────────────────────────────────────
    st.markdown(
        f"""
        <div class="rs-hero">
            <h1 class="rs-title">ReviewSense AI</h1>
            <p class="rs-subtitle">AI-Powered Customer Review Sentiment Analysis</p>
            <p class="rs-desc">
                Paste a customer product review below to classify its sentiment into
                <strong>Negative</strong>, <strong>Neutral</strong>, or <strong>Positive</strong>
                using a pre-trained TF-IDF and Multinomial Naive Bayes pipeline evaluated on real
                e-commerce reviews.
            </p>
            <div class="rs-badges">
                <span class="rs-badge">Model: TF-IDF + Multinomial Naive Bayes</span>
                <span class="rs-badge">Classes: Negative · Neutral · Positive</span>
                <span class="rs-badge">Holdout Accuracy: {safe_accuracy_pct}</span>
                <span class="rs-badge">Cleaned Reviews: {safe_cleaned_rows}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── B. Review Analysis Section ─────────────────────────────────────────
    st.markdown(
        '<h2 class="rs-section-title">Analyze a Customer Review</h2>'
        '<p class="rs-section-sub">Enter review text directly or load one of the genuine test-set sample reviews below.</p>',
        unsafe_allow_html=True,
    )

    # C. Sample Reviews
    if sample_reviews:
        st.caption("Load a real sample review from the holdout test set:")
        s_cols = st.columns(3)
        for col, label in zip(s_cols, CLASS_ORDER):
            entry = sample_reviews.get(label)
            if not entry:
                continue
            rating = entry.get("rating", "?")
            review_text = str(entry.get("review_text", "")).strip()
            with col:
                st.button(
                    f"Load {label} Sample ({rating}/5)",
                    key=f"sample_btn_{label}",
                    on_click=set_sample_review,
                    args=(
                        review_text,
                        f"Loaded genuine {label} review (original rating: {rating}/5, holdout test set).",
                    ),
                    width="stretch",
                )

    if st.session_state["sample_note"]:
        st.caption(st.session_state["sample_note"])

    review_text_input = st.text_area(
        label="Customer review text",
        placeholder="Example: The fabric feels soft and fits true to size, though the stitching around the collar could be stronger...",
        height=150,
        max_chars=5000,
        key="review_input",
        on_change=clear_sample_note,
        label_visibility="collapsed",
    )

    btn_col1, btn_col2, _ = st.columns([1.3, 1.0, 4.0])
    with btn_col1:
        analyze_clicked = st.button(
            "Analyze Sentiment",
            type="primary",
            width="stretch",
        )
    with btn_col2:
        st.button(
            "Clear / Reset",
            on_click=clear_review_state,
            width="stretch",
        )

    if analyze_clicked:
        if not review_text_input or not review_text_input.strip():
            st.session_state["prediction_result"] = None
            st.session_state["input_warning"] = (
                "Please enter a customer review before clicking Analyze Sentiment."
            )
        else:
            st.session_state["input_warning"] = ""
            try:
                predicted_label, prob_map = predict_review_sentiment(
                    model, review_text_input
                )
                st.session_state["prediction_result"] = {
                    "label": predicted_label,
                    "probabilities": prob_map,
                }
            except Exception as exc:
                st.session_state["prediction_result"] = None
                st.error(f"Prediction failed: {exc}")

    if st.session_state["input_warning"]:
        st.warning(st.session_state["input_warning"])

    result = st.session_state["prediction_result"]
    if result is not None:
        pred_label = result["label"]
        prob_map = result["probabilities"]
        style = SENTIMENT_STYLES.get(pred_label, DEFAULT_STYLE)

        res_col1, res_col2 = st.columns([1.1, 1.9], gap="large")
        with res_col1:
            safe_pred_label = html.escape(str(pred_label))
            st.markdown(
                f"""
                <div class="rs-result-card" style="background:{style['bg']};border:1px solid {style['border']};">
                    <div class="rs-result-kicker">Predicted Sentiment</div>
                    <p class="rs-result-label" style="color:{style['color']};">{safe_pred_label}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                "Note: These outputs are **model probability estimates**, not guaranteed confidence. "
                "Bag-of-words Naive Bayes can misclassify mixed-sentiment reviews, sarcasm, or "
                "reviews whose tone reverses mid-sentence."
            )
        with res_col2:
            st.markdown(
                '<div style="font-size:0.9rem;font-weight:600;color:#E2E8F0;margin:0.85rem 0 0.6rem 0;">'
                "Model Probability Estimates (by actual model class order)</div>",
                unsafe_allow_html=True,
            )
            render_probability_bars(prob_map, pred_label)
            prob_sum = sum(prob_map.values())
            st.caption(
                f"Model class order: `{', '.join(prob_map.keys())}` · Sum of probabilities: `{prob_sum:.4f}`"
            )

    # ── D. Dataset Overview ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        '<h2 class="rs-section-title">Dataset Overview</h2>'
        '<p class="rs-section-sub">Statistics loaded directly from <code>model/metrics.json</code> (Women\'s E-Commerce Clothing Reviews).</p>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            render_kpi_card(
                "Cleaned Reviews",
                f"{dataset_stats['cleaned_rows']:,}",
                f"From {dataset_stats['original_rows']:,} original rows",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_kpi_card(
                "Training Set (80%)",
                f"{dataset_stats['train_size']:,}",
                "Stratified split (random_state=42)",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_kpi_card(
                "Testing Set (20%)",
                f"{dataset_stats['test_size']:,}",
                f"Text overlap: {dataset_stats['train_test_overlap_count']}",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_kpi_card(
                "Rows Removed",
                f"{dataset_stats['total_rows_removed']:,}",
                f"{dataset_stats['dropped_missing_or_empty']:,} empty · {dataset_stats['dropped_duplicate_normalized_texts']:,} duplicate",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    d_col1, d_col2 = st.columns([1.25, 1.0], gap="large")
    with d_col1:
        class_dist = dataset_stats["class_distribution_cleaned"]
        fig_dist = build_class_distribution_chart(class_dist)
        try:
            st.pyplot(fig_dist, width="stretch")
        finally:
            plt.close(fig_dist)
    with d_col2:
        dist_rows = []
        for label in ["Negative", "Neutral", "Positive"]:
            info = class_dist.get(label, {"count": 0, "percent": 0.0})
            dist_rows.append(
                {
                    "Sentiment": label,
                    "Count": f"{info['count']:,}",
                    "Share": f"{info['percent']:.2f}%",
                }
            )
        st.markdown("**Class Distribution Summary**")
        st.dataframe(
            pd.DataFrame(dist_rows),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            """
            <div class="rs-note-box">
                <strong>Rating-to-Sentiment Mapping:</strong><br>
                Labels were derived from customer star ratings — not independently annotated:<br>
                • <strong>1–2 stars</strong> → Negative<br>
                • <strong>3 stars</strong> → Neutral<br>
                • <strong>4–5 stars</strong> → Positive<br><br>
                <em>Because Positive reviews dominate the dataset, Neutral and Negative classes are harder for the model to separate cleanly.</em>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── E. Model Performance ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        '<h2 class="rs-section-title">Model Performance</h2>'
        '<p class="rs-section-sub">Holdout test-set evaluation metrics loaded directly from <code>model/metrics.json</code>.</p>',
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            render_kpi_card(
                "Test Accuracy",
                f"{test_metrics['accuracy']:.4f}",
                f"{test_metrics['accuracy'] * 100:.2f}% overall match",
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            render_kpi_card(
                "Macro F1-Score",
                f"{test_metrics['macro_f1']:.4f}",
                f"P={test_metrics['macro_precision']:.4f} · R={test_metrics['macro_recall']:.4f}",
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            render_kpi_card(
                "Weighted F1-Score",
                f"{test_metrics['weighted_f1']:.4f}",
                f"P={test_metrics['weighted_precision']:.4f} · R={test_metrics['weighted_recall']:.4f}",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    p_col1, p_col2 = st.columns([1.05, 1.2], gap="large")
    with p_col1:
        st.markdown("**Per-Class Classification Metrics (Test Set)**")
        per_class = test_metrics["per_class"]
        pc_rows = []
        for label in cm_info["labels"]:
            entry = per_class[label]
            pc_rows.append(
                {
                    "Class": label,
                    "Precision": f"{entry['precision']:.4f}",
                    "Recall": f"{entry['recall']:.4f}",
                    "F1-Score": f"{entry['f1_score']:.4f}",
                    "Support": entry["support"],
                }
            )
        st.dataframe(
            pd.DataFrame(pc_rows),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            """
            <div class="rs-note-box">
                <strong>Model Limitations:</strong><br>
                • Performance is strongest on <strong>Positive</strong> reviews and lower on
                <strong>Neutral</strong> and <strong>Negative</strong> reviews.<br>
                • Three-star reviews often mix praise and criticism, causing overlap with both
                Positive and Negative predictions.<br>
                • TF-IDF + Multinomial Naive Bayes evaluates word frequencies rather than deep
                sentence context or narrative reversals.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p_col2:
        fig_cm = build_confusion_matrix_chart(cm_info["labels"], cm_info["matrix"])
        try:
            st.pyplot(fig_cm, width="stretch")
        finally:
            plt.close(fig_cm)

    with st.expander("Pipeline Configuration & Baseline Comparison"):
        st.markdown(
            f"- **Pipeline:** `{' → '.join(model_info.get('pipeline_steps', []))}`\n"
            f"- **TF-IDF `max_features`:** `{selected_params.get('max_features')}` "
            f"(vocabulary size: `{model_info.get('vocabulary_size')}`)\n"
            f"- **MultinomialNB `alpha`:** `{selected_params.get('alpha')}`\n"
            f"- **MultinomialNB `fit_prior`:** `{selected_params.get('fit_prior')}`\n"
            f"- **Model class order:** `{', '.join(str(c) for c in model.classes_)}`"
        )
        comparison = metrics_data.get("model_comparison", {})
        baseline_eval = comparison.get("baseline_test_evaluation", {}).get("metrics")
        if baseline_eval:
            comp_rows = [
                {
                    "Metric": "Accuracy",
                    "Baseline": f"{baseline_eval['accuracy']:.4f}",
                    "Selected": f"{test_metrics['accuracy']:.4f}",
                },
                {
                    "Metric": "Macro Precision",
                    "Baseline": f"{baseline_eval['macro_precision']:.4f}",
                    "Selected": f"{test_metrics['macro_precision']:.4f}",
                },
                {
                    "Metric": "Macro Recall",
                    "Baseline": f"{baseline_eval['macro_recall']:.4f}",
                    "Selected": f"{test_metrics['macro_recall']:.4f}",
                },
                {
                    "Metric": "Macro F1-Score",
                    "Baseline": f"{baseline_eval['macro_f1']:.4f}",
                    "Selected": f"{test_metrics['macro_f1']:.4f}",
                },
                {
                    "Metric": "Weighted Precision",
                    "Baseline": f"{baseline_eval['weighted_precision']:.4f}",
                    "Selected": f"{test_metrics['weighted_precision']:.4f}",
                },
                {
                    "Metric": "Weighted Recall",
                    "Baseline": f"{baseline_eval['weighted_recall']:.4f}",
                    "Selected": f"{test_metrics['weighted_recall']:.4f}",
                },
                {
                    "Metric": "Weighted F1-Score",
                    "Baseline": f"{baseline_eval['weighted_f1']:.4f}",
                    "Selected": f"{test_metrics['weighted_f1']:.4f}",
                },
            ]
            st.caption(
                f"Selected strictly via {comparison.get('cv_method', 'cross-validation')} on the training set only."
            )
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

    st.markdown(
        '<div class="rs-footer">'
        "ReviewSense AI · Internship Project · Built with Python 3.11, Streamlit, Scikit-learn, Pandas, Joblib, Matplotlib & Seaborn · "
        "No external AI APIs or databases used."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
