# ReviewSense AI – Customer Review Sentiment Analyzer

A beginner-friendly, offline machine learning web application that classifies customer product reviews into **Negative**, **Neutral**, or **Positive** sentiment using **TF-IDF**, **Multinomial Naive Bayes**, and **Streamlit**.

No external AI APIs, LLMs, databases, authentication systems, or paid services are used.

### Objectives

- Build an honest, leak-free **three-class** customer review sentiment analyzer using classical NLP (TF-IDF + Multinomial Naive Bayes).
- Handle real-world class imbalance transparently via training-only 5-fold stratified cross-validation.
- Provide a clean, responsive local web app displaying predicted sentiment, class probability estimates, dataset statistics, and holdout evaluation metrics.
- Disclose rating-derived labeling, probability estimation limits, and weaker minority-class performance openly.

---

## Features

- **Review Sentiment Prediction:** Enter any customer review (up to 5,000 characters) and classify it as **Negative**, **Neutral**, or **Positive**.
- **Model Probability Estimates:** Visual progress bars displaying the three class probability estimates mapped strictly from the saved model's `classes_` order (labeled transparently as probability estimates, not guaranteed confidence).
- **Sample Reviews:** One-click buttons to load genuine Negative, Neutral, and Positive reviews from the holdout test set.
- **Clear / Reset & Input Validation:** Prevents empty input analysis, clears stale sample notes on manual edits, and resets inputs/results cleanly.
- **Dataset Overview Dashboard:** Displays cleaned row counts, train/test split sizes, removed-row counts, rating-to-sentiment mapping, and class distribution chart directly from `model/metrics.json`.
- **Model Evaluation Dashboard:** Shows test Accuracy, Macro F1-score, Weighted F1-score, per-class Precision/Recall/F1-score, Seaborn confusion matrix heatmap, and all 7 baseline vs. selected comparison metrics.
- **Graceful Error Handling:** Validates top-level and nested keys (plus confusion matrix dimensions) in `model/metrics.json`, reporting missing or corrupted artifacts cleanly instead of crashing.
- **HTML Escaping:** Escapes dynamic text rendered inside custom HTML components.

---

## Technology Stack

- **Python 3.11.5**
- **Streamlit** (`1.69.0`) – Web interface
- **Pandas** (`3.1.2`) – Data loading and preprocessing
- **Scikit-learn** (`1.9.1`) – TF-IDF vectorization, Multinomial Naive Bayes, cross-validation, evaluation metrics
- **Joblib** (`1.6.0`) – Model serialization and loading
- **Matplotlib** (`3.11.2`) & **Seaborn** (`0.13.2`) – Charts and confusion matrix visualization

Exact pinned versions are listed in [requirements.txt](requirements.txt).

---

## Dataset

- **Name:** Women's E-Commerce Clothing Reviews
- **Author & Original Source:** `nicapotato` on Kaggle — https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
- **License:** **CC0: Public Domain** (Creative Commons Zero v1.0 Universal; attribution provided as good practice)
- **Downloaded File:** `dataset/Womens Clothing E-Commerce Reviews.csv` (`8.09 MB`, preserved unmodified)
- **Mirror URL Used:** `https://raw.githubusercontent.com/AFAgarap/ecommerce-reviews-analysis/master/Womens%20Clothing%20E-Commerce%20Reviews.csv`
- **Input Column:** `Review Text`

### Rating-to-Sentiment Mapping

Sentiment labels are **rating-derived**, not independently annotated by humans:

| Product Rating | Mapped Sentiment |
|---|---|
| 1 – 2 stars | **Negative** |
| 3 stars | **Neutral** |
| 4 – 5 stars | **Positive** |

### Cleaning & Split Summary

| Stage | Count |
|---|---:|
| Original rows | `23,486` |
| Dropped missing / empty `Review Text` | `845` |
| Dropped duplicate normalized review texts (`strip` + `lower`) | `7` |
| Conflicting normalized review texts | `0` |
| **Cleaned rows** | **`22,634`** |
| Training set (80%, stratified, `random_state=42`) | `18,107` |
| Testing set (20%, stratified, `random_state=42`) | `4,527` |
| Train / test normalized text overlap | `0` |

### Cleaned Class Distribution

| Sentiment | Count | Share |
|---|---:|---:|
| Negative | `2,369` | `10.47%` |
| Neutral | `2,823` | `12.47%` |
| Positive | `17,442` | `77.06%` |

---

## Model Architecture

The trained pipeline is saved at `model/sentiment_classifier.joblib` and consists of:

1. **`TfidfVectorizer`**
   - `lowercase=True`
   - `ngram_range=(1, 2)`
   - `min_df=2`
   - `stop_words=None` (preserves negation words such as `"not"` and `"never"`)
   - `max_features=20000`
2. **`MultinomialNB`**
   - `alpha=0.5`
   - `fit_prior=False`

Hyperparameters were selected strictly using **5-fold stratified cross-validation on the training set** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), comparing 24 configurations by **mean CV Macro F1-score**. The holdout test set was kept untouched during model selection.

---

## Evaluation Metrics (Holdout Test Set – `4,527` Rows)

All values below match `model/metrics.json`.

### Baseline vs. Selected Model

| Metric | Baseline (`max_features=None, alpha=1.0, fit_prior=True`) | Selected (`max_features=20000, alpha=0.5, fit_prior=False`) |
|---|---:|---:|
| Accuracy | `0.7705` | **`0.8067`** |
| Macro Precision | `0.2568` | **`0.6276`** |
| Macro Recall | `0.3333` | **`0.6491`** |
| Macro F1-Score | `0.2901` | **`0.6315`** |
| Weighted Precision | `0.5937` | **`0.8372`** |
| Weighted Recall | `0.7705` | **`0.8067`** |
| Weighted F1-Score | `0.6706` | **`0.8188`** |

### Per-Class Performance (Selected Model)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negative | `0.5553` | `0.4979` | `0.5250` | `474` |
| Neutral | `0.3774` | `0.5611` | `0.4512` | `565` |
| Positive | `0.9500` | `0.8885` | `0.9182` | `3,488` |

### Confusion Matrix (rows = actual, columns = predicted)

| Actual \ Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| **Negative** | `236` | `202` | `36` |
| **Neutral** | `121` | `317` | `127` |
| **Positive** | `68` | `321` | `3,099` |

### Known Limitations

- Sentiment labels are **rating-derived** (`1–2 = Negative`, `3 = Neutral`, `4–5 = Positive`), not independently human-annotated.
- Positive reviews make up **77.06%** of the dataset, so performance is substantially higher on Positive (`F1 = 0.9182`) than on Negative (`F1 = 0.5250`) or Neutral (`F1 = 0.4512`).
- Three-star reviews often mix praise and complaints, causing overlap with both Positive and Negative predictions.
- TF-IDF + Multinomial Naive Bayes relies on word/bigram counts and can misclassify sarcasm or reviews whose sentiment shifts mid-sentence.
- Probability estimates are uncalibrated model outputs, not guaranteed real-world confidence.
- Trained strictly on English women's clothing e-commerce reviews.

---

## Screenshots

### Homepage & Review Analysis Interface
![ReviewSense AI Homepage](screenshots/01_homepage.png)

### Live Predictions & Probability Estimates
| Positive Sample (`5/5`) | Negative Sample (`1/5`) |
|---|---|
| ![Positive Prediction](screenshots/02_prediction_positive.png) | ![Negative Prediction](screenshots/03_prediction_negative.png) |

### Dataset Overview & Class Distribution
![Dataset Overview Dashboard](screenshots/04_dataset_overview.png)

### Model Performance & Confusion Matrix
![Model Performance Dashboard](screenshots/05_model_performance.png)

### Pipeline Configuration & Baseline Comparison
![Pipeline Configuration and Baseline Comparison](screenshots/06_model_comparison.png)

---

## Project Report

A 17-page academic internship project report is included in the repository root:

- **Editable DOCX:** [ReviewSense_AI_Project_Report.docx](ReviewSense_AI_Project_Report.docx)
- **PDF Export:** [ReviewSense_AI_Project_Report.pdf](ReviewSense_AI_Project_Report.pdf)

---

## Project Structure

```text
ReviewSense-AI/
├── .streamlit/
│   └── config.toml
├── dataset/
│   └── Womens Clothing E-Commerce Reviews.csv
├── model/
│   ├── metrics.json
│   └── sentiment_classifier.joblib
├── screenshots/
│   ├── 01_homepage.png
│   ├── 02_prediction_positive.png
│   ├── 03_prediction_negative.png
│   ├── 04_dataset_overview.png
│   ├── 05_model_performance.png
│   └── 06_model_comparison.png
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
├── ReviewSense_AI_Project_Report.docx
├── ReviewSense_AI_Project_Report.pdf
└── train_model.py
```

---

## Installation

1. Open PowerShell inside the project folder (`ReviewSense-AI`).
2. Create and activate a Python 3.11 virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

If PowerShell blocks script activation, install directly without activating `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Optional) Re-run the training and cross-validation pipeline:*

```powershell
python train_model.py
```

---

## How to Run the Application

```powershell
streamlit run app.py
```

Or directly using the virtual environment interpreter:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`).
