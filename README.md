# SMS Spam Classification Pipeline
An end-to-end machine learning classification system built with `scikit-learn` to detect spam in mobile messaging data using TF-IDF feature extraction and Logistic Regression.

## 🏗️ System Architecture

The pipeline consists of four modular components that decouple data processing, model training, evaluation, and user inference:

1. **`src/preprocess.py` (Data & Preprocessing):** Ingests raw tab-separated text data from the UCI SMS Spam Collection (5,500+ messages), handles newline sanitization, and applies a stratified train/test split (`test_size=0.2`, `stratify=y`) to prevent class imbalance bias.

2. **`src/model.py` (Pipeline & Training):** Encapsulates feature extraction (`TfidfVectorizer`) and linear classification (`LogisticRegression`) into a single `scikit-learn` `Pipeline` object; fits on the training partition and serializes model artifacts to `results/spam_pipeline.joblib`.

3. **`src/evaluate.py` (Model Evaluation):** Loads the serialized model artifact, executes predictions across held-out test data, and calculates `classification_report` and `confusion_matrix` to assess precision, recall, and class-specific F1-scores.

4. **`src/predict.py` (CLI Inference):** A command-line interface powered by `argparse` allowing real-time single-message classification without retraining the pipeline.


## 📊 Evaluation & Benchmark Results

Evaluated on the held-out test split (1,115 messages) using a fixed random seed (`random_state=42`):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **Ham (Legitimate)** | 0.97 | 1.00 | 0.98 | 966 |
| **Spam (Junk)** | **1.00** | **~0.80** | **0.89** | 149 |
| **Accuracy** | — | — | **0.97** | 1,115 |
| **Macro Average** | 0.98 | 0.90 | 0.94 | 1,115 |
| **Weighted Average** | 0.97 | 0.97 | 0.97 | 1,115 |

### Confusion Matrix
```text
                Predicted Ham    Predicted Spam
Actual Ham           966               0
Actual Spam           30              119
```

## 🚀 Setup & Installation

### 1. Clone the repository
```bash
git clone "https://github.com/hemanth678901-stack/SMS-Spam-Classifier"
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
```

### On Windows (PowerShell):
```bash
.venv\Scripts\Activate.ps1
```

### On Linux/macOS:
```bash
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train and serialize the model
```bash
python -m src.model
```

### 5. Run evaluation metrics
```bash
python -m src.evaluate
```

### 6. Run CLI inference
```bash
python -m src.predict "WINNER! Claim your free cash prize now!"
```
### 7. Run test suite
```bash
python -m pytest
```

## ⚠️ Limitations & Failure Modes

**Conservative Decision Threshold:* High precision with ~0.80 recall leaves subtle or non-keyword-dense spam messages unflagged in the inbox.

**Lexical Bag-of-Words Limits:* `TfidfVectorizer` evaluates tokens independently; it cannot understand semantic context, word order or intensional character obfuscations.

**Single Domain Distribution:* Trained strictly on SMS-style short messages; distribution shifts(long-form emails or technical forum posts) will degraded performance.