"""Train the SMS spam classifier and save the fitted pipeline."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.preprocess import stratify_split
import logging
from typing import List, Tuple, Any
import joblib
from pathlib import Path

# Keep simple training messages in one log file so the run is easy to check.
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.FileHandler("System.log")
formatter = logging.Formatter("%(asctime)s - %(message)s - %(levelname)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

# This helps the script find folders correctly from any running location.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def train() -> Tuple[List, Any]:
    """Build the ML pipeline, train it, and return the test data."""
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('classifier', LogisticRegression())
    ])
    # Get the split data from preprocess.py before fitting the model.
    x_train, x_test, y_train, y_test = stratify_split() #type: ignore
    logger.info("Training has started.")
    pipeline.fit(x_train, y_train)
    logger.info("Training has been completed.")

    # Save the trained pipeline so evaluation and prediction can reuse it.
    output_path = Path(PROJECT_ROOT / "results")
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path / "spam_pipeline.joblib")
    return x_test, y_test

x_test , y_test = train()