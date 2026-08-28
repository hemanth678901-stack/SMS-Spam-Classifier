"""Basic tests for the trained spam model and data split."""

import pytest
from pathlib import Path
from src.preprocess import stratify_split
import joblib

# Build the project root path so the test can find the saved model.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def test_pipeline_prediction() -> None:
    """Check that the saved model predicts one spam and one normal message."""
    # Load the pipeline that was saved during training.
    pipeline = joblib.load(PROJECT_ROOT / "results" / "spam_pipeline.joblib")
    # Use one clear spam example and one normal message as a quick sanity check.
    pred = pipeline.predict(["Winner! Claim the prize", "Hey are we meeting today"])

    assert len(pred) == 2
    assert pred[0] == "spam" and pred[1] == "ham"

def test_stratify_split() -> None:
    """Check that preprocessing gives train and test data with expected size."""
    x_train, x_test, y_train, y_test = stratify_split() #type: ignore

    # Make sure both splits have data before checking the test ratio.
    assert len(x_test) > 0 and len(x_train) > 0
    assert abs(len(x_test) / (len(x_test) + len(x_train)) - 0.20) < 0.01
    