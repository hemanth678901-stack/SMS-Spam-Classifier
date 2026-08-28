"""Run a saved spam classifier on one message from the command line."""

import argparse
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Create the command line parser for one message at a time.
parser = argparse.ArgumentParser()

# The user passes the SMS text here.
parser.add_argument("--request", type=str, required=True)

def main() -> None:
    """Load the trained pipeline and print the predicted label."""
    args = parser.parse_args()
    # Load the model that was created by running src.model first.
    pipeline = joblib.load(PROJECT_ROOT / "results" / "spam_pipeline.joblib")
    pred = pipeline.predict([args.request])
    print(pred)

if __name__ == "__main__":
    main()
