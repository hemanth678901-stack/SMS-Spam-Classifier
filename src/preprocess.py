"""Load the SMS dataset and split it for training and testing."""

from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import List, Optional
import logging
import pandas as pd

# Log the data loading step so it is easier to debug file/path problems.
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.FileHandler("System.log")
formatter = logging.Formatter("%(asctime)s - %(message)s - %(levelname)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

# Build the project root path once, then reuse it for the dataset path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def stratify_split() -> Optional[List]:
    """Read the SMS data and create a balanced train/test split."""
    filepath = PROJECT_ROOT / "data" / "SMSSpamCollection"
    try:
        # The dataset is tab-separated, with the label first and message text second.
        df = pd.read_csv(filepath, header=None, sep="\t", names=['label', 'text'])
        logger.info("All the lines is successfully loaded.")
        # Stratify keeps the ham/spam ratio similar in both train and test data.
        x_train, x_test, y_train, y_test = train_test_split(
                df['text'],
                df['label'],
                test_size=0.2,
                random_state=42,
                stratify=df['label']
            )
        return [x_train, x_test, y_train, y_test]
    except FileNotFoundError as e:
        # Raise the error again so the caller knows the dataset is missing.
        logger.error("Data file does not exist.")
        raise FileNotFoundError

if __name__ == "__main__":
    stratify_split()
