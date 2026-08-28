from sklearn.metrics import classification_report, confusion_matrix
import logging
import joblib
from pathlib import Path
from preprocess import stratify_split

# Set up the logging config
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.FileHandler("System.log")
formatter = logging.Formatter("%(asctime)s - %(message)s - %(levelname)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

#Build the absolute path for the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def evaluate_model() -> None:
    """Load the test split and model artificat, runs predictions and logs report."""
    # Optain the test data
    test_data = stratify_split()
    # Extract the x_test and y_test in stratify_split().
    x_test, y_test = test_data[1], test_data[-1] #type: ignore
    # Load the model via joblib
    model_path = PROJECT_ROOT / "results" / "spam_pipeline.joblib"
    pipeline = joblib.load(model_path)
    y_pred = pipeline.predict(x_test)
    logger.info("Prediction was generated successfully.")
    report = classification_report(y_test, y_pred)
    logger.info("Report was generated successfully.")
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    logger.info("Confusion matrix is successfully completed.")
    print(report)
    print(cm)

if __name__ == "__main__":
    evaluate_model()