from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "diabetes.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "diabetes_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CLASSIFICATION_THRESHOLD = 7.0

INPUT_FEATURES = [
    "chol",
    "stab.glu",
    "hdl",
    "ratio",
    "location",
    "age",
    "gender",
    "height",
    "weight",
    "frame",
    "bp.1s",
    "bp.1d",
    "waist",
    "hip",
    "time.ppn",
]
NUMERICAL_FEATURES = [
    "chol",
    "stab.glu",
    "hdl",
    "ratio",
    "age",
    "height",
    "weight",
    "bp.1s",
    "bp.1d",
    "waist",
    "hip",
    "time.ppn",
    "bmi",
    "waist_hip_ratio",
]
CATEGORICAL_FEATURES = ["location", "gender", "frame"]

INPUT_RANGES = {
    "age": (0, 120),
    "height": (1, 96),
    "weight": (1, 1_000),
    "waist": (1, 200),
    "hip": (1, 250),
    "bp.1s": (40, 300),
    "bp.1d": (20, 200),
}
