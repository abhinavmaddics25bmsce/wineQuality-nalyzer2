"""Every value someone may change, in one place."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "WineQT.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
GOOD_THRESHOLD = 7          # quality >= 7 is "good"
MAX_UPLOAD_BYTES = 1_000_000
MAX_ROWS = 2000
SHAP_BACKGROUND = 40        # reference wines used by the explainer
MODEL_VERSION = "1.0"

# name: (unit, allowed minimum, allowed maximum)
FEATURES = {
    "fixed acidity": ("g/dm3", 3.0, 18.0),
    "volatile acidity": ("g/dm3", 0.05, 2.0),
    "citric acid": ("g/dm3", 0.0, 1.5),
    "residual sugar": ("g/dm3", 0.5, 20.0),
    "chlorides": ("g/dm3", 0.005, 0.7),
    "free sulfur dioxide": ("mg/dm3", 0.0, 80.0),
    "total sulfur dioxide": ("mg/dm3", 3.0, 320.0),
    "density": ("g/cm3", 0.985, 1.010),
    "pH": ("-", 2.5, 4.5),
    "sulphates": ("g/dm3", 0.2, 2.2),
    "alcohol": ("% vol", 7.0, 16.0),
}
