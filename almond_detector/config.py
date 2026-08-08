import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables if .env exists
load_dotenv()

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Default Paths
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"

MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)

# Default Model Paths
DEFAULT_DETECTION_MODEL = os.getenv("DETECTION_MODEL_PATH", str(MODELS_DIR / "detection_best.pt"))
DEFAULT_CLASSIFICATION_MODEL = os.getenv("CLASSIFICATION_MODEL_PATH", str(MODELS_DIR / "classification_best.pt"))

# Server Configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
NGROK_AUTH_TOKEN = os.getenv("NGROK_AUTH_TOKEN", "")

# Detection and Classification Defaults
DEFAULT_DETECTION_CONF = float(os.getenv("DETECTION_CONF_THRESH", "0.3"))
DEFAULT_CLASSIFICATION_CONF = float(os.getenv("CLASSIFICATION_CONF_THRESH", "0.6"))
DEFAULT_IOU_THRESH = float(os.getenv("IOU_THRESH", "0.3"))

# Almond Classes
ALMOND_CLASSES = ['mamra', 'regular', 'sanora', 'carmel', 'polish_indi']
CLASS_COLOR_MAP = {
    'mamra': (0, 255, 0),        # Green
    'regular': (255, 0, 0),      # Blue
    'sanora': (0, 0, 255),       # Red
    'carmel': (255, 255, 0),     # Cyan
    'polish_indi': (255, 0, 255) # Magenta
}
