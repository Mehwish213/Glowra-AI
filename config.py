"""Central configuration for GLOWRA-AI.

Model/preprocessing values are synced with Skin_Model_Done.ipynb:
  - torchvision efficientnet_b0, classifier[1] = Sequential(Dropout(0.4), Linear(1280, 4))
  - Resize((224, 224)) -> ToTensor -> Normalize(ImageNet mean/std), RGB
  - ImageFolder (alphabetical) class order: acne, eczema, normal, pigmentation
  - Best validation accuracy 81.98% (111 val images), macro F1 0.82
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---- Paths -----------------------------------------------------------------
MODEL_PATH = BASE_DIR / "models" / "best_skin_model.pth"
CATALOG_PATH = BASE_DIR / "products.csv"

# ---- Model / preprocessing (from notebook) ----------------------------------
CLASS_NAMES = ["acne", "eczema", "normal", "pigmentation"]  # index == training label
DISPLAY_NAMES = {c: c.capitalize() for c in CLASS_NAMES}
IMG_SIZE = (224, 224)  # (height, width)
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)
DROPOUT = 0.4

# Notebook validation metrics (shown in the UI as honest context)
VAL_METRICS = {
    "val_accuracy": 0.8198,
    "macro_f1": 0.82,
    "per_class_f1": {"acne": 0.87, "eczema": 0.79, "normal": 0.74, "pigmentation": 0.87},
    "n_val": 111,
}

# ---- Thresholds (tunable) ---------------------------------------------------
BLUR_THRESHOLD = 60.0          # Laplacian variance (measured on a 512px-wide copy)
DARK_THRESHOLD = 45.0          # mean grayscale intensity
BRIGHT_THRESHOLD = 225.0
LOW_CONFIDENCE_THRESHOLD = 0.55
QUALITY_REF_WIDTH = 512        # resize before blur check so it is resolution-independent
MIN_IMAGE_SIDE = 96            # reject tiny images outright
FACE_PADDING = 0.20            # fractional padding around detected face box
MIN_FACE_FRACTION = 0.08       # face must cover >= 8% of image area to be cropped

# ---- Gemini -----------------------------------------------------------------
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT_MS = 60_000
GEMINI_MAX_RETRIES = 2
CANDIDATE_LIMIT = 25           # catalog rows passed to Gemini for ranking

# ---- UI option lists --------------------------------------------------------
SKIN_TYPES = ["Oily", "Dry", "Combination", "Normal", "Sensitive"]
SYMPTOMS = [
    "Itching", "Dryness / Flaking", "Redness", "Acne-like spots",
    "Dark patches", "Burning / Stinging", "Swelling", "Rough texture",
]
DURATIONS = ["Less than 1 week", "1–2 weeks", "2–4 weeks", "1–3 months", "3+ months"]
RED_FLAGS = [
    "Trouble breathing", "Rapidly worsening rash", "Fever",
    "Swelling near eyes/lips", "Oozing/blisters",
]
# Red flags that warrant urgent / emergency care rather than a routine visit
URGENT_RED_FLAGS = {"Trouble breathing", "Swelling near eyes/lips"}

# Dermatologist-escalation heuristics (also passed to Gemini as context)
HIGH_PAIN_THRESHOLD = 7
LONG_DURATION = {"1–3 months", "3+ months"}

DISCLAIMER = (
    "GLOWRA-AI is an educational tool, not a medical diagnosis. "
    "The classifier was validated on a small dataset (~82% accuracy) and can be wrong. "
    "Always consult a qualified dermatologist for medical concerns."
)
