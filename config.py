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
CATALOG_PATH = BASE_DIR / "data" / "products.csv"

# ---- Model / preprocessing (from notebook) ----------------------------------
CLASS_NAMES = ["acne", "eczema", "normal", "pigmentation"]  # index == training label
DISPLAY_NAMES = {c: c.capitalize() for c in CLASS_NAMES}
CATEGORY_SYNONYMS: dict[str, set[str]] = {
    "acne": {
        "acne", "acne vulgaris", "comedones", "closed comedones", "open comedones",
        "whiteheads", "blackheads", "pimples", "blemishes", "papules", "pustules",
    },
    "eczema": {
        "eczema", "atopic dermatitis", "dermatitis", "contact dermatitis",
        "facial eczema", "seborrheic eczema", "xerosis", "dry flaky dermatitis",
    },
    "pigmentation": {
        "pigmentation", "hyperpigmentation", "melasma", "dark spots",
        "post-inflammatory hyperpigmentation", "pih", "sun spots", "uneven skin tone",
    },
    "normal": {"normal", "healthy", "healthy skin", "clear skin"},
}


def normalize_supported_category(label: str | None) -> str | None:
    """Map valid clinical/lay synonyms to one of the 4 supported categories, else None."""
    low = (label or "").strip().lower()
    if not low:
        return None
    for cat, terms in CATEGORY_SYNONYMS.items():
        if low in terms or any(t in low for t in terms if len(t) > 5):
            return cat
    return None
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
BLUR_THRESHOLD = 8.0           # Laplacian variance (skin portraits naturally have softer texture than text)
DARK_THRESHOLD = 45.0          # mean grayscale intensity
BRIGHT_THRESHOLD = 225.0
LOW_CONFIDENCE_THRESHOLD = 0.65
QUALITY_REF_WIDTH = 512        # resize before blur check so it is resolution-independent
MIN_IMAGE_SIDE = 96            # reject tiny images outright
FACE_PADDING = 0.20            # fractional padding around detected face box
MIN_FACE_FRACTION = 0.08       # face must cover >= 8% of image area to be cropped

# ---- Gemini -----------------------------------------------------------------
GEMINI_MODEL = "gemini-3.1-flash-lite-preview"
GEMINI_FALLBACK_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
]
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

# ---- Post-Procedure Skin Assessment (separate from permanent skin types) ----
PROCEDURES = [
    "Laser Treatment",
    "Chemical Peeling",
    "Microneedling",
    "Microdermabrasion",
    "Other dermatological skin treatment",
    "None / Not sure",
]
PROCEDURE_TIMELINES = [
    "Within 24 hours",
    "1–3 days ago",
    "4–7 days ago",
    "1–2 weeks ago",
    "More than 2 weeks ago",
]
POST_PROC_ACUTE_TIMELINES = {"Within 24 hours", "1–3 days ago"}
POST_PROC_SYMPTOMS = [
    "Redness / Flushing",
    "Dryness / Tightness",
    "Peeling / Flaking",
    "Uneven texture / Roughness",
    "Dark spots / Pigmentation",
    "Burning / Stinging",
    "Swelling",
    "Sensitivity to touch",
]
POST_PROC_RED_FLAGS = [
    "Severe or worsening pain",
    "Pus / yellow crusting",
    "Blistering / open wounds",
    "Fever",
    "Significant or worsening swelling",
    "Swelling near eyes/lips",
    "Spreading redness or warmth",
]
POST_PROC_URGENT_RED_FLAGS = {
    "Fever",
    "Swelling near eyes/lips",
    "Pus / yellow crusting",
    "Blistering / open wounds",
    "Spreading redness or warmth",
}
BASELINE_CONDITIONS = [
    "Existing pigmentation / dark spots",
    "Existing acne / breakouts",
    "Existing redness / flushing",
    "Existing dryness / flaking",
    "Existing sensitivity / irritation",
    "Existing acne scars / texture",
]
TREATMENT_AREAS = [
    "Full face",
    "Cheeks",
    "Forehead",
    "Nose",
    "Chin / Jawline",
    "Under-eye / Periorbital",
    "Neck",
]
SYMPTOM_PROGRESSIONS = [
    "Improving",
    "Unchanged",
    "Worsening",
    "Not sure",
]
POST_PROC_INDICATORS = [
    "Redness",
    "Pigmentation / Dark Spots",
    "Dryness",
    "Peeling",
    "Irritation",
    "Uneven Texture",
    "Acne / Breakouts",
    "Swelling",
    "Scarring",
    "Other Visible Changes",
]
POST_PROC_DISCLAIMER = (
    "Post-Procedure Skin Assessment is an educational recovery-support tool and is NOT a substitute "
    "for professional dermatological advice. AI cannot identify a specific cosmetic procedure from a "
    "photo alone and always relies on your reported procedure history. Follow your treating clinician's "
    "post-care instructions first."
)
