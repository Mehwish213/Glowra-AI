from pathlib import Path

try:
    from ultralytics import YOLO
except ModuleNotFoundError as exc:
    if exc.name != "ultralytics":
        raise
    raise SystemExit(
        "ultralytics is not installed in the active Python environment. "
        "Run `python -m pip install -r requirements.txt`."
    ) from exc

PROJECT_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = PROJECT_DIR / "veritaderm.pt"
IMAGE_PATH = PROJECT_DIR / "image.png"

model = YOLO(str(WEIGHTS_PATH))
print(model.names)

results = model.predict(
    str(IMAGE_PATH),
    conf=0.25,
    save=True,
    project=str(PROJECT_DIR / "runs"),
)
print("Ho gaya!")