---
title: Skin Advisor
emoji: 🧴
colorFrom: teal
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# Skin Advisor

Facial skin assessment demo: **OpenCV** quality gate → **Gemini 3.5 Flash-Lite** scope/safety gate →
**EfficientNet-B0** classifier (Acne / Eczema / Normal / Pigmentation) → structured report →
**Gemini** visual cross-check and **top-3 product picks grounded in `products.csv`**.

> Educational tool, not a medical diagnosis. Validation accuracy of the classifier is ~82% on 111 images.
> Photos are sent to Google's Gemini API.

## Pipeline
1. **Input**: photo + skin type, symptoms, pain (0-10), duration, red-flag symptoms (unanswered → `None`).
2. **Gate** (no disease output if it fails): blur (Laplacian variance), exposure (mean luminance), face crop
   (OpenCV Haar), then Gemini checks it is a facial region and within the 4 supported classes / not medically unsafe.
3. **Inference**: RGB → Resize 224×224 → ImageNet normalization → EfficientNet-B0 → softmax + bar chart.
4. **Report**: top class, all scores, your answers, red-flag status (UI + JSON).
5. **Gemini**: cross-checks image vs prediction/symptoms, escalates to a dermatologist when warranted, ranks 3 products.
   Product ids are validated against the CSV and all displayed fields are re-read from it.

## Files
| File | Purpose |
|---|---|
| `app.py` | Gradio UI + pipeline orchestration |
| `config.py` | Thresholds, class order, normalization (synced with `Skin_Model_Done.ipynb`) |
| `quality_gate.py` | Blur/brightness checks, face detection + crop |
| `inference.py` | EfficientNet-B0 loading, prediction, Plotly chart |
| `gemini_advisor.py` | Gemini scope gate + cross-check/ranker (Pydantic structured output) |
| `catalog_loader.py` | CSV loading and candidate pre-filtering |
| `models/best_skin_model.pth` | Fine-tuned weights (Git LFS) |
| `products.csv` | Product catalog |

## Run locally
```bash
pip install -r requirements.txt
cp .env.example .env      # then put your GEMINI_API_KEY in it
python app.py
```

## Deploy to Hugging Face Spaces
1. Create a Space (SDK: Gradio) and push this folder. `.gitattributes` already tracks `*.pth` with Git LFS
   (`git lfs install` before the first commit).
2. **Space → Settings → Variables and secrets → New secret**: `GEMINI_API_KEY`. Never commit `.env`
   (it is in `.gitignore`).
3. The Space builds automatically; first prediction loads the model (~16 MB).

## Tuning
Thresholds live in `config.py` (`BLUR_THRESHOLD`, `DARK_THRESHOLD`, `BRIGHT_THRESHOLD`, `LOW_CONFIDENCE_THRESHOLD`).
