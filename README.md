---
title: GLOWRA-AI Skin Advisor
emoji: 🌸
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
---

<div align="center">

# 🌸 GLOWRA-AI

**AI-Assisted Facial Skin Assessment, Post-Procedure Recovery Support & Skincare Advisor**

*Combining computer-vision quality gating, EfficientNet-B0 classification, and Gemini Vision cross-checking with verified Pakistani skincare recommendations.*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Gradio 6](https://img.shields.io/badge/Gradio-6.8%2B-FF7C00?style=flat-square&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Quality%20Gate-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-Vision%20%26%20Structured%20Output-B84A6A?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![Tests](https://img.shields.io/badge/Pytest-10%2F10%20Passing-2EA043?style=flat-square)](tests/test_skin_advisor.py)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Application Screenshots](#application-screenshots)
- [Technology Stack](#technology-stack)
- [AI Architecture](#ai-architecture)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Environment Variables](#environment-variables)
- [How to Use](#how-to-use)
- [Safety and Privacy](#safety-and-privacy)
- [Current Limitations](#current-limitations)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Author](#author)

---

## Overview

**GLOWRA-AI** is an educational dermatology-tech web application built with **Gradio**, **PyTorch**, **OpenCV**, and **Google Gemini**. It provides two distinct, safety-gated workflows:

1. **Standard Facial Skin Assessment** — Evaluates facial skin photos across four supported categories (**Acne**, **Eczema**, **Pigmentation**, **Normal**) using an EfficientNet-B0 classifier paired with Gemini Vision cross-checking.
2. **Post-Procedure Skin Assessment** — A dedicated recovery-support module for skin following cosmetic or dermatological procedures (such as laser treatment, chemical peels, microneedling, or microdermabrasion), kept strictly separate from permanent skin-type classification.

### Who It Helps
- Users seeking structured, educational skincare guidance and ingredient-aware AM/PM routines tailored to locally available Pakistani brands in **PKR (`₨`)**.
- Individuals tracking visible recovery indicators after cosmetic procedures with clear red-flag escalation rules.
- Developers and researchers exploring dual-model verification (CNN + multimodal LLM) with independent Python safety gates.

---

## Key Features

- **🔬 Standard Skin Assessment (`screen_assessment`)**
  - Drag-and-drop and webcam facial image capture with live image preview and one-click removal.
  - Real-time **OpenCV Image Quality Check** (resolution, brightness, sharpness, and face/frame detection).
  - Skin profile intake (skin type, symptom duration, concerns, custom preferences, pain slider, and red-flag symptoms).
- **🌸 Post-Procedure Skin Assessment (`screen_post_proc`)**
  - **Universal Baseline vs. Current Comparison** across 10 recovery indicators (*Redness, Pigmentation, Dryness, Peeling, Irritation, Uneven Texture, Acne, Swelling, Scarring, Other*).
  - Supports optional baseline skin history and baseline photo comparison without claiming to identify a procedure from a photo alone.
  - Enforces independent Python safety rules (urgent red-flag suppression and a 24-hour post-procedure product hold).
- **✨ Live AI Scan (`screen_scanning`)**
  - 6-stage real-time progress view tracking quality checks, face cropping, scope validation, CNN inference, cross-checking, and report generation.
- **📊 Skin Analysis Results (`screen_results`)**
  - Interactive 4-class EfficientNet-B0 probability chart (`Plotly`), 3-state Gemini Cross-Check status (`Consistent`, `Inconsistent`, `Unable to Verify` with visual alternative callouts), AM/PM routines, and downloadable **JSON** and **PDF** reports.
- **🧴 Skincare Product Recommendations (`screen_products`)**
  - Ingredient-filtered recommendations grounded in `products.csv` and live Pakistani Shopify stores (`jenpharm.com`, `accufixcosmetics.com`, `conaturalintl.com`, `organictraveller.store`) with verified **PKR (`₨`)** pricing, availability, and direct `Buy Now →` links.
- **🛡️ Ingredient & Product Suitability Checker (`screen_compat`)**
  - Evaluates uploaded product label photos or entered product names/ingredients against the user's skin context (`Suitable`, `Use with Caution`, `Not Recommended`) and suggests safer alternatives.
- **📈 Skin Progress Tracking (`screen_progress`)**
  - Compares assessment history and visualizes changes over time.

---

## Application Screenshots

### 1. Home Screen (`screen_home`)
![GLOWRA-AI Home Screen](assets/home_screen.jpg)
*GLOWRA-AI Home interface featuring the rose/mauve/ivory design system, top 8-screen navigation bar, Light/Dark mode toggle, Standard & Post-Procedure assessment cards, and 3D holographic scanner preview.*

### 2. Other Application Modules
| Module | Screen ID | Screenshot Status |
|---|---|---|
| Standard Skin Assessment | `screen_assessment` | *Screenshot placeholder — run locally at `http://127.0.0.1:7860/`* |
| Post-Procedure Assessment | `screen_post_proc` | *Screenshot placeholder — run locally at `http://127.0.0.1:7860/`* |
| AI Scan Progress | `screen_scanning` | *Screenshot placeholder — run locally at `http://127.0.0.1:7860/`* |
| Results Dashboard | `screen_results` | *Screenshot placeholder — run locally at `http://127.0.0.1:7860/`* |
| Pakistani Skincare Products | `screen_products` | *Screenshot placeholder — run locally at `http://127.0.0.1:7860/`* |
| Product Suitability Check | `screen_compat` | *Screenshot placeholder — run locally at `http://127.0.0.1:7860/`* |
| Progress Tracker | `screen_progress` | *Screenshot placeholder — run locally at `http://127.0.0.1:7860/`* |

---

## Technology Stack

| Category | Technologies |
|---|---|
| **Frontend / UI** | Gradio (`>=6.8,<7`), custom HTML5/CSS3 (`ui_theme.py`, `ui_components.py`), Plotly (`>=5.24`), Lucide inline SVGs |
| **Backend** | Python (`3.11+`), `python-dotenv` (`>=1.0`) |
| **AI / Machine Learning** | PyTorch (`>=2.5,<2.7`), TorchVision (`>=0.20,<0.22`) — fine-tuned **EfficientNet-B0** (`models/best_skin_model.pth`) |
| **Image Processing** | OpenCV Headless (`>=4.10,<5`), Pillow (`>=10.3`), NumPy (`<2.3`) |
| **Generative AI** | Google GenAI SDK (`google-genai>=1.0`) with Gemini Vision (`gemini-3.1-flash-lite-preview` + fallback models) & Pydantic (`>=2.8`) structured schemas |
| **Data & Reporting** | Pandas (`>=2.2`), `products.csv`, live Shopify JSON store matching, ReportLab (`>=4.0`) PDF generation |
| **Testing & Packaging** | `pytest` (`tests/test_skin_advisor.py`), Git LFS (`*.pth` model weights), Hugging Face Spaces (`sdk: gradio`) |

---

## AI Architecture

GLOWRA-AI processes every Standard Skin Assessment through a multi-stage verification pipeline before generating skincare recommendations:

```mermaid
flowchart LR
    A["Facial Photo + User Profile"] --> B{"Urgent Red-Flag\nShort-Circuit?"}
    B -- "Yes" --> Z["Halt AI & Advise\nUrgent Medical Care"]
    B -- "No" --> C["OpenCV Quality Gate\n(Size, Brightness, Blur)"]
    C -- "Fail" --> Y["Request Clearer Photo"]
    C -- "Pass" --> D["Haar Cascade\nFace Crop"]
    D --> E["Gemini Scope Gate\n(Facial & 4-Class Scope)"]
    E -- "Uncertain / Outside Scope" --> X["Stop & Recommend\nDermatologist / Retry"]
    E -- "Supported" --> F["EfficientNet-B0\n4-Class Softmax"]
    F --> G["Gemini Visual Cross-Check\n& Catalog Ranking"]
    G --> H["PKR Store Enrichment\n& JSON / PDF Report"]
```

1. **Image Input & Safety Gate**: Photos are EXIF-normalized and converted to RGB. Urgent red flags (*trouble breathing*, *swelling near eyes/lips*) bypass AI classification immediately.
2. **Quality Validation (`quality_gate.py`)**: Checks minimum side (`≥ 96px`), mean luminance (`45.0–225.0`), and Laplacian variance (`≥ 8.0`).
3. **Face Detection (`quality_gate.py`)**: Detects and crops the primary facial region (20% padding) using OpenCV Haar cascades, falling back to the full frame for valid facial close-ups.
4. **Scope Gate (`gemini_advisor.py`)**: Gemini Vision verifies facial skin and classifies scope into `supported_category`, `uncertain_unable_to_verify`, or `outside_supported_scope`.
5. **EfficientNet-B0 Classification (`inference.py`)**: Resizes to `224×224`, normalizes with ImageNet mean/std, and computes 4-class probabilities (`acne`, `eczema`, `normal`, `pigmentation`).
6. **Cross-Check & Recommendations (`gemini_advisor.py`, `catalog_loader.py`, `ecommerce_catalog.py`)**: Compares the CNN output against visual evidence (`consistent`, `inconsistent`, `unable_to_verify`), merges catalog candidates for both the model class and scope hint if they disagree, and enriches top-3 picks with verified PKR prices and purchase URLs.

---

## Project Structure

```text
skin_advisor/
├── app.py                     # Gradio UI entrypoint, 8-screen navigation & pipelines
├── config.py                  # Model hyperparameters, thresholds, Gemini config & UI lists
├── requirements.txt           # CPU-compatible Python dependencies
├── render.yaml                # Render deployment blueprint
├── .env.example               # Template for GEMINI_API_KEY environment variable
├── .gitattributes             # Git LFS tracking for *.pth model weights
├── .gitignore                 # Excludes .env, caches, and local artifacts
├── core/                      # Backend AI, vision, catalog & PDF modules
│   ├── __init__.py
│   ├── quality_gate.py        # OpenCV blur/exposure checks & Haar-cascade face cropping
│   ├── inference.py           # EfficientNet-B0 loader, preprocessing & Plotly bar chart
│   ├── gemini_advisor.py      # Gemini scope gate, cross-check, compatibility & post-procedure AI
│   ├── catalog_loader.py      # data/products.csv loader & safety-aware candidate filtering
│   ├── ecommerce_catalog.py   # Verified Pakistani Shopify store matching & PKR pricing
│   └── pdf_report.py          # ReportLab PDF generator for Standard & Post-Procedure reports
├── ui/                        # Gradio UI theme & component renderers
│   ├── __init__.py
│   ├── ui_theme.py            # Rose/mauve/ivory CSS design system & Light/Dark mode styles
│   └── ui_components.py       # HTML/SVG renderers for all 8 Gradio screens
├── data/
│   └── products.csv           # Curated skincare product catalog
├── assets/
│   ├── face_3d.png            # Hero facial visualization asset
│   └── home_screen.jpg        # Application Home screen screenshot
├── docs/
│   └── Project_Proposal.docx  # Project proposal document
├── models/
│   └── best_skin_model.pth    # Fine-tuned EfficientNet-B0 weights (Git LFS)
└── tests/
    └── test_skin_advisor.py   # Automated pytest suite (10 tests)
```

---

## Installation and Setup

### Prerequisites
- Python **3.11+**
- Git and Git LFS (required to pull `models/best_skin_model.pth`)
- A Google Gemini API key (`GEMINI_API_KEY`)

### 1. Clone the Repository
```bash
git clone https://github.com/ShumailaMaryam062/Glowra-AI.git
cd Glowra-AI
git lfs pull
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the project root directory (never commit `.env` — it is excluded by `.gitignore`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. Run the Application
```bash
python app.py
```
Open `http://127.0.0.1:7860/` in your browser.

### 6. Run Tests
```bash
python -m pytest tests/test_skin_advisor.py -v
```

---

## Environment Variables

| Variable | Purpose | Required |
|---|---|---|
| `GEMINI_API_KEY` | Authenticates requests to Google Gemini API for scope gating, visual cross-checking, post-procedure comparison, product compatibility, and the Q&A assistant. | **Yes** (for Gemini AI stages; local OpenCV quality gate and EfficientNet-B0 inference run without it) |

---

## How to Use

1. **Launch & Choose Mode**: Open `http://127.0.0.1:7860/` and select **Standard Assessment** or **Post-Procedure Care** from the Home screen or top navigation bar.
2. **Upload & Verify Photo**: Drag and drop a well-lit facial photo (or use webcam capture). Inspect the live **Image Preview** and **Image Quality Check** card before submitting.
3. **Add Context**: Optionally select your skin type, symptom duration, concerns, preferences, or safety symptoms (for Post-Procedure, add procedure type, timeline, and optional baseline photo/history).
4. **Analyze & Review**: Click **Analyze My Skin** (or **Start Assessment**), follow the 6-stage AI Scan, and review your **Results** dashboard, **Products** (PKR pricing & `Buy Now →` links), and downloadable **JSON/PDF** reports.
5. **Check Products & Track Progress**: Use **Product Check** to evaluate any skincare product against your skin profile, and **Progress** to compare assessments over time.

---

## Safety and Privacy

- **Educational Purpose Only**: GLOWRA-AI is not a medical device and does not diagnose skin diseases or replace a qualified dermatologist.
- **Safety Gates**: Urgent red-flag symptoms immediately suppress cosmetic product recommendations and advise urgent medical evaluation. Post-procedure recommendations are also withheld within the first 24 hours after a procedure.
- **Image Handling**: Uploaded photos are processed in-session for OpenCV quality checks and EfficientNet-B0 inference, and transmitted to Google's Gemini API for visual verification and recommendations. GLOWRA-AI does not maintain a permanent server-side user photo database.

---

## Current Limitations

- **Small Classifier Validation Set**: EfficientNet-B0 was validated on 111 images (~82% validation accuracy, 0.82 macro F1) across only 4 classes (*Acne, Eczema, Normal, Pigmentation*).
- **External API & Network Dependency**: Gemini Vision stages require a valid `GEMINI_API_KEY` and internet access; live PKR store links depend on public Shopify catalog endpoints.
- **Session-Based State**: Assessment history and progress comparisons live in the active Gradio session rather than a persistent multi-user database.

---

## Future Improvements

- Expand EfficientNet-B0 training data across more diverse skin tones and lighting conditions.
- Add persistent user accounts and encrypted database storage for longitudinal progress tracking.
- Capture and embed screenshots for all 8 screens and mobile responsive viewports in this README.

---

## Contributing

Contributions are welcome via standard GitHub pull requests:

1. Fork the repository and create a feature branch (`git checkout -b feature/your-feature`).
2. Keep existing safety gates and assessment logic intact.
3. Run `python -m pytest tests/test_skin_advisor.py -v` to ensure all tests pass.
4. Open a pull request describing your changes clearly.

---

## License

No `LICENSE` file is currently included in this repository. All rights remain with the repository owner until a license is explicitly added.

---

## Acknowledgements

- [PyTorch](https://pytorch.org/) & [TorchVision](https://pytorch.org/vision/) — EfficientNet-B0 inference
- [Gradio](https://www.gradio.app/) — Interactive multi-screen web interface
- [Google Gemini API (`google-genai`)](https://ai.google.dev/) — Multimodal scope gating, visual cross-checking, and structured skincare guidance
- [OpenCV](https://opencv.org/) — Local image quality validation and Haar-cascade face detection
- [Pydantic](https://docs.pydantic.dev/), [Plotly](https://plotly.com/python/), and [ReportLab](https://www.reportlab.com/) — Schema validation, charts, and PDF reporting

---

## Author

**ShumailaMaryam062**
- GitHub: [@ShumailaMaryam062](https://github.com/ShumailaMaryam062/Glowra-AI)
