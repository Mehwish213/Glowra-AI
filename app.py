"""GLOWRA-AI - Multi-screen luxury Gradio app (pipeline orchestration + UI)."""
from __future__ import annotations

import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from PIL import Image, ImageOps

import config
import gemini_advisor as ga
import pdf_report
import quality_gate
import ui_components as ui
import ui_theme

load_dotenv()  # local .env; on Hugging Face Spaces use a Secret named GEMINI_API_KEY
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("skin_advisor")

NONE = "None"
PROCEDURAL_SKIN = "Procedural Skin"
DURATION_PLACEHOLDER = "Select duration (optional)"
SCREENS = ("home", "assessment", "scanning", "results", "products", "compat", "progress")


def infer_procedural_skin_type(wash_feel: str | None, reaction: str | None, pores: str | None) -> str:
    """Deterministic procedural skin-type classifier from 3 clinical intake signals."""
    if reaction == "Stings, flushes, or turns red easily":
        return "Sensitive"
    if wash_feel == "Tight / Flaky":
        return "Dry"
    if wash_feel == "Shiny all over" or pores == "Large pores & midday shine":
        return "Oily"
    if wash_feel == "Shiny T-zone, normal/dry cheeks" or pores == "Medium pores on nose/forehead only":
        return "Combination"
    if pores == "Small / barely visible pores":
        return "Dry"
    return "Normal"


def apply_procedural_quiz(wash_feel, reaction, pores):
    inferred = infer_procedural_skin_type(wash_feel, reaction, pores)
    badge = f'<div style="font-size:12.5px; color:var(--sa-ink); padding:6px 10px; background:#FDEBF2; border-radius:10px;">✦ Procedural Skin Type: <strong>{inferred}</strong></div>'
    return inferred, badge


def _resolve_skin_type(skin_type, wash_feel, reaction, pores) -> tuple[str, bool]:
    if skin_type == PROCEDURAL_SKIN or (not skin_type and any([wash_feel, reaction, pores])):
        return infer_procedural_skin_type(wash_feel, reaction, pores), True
    return (skin_type or NONE), False


# ------------------------------------------------------------------ helpers
def _answers(skin_type, symptoms, pain, skip_pain, duration, red_flags, user_instructions: str = "") -> dict:
    clean_duration = NONE if (not duration or duration == DURATION_PLACEHOLDER) else duration
    return {
        "Skin type": skin_type or NONE,
        "Symptoms": list(symptoms) if symptoms else NONE,
        "Pain severity (0-10)": NONE if skip_pain else int(pain),
        "Symptom duration": clean_duration,
        "Red-flag symptoms": list(red_flags) if red_flags else NONE,
        "Custom preferences": (user_instructions or "").strip() or NONE,
    }


def build_report(pred, answers: dict, face_found: bool, quality: quality_gate.QualityResult) -> dict:
    red = answers["Red-flag symptoms"]
    red_list = [] if red == NONE else red
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "detected_condition": {
            "class": config.DISPLAY_NAMES[pred.top_class],
            "confidence": round(pred.confidence, 4),
            "low_confidence": pred.low_confidence,
        },
        "class_scores": {config.DISPLAY_NAMES[c]: round(pred.scores[c], 4) for c in config.CLASS_NAMES},
        "user_assessment": answers,
        "red_flag_status": {
            "any_red_flag": bool(red_list),
            "selected": red_list,
            "urgent_care_flag": bool(set(red_list) & config.URGENT_RED_FLAGS),
        },
        "image_checks": {
            "blur_score": round(quality.blur_score, 1),
            "mean_brightness": round(quality.brightness, 1),
            "face_cropped": face_found,
        },
        "model_info": {
            "architecture": "EfficientNet-B0 (torchvision)",
            "val_accuracy": config.VAL_METRICS["val_accuracy"],
            "val_macro_f1": config.VAL_METRICS["macro_f1"],
        },
    }


def local_escalation_reasons(answers: dict, pred) -> list[str]:
    reasons = []
    red = answers["Red-flag symptoms"]
    if red != NONE:
        reasons.append("you selected serious symptoms (" + ", ".join(red) + ")")
    if answers["Pain severity (0-10)"] != NONE and answers["Pain severity (0-10)"] >= config.HIGH_PAIN_THRESHOLD:
        reasons.append(f"your reported pain is high ({answers['Pain severity (0-10)']}/10)")
    if answers["Symptom duration"] in config.LONG_DURATION:
        reasons.append("the symptoms have lasted more than a month")
    if pred.low_confidence:
        reasons.append("the model's confidence is low")
    return reasons


def _save_report_file(report: dict) -> str:
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix="_glowra_ai_report.json", delete=False, encoding="utf-8"
    )
    json.dump(report, tmp, indent=2, ensure_ascii=False)
    tmp.close()
    return tmp.name


def _screen_updates(target: str):
    return tuple(gr.update(visible=(s == target)) for s in SCREENS)


def _nav_class_updates(target: str):
    return tuple(
        gr.update(elem_classes=["sa-nav-btn-active" if s == target else "sa-nav-btn"])
        for s in SCREENS
    )


def navigate_to(target: str):
    return _screen_updates(target) + _nav_class_updates(target)


# ------------------------------------------------------------------ pipeline
def run_pipeline(image, skin_type, wash_feel, reaction, pores, symptoms, pain, skip_pain, duration, red_flags, user_instructions):
    """Generator running the 6 real backend stages and streaming live UI updates."""
    # Form validation before leaving Screen 2
    if image is None:
        val_html = (
            '<div class="sa-alert-error">'
            "<strong>Photo required:</strong> Please upload or capture a clear facial skin photo before starting analysis."
            "</div>"
        )
        yield (
            val_html,
            gr.update(),  # scan_html
            gr.update(visible=False),  # scan_back_btn
            gr.update(),  # results_top_html
            gr.update(),  # plot
            gr.update(),  # results_cards_html
            gr.update(),  # report_json
            gr.update(),  # download_btn
            gr.update(),  # download_pdf_btn
            gr.update(),  # products_html
            gr.update(),  # products_pdf_btn
            gr.update(),  # latest_report_state
            *_screen_updates("assessment"),
            *_nav_class_updates("assessment"),
        )
        return

    resolved_skin, _ = _resolve_skin_type(skin_type, wash_feel, reaction, pores)
    answers = _answers(resolved_skin, symptoms, pain, skip_pain, duration, red_flags, user_instructions=user_instructions)
    img = ImageOps.exif_transpose(
        Image.fromarray(image) if not isinstance(image, Image.Image) else image
    ).convert("RGB")
    img_uri = ui.pil_to_data_uri(img)

    def _yield_scan(stage_idx: int, pct: int, note: str, err_title: str | None = None, err_msg: str | None = None):
        return (
            "",  # clear validation
            ui.render_scanning_stage(img_uri, stage_idx, pct, note, err_title, err_msg),
            gr.update(visible=bool(err_title)),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            *_screen_updates("scanning"),
            *_nav_class_updates("scanning"),
        )

    # Stage 1: Checking Image Quality
    yield _yield_scan(0, 12, "Checking image resolution, exposure, and sharpness...")
    q = quality_gate.assess_quality(img)
    if not q.passed:
        yield _yield_scan(0, 12, "Quality check failed.", "Image Quality Check Failed", q.message)
        return

    # Stage 2: Detecting Facial Region
    yield _yield_scan(1, 28, "Detecting facial region and preparing crop...")
    crop = quality_gate.detect_and_crop_face(img)

    # Stage 3: Validating Skin Assessment (Gemini scope gate + user assessment)
    yield _yield_scan(2, 45, "Validating facial scope and assessment inputs with Gemini...")
    try:
        gate = ga.check_scope(img)
    except ga.GeminiError as e:
        log.error("scope gate failed [%s]: %s", e.error_code, e)
        titles = {
            "missing_api_key": "API Key Not Configured",
            "auth_error": "API Authentication Failed",
            "permission_denied": "API Permission Denied",
            "model_not_found": "Model Not Found",
            "rate_limit": "Verification Rate-Limited",
            "timeout": "Verification Timed Out",
            "invalid_argument": "Invalid Verification Request",
            "invalid_image": "Invalid Image",
        }
        yield _yield_scan(
            2, 45, "Verification failed.",
            titles.get(e.error_code, "Verification Unavailable"),
            e.user_message or "I couldn't verify that this is a suitable facial image because the AI verification service is unavailable. Please try again in a moment.",
        )
        return
    block = ga.gate_message(gate)
    if block:
        yield _yield_scan(2, 45, "Image not supported.", "Image Not Supported", block)
        return

    # Stage 4: Running EfficientNet-B0 Model
    yield _yield_scan(3, 66, "Running EfficientNet-B0 4-class dermatology classifier...")
    import inference  # lazy import so UI starts fast

    pred = inference.predict(crop.image)
    fig = inference.score_chart(pred)

    # Stage 5: Gemini Visual Cross-Check + Ingredient & Usage Recommendations
    yield _yield_scan(4, 84, "Cross-checking visual findings and building ingredient & usage routine...")
    report = build_report(pred, answers, crop.face_found, q)
    reasons = local_escalation_reasons(answers, pred)
    adv = None
    recs: list[dict] = []
    try:
        adv = ga.cross_check_and_recommend(crop.image if crop.face_found else img, report)
        recs = ga.enrich_recommendations(adv)
        report["gemini_cross_check"] = {**adv.model_dump(mode="json"), "recommendations": recs}
    except ga.GeminiError as e:
        log.error("advisor failed [%s]: %s", e.error_code, e)
        report["gemini_cross_check"] = {"error": "unavailable"}

    # Stage 6: Preparing Skin Report & PDF Summary
    yield _yield_scan(5, 100, "Finalizing your Skin Report, PDF summary, and routine...")
    report_path = _save_report_file(report)
    pdf_path = pdf_report.generate_pdf_report(report, adv, recs)
    results_top_html = ui.render_results_top_and_bars(report, pred, adv, img_uri, reasons)
    results_cards_html = ui.render_results_detail_cards(report, adv, reasons)
    products_html = ui.render_products_screen(recs, adv)

    yield (
        "",
        ui.render_scanning_stage(img_uri, 6, 100, "Analysis complete."),
        gr.update(visible=False),
        results_top_html,
        fig,
        results_cards_html,
        report,
        gr.update(value=report_path, visible=True),
        gr.update(value=pdf_path, visible=True),
        products_html,
        gr.update(value=pdf_path, visible=True),
        report,
        *_screen_updates("results"),
        *_nav_class_updates("results"),
    )


def run_product_check(
    compat_face_img,
    assess_face_img,
    product_img,
    product_notes: str,
    latest_report: dict | None,
    skin_type: str | None,
    wash_feel: str | None,
    reaction: str | None,
    pores: str | None,
    symptoms: list[str] | None,
):
    face_raw = compat_face_img if compat_face_img is not None else assess_face_img
    if face_raw is None and not latest_report:
        return (
            '<div class="sa-alert-error"><strong>Skin context required:</strong> Please upload a facial photo '
            '(here or on the Assessment tab) or run a Skin Assessment first so we can check product compatibility.</div>'
        )
    if product_img is None and not (product_notes or "").strip():
        return (
            '<div class="sa-alert-error"><strong>Product required:</strong> Please upload a product photo '
            'or enter the product name / ingredients.</div>'
        )

    face_pil = None
    if face_raw is not None:
        face_pil = ImageOps.exif_transpose(
            Image.fromarray(face_raw) if not isinstance(face_raw, Image.Image) else face_raw
        ).convert("RGB")
    prod_pil = None
    if product_img is not None:
        prod_pil = ImageOps.exif_transpose(
            Image.fromarray(product_img) if not isinstance(product_img, Image.Image) else product_img
        ).convert("RGB")

    resolved_skin, _ = _resolve_skin_type(skin_type, wash_feel, reaction, pores)
    if latest_report:
        cond = latest_report["detected_condition"]["class"]
        ctx_skin = latest_report["user_assessment"].get("Skin type", resolved_skin)
        ctx_sym = latest_report["user_assessment"].get("Symptoms", symptoms or [])
    else:
        cond = "Normal"
        ctx_skin = resolved_skin
        ctx_sym = list(symptoms) if symptoms else []

    skin_context = {
        "predicted_condition": cond,
        "skin_type": ctx_skin,
        "symptoms": ctx_sym if isinstance(ctx_sym, list) else [],
    }
    try:
        res = ga.check_product_compatibility(face_pil, prod_pil, product_notes or "", skin_context)
    except ga.GeminiError as e:
        log.error("product compatibility check failed [%s]: %s", e.error_code, e)
        return (
            f'<div class="sa-alert-error"><strong>Compatibility check unavailable:</strong> '
            f'{e.user_message or "The Gemini service could not be reached right now. Please try again in a moment."}</div>'
        )
    return ui.render_compatibility_result(res, skin_context)


def run_routine_conflict_check(
    products_text: str,
    latest_report: dict | None,
    skin_type: str | None,
    wash_feel: str | None,
    reaction: str | None,
    pores: str | None,
    symptoms: list[str] | None,
):
    if not (products_text or "").strip() or len([l for l in products_text.splitlines() if l.strip()]) < 2:
        return (
            '<div class="sa-alert-error"><strong>Enter at least 2 products:</strong> '
            'List 2–4 skincare products (one per line) to check for active-ingredient conflicts.</div>'
        )
    resolved_skin, _ = _resolve_skin_type(skin_type, wash_feel, reaction, pores)
    if latest_report:
        cond = latest_report["detected_condition"]["class"]
        ctx_skin = latest_report["user_assessment"].get("Skin type", resolved_skin)
        ctx_sym = latest_report["user_assessment"].get("Symptoms", symptoms or [])
    else:
        cond = "Normal"
        ctx_skin = resolved_skin
        ctx_sym = list(symptoms) if symptoms else []
    skin_context = {
        "predicted_condition": cond,
        "skin_type": ctx_skin,
        "symptoms": ctx_sym if isinstance(ctx_sym, list) else [],
    }
    try:
        res = ga.check_routine_conflicts(products_text, skin_context)
    except ga.GeminiError as e:
        log.error("routine conflict check failed [%s]: %s", e.error_code, e)
        return f'<div class="sa-alert-error"><strong>Check unavailable:</strong> {e.user_message}</div>'
    return ui.render_routine_conflict_result(res)


def run_follow_up_chat(question: str, history: list[dict] | None, latest_report: dict | None):
    hist = list(history or [])
    q = (question or "").strip()
    if not q:
        return hist, ""
    try:
        ans = ga.ask_follow_up(q, latest_report, hist)
    except ga.GeminiError as e:
        ans = f"⚠️ {e.user_message}"
    hist.append({"role": "user", "content": q})
    hist.append({"role": "assistant", "content": ans})
    return hist, ""


def _load_json_report(filepath: str | None) -> dict | None:
    if not filepath:
        return None
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "class_scores" not in data or "detected_condition" not in data:
        raise ValueError("Invalid GLOWRA-AI report JSON structure.")
    return data


def run_progress_compare(prev_file: str | None, curr_file: str | None, latest_report: dict | None):
    if not prev_file:
        return (
            '<div class="sa-alert-error"><strong>Previous report required:</strong> '
            'Upload a previous GLOWRA-AI <code>.json</code> report to compare progress.</div>',
            None,
        )
    try:
        prev_rep = _load_json_report(prev_file)
        curr_rep = _load_json_report(curr_file) if curr_file else latest_report
    except Exception as e:
        return f'<div class="sa-alert-error"><strong>Invalid JSON file:</strong> {e}</div>', None

    if not curr_rep:
        return (
            '<div class="sa-alert-error"><strong>Current report missing:</strong> '
            'Run a new Skin Assessment first or upload a second <code>.json</code> report.</div>',
            None,
        )
    return ui.render_progress_comparison(prev_rep, curr_rep), ui.progress_chart(prev_rep, curr_rep)


def toggle_qa_drawer(is_open: bool):
    new_state = not bool(is_open)
    return new_state, gr.update(visible=new_state)


def close_qa_drawer():
    return False, gr.update(visible=False)


# ------------------------------------------------------------------ UI
with gr.Blocks(title="GLOWRA-AI", fill_width=True) as demo:
    latest_report_state = gr.State(None)
    qa_open_state = gr.State(False)

    # Floating Glassmorphic Top Navigation Bar (single-row segmented pill)
    with gr.Row(elem_id="sa-navbar", elem_classes=["sa-nav-shell"]):
        gr.HTML(ui.brand_header_html(), elem_id="sa-nav-brand", elem_classes=["sa-nav-brand-wrap"])
        with gr.Row(elem_id="sa-nav-pills", elem_classes=["sa-nav-pills"]):
            nav_home = gr.Button("Home", size="sm", scale=0, min_width=0, elem_id="sa-btn-home", elem_classes=["sa-nav-btn-active"])
            nav_assess = gr.Button("Assessment", size="sm", scale=0, min_width=0, elem_id="sa-btn-assess", elem_classes=["sa-nav-btn"])
            nav_scan = gr.Button("AI Scan", size="sm", scale=0, min_width=0, elem_id="sa-btn-scan", elem_classes=["sa-nav-btn"])
            nav_results = gr.Button("Results", size="sm", scale=0, min_width=0, elem_id="sa-btn-results", elem_classes=["sa-nav-btn"])
            nav_products = gr.Button("Products", size="sm", scale=0, min_width=0, elem_id="sa-btn-products", elem_classes=["sa-nav-btn"])
            nav_compat = gr.Button("Product Check", size="sm", scale=0, min_width=0, elem_id="sa-btn-compat", elem_classes=["sa-nav-btn"])
            nav_progress = gr.Button("Progress", size="sm", scale=0, min_width=0, elem_id="sa-btn-progress", elem_classes=["sa-nav-btn"])
        with gr.Row(elem_id="sa-nav-right", elem_classes=["sa-nav-right"]):
            gr.HTML(
                '<div class="sa-status-pill" title="Skin Health: Ready"><span class="sa-status-dot"></span>'
                '<strong>Ready</strong></div>'
            )
            theme_btn = gr.Button("🌙", size="sm", scale=0, min_width=38, elem_id="sa-theme-toggle-btn")
            nav_cta = gr.Button("Start Analysis →", size="sm", scale=0, min_width=0, elem_id="sa-btn-cta", elem_classes=["sa-btn-primary"])

    # ---------------- MAIN CONTENT AREA ----------------
    with gr.Column(elem_id="sa-main-content"):
            # ---------------- SCREEN 1: HOME PAGE ----------------
            with gr.Column(visible=True) as screen_home:
                with gr.Row(equal_height=True):
                    with gr.Column(scale=6):
                        gr.HTML(
                            """
                            <div style="padding: 12px 8px 0 0;">
                              <span class="sa-eyebrow">✦ AI-Powered Skin Analysis</span>
                              <h1 class="sa-h1">Understand Your Skin.<br><em>Discover Better Care.</em></h1>
                              <p class="sa-subtitle" style="max-width:520px; margin-bottom:24px;">
                                Get instant AI-assisted facial skin assessment, Gemini visual cross-checking,
                                and personalized Pakistani skincare recommendations with a full AM/PM routine.
                              </p>
                            </div>
                            """
                        )
                        with gr.Row():
                            home_start_btn = gr.Button("Start Skin Analysis →", elem_classes=["sa-btn-primary"])
                            home_how_btn = gr.Button("▶ How It Works", elem_classes=["sa-btn-secondary"])
                        gr.HTML(
                            """
                            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(125px, 1fr)); gap:12px; margin-top:24px;">
                              <div class="sa-feature-pill">
                                <div style="font-size:20px;">👩‍🔬</div>
                                <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-top:4px;">AI Analysis</div>
                                <div style="font-size:11px; color:var(--sa-muted);">Deep Learning</div>
                              </div>
                              <div class="sa-feature-pill">
                                <div style="font-size:20px;">🛡️</div>
                                <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-top:4px;">Trusted & Safe</div>
                                <div style="font-size:11px; color:var(--sa-muted);">Your Privacy First</div>
                              </div>
                              <div class="sa-feature-pill">
                                <div style="font-size:20px;">⚡</div>
                                <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-top:4px;">Instant Results</div>
                                <div style="font-size:11px; color:var(--sa-muted);">In Seconds</div>
                              </div>
                              <div class="sa-feature-pill">
                                <div style="font-size:20px;">☆</div>
                                <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-top:4px;">Personalized</div>
                                <div style="font-size:11px; color:var(--sa-muted);">Skincare Tips</div>
                              </div>
                            </div>
                            <div style="display:flex; align-items:center; gap:14px; margin-top:20px; padding:10px 14px; background:rgba(255,255,255,0.65); border-radius:20px; border:1px solid rgba(255,255,255,0.9); width:fit-content;">
                              <svg width="48" height="44" viewBox="0 0 60 52" fill="none">
                                <ellipse cx="30" cy="46" rx="24" ry="5" fill="#E9DCE3"/>
                                <rect x="13" y="20" width="34" height="24" rx="8" fill="#F8C8DC" stroke="#E63E7A" stroke-width="1.3"/>
                                <path d="M18 20 C22 10 38 10 42 20 Z" fill="#FFFFFF"/>
                              </svg>
                              <div style="font-size:12px; color:var(--sa-muted);">
                                <strong style="color:var(--sa-ink);">Botanical & Clinical Care</strong><br>
                                Real EfficientNet-B0 + Gemini Vision pipeline
                              </div>
                            </div>
                            """
                        )
                    with gr.Column(scale=6):
                        gr.HTML(ui.render_home_hero_right())
                gr.HTML(ui.render_home_how_it_works())

            # ---------------- SCREEN 2: SKIN ASSESSMENT PAGE ----------------
            with gr.Column(visible=False) as screen_assessment:
                with gr.Row(equal_height=False):
                    # Left Side: 3D Facial Visualization + Tips
                    with gr.Column(scale=5):
                        gr.HTML(ui.render_assessment_left())

                    # Right Side: Spacious Multi-Step Assessment Form
                    with gr.Column(scale=7, elem_classes=["sa-form-panel"]):
                        gr.HTML(
                            """
                            <div style="margin-bottom:14px;">
                              <span class="sa-eyebrow">Step 1–3 · Clinical & Cosmetic Intake</span>
                              <h2 class="sa-h2" style="margin-top:10px;">Skin Assessment</h2>
                              <p class="sa-subtitle" style="font-size:13.5px;">
                                Upload a facial photo and share your skin profile. Your photo is sent to Google's Gemini API for verification and cross-checking.
                              </p>
                            </div>
                            """
                        )
                        validation_msg = gr.HTML("")
                        with gr.Column(elem_classes=["sa-upload-zone"]):
                            image = gr.Image(
                                label="Step 1 · Facial Skin Photo (drag & drop, upload, or webcam)",
                                type="pil",
                                sources=["upload", "webcam"],
                                interactive=True,
                                height=280,
                            )

                        gr.HTML('<div style="height:8px;"></div>')
                        with gr.Row():
                            skin_type = gr.Dropdown(
                                config.SKIN_TYPES + [PROCEDURAL_SKIN],
                                value=PROCEDURAL_SKIN,
                                filterable=False,
                                label="Step 2 · Skin Type (select or use Procedural Skin)",
                            )
                            duration = gr.Dropdown(
                                [DURATION_PLACEHOLDER] + config.DURATIONS,
                                value=DURATION_PLACEHOLDER,
                                filterable=False,
                                label="Symptom Duration (optional)",
                            )

                        with gr.Accordion("Procedural Skin-Type Quiz (auto-calculates your skin type)", open=False):
                            with gr.Row():
                                wash_feel = gr.Dropdown(
                                    ["Select post-wash feel...", "Tight / Flaky", "Balanced / Comfortable", "Shiny all over", "Shiny T-zone, normal/dry cheeks"],
                                    value="Select post-wash feel...",
                                    filterable=False,
                                    label="1. Skin feel 1 hr after washing",
                                )
                                reaction = gr.Dropdown(
                                    ["Select reaction...", "Rarely reacts", "Stings, flushes, or turns red easily"],
                                    value="Select reaction...",
                                    filterable=False,
                                    label="2. Reaction to new products",
                                )
                                pores = gr.Dropdown(
                                    ["Select pore & oil pattern...", "Small / barely visible pores", "Medium pores on nose/forehead only", "Large pores & midday shine"],
                                    value="Select pore & oil pattern...",
                                    filterable=False,
                                    label="3. Pores & midday oil",
                                )
                            proc_badge = gr.HTML("")

                        symptoms = gr.CheckboxGroup(
                            config.SYMPTOMS,
                            label="Reported Symptoms (select all that apply)",
                        )

                        with gr.Row():
                            pain = gr.Slider(0, 10, value=0, step=1, label="Pain Level (0–10)", scale=3)
                            skip_pain = gr.Checkbox(value=True, label="Skip pain question", scale=1)

                        red_flags = gr.CheckboxGroup(
                            config.RED_FLAGS,
                            label="Step 3 · Red-Flag / Serious Symptoms (Safety Check)",
                        )

                        user_instructions = gr.Textbox(
                            label="Custom Instructions / Preferences (optional)",
                            placeholder="e.g. Fragrance-free, budget-friendly, avoid retinol, local pharmacy options...",
                            lines=2,
                        )

                        gr.HTML('<div style="height:10px;"></div>')
                        go_btn = gr.Button("Analyze My Skin →", elem_classes=["sa-btn-primary"])

            # ---------------- SCREEN 3: AI ANALYSIS / SCANNING PAGE ----------------
            with gr.Column(visible=False) as screen_scanning:
                scan_html = gr.HTML(
                    ui.render_scanning_stage(
                        None, 0, 0, "Submit your assessment on the Assessment tab to begin live analysis."
                    )
                )
                with gr.Row():
                    scan_back_btn = gr.Button(
                        "← Return to Skin Assessment", visible=False, elem_classes=["sa-btn-secondary"]
                    )

            # ---------------- SCREEN 4: SKIN ANALYSIS RESULTS DASHBOARD ----------------
            with gr.Column(visible=False) as screen_results:
                results_top_html = gr.HTML(
                    '<div class="sa-card" style="text-align:center;"><h3 class="sa-h2">No Analysis Yet</h3>'
                    '<p class="sa-subtitle">Complete a Skin Assessment to view your AI dermatology results dashboard.</p></div>'
                )
                with gr.Row():
                    with gr.Column(scale=7, elem_classes=["sa-card"]):
                        plot = gr.Plot(label="EfficientNet-B0 Class Probabilities")
                    with gr.Column(scale=5, elem_classes=["sa-card"]):
                        gr.HTML(
                            """
                            <h3 style="font-family:var(--sa-serif); font-size:24px; margin:0 0 10px; color:var(--sa-ink);">
                              Export & Next Step
                            </h3>
                            <p class="sa-subtitle" style="font-size:13.5px; margin-bottom:18px;">
                              Download your complete structured JSON or PDF report (with AM/PM routine), or explore your personalized Pakistani skincare picks.
                            </p>
                            """
                        )
                        download_btn = gr.DownloadButton(
                            "Download Structured Report (JSON)",
                            visible=False,
                            elem_classes=["sa-btn-secondary"],
                        )
                        gr.HTML('<div style="height:8px;"></div>')
                        download_pdf_btn = gr.DownloadButton(
                            "Download Full Skin & Routine Report (PDF)",
                            visible=False,
                            elem_classes=["sa-btn-secondary"],
                        )
                        gr.HTML('<div style="height:10px;"></div>')
                        to_products_btn = gr.Button(
                            "View Personalized Skincare Picks →",
                            elem_classes=["sa-btn-primary"],
                        )
                results_cards_html = gr.HTML("")
                with gr.Accordion("Inspect Raw Structured JSON Report", open=False):
                    report_json = gr.JSON()

            # ---------------- SCREEN 5: PERSONALIZED PRODUCT RECOMMENDATIONS ----------------
            with gr.Column(visible=False) as screen_products:
                products_html = gr.HTML(
                    '<div class="sa-card" style="text-align:center;"><h3 class="sa-h2">Your Personalized Skincare Picks</h3>'
                    '<p class="sa-subtitle">Run an analysis first to receive tailored Pakistani skincare brand picks and your daily AM/PM routine.</p></div>'
                )
                with gr.Row():
                    products_back_btn = gr.Button("← Back to Results Dashboard", elem_classes=["sa-btn-secondary"])
                    products_pdf_btn = gr.DownloadButton(
                        "Download Full Summary & Routine (PDF)",
                        visible=False,
                        elem_classes=["sa-btn-secondary"],
                    )
                    products_new_btn = gr.Button("Start New Assessment →", elem_classes=["sa-btn-primary"])

            # ---------------- SCREEN 6: PRODUCT SUITABILITY / COMPATIBILITY CHECKER ----------------
            with gr.Column(visible=False) as screen_compat:
                gr.HTML(
                    """
                    <div style="margin-bottom:18px;">
                      <span class="sa-eyebrow">✦ Ingredient &amp; Skin Match Analyzer</span>
                      <h2 class="sa-h2" style="margin-top:10px;">Product Suitability Checker</h2>
                      <p class="sa-subtitle" style="font-size:14px;">
                        Upload any product bottle/label photo or enter its name and ingredients to check if it suits your skin.
                      </p>
                    </div>
                    """
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes=["sa-form-panel"]):
                        compat_product_img = gr.Image(
                            label="Upload ANY Product Photo (bottle or ingredient label)",
                            type="pil",
                            sources=["upload", "webcam"],
                            interactive=True,
                            height=210,
                        )
                        compat_notes = gr.Textbox(
                            label="Or Enter Product Name / Ingredients",
                            placeholder="e.g., Jenpharm MandelAC Face Wash, or paste ingredient list...",
                            lines=3,
                        )
                        compat_face_img = gr.Image(
                            label="Your Facial Photo (optional if already uploaded in Assessment)",
                            type="pil",
                            sources=["upload", "webcam"],
                            interactive=True,
                            height=180,
                        )
                        compat_check_btn = gr.Button("Check Product Compatibility →", elem_classes=["sa-btn-primary"])
                    with gr.Column(scale=7):
                        compat_result_html = gr.HTML(
                            '<div class="sa-card" style="text-align:center;">'
                            '<h3 class="sa-h2">Ready to Check</h3>'
                            '<p class="sa-subtitle">Upload a product photo or enter its name on the left to see whether it suits your skin, '
                            'flagged ingredients, and safer Pakistani brand alternatives if needed.</p></div>'
                        )

                gr.HTML('<div style="height:22px;"></div>')
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes=["sa-form-panel"]):
                        gr.HTML(
                            """
                            <span class="sa-eyebrow">✦ Routine Layering Safety</span>
                            <h3 class="sa-h2" style="font-size:26px; margin-top:8px;">Routine &amp; Ingredient Conflict Checker</h3>
                            <p class="sa-subtitle" style="font-size:13px; margin-bottom:10px;">
                              List 2–4 products you use together (one per line) to detect active clashes and get a safe AM/PM schedule.
                            </p>
                            """
                        )
                        routine_products_box = gr.Textbox(
                            label="Your Routine Products (2–4 lines)",
                            placeholder="1. Jenpharm MandelAC Face Wash\n2. Salicylic Acid 2% Serum\n3. Retinol 0.5% Night Cream",
                            lines=4,
                        )
                        routine_check_btn = gr.Button("Check Routine Conflicts →", elem_classes=["sa-btn-primary"])
                    with gr.Column(scale=7):
                        routine_result_html = gr.HTML(
                            '<div class="sa-card" style="text-align:center;">'
                            '<h3 class="sa-h2">Routine Conflict Analyzer</h3>'
                            '<p class="sa-subtitle">Enter 2–4 products on the left to check for Retinol, AHA/BHA, Vitamin C, or Benzoyl Peroxide clashes.</p></div>'
                        )

            # ---------------- SCREEN 7: BEFORE / AFTER SKIN PROGRESS TRACKER ----------------
            with gr.Column(visible=False) as screen_progress:
                gr.HTML(
                    """
                    <div style="margin-bottom:18px;">
                      <span class="sa-eyebrow">✦ Before &amp; After Skin Progress</span>
                      <h2 class="sa-h2" style="margin-top:10px;">Skin Progress Tracker</h2>
                      <p class="sa-subtitle" style="font-size:14px;">
                        Upload a previous GLOWRA-AI <code>.json</code> report to compare it against your current scan (or upload two saved reports).
                      </p>
                    </div>
                    """
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_classes=["sa-form-panel"]):
                        prev_json_file = gr.File(
                            label="Previous Scan Report (.json)",
                            file_types=[".json"],
                            type="filepath",
                        )
                        curr_json_file = gr.File(
                            label="Current Scan Report (.json — optional if you just ran an analysis)",
                            file_types=[".json"],
                            type="filepath",
                        )
                        compare_btn = gr.Button("Compare Skin Progress →", elem_classes=["sa-btn-primary"])
                    with gr.Column(scale=8):
                        progress_html = gr.HTML(
                            '<div class="sa-card" style="text-align:center;">'
                            '<h3 class="sa-h2">Upload a Previous Report</h3>'
                            '<p class="sa-subtitle">Compare 4-class confidence scores and symptoms over time.</p></div>'
                        )
                        progress_plot = gr.Plot(label="Before vs. After Class Probabilities")

    # ---------------- FLOATING BOTTOM-RIGHT Q&A CHATBOT WIDGET ----------------
    with gr.Column(elem_id="sa-qa-widget"):
        with gr.Column(visible=False, elem_id="sa-qa-drawer") as qa_drawer:
            with gr.Row(elem_id="sa-qa-header-row"):
                gr.HTML(
                    """
                    <div>
                      <div style="font-family:var(--sa-serif); font-size:19px; font-weight:700; color:var(--sa-ink);">
                        GLOWRA-<span style="color:#E63E7A; font-style:italic;">AI</span> Assistant
                      </div>
                      <div style="font-size:11px; color:var(--sa-muted);">Ask about your report, routine, or ingredients</div>
                    </div>
                    """
                )
                qa_close_btn = gr.Button("✕", size="sm", scale=0, min_width=32, elem_id="sa-qa-close-btn")
            qa_chatbot = gr.Chatbot(value=[], height=270, layout="bubble", show_label=False)
            with gr.Row():
                qa_input = gr.Textbox(
                    placeholder="Ask a skincare question...",
                    show_label=False,
                    scale=4,
                )
                qa_send_btn = gr.Button("Send", size="sm", scale=1, min_width=64, elem_classes=["sa-btn-primary"])
        qa_fab_btn = gr.Button("💬", size="sm", scale=0, min_width=58, elem_id="sa-qa-fab-btn")

    # ---------------- NAVIGATION & PIPELINE WIRING ----------------
    screen_outputs = [screen_home, screen_assessment, screen_scanning, screen_results, screen_products, screen_compat, screen_progress]
    nav_outputs = [nav_home, nav_assess, nav_scan, nav_results, nav_products, nav_compat, nav_progress]
    all_nav_targets = screen_outputs + nav_outputs

    nav_home.click(lambda: navigate_to("home"), outputs=all_nav_targets)
    nav_assess.click(lambda: navigate_to("assessment"), outputs=all_nav_targets)
    nav_scan.click(lambda: navigate_to("scanning"), outputs=all_nav_targets)
    nav_results.click(lambda: navigate_to("results"), outputs=all_nav_targets)
    nav_products.click(lambda: navigate_to("products"), outputs=all_nav_targets)
    nav_compat.click(lambda: navigate_to("compat"), outputs=all_nav_targets)
    nav_progress.click(lambda: navigate_to("progress"), outputs=all_nav_targets)

    for q_ctrl in (wash_feel, reaction, pores):
        q_ctrl.change(apply_procedural_quiz, inputs=[wash_feel, reaction, pores], outputs=[skin_type, proc_badge])

    compat_check_btn.click(
        run_product_check,
        inputs=[
            compat_face_img,
            image,
            compat_product_img,
            compat_notes,
            latest_report_state,
            skin_type,
            wash_feel,
            reaction,
            pores,
            symptoms,
        ],
        outputs=[compat_result_html],
    )
    routine_check_btn.click(
        run_routine_conflict_check,
        inputs=[routine_products_box, latest_report_state, skin_type, wash_feel, reaction, pores, symptoms],
        outputs=[routine_result_html],
    )
    qa_fab_btn.click(toggle_qa_drawer, inputs=[qa_open_state], outputs=[qa_open_state, qa_drawer], queue=False)
    qa_close_btn.click(close_qa_drawer, outputs=[qa_open_state, qa_drawer], queue=False)
    theme_btn.click(
        fn=None,
        inputs=None,
        outputs=None,
        js="""() => {
          const root = document.documentElement;
          const nextDark = !root.classList.contains('sa-dark');
          root.classList.toggle('sa-dark', nextDark);
          document.body.classList.toggle('sa-dark', nextDark);
          root.setAttribute('data-theme', nextDark ? 'dark' : 'light');
          localStorage.setItem('glowra-theme', nextDark ? 'dark' : 'light');
          const btn = document.querySelector('#sa-theme-toggle-btn button') || document.getElementById('sa-theme-toggle-btn');
          if (btn) btn.textContent = nextDark ? '☀️' : '🌙';
        }""",
    )
    qa_send_btn.click(
        run_follow_up_chat,
        inputs=[qa_input, qa_chatbot, latest_report_state],
        outputs=[qa_chatbot, qa_input],
    )
    qa_input.submit(
        run_follow_up_chat,
        inputs=[qa_input, qa_chatbot, latest_report_state],
        outputs=[qa_chatbot, qa_input],
    )
    compare_btn.click(
        run_progress_compare,
        inputs=[prev_json_file, curr_json_file, latest_report_state],
        outputs=[progress_html, progress_plot],
    )

    nav_cta.click(lambda: navigate_to("assessment"), outputs=all_nav_targets)
    home_start_btn.click(lambda: navigate_to("assessment"), outputs=all_nav_targets)
    home_how_btn.click(lambda: navigate_to("assessment"), outputs=all_nav_targets)
    scan_back_btn.click(lambda: navigate_to("assessment"), outputs=all_nav_targets)
    to_products_btn.click(lambda: navigate_to("products"), outputs=all_nav_targets)
    products_back_btn.click(lambda: navigate_to("results"), outputs=all_nav_targets)
    products_new_btn.click(lambda: navigate_to("assessment"), outputs=all_nav_targets)

    go_btn.click(
        run_pipeline,
        inputs=[image, skin_type, wash_feel, reaction, pores, symptoms, pain, skip_pain, duration, red_flags, user_instructions],
        outputs=[
            validation_msg,
            scan_html,
            scan_back_btn,
            results_top_html,
            plot,
            results_cards_html,
            report_json,
            download_btn,
            download_pdf_btn,
            products_html,
            products_pdf_btn,
            latest_report_state,
            *all_nav_targets,
        ],
    )

if __name__ == "__main__":
    demo.queue(max_size=8).launch(
        theme=gr.themes.Soft(primary_hue="pink", neutral_hue="slate"),
        css=ui_theme.CUSTOM_CSS,
        head=ui_theme.HEAD_HTML,
        js=ui_theme.THREE_JS_SCRIPT,
    )
