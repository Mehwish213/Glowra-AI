"""GLOWRA-AI - Multi-screen luxury Gradio app (pipeline orchestration + UI)."""
from __future__ import annotations

import html
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from PIL import Image, ImageOps

import config
from core import catalog_loader
from core import gemini_advisor as ga
from core import pdf_report
from core import quality_gate
from ui import ui_components as ui
from ui import ui_theme

load_dotenv()  # local .env; on Hugging Face Spaces use a Secret named GEMINI_API_KEY
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("skin_advisor")

NONE = "None"
SKIN_TYPE_PLACEHOLDER = "Select skin type (optional)"
DURATION_PLACEHOLDER = "Select duration (optional)"
SCREENS = ("home", "assessment", "post_proc", "scanning", "results", "products", "compat", "progress")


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


def _combine_red_flags(selected: list[str] | None, other_text: str | None) -> list[str]:
    out = [str(x).strip() for x in (selected or []) if str(x).strip()]
    extra = (other_text or "").strip()
    if extra and not any(x.lower() == extra.lower() for x in out):
        out.append(extra)
    return out


def _render_safety_notice(selected: list[str] | None, other_text: str | None) -> str:
    items = _combine_red_flags(selected, other_text)
    if not items:
        return (
            '<div class="sa-rf-notice sa-rf-notice-neutral">'
            "<strong>Safety Note:</strong> Selecting no symptoms does not confirm that a condition is medically safe. "
            "Seek medical care anytime you feel unwell."
            "</div>"
        )
    if any(_is_urgent_red_flag(x) for x in items):
        return (
            '<div class="sa-rf-notice sa-rf-notice-urgent">'
            "<strong>🚨 Emergency Warning:</strong> Trouble breathing or swelling involving the eyes, lips, tongue, or throat "
            "requires <strong>immediate emergency medical assistance</strong>. Do not wait for an automated analysis."
            "</div>"
        )
    return (
        '<div class="sa-rf-notice sa-rf-notice-warn">'
        "<strong>⚠️ Medical Assessment Recommended:</strong> You selected serious symptoms. "
        "Please arrange prompt evaluation with a qualified clinician or dermatologist."
        "</div>"
    )


def _is_urgent_red_flag(item: str) -> bool:
    if item in config.URGENT_RED_FLAGS:
        return True
    low = item.lower()
    return "trouble breathing" in low or (
        "swelling" in low and any(k in low for k in ("lip", "tongue", "throat", "eye"))
    )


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
            "urgent_care_flag": any(_is_urgent_red_flag(r) for r in red_list),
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
    if pred.top_class == "normal":
        syms = answers.get("Symptoms", NONE)
        sym_set = set(syms) if isinstance(syms, list) else set()
        if sym_set & {"Itching", "Burning / Stinging", "Swelling"}:
            reasons.append("you reported active symptoms despite a Normal prediction")
    return reasons


def _cleanup_old_temp_files(max_age_seconds: int = 3600) -> None:
    """Best-effort cleanup of old generated JSON/PDF temp files."""
    import time as _time

    cutoff = _time.time() - max_age_seconds
    tmp_dir = Path(tempfile.gettempdir())
    for pat in ("*_glowra_ai_report.json", "*_GLOWRA_AI_Report.pdf", "*_GLOWRA_AI_PostProcedure_Report.pdf"):
        for p in tmp_dir.glob(pat):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink(missing_ok=True)
            except OSError:
                pass


def _save_report_file(report: dict) -> str:
    _cleanup_old_temp_files()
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
def run_pipeline(image, skin_type, symptoms, pain, skip_pain, duration, red_flags, other_red_flag, user_instructions):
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

    resolved_skin = NONE if (not skin_type or skin_type == SKIN_TYPE_PLACEHOLDER) else skin_type
    parsed_red_flags = _combine_red_flags(red_flags, other_red_flag)
    answers = _answers(resolved_skin, symptoms, pain, skip_pain, duration, parsed_red_flags, user_instructions=user_instructions)
    img = ImageOps.exif_transpose(
        Image.fromarray(image) if not isinstance(image, Image.Image) else image
    ).convert("RGB")
    img_uri = ui.pil_to_data_uri(img)

    # Urgent Care Short-Circuit: halt cosmetic classification/product recommendations immediately
    if any(_is_urgent_red_flag(r) for r in parsed_red_flags):
        urgent_msg = (
            "You reported urgent warning symptoms ("
            + ", ".join(parsed_red_flags)
            + "). Automated skin classification and cosmetic product suggestions have been disabled for your safety. "
            "Please contact emergency services or visit urgent care immediately."
        )
        yield (
            "",
            ui.render_scanning_stage(img_uri, 0, 100, "Urgent medical care required.", "Seek Urgent Medical Care", urgent_msg),
            gr.update(visible=True),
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
        return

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
    scope_kind, block = ga.gate_decision(gate)
    log.info(
        "Scope Gate Diagnostic | kind=%s | scope_status=%s | matched=%s | in_scope=%s | unsafe=%s | out_of_scope=%s",
        scope_kind,
        getattr(gate, "scope_status", "unknown"),
        getattr(gate, "matched_category", None),
        gate.in_scope,
        gate.medically_unsafe,
        gate.out_of_scope_condition or "None",
    )
    if block:
        err_title = "Uncertain / Unable to Verify" if scope_kind == "uncertain" else "Outside Supported Scope"
        yield _yield_scan(2, 45, "Verification stopped.", err_title, block)
        return

    # Stage 4: Running EfficientNet-B0 Model
    yield _yield_scan(3, 66, "Running EfficientNet-B0 4-class dermatology classifier...")
    from core import inference  # lazy import so UI starts fast

    pred = inference.predict(crop.image)
    fig = inference.score_chart(pred)

    # Stage 5: Gemini Visual Cross-Check + Ingredient & Usage Recommendations
    yield _yield_scan(4, 84, "Cross-checking visual findings and building ingredient & usage routine...")
    report = build_report(pred, answers, crop.face_found, q)
    reasons = local_escalation_reasons(answers, pred)
    adv = None
    recs: list[dict] = []
    try:
        adv = ga.cross_check_and_recommend(
            crop.image if crop.face_found else img,
            report,
            visual_hint=getattr(gate, "matched_category", None),
        )
        recs = ga.enrich_recommendations(adv)
        status_val = getattr(adv, "cross_check_status", "consistent" if adv.image_consistent_with_model else "inconsistent")
        log.info(
            "AI Cross-Check Diagnostic | model=%s (%.1f%%) | face_cropped=%s | blur=%.1f | brightness=%.1f | "
            "skin_type=%s | symptoms=%s | status=%s | consistent=%s | alternative=%s",
            pred.top_class,
            pred.confidence * 100.0,
            crop.face_found,
            q.blur_score,
            q.brightness,
            answers.get("Skin type"),
            answers.get("Symptoms"),
            status_val,
            adv.image_consistent_with_model,
            adv.alternative_possibility or "None",
        )
        report["gemini_cross_check"] = {**adv.model_dump(mode="json"), "recommendations": recs}
    except ga.GeminiError as e:
        log.error(
            "AI Cross-Check Diagnostic | advisor failed [%s] | model=%s (%.1f%%) | face_cropped=%s | err=%s",
            e.error_code,
            pred.top_class,
            pred.confidence * 100.0,
            crop.face_found,
            e,
        )
        report["gemini_cross_check"] = {"cross_check_status": "unable_to_verify", "error": e.error_code}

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

    resolved_skin = NONE if (not skin_type or skin_type == SKIN_TYPE_PLACEHOLDER) else skin_type
    if latest_report:
        cond = latest_report["detected_condition"]["class"]
        gcc = latest_report.get("gemini_cross_check") or {}
        if gcc.get("cross_check_status") == "inconsistent" and gcc.get("alternative_possibility"):
            cond = f"{cond} (Visual cross-check suggests: {gcc['alternative_possibility']})"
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
    symptoms: list[str] | None,
):
    if not (products_text or "").strip() or len([l for l in products_text.splitlines() if l.strip()]) < 2:
        return (
            '<div class="sa-alert-error"><strong>Enter at least 2 products:</strong> '
            'List 2–4 skincare products (one per line) to check for active-ingredient conflicts.</div>'
        )
    resolved_skin = NONE if (not skin_type or skin_type == SKIN_TYPE_PLACEHOLDER) else skin_type
    if latest_report:
        cond = latest_report["detected_condition"]["class"]
        gcc = latest_report.get("gemini_cross_check") or {}
        if gcc.get("cross_check_status") == "inconsistent" and gcc.get("alternative_possibility"):
            cond = f"{cond} (Visual cross-check suggests: {gcc['alternative_possibility']})"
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


def reset_assessment_form():
    return (
        None,
        SKIN_TYPE_PLACEHOLDER,
        DURATION_PLACEHOLDER,
        [],
        gr.update(value=0, interactive=False),
        True,
        [],
        "",
        "",
        "",
        _render_safety_notice([], ""),
    )


def reset_post_procedure_form():
    ready_html = (
        '<div class="sa-card" style="padding:28px;">'
        '<span class="sa-eyebrow">Post-Procedure Recovery Dashboard</span>'
        '<h3 class="sa-h2" style="margin-top:10px;">Ready to Assess Recovery</h3>'
        '<p class="sa-subtitle" style="font-size:13.5px; margin-bottom:16px;">'
        'Complete Sections A–D on the left and click Analyze Post-Procedure Skin.</p>'
        '<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:12px;">'
        '<div class="sa-feature-pill"><strong>1. Quality &amp; Safety Gate</strong><br><span style="font-size:12px; color:var(--sa-muted);">Checks blur, lighting &amp; urgent warning signs</span></div>'
        '<div class="sa-feature-pill"><strong>2. Baseline vs. Current</strong><br><span style="font-size:12px; color:var(--sa-muted);">Universal 10-indicator comparison</span></div>'
        '<div class="sa-feature-pill"><strong>3. Precautions &amp; Avoid List</strong><br><span style="font-size:12px; color:var(--sa-muted);">Actives to pause &amp; recovery-safe picks</span></div>'
        '</div></div>'
    )
    return (
        None,
        None,
        [],
        "",
        "None (skip)",
        config.PROCEDURES[0],
        "",
        config.TREATMENT_AREAS[0],
        "",
        config.PROCEDURE_TIMELINES[1],
        [],
        "",
        "",
        config.SYMPTOM_PROGRESSIONS[3],
        gr.update(value=0, interactive=False),
        True,
        [],
        "",
        "",
        ready_html,
        None,
        gr.update(visible=False),
    )


def _severity_badge(label: str, level: str) -> str:
    lvl = (level or "none").lower()
    palette = {
        "none": ("#ECFDF5", "#065F46", "None"),
        "mild": ("#FEF9C3", "#854D0E", "Mild"),
        "moderate": ("#FFEDD5", "#9A3412", "Moderate"),
        "pronounced": ("#FEE2E2", "#991B1B", "Pronounced"),
    }
    bg, fg, text = palette.get(lvl, ("#F1F5F9", "#334155", lvl.capitalize()))
    return (
        f'<div style="padding:10px 12px; border-radius:12px; background:{bg}; border:1px solid rgba(15,23,42,0.08);">'
        f'<div style="font-size:11.5px; color:#475569; font-weight:600;">{html.escape(label)}</div>'
        f'<div style="font-size:14px; font-weight:700; color:{fg}; margin-top:2px;">{html.escape(text)}</div>'
        "</div>"
    )


def _change_badge(change: str) -> str:
    palette = {
        "Improved": ("#ECFDF5", "#065F46"),
        "Unchanged": ("#F1F5F9", "#334155"),
        "Possibly New": ("#FFF7ED", "#9A3412"),
        "Worsened": ("#FEE2E2", "#991B1B"),
        "Cannot Determine": ("#F3E8EE", "#6B7280"),
    }
    bg, fg = palette.get(change, ("#F1F5F9", "#334155"))
    return (
        f'<span style="padding:2px 8px; border-radius:999px; background:{bg}; color:{fg}; '
        f'font-size:11px; font-weight:700; white-space:nowrap;">{html.escape(change)}</span>'
    )


def _render_post_proc_dashboard(
    context: dict,
    res: ga.PostProcedureAssessmentResult,
    recs: list[dict],
    extra_reasons: list[str],
    urgent_flag: bool,
) -> str:
    esc = html.escape
    ind_cards = []
    for ind in res.indicators:
        sev = ind.severity.value if hasattr(ind.severity, "value") else str(ind.severity)
        sev_badge = _severity_badge(ind.indicator, sev)
        chg_badge = _change_badge(ind.change_vs_baseline)
        ind_cards.append(
            f'<div style="padding:12px; border-radius:12px; background:rgba(255,255,255,0.82); border:1px solid rgba(15,23,42,0.08);">'
            f'<div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:6px;">'
            f'<div style="flex:1;">{sev_badge}</div>'
            f'<div style="display:flex; flex-direction:column; align-items:flex-end; gap:4px;">{chg_badge}'
            f'<span style="font-size:10.5px; color:var(--sa-muted); font-weight:600;">Conf: {esc(ind.confidence)}</span></div>'
            f'</div>'
            f'<div style="font-size:11.5px; color:var(--sa-muted); margin-bottom:4px;">'
            f'<strong>Baseline:</strong> {esc(ind.baseline_status)} · <strong>Relation:</strong> {esc(ind.procedure_relationship)}'
            f'</div>'
            f'<div style="font-size:12.5px; color:var(--sa-ink); line-height:1.45;">'
            f'<strong>Current:</strong> {esc(ind.current_observation)} — {esc(ind.explanation)}'
            f'</div></div>'
        )
    indicators_html = (
        '<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px; margin-bottom:16px;">'
        + "".join(ind_cards)
        + "</div>"
    )

    alert_html = ""
    if urgent_flag:
        alert_html += (
            '<div class="sa-alert-error" style="margin-bottom:14px;">'
            "<strong>Urgent Medical Evaluation Recommended:</strong> You reported urgent warning symptoms "
            "(fever, pus/crusting, blistering, spreading redness/warmth, or swelling near eyes/lips). "
            "Product recommendations are suppressed. Contact your treating clinician or urgent care immediately."
            "</div>"
        )
    if res.recommend_dermatologist or extra_reasons:
        why = res.dermatologist_reason or ""
        if extra_reasons:
            extra_txt = "Also flagged because " + "; ".join(extra_reasons) + "."
            why = f"{why} {extra_txt}".strip() if why else extra_txt
        alert_html += (
            '<div style="margin-bottom:14px; padding:12px 14px; border-radius:14px; background:#FFF7ED; border:1px solid #FDBA74; color:#9A3412;">'
            f'<strong>Clinician / Dermatologist Review Recommended:</strong> {esc(why)}'
            "</div>"
        )

    align_badge = (
        '<span style="padding:3px 10px; border-radius:999px; background:#ECFDF5; color:#065F46; font-size:12px; font-weight:700;">Consistent with Timeline</span>'
        if res.expected_for_reported_timeline
        else '<span style="padding:3px 10px; border-radius:999px; background:#FEF2F2; color:#991B1B; font-size:12px; font-weight:700;">Needs Clinician Check</span>'
    )
    basis_badge = (
        f'<span style="padding:3px 10px; border-radius:999px; background:rgba(20,30,70,0.08); color:var(--sa-ink); '
        f'font-size:11.5px; font-weight:600;">Comparison: {esc(res.comparison_basis)}</span>'
    )

    concerns_html = ""
    if res.potential_concerns:
        c_li = "".join(f"<li style='margin-bottom:4px;'>{esc(c)}</li>" for c in res.potential_concerns)
        concerns_html = (
            f'<div style="margin-bottom:14px; padding:10px 14px; border-radius:12px; background:#FFFBEB; border:1px solid #FDE68A; font-size:12.5px; color:#92400E;">'
            f'<strong>Potential Concerns &amp; Uncertainty:</strong><ul style="margin:4px 0 0; padding-left:18px;">{c_li}</ul></div>'
        )

    avoid_pills = "".join(
        f'<span style="display:inline-block; padding:4px 10px; margin:3px 6px 3px 0; border-radius:999px; '
        f'background:#FEE2E2; color:#991B1B; font-size:12px; font-weight:600;">✕ {esc(item)}</span>'
        for item in res.ingredients_to_avoid
    ) or '<span style="font-size:12.5px; color:var(--sa-muted);">Avoid harsh acids, retinoids, and fragrance.</span>'

    precautions_li = "".join(f"<li style='margin-bottom:6px;'>{esc(p)}</li>" for p in res.precautions)

    if not res.products_appropriate_now:
        suit_note = res.product_suitability_note or (
            "Over-the-counter products are paused for your safety. Follow your treating clinician's post-op instructions first."
        )
        recs_html = (
            f'<div style="padding:12px 14px; border-radius:12px; background:#F8FAFC; border:1px solid #E2E8F0; font-size:13px;">'
            f'<strong>Product Recommendations Suppressed / Paused:</strong> {esc(suit_note)}'
            f"</div>"
        )
    elif not recs:
        suit_note = res.product_suitability_note or "No suitable gentle catalog products could be safely matched right now."
        recs_html = f'<p style="font-size:13px; color:var(--sa-muted);">{esc(suit_note)}</p>'
    else:
        cards = []
        for rec in recs:
            rating_txt = f"★ {rec['rating']} ({rec['reviews']})" if rec["rating"] else "Unrated"
            price_disp = rec.get("price_display") or "Price unavailable"
            avail = rec.get("availability") or "Purchase link unavailable"
            orig_meta = (
                f" · Orig ${rec['original_price']:.2f} {rec.get('original_currency', 'USD')}"
                if rec.get("is_imported") and rec.get("original_price")
                else ""
            )
            buy_url = rec.get("purchase_url")
            cta = (
                f'<a href="{esc(buy_url)}" target="_blank" rel="noopener noreferrer" '
                'style="display:inline-block; margin-top:8px; background:#141E46; color:#FFFFFF; text-decoration:none; '
                'font-size:12px; font-weight:700; padding:7px 14px; border-radius:999px;">Buy Now →</a>'
                if buy_url
                else '<div style="margin-top:8px; font-size:11.5px; font-weight:600; color:var(--sa-muted);">Purchase link unavailable</div>'
            )
            benefits = "".join(f"<li>{esc(b)}</li>" for b in rec.get("key_benefits", []))
            usage = f"<div style='margin-top:6px; font-size:12px;'><strong>Usage:</strong> {esc(rec['usage_note'])}</div>" if rec.get("usage_note") else ""
            cards.append(
                f'<div style="padding:14px; border-radius:14px; background:rgba(255,255,255,0.85); border:1px solid rgba(15,23,42,0.08);">'
                f'<div style="font-size:11px; font-weight:700; color:#E63E7A; text-transform:uppercase;">#{rec["rank"]} {esc(rec["label"])}</div>'
                f'<div style="font-size:14.5px; font-weight:700; color:var(--sa-ink); margin-top:2px;">{esc(rec["product_name"])}</div>'
                f'<div style="font-size:12px; color:var(--sa-muted); margin-bottom:4px;">{esc(rec["brand_name"])} · <strong>{esc(price_disp)}</strong>{esc(orig_meta)} · {esc(rating_txt)}</div>'
                f'<div style="font-size:11.5px; color:var(--sa-muted); margin-bottom:6px;">{esc(avail)}</div>'
                f'<div style="font-size:12.5px; color:var(--sa-ink); margin-bottom:6px;">{esc(rec["reasoning"])}</div>'
                f'<ul style="margin:0; padding-left:18px; font-size:12px; color:var(--sa-muted);">{benefits}</ul>'
                f"{usage}{cta}</div>"
            )
        recs_html = '<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px;">' + "".join(cards) + "</div>"

    return (
        f'<div class="sa-card" style="padding:24px;">'
        f"{alert_html}"
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:12px;">'
        f'<div><span class="sa-eyebrow">Reported: {esc(context["procedure"])} · {esc(context["timeline"])}</span>'
        f'<h3 class="sa-h2" style="margin-top:6px;">Universal Baseline vs. Current Comparison</h3></div>'
        f'<div style="display:flex; gap:6px; flex-wrap:wrap;">{basis_badge}{align_badge}</div></div>'
        f'<p style="font-size:13.5px; color:var(--sa-ink); margin-bottom:14px;">{esc(res.visible_findings_summary)}</p>'
        f"{indicators_html}"
        f'<div style="padding:12px 14px; border-radius:12px; background:rgba(255,255,255,0.7); border:1px solid rgba(15,23,42,0.08); margin-bottom:14px; font-size:13px;">'
        f'<strong>Pre-Existing vs. Post-Procedure Summary:</strong> {esc(res.temporary_vs_baseline_note)}<br>'
        f'<span style="display:inline-block; margin-top:6px;"><strong>Timeline Context:</strong> {esc(res.timeline_alignment_note)}</span>'
        f"</div>"
        f"{concerns_html}"
        f'<div style="margin-bottom:14px;"><strong style="font-size:13px;">Ingredients &amp; Products to Avoid During Recovery:</strong><div style="margin-top:6px;">{avoid_pills}</div></div>'
        f'<div style="margin-bottom:16px;"><strong style="font-size:13px;">Recovery Precautions:</strong><ul style="margin:6px 0 0 0; padding-left:18px; font-size:13px;">{precautions_li}</ul></div>'
        f'<div style="margin-bottom:14px;"><strong style="font-size:13px; display:block; margin-bottom:8px;">Gentle Recovery Skincare Options (Catalog-Grounded)</strong>{recs_html}</div>'
        f'<div style="font-size:12px; color:var(--sa-muted); border-top:1px solid rgba(15,23,42,0.08); padding-top:10px;">'
        f'<strong>Patch Test &amp; Disclaimer:</strong> {esc(res.patch_test_reminder)} {esc(config.POST_PROC_DISCLAIMER)}'
        f"</div></div>"
    )


def run_post_procedure_pipeline(
    image,
    baseline_image,
    baseline_conditions,
    prev_treatments,
    baseline_skin,
    procedure,
    procedure_details,
    treatment_area,
    sessions_count,
    timeline,
    symptoms,
    symptom_notes,
    symptom_start,
    symptom_progression,
    pain,
    skip_pain,
    red_flags,
    other_red_flag="",
    progress=gr.Progress(),
):
    if image is None:
        return (
            '<div class="sa-alert-error"><strong>Photo required:</strong> Please upload a clear current facial photo first.</div>',
            gr.update(),
            None,
            gr.update(visible=False),
            gr.update(),
        )

    img = ImageOps.exif_transpose(
        Image.fromarray(image) if not isinstance(image, Image.Image) else image
    ).convert("RGB")

    progress(0.12, desc="Checking current image quality")
    q = quality_gate.assess_quality(img)
    if not q.passed:
        return (
            f'<div class="sa-alert-error"><strong>Image Quality Check Failed:</strong> {html.escape(q.message)}</div>',
            gr.update(),
            None,
            gr.update(visible=False),
            gr.update(),
        )

    baseline_pil = None
    if baseline_image is not None:
        baseline_pil = ImageOps.exif_transpose(
            Image.fromarray(baseline_image) if not isinstance(baseline_image, Image.Image) else baseline_image
        ).convert("RGB")
        qb = quality_gate.assess_quality(baseline_pil)
        if not qb.passed:
            return (
                f'<div class="sa-alert-error"><strong>Baseline Photo Quality Failed:</strong> {html.escape(qb.message)}</div>',
                gr.update(),
                None,
                gr.update(visible=False),
                gr.update(),
            )

    progress(0.28, desc="Detecting face")
    crop = quality_gate.detect_and_crop_face(img)
    baseline_crop = quality_gate.detect_and_crop_face(baseline_pil).image if baseline_pil is not None else None

    progress(0.45, desc="Verifying facial region & safety")
    try:
        gate = ga.check_post_procedure_scope(img)
    except ga.GeminiError as e:
        log.error("post-procedure scope gate failed: %s", e)
        return (
            f'<div class="sa-alert-error"><strong>Verification Unavailable:</strong> {html.escape(e.user_message)}</div>',
            gr.update(),
            None,
            gr.update(visible=False),
            gr.update(),
        )

    block = ga.post_procedure_gate_message(gate)
    if block:
        return (
            f'<div class="sa-alert-error"><strong>Cannot Proceed:</strong> {html.escape(block)}</div>',
            gr.update(),
            None,
            gr.update(visible=False),
            gr.update(),
        )

    rf_list = _combine_red_flags(red_flags, other_red_flag)
    sym_list = list(symptoms) if symptoms else []
    base_cond_list = list(baseline_conditions) if baseline_conditions else []
    notes_str = (symptom_notes or "").strip()
    proc_details_str = (procedure_details or "").strip()
    prev_tx_str = (prev_treatments or "").strip()
    sym_start_str = (symptom_start or "").strip()
    sessions_str = (sessions_count or "").strip()
    pain_val = NONE if skip_pain else int(pain)
    baseline_val = None if (not baseline_skin or baseline_skin.startswith("None")) else baseline_skin

    context = {
        "assessment_mode": "post_procedure_recovery",
        "procedure": procedure or "None / Not sure",
        "procedure_details": proc_details_str or NONE,
        "treatment_area": treatment_area or "Full face",
        "sessions_count": sessions_str or NONE,
        "timeline": timeline or "1–3 days ago",
        "baseline_photo_provided": baseline_pil is not None,
        "baseline_skin_type_optional": baseline_val or NONE,
        "previous_skin_conditions": base_cond_list or [NONE],
        "previous_treatments": prev_tx_str or NONE,
        "reported_symptoms": sym_list or [NONE],
        "additional_symptom_notes": notes_str or NONE,
        "symptoms_started": sym_start_str or NONE,
        "symptom_progression": symptom_progression or "Not sure",
        "pain_severity_0_to_10": pain_val,
        "red_flag_symptoms": rf_list or [NONE],
        "image_checks": {"blur_score": round(q.blur_score, 1), "mean_brightness": round(q.brightness, 1), "face_cropped": crop.face_found},
    }

    safety = ga.evaluate_post_procedure_safety(context)
    progress(0.75, desc="Comparing baseline vs. current skin")
    try:
        cands = (
            []
            if safety["suppress_products"]
            else catalog_loader.get_post_procedure_candidates(context["procedure"], context["timeline"], sym_list)
        )
        res = ga.assess_post_procedure(
            crop.image if crop.face_found else img,
            context,
            cands,
            baseline_img=baseline_crop,
        )
        recs = ga.enrich_post_procedure_recommendations(res) if res.products_appropriate_now else []
    except ga.GeminiError as e:
        log.error("post-procedure assessment failed: %s", e)
        return (
            f'<div class="sa-alert-error"><strong>Assessment Unavailable:</strong> {html.escape(e.user_message)}</div>',
            gr.update(),
            None,
            gr.update(visible=False),
            gr.update(),
        )

    dashboard_html = _render_post_proc_dashboard(context, res, recs, safety["reasons"], safety["urgent_care"])
    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **context,
        "assessment": res.model_dump(mode="json"),
        "recommendations": recs,
    }
    _cleanup_old_temp_files()
    pp_pdf_path = pdf_report.generate_post_procedure_pdf(report_payload)
    progress(1.0)
    return (
        "",
        dashboard_html,
        report_payload,
        gr.update(value=pp_pdf_path, visible=True),
        report_payload,
    )


def _assess_preview_and_quality(img):
    """Return live preview, OpenCV quality card HTML, and Remove button state."""
    if img is None:
        return (
            ui.render_assessment_preview_html(None),
            ui.render_assessment_quality_html(None),
            gr.update(interactive=False),
        )
    pil_img = ImageOps.exif_transpose(img).convert("RGB")
    qres = quality_gate.assess_quality(pil_img)
    fcrop = quality_gate.detect_and_crop_face(pil_img)
    return (
        ui.render_assessment_preview_html(pil_img),
        ui.render_assessment_quality_html(pil_img, qres, fcrop.face_found),
        gr.update(interactive=True),
    )


def _remove_assessment_image():
    """Clear uploaded facial photo, preview, quality card, validation banner, and disable Remove button."""
    return (
        None,
        ui.render_assessment_preview_html(None),
        ui.render_assessment_quality_html(None),
        "",
        gr.update(interactive=False),
    )


# ------------------------------------------------------------------ UI
with gr.Blocks(title="GLOWRA-AI", fill_width=True) as demo:
    latest_report_state = gr.State(None)
    qa_open_state = gr.State(False)

    # Floating Glassmorphic Top Navigation Bar (single-row segmented pill)
    with gr.Row(elem_id="sa-navbar", elem_classes=["sa-nav-shell"]):
        gr.HTML(ui.brand_header_html(), elem_id="sa-nav-brand", elem_classes=["sa-nav-brand-wrap"])
        with gr.Row(elem_id="sa-nav-pills", elem_classes=["sa-nav-pills"]):
            nav_home = gr.Button("🏠 Home", size="sm", scale=0, min_width=0, elem_id="sa-btn-home", elem_classes=["sa-nav-btn-active"])
            nav_assess = gr.Button("🔬 Assessment", size="sm", scale=0, min_width=0, elem_id="sa-btn-assess", elem_classes=["sa-nav-btn"])
            nav_post_proc = gr.Button("🌸 Post-Procedure", size="sm", scale=0, min_width=0, elem_id="sa-btn-post-proc", elem_classes=["sa-nav-btn"])
            nav_scan = gr.Button("✨ AI Scan", size="sm", scale=0, min_width=0, elem_id="sa-btn-scan", elem_classes=["sa-nav-btn"])
            nav_results = gr.Button("📊 Results", size="sm", scale=0, min_width=0, elem_id="sa-btn-results", elem_classes=["sa-nav-btn"])
            nav_products = gr.Button("🧴 Products", size="sm", scale=0, min_width=0, elem_id="sa-btn-products", elem_classes=["sa-nav-btn"])
            nav_compat = gr.Button("🛡️ Product Check", size="sm", scale=0, min_width=0, elem_id="sa-btn-compat", elem_classes=["sa-nav-btn"])
            nav_progress = gr.Button("📈 Progress", size="sm", scale=0, min_width=0, elem_id="sa-btn-progress", elem_classes=["sa-nav-btn"])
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
                            home_post_proc_btn = gr.Button("Post-Procedure Care →", elem_classes=["sa-btn-secondary"])
                            home_how_btn = gr.Button("How It Works", elem_classes=["sa-btn-secondary"])
                        gr.HTML(
                            """
                            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:14px; margin-top:20px;">
                              <div class="sa-home-mode-card" onclick="document.getElementById('sa-btn-assess')?.click()" style="cursor:pointer;">
                                <div style="display:flex; align-items:center; gap:10px;">
                                  <span style="font-size:20px;">🔬</span>
                                  <div>
                                    <div style="font-size:14px; font-weight:700; color:var(--sa-ink);">Standard Assessment</div>
                                    <div style="font-size:12px; color:var(--sa-muted); margin-top:2px;">Analyze acne, eczema, pigmentation &amp; normal skin</div>
                                  </div>
                                </div>
                              </div>
                              <div class="sa-home-mode-card" onclick="document.getElementById('sa-btn-post-proc')?.click()" style="cursor:pointer;">
                                <div style="display:flex; align-items:center; gap:10px;">
                                  <span style="font-size:20px;">🌸</span>
                                  <div>
                                    <div style="font-size:14px; font-weight:700; color:var(--sa-ink);">Post-Procedure Assessment</div>
                                    <div style="font-size:12px; color:var(--sa-muted); margin-top:2px;">Track recovery after laser, peel, or microneedling</div>
                                  </div>
                                </div>
                              </div>
                            </div>
                            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(125px, 1fr)); gap:12px; margin-top:14px;">
                              <div class="sa-feature-pill">
                                <div style="font-size:20px;">👩‍🔬</div>
                                <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-top:4px;">AI Analysis</div>
                                <div style="font-size:11px; color:var(--sa-muted);">Deep Learning</div>
                              </div>
                              <div class="sa-feature-pill">
                                <div style="font-size:20px;">🛡️</div>
                                <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-top:4px;">Trusted &amp; Safe</div>
                                <div style="font-size:11px; color:var(--sa-muted);">Your Privacy First</div>
                              </div>
                              <div class="sa-feature-pill">
                                <div style="font-size:20px;">⚡</div>
                                <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-top:4px;">Instant Results</div>
                                <div style="font-size:11px; color:var(--sa-muted);">In Seconds</div>
                              </div>
                              <div class="sa-feature-pill">
                                <div style="font-size:20px;">💗</div>
                                <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-top:4px;">Personalized</div>
                                <div style="font-size:11px; color:var(--sa-muted);">Skincare Tips</div>
                              </div>
                            </div>
                            """
                        )
                    with gr.Column(scale=6):
                        gr.HTML(ui.render_home_hero_right())
                gr.HTML(ui.render_home_how_it_works())

            # ---------------- SCREEN 2: SKIN ASSESSMENT PAGE ----------------
            with gr.Column(visible=False) as screen_assessment:
                gr.HTML(ui.render_assessment_hero())
                validation_msg = gr.HTML("")

                # Section 1: Upload Your Facial Image (3-column balanced card)
                with gr.Group(elem_classes=["sa-section-card"]):
                    gr.HTML(
                        '<div class="sa-pp-step-head"><span class="sa-pp-step-num">1</span>'
                        '<div><h3 style="margin:0; font-size:16px; color:var(--sa-ink);">📷 Upload Your Facial Image</h3>'
                        '<p style="margin:0; font-size:12.5px; color:var(--sa-muted);">Upload a clear, well-lit photo of your face for analysis.</p></div></div>'
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5, elem_classes=["sa-upload-zone"]):
                            image = gr.Image(
                                label="Drag & drop your image, upload, or use webcam",
                                type="pil",
                                sources=["upload", "webcam"],
                                interactive=True,
                                height=225,
                            )
                        with gr.Column(scale=4):
                            assess_preview_html = gr.HTML(ui.render_assessment_preview_html(None))
                            remove_img_btn = gr.Button("✕ Remove Image", size="sm", interactive=False, elem_classes=["sa-btn-secondary"])
                        with gr.Column(scale=4):
                            assess_quality_html = gr.HTML(ui.render_assessment_quality_html(None))

                # Section 2: Tell Us About Your Skin (3-column profile + compact safety/pain)
                with gr.Group(elem_classes=["sa-section-card", "sa-form-panel"]):
                    gr.HTML(
                        '<div class="sa-pp-step-head"><span class="sa-pp-step-num">2</span>'
                        '<div><h3 style="margin:0; font-size:16px; color:var(--sa-ink);">Tell Us About Your Skin</h3>'
                        '<p style="margin:0; font-size:12.5px; color:var(--sa-muted);">Help us understand your skin condition better.</p></div></div>'
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1):
                            skin_type = gr.Dropdown(
                                [SKIN_TYPE_PLACEHOLDER] + config.SKIN_TYPES,
                                value=SKIN_TYPE_PLACEHOLDER,
                                filterable=False,
                                label="Skin Type",
                            )
                            duration = gr.Dropdown(
                                [DURATION_PLACEHOLDER] + config.DURATIONS,
                                value=DURATION_PLACEHOLDER,
                                filterable=False,
                                label="Symptom Duration (optional)",
                            )
                        with gr.Column(scale=2):
                            symptoms = gr.CheckboxGroup(
                                config.SYMPTOMS,
                                label="Main Concern(s) / Reported Symptoms",
                            )
                        with gr.Column(scale=1):
                            user_instructions = gr.Textbox(
                                label="Additional Details (Optional)",
                                placeholder="e.g. occasional breakouts, fragrance-free, avoid retinol...",
                                lines=4,
                            )
                    with gr.Accordion("Pain Level & Safety Check (Optional)", open=False):
                        with gr.Row():
                            pain = gr.Slider(0, 10, value=0, step=1, label="Pain Level (0–10)", interactive=False, scale=3)
                            skip_pain = gr.Checkbox(value=True, label="Skip pain question", scale=1)
                        red_flags = gr.CheckboxGroup(
                            config.RED_FLAGS,
                            label="Red-Flag / Serious Symptoms (select all that apply)",
                        )
                        other_red_flag = gr.Textbox(
                            label="Other Serious Symptom (optional)",
                            placeholder="Describe another serious symptom (e.g. severe swelling, pus, spreading rash)...",
                        )
                        safety_notice_html = gr.HTML(_render_safety_notice([], ""))

                # Section 3: Start Analysis (Prominent horizontal action bar)
                with gr.Group(elem_classes=["sa-section-card"]):
                    gr.HTML(
                        '<div class="sa-pp-step-head"><span class="sa-pp-step-num">3</span>'
                        '<div><h3 style="margin:0; font-size:16px; color:var(--sa-ink);">✨ Start Analysis</h3>'
                        '<p style="margin:0; font-size:12.5px; color:var(--sa-muted);">Click below to get your personalized skin assessment.</p></div></div>'
                    )
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=3):
                            gr.HTML('<div class="sa-assess-time-pill">🕒 <span>Analysis takes only <strong>30–60 seconds</strong> ⚡</span></div>')
                        with gr.Column(scale=5):
                            go_btn = gr.Button("Analyze My Skin", elem_classes=["sa-btn-primary"])
                        with gr.Column(scale=2):
                            reset_assess_btn = gr.Button("Reset Form", elem_classes=["sa-btn-secondary"])

                gr.HTML(ui.render_assessment_footer())

            # ---------------- SCREEN 2B: POST-PROCEDURE SKIN ASSESSMENT ----------------
            with gr.Column(visible=False) as screen_post_proc:
                gr.HTML(ui.render_post_proc_hero())
                gr.HTML(
                    f'<div style="margin-bottom:14px; padding:10px 14px; border-radius:12px; background:#FCEBF1; border:1px solid #EADDE1; font-size:12px; color:#231F20;">'
                    f'<strong>Medical Disclaimer:</strong> {config.POST_PROC_DISCLAIMER}</div>'
                )
                post_proc_val_msg = gr.HTML("")

                # Section 1: Procedure Information (5-column horizontal row on desktop)
                with gr.Group(elem_classes=["sa-section-card"]):
                    gr.HTML(
                        '<div class="sa-pp-step-head"><span class="sa-pp-step-num">1</span>'
                        '<div><h3 style="margin:0; font-size:16px; color:var(--sa-ink);">Procedure Information</h3>'
                        '<p style="margin:0; font-size:12.5px; color:var(--sa-muted);">Tell us about the procedure you had</p></div></div>'
                    )
                    with gr.Row():
                        post_proc_type = gr.Dropdown(
                            config.PROCEDURES,
                            value=config.PROCEDURES[0],
                            filterable=False,
                            label="Procedure Type *",
                        )
                        post_proc_procedure_details = gr.Textbox(
                            label="Procedure Details",
                            placeholder="e.g. CO2 laser, deep peel...",
                        )
                        post_proc_area = gr.Dropdown(
                            config.TREATMENT_AREAS,
                            value=config.TREATMENT_AREAS[0],
                            filterable=False,
                            label="Treatment Area",
                        )
                        post_proc_sessions = gr.Textbox(
                            label="Number of Sessions",
                            placeholder="e.g. 1, 2, 3...",
                        )
                        post_proc_timeline = gr.Dropdown(
                            config.PROCEDURE_TIMELINES,
                            value=config.PROCEDURE_TIMELINES[1],
                            filterable=False,
                            label="Time Since Procedure",
                        )

                # Section 2: Baseline Skin Information (4-column balanced row)
                with gr.Group(elem_classes=["sa-section-card"]):
                    gr.HTML(
                        '<div class="sa-pp-step-head"><span class="sa-pp-step-num">2</span>'
                        '<div><h3 style="margin:0; font-size:16px; color:var(--sa-ink);">Baseline Skin Information</h3>'
                        '<p style="margin:0; font-size:12.5px; color:var(--sa-muted);">Share your previous skin condition (optional)</p></div></div>'
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=2):
                            post_proc_baseline_conditions = gr.CheckboxGroup(
                                config.BASELINE_CONDITIONS,
                                label="Previous Skin Conditions",
                            )
                        with gr.Column(scale=1):
                            post_proc_prev_treatments = gr.Textbox(
                                label="Previous Skin Treatments",
                                placeholder="e.g. Prior peels, tretinoin...",
                            )
                            post_proc_baseline_skin = gr.Dropdown(
                                ["None (skip)"] + config.SKIN_TYPES,
                                value="None (skip)",
                                filterable=False,
                                label="Baseline Skin Type",
                            )
                        with gr.Column(scale=1, elem_classes=["sa-upload-zone"]):
                            post_proc_baseline_img = gr.Image(
                                label="Baseline Photo (Optional)",
                                type="pil",
                                sources=["upload", "webcam"],
                                interactive=True,
                                height=150,
                            )

                # Section 3: Current Skin Condition (3-column + 3-column grid)
                with gr.Group(elem_classes=["sa-section-card"]):
                    gr.HTML(
                        '<div class="sa-pp-step-head"><span class="sa-pp-step-num">3</span>'
                        '<div><h3 style="margin:0; font-size:16px; color:var(--sa-ink);">Current Skin Condition</h3>'
                        '<p style="margin:0; font-size:12.5px; color:var(--sa-muted);">Describe your current skin condition</p></div></div>'
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1, elem_classes=["sa-upload-zone"]):
                            post_proc_image = gr.Image(
                                label="Current Facial Photo *",
                                type="pil",
                                sources=["upload", "webcam"],
                                interactive=True,
                                height=170,
                            )
                        with gr.Column(scale=1):
                            post_proc_symptoms = gr.CheckboxGroup(
                                config.POST_PROC_SYMPTOMS,
                                label="Current Symptoms",
                            )
                        with gr.Column(scale=1):
                            post_proc_symptom_notes = gr.Textbox(
                                label="Custom Notes",
                                placeholder="Add any additional details...",
                                lines=5,
                            )
                    with gr.Row():
                        with gr.Column(scale=1):
                            post_proc_pain = gr.Slider(0, 10, value=0, step=1, label="Pain Level (0–10)", interactive=False)
                            post_proc_skip_pain = gr.Checkbox(value=True, label="Skip pain")
                        with gr.Column(scale=1):
                            post_proc_sym_start = gr.Textbox(
                                label="When Symptoms Started",
                                placeholder="e.g. Immediately after, Day 2...",
                            )
                        with gr.Column(scale=1):
                            post_proc_progression = gr.Dropdown(
                                config.SYMPTOM_PROGRESSIONS,
                                value=config.SYMPTOM_PROGRESSIONS[3],
                                filterable=False,
                                label="Symptom Progression",
                            )

                # Section 4: Safety Information (2-column row: checkboxes + callout)
                with gr.Group(elem_classes=["sa-section-card"]):
                    gr.HTML(
                        '<div class="sa-pp-step-head"><span class="sa-pp-step-num">4</span>'
                        '<div><h3 style="margin:0; font-size:16px; color:var(--sa-ink);">Safety Information</h3>'
                        '<p style="margin:0; font-size:12.5px; color:var(--sa-muted);">Let us know if you notice any serious symptoms</p></div></div>'
                    )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=2):
                            post_proc_red_flags = gr.CheckboxGroup(
                                config.POST_PROC_RED_FLAGS,
                                label="Red Flag Symptoms",
                            )
                            post_proc_other_red_flag = gr.Textbox(
                                label="Other Serious Symptoms (optional)",
                                placeholder="Describe any other urgent symptom...",
                            )
                        with gr.Column(scale=1):
                            gr.HTML(
                                '<div class="sa-pp-safety-callout">'
                                '<div style="width:32px; height:32px; border-radius:50%; background:#B84A6A; color:#FFFFFF; '
                                'font-weight:800; display:flex; align-items:center; justify-content:center; flex-shrink:0;">!</div>'
                                '<div><strong>Medical Safety Notice:</strong> If you experience severe symptoms, '
                                'pus, blistering, fever, or spreading redness, please consult a dermatologist immediately.</div>'
                                '</div>'
                            )

                # Centered Action Buttons
                with gr.Row():
                    gr.Column(scale=1)
                    post_proc_btn = gr.Button("✦ Start Assessment →", elem_classes=["sa-btn-primary"], scale=2)
                    reset_post_proc_btn = gr.Button("↺ Reset Form", elem_classes=["sa-btn-secondary"], scale=1)
                    gr.Column(scale=1)

                # Results Dashboard & Exports below form
                post_proc_dashboard_html = gr.HTML(
                    """
                    <div class="sa-card" style="margin-top:14px; padding:24px;">
                      <span class="sa-eyebrow">Post-Procedure Recovery Dashboard</span>
                      <h3 class="sa-h2" style="margin-top:8px; font-size:24px;">Ready to Assess Recovery</h3>
                      <p class="sa-subtitle" style="font-size:13.5px; margin-bottom:14px;">
                        Complete Sections 1–4 above and click <strong>Start Assessment →</strong> to view your baseline vs. current comparison.
                      </p>
                      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:12px;">
                        <div class="sa-feature-pill"><strong>1. Quality &amp; Safety Gate</strong><br><span style="font-size:12px; color:var(--sa-muted);">Checks blur, lighting &amp; urgent warning signs</span></div>
                        <div class="sa-feature-pill"><strong>2. Baseline vs. Current</strong><br><span style="font-size:12px; color:var(--sa-muted);">Universal 10-indicator comparison</span></div>
                        <div class="sa-feature-pill"><strong>3. Precautions &amp; Avoid List</strong><br><span style="font-size:12px; color:var(--sa-muted);">Actives to pause &amp; recovery-safe picks</span></div>
                      </div>
                    </div>
                    """
                )
                with gr.Accordion("Structured Post-Procedure JSON Report", open=False):
                    post_proc_json = gr.JSON()
                post_proc_pdf_btn = gr.DownloadButton(
                    "Download Post-Procedure PDF", visible=False, elem_classes=["sa-btn-secondary"]
                )

                gr.HTML(
                    """
                    <div class="sa-pp-footer">
                      <div><strong style="color:var(--sa-ink); font-size:13.5px;">Your Skin. Our Priority.</strong><br><span style="font-size:12px; color:var(--sa-muted);">Powered by AI. Backed by Dermatology Science.</span></div>
                      <div><strong style="color:var(--sa-ink); font-size:13.5px;">Get Expert Insights</strong><br><span style="font-size:12px; color:var(--sa-muted);">Make informed skincare recovery decisions.</span></div>
                      <div><strong style="color:var(--sa-ink); font-size:13.5px;">Healthy, Radiant Skin</strong><br><span style="font-size:12px; color:var(--sa-muted);">With GLOWRA-AI Post-Procedure Care.</span></div>
                    </div>
                    """
                )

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
    screen_outputs = [screen_home, screen_assessment, screen_post_proc, screen_scanning, screen_results, screen_products, screen_compat, screen_progress]
    nav_outputs = [nav_home, nav_assess, nav_post_proc, nav_scan, nav_results, nav_products, nav_compat, nav_progress]
    all_nav_targets = screen_outputs + nav_outputs

    nav_home.click(lambda: navigate_to("home"), outputs=all_nav_targets, queue=False)
    nav_assess.click(lambda: navigate_to("assessment"), outputs=all_nav_targets, queue=False)
    nav_post_proc.click(lambda: navigate_to("post_proc"), outputs=all_nav_targets, queue=False)
    nav_scan.click(lambda: navigate_to("scanning"), outputs=all_nav_targets, queue=False)
    nav_results.click(lambda: navigate_to("results"), outputs=all_nav_targets, queue=False)
    nav_products.click(lambda: navigate_to("products"), outputs=all_nav_targets, queue=False)
    nav_compat.click(lambda: navigate_to("compat"), outputs=all_nav_targets, queue=False)
    nav_progress.click(lambda: navigate_to("progress"), outputs=all_nav_targets, queue=False)

    compat_check_btn.click(
        run_product_check,
        inputs=[
            compat_face_img,
            image,
            compat_product_img,
            compat_notes,
            latest_report_state,
            skin_type,
            symptoms,
        ],
        outputs=[compat_result_html],
    )
    routine_check_btn.click(
        run_routine_conflict_check,
        inputs=[routine_products_box, latest_report_state, skin_type, symptoms],
        outputs=[routine_result_html],
    )
    qa_fab_btn.click(toggle_qa_drawer, inputs=[qa_open_state], outputs=[qa_open_state, qa_drawer], queue=False)
    qa_close_btn.click(close_qa_drawer, outputs=[qa_open_state, qa_drawer], queue=False)
    theme_btn.click(
        fn=None,
        inputs=None,
        outputs=None,
        queue=False,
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

    nav_cta.click(lambda: navigate_to("assessment"), outputs=all_nav_targets, queue=False)
    home_start_btn.click(lambda: navigate_to("assessment"), outputs=all_nav_targets, queue=False)
    home_post_proc_btn.click(lambda: navigate_to("post_proc"), outputs=all_nav_targets, queue=False)
    home_how_btn.click(
        fn=None,
        inputs=None,
        outputs=None,
        queue=False,
        js="() => { const el = document.getElementById('sa-how-it-works'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }",
    )
    scan_back_btn.click(lambda: navigate_to("assessment"), outputs=all_nav_targets, queue=False)
    to_products_btn.click(lambda: navigate_to("products"), outputs=all_nav_targets, queue=False)
    products_back_btn.click(lambda: navigate_to("results"), outputs=all_nav_targets, queue=False)
    products_new_btn.click(lambda: navigate_to("assessment"), outputs=all_nav_targets, queue=False)

    image.change(
        _assess_preview_and_quality,
        inputs=[image],
        outputs=[assess_preview_html, assess_quality_html, remove_img_btn],
        queue=False,
    )
    remove_img_btn.click(
        _remove_assessment_image,
        outputs=[image, assess_preview_html, assess_quality_html, validation_msg, remove_img_btn],
        queue=False,
    )
    reset_assess_btn.click(
        reset_assessment_form,
        outputs=[
            image,
            skin_type,
            duration,
            symptoms,
            pain,
            skip_pain,
            red_flags,
            other_red_flag,
            user_instructions,
            validation_msg,
            safety_notice_html,
        ],
        queue=False,
    ).then(
        _assess_preview_and_quality,
        inputs=[image],
        outputs=[assess_preview_html, assess_quality_html, remove_img_btn],
        queue=False,
    )
    reset_post_proc_btn.click(
        reset_post_procedure_form,
        outputs=[
            post_proc_image,
            post_proc_baseline_img,
            post_proc_baseline_conditions,
            post_proc_prev_treatments,
            post_proc_baseline_skin,
            post_proc_type,
            post_proc_procedure_details,
            post_proc_area,
            post_proc_sessions,
            post_proc_timeline,
            post_proc_symptoms,
            post_proc_symptom_notes,
            post_proc_sym_start,
            post_proc_progression,
            post_proc_pain,
            post_proc_skip_pain,
            post_proc_red_flags,
            post_proc_other_red_flag,
            post_proc_val_msg,
            post_proc_dashboard_html,
            post_proc_json,
            post_proc_pdf_btn,
        ],
        queue=False,
    )

    skip_pain.change(lambda s: gr.update(interactive=not s), inputs=[skip_pain], outputs=[pain], queue=False)
    post_proc_skip_pain.change(
        lambda s: gr.update(interactive=not s), inputs=[post_proc_skip_pain], outputs=[post_proc_pain], queue=False
    )

    for ctrl in (red_flags, other_red_flag):
        ctrl.change(_render_safety_notice, inputs=[red_flags, other_red_flag], outputs=[safety_notice_html], queue=False)

    go_btn.click(
        lambda: gr.update(interactive=False, value="Analyzing..."),
        outputs=[go_btn],
        queue=False,
    ).then(
        run_pipeline,
        inputs=[image, skin_type, symptoms, pain, skip_pain, duration, red_flags, other_red_flag, user_instructions],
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
        concurrency_limit=1,
    ).then(
        lambda: gr.update(interactive=True, value="Analyze My Skin"),
        outputs=[go_btn],
        queue=False,
    )

    post_proc_btn.click(
        run_post_procedure_pipeline,
        inputs=[
            post_proc_image,
            post_proc_baseline_img,
            post_proc_baseline_conditions,
            post_proc_prev_treatments,
            post_proc_baseline_skin,
            post_proc_type,
            post_proc_procedure_details,
            post_proc_area,
            post_proc_sessions,
            post_proc_timeline,
            post_proc_symptoms,
            post_proc_symptom_notes,
            post_proc_sym_start,
            post_proc_progression,
            post_proc_pain,
            post_proc_skip_pain,
            post_proc_red_flags,
            post_proc_other_red_flag,
        ],
        outputs=[post_proc_val_msg, post_proc_dashboard_html, post_proc_json, post_proc_pdf_btn, latest_report_state],
    )

if __name__ == "__main__":
    demo.queue(max_size=8).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        theme=gr.themes.Soft(primary_hue="pink", neutral_hue="slate"),
        css=ui_theme.CUSTOM_CSS,
        head=ui_theme.HEAD_HTML,
        js=ui_theme.THREE_JS_SCRIPT,
    )
