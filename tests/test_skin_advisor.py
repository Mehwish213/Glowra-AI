"""Automated unit and integration tests for GLOWRA-AI / Skin Advisor."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app
import config
from core import catalog_loader
from core import pdf_report
from core import quality_gate


def test_quality_gate_rejects_small_dark_bright_blurry():
    from PIL import ImageFilter

    tiny = Image.new("RGB", (40, 40), (140, 140, 140))
    assert not quality_gate.assess_quality(tiny).passed

    dark = Image.new("RGB", (224, 224), (10, 10, 10))
    assert not quality_gate.assess_quality(dark).passed

    bright = Image.new("RGB", (224, 224), (250, 250, 250))
    assert not quality_gate.assess_quality(bright).passed

    flat = Image.new("RGB", (224, 224), (140, 140, 140))
    assert not quality_gate.assess_quality(flat).passed

    sharp = Image.new("RGB", (256, 256), (140, 130, 125))
    draw = ImageDraw.Draw(sharp)
    for i in range(0, 256, 8):
        draw.line([(i, 0), (i, 255)], fill=(200, 180, 170), width=2)
    assert quality_gate.assess_quality(sharp).passed

    # Slightly soft / compressed portrait should pass (>= 15.0)
    soft = sharp.filter(ImageFilter.GaussianBlur(radius=1.5))
    assert quality_gate.assess_quality(soft).passed


def test_catalog_word_boundary_and_post_procedure_safety():
    assert not catalog_loader._has("water, sodium benzoate, ethylhexyl cocoate", "oat")
    assert catalog_loader._has("water, colloidal oat, glycerin", "oat")

    pp = catalog_loader.get_post_procedure_candidates(
        "Laser Treatment", "4–7 days ago", ["Redness / Flushing", "Dryness / Tightness"]
    )
    assert len(pp) > 0
    for c in pp:
        ing = c["ingredients_excerpt"].lower()
        for bad in ("retinol", "salicylic acid", "glycolic acid", "benzoyl peroxide", "alcohol denat"):
            assert not catalog_loader._has(ing, bad), f"Unexpected {bad} in {c['product_name']}"


def test_urgent_care_short_circuit():
    img = Image.new("RGB", (224, 224), (180, 150, 140))
    gen = app.run_pipeline(
        img, app.SKIN_TYPE_PLACEHOLDER, [], 0, True, app.DURATION_PLACEHOLDER, ["Trouble breathing"], "", ""
    )
    out = next(gen)
    assert "Seek Urgent Medical Care" in out[1]
    # Generator should terminate immediately without running EfficientNet-B0 or Gemini
    try:
        next(gen)
        assert False, "Expected urgent care short-circuit to stop generator"
    except StopIteration:
        pass


def test_post_procedure_validation_and_navigation():
    for s in app.SCREENS:
        assert len(app.navigate_to(s)) == len(app.SCREENS) * 2

    res_none = app.run_post_procedure_pipeline(
        None, None, [], "", "None (skip)", "Laser Treatment", "", "Full face", "", "1–3 days ago", [], "", "", "Not sure", 0, True, []
    )
    assert "Photo required" in res_none[0]
    assert len(res_none) == 5

    dark = Image.new("RGB", (224, 224), (5, 5, 5))
    res_dark = app.run_post_procedure_pipeline(
        dark, None, [], "", "None (skip)", "Laser Treatment", "", "Full face", "", "1–3 days ago", [], "", "", "Not sure", 0, True, []
    )
    assert "Image Quality Check Failed" in res_dark[0]


def test_post_procedure_universal_comparison_and_safety_rules():
    from core import gemini_advisor as ga

    # 1. Within 24 hours & unknown procedure suppress products in both Python safety & catalog
    s_24h = ga.evaluate_post_procedure_safety({"timeline": "Within 24 hours", "procedure": "Laser Treatment"})
    assert s_24h["suppress_products"] is True
    assert catalog_loader.get_post_procedure_candidates("Laser Treatment", "Within 24 hours") == []

    s_unk = ga.evaluate_post_procedure_safety({"timeline": "4–7 days ago", "procedure": "None / Not sure"})
    assert s_unk["suppress_products"] is True
    assert catalog_loader.get_post_procedure_candidates("None / Not sure", "4–7 days ago") == []

    # 2. Red flags & worsening symptoms suppress products & trigger dermatologist referral
    s_rf = ga.evaluate_post_procedure_safety({
        "timeline": "1–2 weeks ago",
        "procedure": "Chemical Peeling",
        "red_flag_symptoms": ["Pus / yellow crusting"],
        "symptom_progression": "Worsening",
        "pain_severity_0_to_10": 8,
    })
    assert s_rf["urgent_care"] is True
    assert s_rf["recommend_dermatologist"] is True
    assert s_rf["suppress_products"] is True

    # 3. Dashboard renders universal baseline vs current comparison labels
    sample_res = ga.PostProcedureAssessmentResult(
        visible_findings_summary="Mild new redness with pre-existing pigmentation.",
        comparison_basis="Baseline History Only (No Baseline Photo)",
        indicators=[
            ga.IndicatorAssessment(
                indicator="Pigmentation / Dark Spots",
                current_observation="Existing melasma patches on cheeks.",
                severity=ga.ConditionSeverity.mild,
                baseline_status="Existing Before Procedure",
                change_vs_baseline="Unchanged",
                procedure_relationship="Pre-Existing / Unlikely Procedure-Related",
                confidence="Moderate",
                explanation="Reported as existing prior to the peel.",
            ),
            ga.IndicatorAssessment(
                indicator="Redness",
                current_observation="Diffuse mild erythema on treated cheeks.",
                severity=ga.ConditionSeverity.mild,
                baseline_status="Absent / Clear at Baseline",
                change_vs_baseline="Possibly New",
                procedure_relationship="Likely Procedure-Related",
                confidence="Moderate",
                explanation="Consistent with recent peel recovery.",
            ),
        ],
        temporary_vs_baseline_note="Pigmentation pre-existed; mild redness is temporary recovery.",
        expected_for_reported_timeline=True,
        timeline_alignment_note="Expected at 4-7 days post-peel.",
        potential_concerns=["Cannot rule out delayed irritation without in-person exam."],
        recommend_dermatologist=False,
        products_appropriate_now=True,
        product_suitability_note="Gentle barrier moisturizer suitable.",
        precautions=["Use broad-spectrum mineral SPF"],
        ingredients_to_avoid=["Retinoids", "AHAs/BHAs"],
        recommendations=[],
        patch_test_reminder="Patch test first.",
    )
    html_dash = app._render_post_proc_dashboard(
        {"procedure": "Chemical Peeling", "timeline": "4–7 days ago"},
        sample_res,
        [],
        [],
        False,
    )
    assert "Existing Before Procedure" in html_dash
    assert "Possibly New" in html_dash
    assert "Unchanged" in html_dash
    assert "Universal Baseline vs. Current Comparison" in html_dash


def test_post_procedure_pdf_generation():
    payload = {
        "generated_at_utc": "2026-12-15T00:00:00+00:00",
        "procedure": "Laser Treatment",
        "timeline": "4–7 days ago",
        "treatment_area": "Full face",
        "symptom_progression": "Improving",
        "pain_severity_0_to_10": "None",
        "assessment": {
            "visible_findings_summary": "Mild temporary redness and dryness.",
            "comparison_basis": "Baseline History Only (No Baseline Photo)",
            "temporary_vs_baseline_note": "Redness is temporary; pigmentation existed before.",
            "indicators": [
                {
                    "indicator": "Redness",
                    "severity": "mild",
                    "baseline_status": "Absent / Clear at Baseline",
                    "change_vs_baseline": "Possibly New",
                    "procedure_relationship": "Likely Procedure-Related",
                    "confidence": "Moderate",
                }
            ],
            "ingredients_to_avoid": ["Retinoids", "AHAs/BHAs"],
            "precautions": ["Use gentle cleanser", "Apply mineral SPF"],
        },
        "recommendations": [],
    }
    pdf_path = pdf_report.generate_post_procedure_pdf(payload)
    assert os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 500
    os.remove(pdf_path)


def test_ecommerce_url_validation_pkr_and_live_stores():
    from core import ecommerce_catalog
    from ui import ui_components as ui

    assert not ecommerce_catalog.validate_purchase_url("https://www.google.com/search?q=jenpharm")
    assert not ecommerce_catalog.validate_purchase_url("https://www.naheed.pk/catalogsearch/result/?q=cleanser")
    assert not ecommerce_catalog.validate_purchase_url("https://www.jenpharm.com/")
    assert not ecommerce_catalog.validate_purchase_url("http://www.jenpharm.com/products/mandelac")
    assert ecommerce_catalog.validate_purchase_url("https://www.jenpharm.com/products/mandelac-face-wash")
    assert ecommerce_catalog.format_pkr(2500) == "₨2,500"

    pk_items = ecommerce_catalog.get_verified_pk_products()
    assert len(pk_items) > 0, "Expected live PK store products"
    sample = pk_items[0]
    ecom = ecommerce_catalog.enrich_with_ecommerce(sample["brand_name"], sample["product_title"])
    assert ecom["purchase_url"] == sample["purchase_url"]
    assert ecom["price_display"].startswith("₨")

    imported = ecommerce_catalog.enrich_with_ecommerce("NonExistentBrandXYZ", "NonExistentSerumXYZ", price_usd=20.0)
    assert imported["purchase_url"] is None
    assert imported["is_imported"] is True
    assert imported["original_currency"] == "USD"
    assert imported["price_display"].startswith("₨")

    html_cards = ui.render_products_screen(
        [{
            "rank": 1,
            "label": "Primary Pick",
            "step_role": "Gentle Cleanser",
            "brand_name": sample["brand_name"],
            "product_title": sample["product_title"],
            "reasoning": "Fits gentle cleansing.",
            "target_actives": ["Glycerin"],
            "avoid_ingredients": [],
            "usage_note": "Use AM/PM.",
            **ecom,
        }],
        type("Adv", (), {"treatment_products_needed": True, "am_routine": ["Cleanse"], "pm_routine": ["Cleanse"], "patch_test_reminder": "Patch test."})(),
    )
    assert "Buy Now →" in html_cards
    assert "google.com/search" not in html_cards
    assert "catalogsearch" not in html_cards


def test_cross_check_three_states_display():
    from ui import ui_components as ui
    from core.inference import Prediction

    pred = Prediction(
        top_class="normal",
        confidence=0.753,
        scores={"acne": 0.123, "eczema": 0.027, "normal": 0.753, "pigmentation": 0.097},
        low_confidence=False,
        ordered=[("normal", 0.753), ("acne", 0.123), ("pigmentation", 0.097), ("eczema", 0.027)],
    )
    report = {
        "detected_condition": {"class": "Normal", "confidence": 0.753, "low_confidence": False},
        "red_flag_status": {"urgent_care_flag": False},
    }

    # 1. Consistent
    adv_ok = type("Adv", (), {
        "cross_check_status": "consistent",
        "image_consistent_with_model": True,
        "consistency_explanation": "Matches normal skin.",
        "alternative_possibility": "",
    })()
    h_ok = ui.render_results_top_and_bars(report, pred, adv_ok, None, [])
    assert "AI Cross-Check: Consistent" in h_ok
    assert "High Confidence" in h_ok

    # 2. Inconsistent (must show explanation and NOT show High Confidence)
    adv_inc = type("Adv", (), {
        "cross_check_status": "inconsistent",
        "image_consistent_with_model": False,
        "consistency_explanation": "Forehead shows closed comedones.",
        "alternative_possibility": "Acne vulgaris",
    })()
    h_inc = ui.render_results_top_and_bars(report, pred, adv_inc, None, [])
    assert "AI Cross-Check: Inconsistent" in h_inc
    assert "Why it disagrees:" in h_inc
    assert "Acne vulgaris" in h_inc
    assert "High Confidence" not in h_inc

    # 3. Unable to Verify (both explicit status and adv=None)
    adv_unv = type("Adv", (), {
        "cross_check_status": "unable_to_verify",
        "image_consistent_with_model": False,
        "consistency_explanation": "Insufficient lighting to verify.",
        "alternative_possibility": "",
    })()
    h_unv = ui.render_results_top_and_bars(report, pred, adv_unv, None, [])
    assert "AI Cross-Check: Unable to Verify" in h_unv
    assert "Verification Note:" in h_unv

    h_none = ui.render_results_top_and_bars(report, pred, None, None, [])
    assert "AI Cross-Check: Unable to Verify" in h_none


def test_category_mapping_and_scope_gate_states():
    from core import gemini_advisor as ga
    from core import inference

    # 1. Category synonym normalization
    assert config.normalize_supported_category("Atopic Dermatitis") == "eczema"
    assert config.normalize_supported_category("Facial Eczema") == "eczema"
    assert config.normalize_supported_category("Melasma") == "pigmentation"
    assert config.normalize_supported_category("Acne Vulgaris") == "acne"
    assert config.normalize_supported_category("Impetigo") is None

    # 2. Scope gate 3 distinct states
    supported = ga.ScopeGateResult(
        body_part=ga.BodyPart.cheek,
        is_facial=True,
        visible_condition_summary="Dry, red, flaky patch consistent with facial eczema.",
        scope_status="supported_category",
        matched_category="eczema",
        in_scope=True,
        medically_unsafe=False,
        reasoning="Atopic dermatitis on cheek is within supported Eczema category.",
    )
    assert ga.gate_decision(supported) == ("supported", None)

    uncertain = ga.ScopeGateResult(
        body_part=ga.BodyPart.full_face,
        is_facial=True,
        visible_condition_summary="Low contrast makes redness difficult to evaluate.",
        scope_status="uncertain_unable_to_verify",
        in_scope=False,
        medically_unsafe=False,
        reasoning="Insufficient clarity.",
    )
    kind_u, msg_u = ga.gate_decision(uncertain)
    assert kind_u == "uncertain" and "impetigo" not in msg_u.lower()

    outside = ga.ScopeGateResult(
        body_part=ga.BodyPart.full_face,
        is_facial=True,
        visible_condition_summary="Honey-colored purulent crusting.",
        scope_status="outside_supported_scope",
        in_scope=False,
        out_of_scope_condition="impetigo",
        medically_unsafe=True,
        reasoning="Acute bacterial skin infection requires clinician care.",
    )
    kind_o, msg_o = ga.gate_decision(outside)
    assert kind_o == "outside_scope" and "impetigo" in msg_o.lower()

    # 3. EfficientNet-B0 inference produces valid 4-class probabilities
    sample = Image.new("RGB", (224, 224), (190, 150, 140))
    pred = inference.predict(sample)
    assert set(pred.scores.keys()) == set(config.CLASS_NAMES)
    assert abs(sum(pred.scores.values()) - 1.0) < 1e-4


def test_reset_form_callbacks():
    r_ass = app.reset_assessment_form()
    assert len(r_ass) == 11
    assert r_ass[0] is None and r_ass[1] == app.SKIN_TYPE_PLACEHOLDER and r_ass[5] is True

    r_pp = app.reset_post_procedure_form()
    assert len(r_pp) == 22
    assert r_pp[0] is None and r_pp[1] is None and r_pp[15] is True
