"""Structured PDF report generator (Summary + AM/PM Routine + Product Usage) using ReportLab."""
from __future__ import annotations

import tempfile
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config


def _e(text) -> str:
    """Escape plain text safely for ReportLab XML paragraphs."""
    return escape(str(text or ""))


def _p(markup: str, style) -> Paragraph:
    """Create a Paragraph from already-safe ReportLab markup."""
    return Paragraph(markup, style)


def generate_pdf_report(report: dict, adv, recs: list[dict]) -> str:
    """Generate a clean, structured PDF summary + AM/PM routine + product usage guide."""
    tmp = tempfile.NamedTemporaryFile(
        mode="wb", suffix="_GLOWRA_AI_Report.pdf", delete=False
    )
    tmp.close()
    path = tmp.name

    doc = SimpleDocTemplate(
        path,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="GLOWRA-AI Report",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#141E46")
    pink = colors.HexColor("#E63E7A")
    blush_bg = colors.HexColor("#FDEBF2")
    cream_bg = colors.HexColor("#FFF9FB")
    soft_border = colors.HexColor("#E8D3DF")

    h1 = ParagraphStyle("SAH1", parent=styles["Heading1"], fontSize=19, leading=23, textColor=navy, spaceAfter=3)
    h2 = ParagraphStyle("SAH2", parent=styles["Heading2"], fontSize=12.5, leading=16, textColor=pink, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("SABody", parent=styles["BodyText"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#222842"))
    list_item = ParagraphStyle("SAList", parent=body, leftIndent=10, spaceAfter=3)
    small = ParagraphStyle("SASmall", parent=styles["BodyText"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#5A627E"))

    story = []
    story.append(_p("GLOWRA-AI — Skin Assessment &amp; Routine Report", h1))
    story.append(_p(f"Generated (UTC): {_e(report.get('generated_at_utc', ''))}", small))
    story.append(_p(_e(config.DISCLAIMER), small))
    story.append(Spacer(1, 8))

    # 1. AI Skin Analysis Summary
    dc = report["detected_condition"]
    story.append(_p("1. AI Skin Analysis Summary", h2))
    story.append(
        _p(
            f"<b>Predicted Condition:</b> {_e(dc['class'])} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Confidence:</b> {dc['confidence'] * 100:.1f}% &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Low Confidence Flag:</b> {'Yes' if dc.get('low_confidence') else 'No'}",
            body,
        )
    )
    story.append(Spacer(1, 6))

    score_rows = [[_p("<b>Condition Class</b>", ParagraphStyle("TH", parent=body, textColor=colors.white)),
                   _p("<b>Model Confidence</b>", ParagraphStyle("TH", parent=body, textColor=colors.white))]]
    for cls_name, prob in report.get("class_scores", {}).items():
        score_rows.append([_p(_e(cls_name), body), _p(f"{prob * 100:.1f}%", body)])
    t_scores = Table(score_rows, colWidths=[3.0 * inch, 2.2 * inch], hAlign="LEFT")
    t_scores.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("GRID", (0, 0), (-1, -1), 0.5, soft_border),
                ("BACKGROUND", (0, 1), (-1, -1), cream_bg),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_scores)

    # 2. Skin Profile & Image Checks
    story.append(_p("2. Skin Profile &amp; Image Checks", h2))
    ans = report.get("user_assessment", {})
    ic = report.get("image_checks", {})
    rf = report.get("red_flag_status", {})
    profile_rows = [[_p("<b>Assessment Field</b>", body), _p("<b>Reported Value</b>", body)]]
    for k, v in ans.items():
        val_str = ", ".join(str(x) for x in v) if isinstance(v, list) else str(v)
        profile_rows.append([_p(_e(k), body), _p(_e(val_str), body)])
    rf_val = ", ".join(rf.get("selected", [])) if rf.get("any_red_flag") else "None reported"
    profile_rows.append([_p("Red-Flag Status", body), _p(_e(rf_val), body)])
    profile_rows.append(
        [
            _p("Image Quality", body),
            _p(
                f"Blur: {_e(ic.get('blur_score', ''))} | Brightness: {_e(ic.get('mean_brightness', ''))} | "
                f"Face Cropped: {'Yes' if ic.get('face_cropped') else 'No'}",
                body,
            ),
        ]
    )
    t_prof = Table(profile_rows, colWidths=[2.1 * inch, 5.1 * inch], hAlign="LEFT")
    t_prof.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), blush_bg),
                ("GRID", (0, 0), (-1, -1), 0.5, soft_border),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_prof)

    # 3. AI Visual Cross-Check & Dermatologist Guidance
    story.append(_p("3. AI Visual Cross-Check &amp; Dermatologist Guidance", h2))
    if adv is not None:
        cons = "Consistent with EfficientNet-B0" if adv.image_consistent_with_model else "Not consistent with EfficientNet-B0"
        story.append(_p(f"<b>Cross-Check Status:</b> {_e(cons)}", body))
        story.append(_p(f"<b>Visual Impression:</b> {_e(adv.gemini_visual_impression)}", body))
        story.append(Spacer(1, 3))
        story.append(_p(_e(adv.consistency_explanation), body))
        if adv.recommend_dermatologist:
            story.append(Spacer(1, 3))
            story.append(_p(f"<b>Dermatologist Referral Recommended:</b> {_e(adv.dermatologist_reason)}", body))
    else:
        story.append(_p("Gemini visual cross-check was unavailable for this run.", body))

    # 4. Day (AM) & Night (PM) Routine (Side-by-Side Structured Table)
    story.append(_p("4. Daily Skincare Routine (Day &amp; Night)", h2))
    am_list = (getattr(adv, "am_routine", None) if adv else None) or ["Gentle cleanser", "Hydrating moisturizer", "Broad-spectrum SPF 50+"]
    pm_list = (getattr(adv, "pm_routine", None) if adv else None) or ["Gentle cleanser", "Targeted treatment (if needed)", "Barrier moisturizer"]

    am_cell = [_p("<b>Morning (AM) Routine</b>", body)] + [_p(f"{i}. {_e(s)}", list_item) for i, s in enumerate(am_list, 1)]
    pm_cell = [_p("<b>Evening (PM) Routine</b>", body)] + [_p(f"{i}. {_e(s)}", list_item) for i, s in enumerate(pm_list, 1)]
    t_routine = Table([[am_cell, pm_cell]], colWidths=[3.6 * inch, 3.6 * inch], hAlign="LEFT")
    t_routine.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), cream_bg),
                ("BOX", (0, 0), (-1, -1), 0.75, soft_border),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, soft_border),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(t_routine)

    # 5. Recommended Products & How to Use (Structured Cards Table)
    story.append(_p("5. Recommended Products &amp; How to Use", h2))
    if recs:
        for r in recs:
            brand = r.get("brand_name") or ""
            title = r.get("product_title") or r.get("product_name") or "Recommended Step"
            header_txt = f"#{r['rank']} {brand} — {title}" if brand else f"#{r['rank']} {title}"
            role = r.get("step_role") or r.get("category") or ""
            actives = ", ".join(r.get("target_actives", []))
            avoids = ", ".join(r.get("avoid_ingredients", []))

            card_lines = [
                _p(f"<b>{_e(header_txt)}</b> &nbsp;({_e(role)})", body),
                _p(f"<b>Why it fits:</b> {_e(r.get('reasoning', ''))}", body),
            ]
            if actives:
                card_lines.append(_p(f"<b>Look for (Actives):</b> {_e(actives)}", body))
            if avoids:
                card_lines.append(_p(f"<b>Avoid:</b> {_e(avoids)}", body))
            if r.get("usage_note"):
                card_lines.append(_p(f"<b>How to use:</b> {_e(r['usage_note'])}", body))

            t_card = Table([[card_lines]], colWidths=[7.2 * inch], hAlign="LEFT")
            t_card.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), cream_bg),
                        ("BOX", (0, 0), (-1, -1), 0.6, soft_border),
                        ("LINEBEFORE", (0, 0), (0, -1), 3, pink),
                        ("PADDING", (0, 0), (-1, -1), 8),
                    ]
                )
            )
            story.append(t_card)
            story.append(Spacer(1, 6))
    else:
        story.append(_p("No active treatment products were required for this assessment.", body))

    if adv is not None and getattr(adv, "patch_test_reminder", ""):
        story.append(Spacer(1, 4))
        story.append(_p(f"<b>Patch Test Reminder:</b> {_e(adv.patch_test_reminder)}", body))

    doc.build(story)
    return path


def generate_post_procedure_pdf(report_payload: dict) -> str:
    """Generate a structured Post-Procedure Recovery PDF summary."""
    tmp = tempfile.NamedTemporaryFile(
        mode="wb", suffix="_GLOWRA_AI_PostProcedure_Report.pdf", delete=False
    )
    tmp.close()
    path = tmp.name

    doc = SimpleDocTemplate(
        path,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="GLOWRA-AI Post-Procedure Report",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#141E46")
    pink = colors.HexColor("#E63E7A")
    blush_bg = colors.HexColor("#FDEBF2")
    cream_bg = colors.HexColor("#FFF9FB")
    soft_border = colors.HexColor("#E8D3DF")

    h1 = ParagraphStyle("PPH1", parent=styles["Heading1"], fontSize=18, leading=22, textColor=navy, spaceAfter=3)
    h2 = ParagraphStyle("PPH2", parent=styles["Heading2"], fontSize=12.5, leading=16, textColor=pink, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("PPBody", parent=styles["BodyText"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#222842"))
    small = ParagraphStyle("PPSmall", parent=styles["BodyText"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#5A627E"))

    assessment = report_payload.get("assessment", {})
    indicators = assessment.get("indicators", [])
    recs = report_payload.get("recommendations", [])

    story = [
        _p("GLOWRA-AI — Post-Procedure Recovery Assessment", h1),
        _p(f"Generated (UTC): {_e(report_payload.get('generated_at_utc', ''))}", small),
        _p(_e(config.POST_PROC_DISCLAIMER), small),
        Spacer(1, 8),
        _p("1. Reported Procedure &amp; Baseline Context", h2),
        _p(
            f"<b>Procedure:</b> {_e(report_payload.get('procedure'))} &nbsp;|&nbsp; "
            f"<b>Timeline:</b> {_e(report_payload.get('timeline'))} &nbsp;|&nbsp; "
            f"<b>Area:</b> {_e(report_payload.get('treatment_area', 'Full face'))} &nbsp;|&nbsp; "
            f"<b>Pain (0-10):</b> {_e(report_payload.get('pain_severity_0_to_10'))}",
            body,
        ),
        _p(
            f"<b>Comparison Basis:</b> {_e(assessment.get('comparison_basis', 'Baseline History Only'))} &nbsp;|&nbsp; "
            f"<b>Progression:</b> {_e(report_payload.get('symptom_progression', 'Not sure'))}",
            body,
        ),
        _p("2. Universal Baseline vs. Current Skin Comparison", h2),
        _p(_e(assessment.get("visible_findings_summary", "")), body),
        Spacer(1, 4),
    ]
    if indicators:
        ind_rows = [[
            _p("<b>Indicator</b>", body),
            _p("<b>Severity</b>", body),
            _p("<b>Baseline Status</b>", body),
            _p("<b>Change</b>", body),
            _p("<b>Relationship</b>", body),
            _p("<b>Conf.</b>", body),
        ]]
        for ind in indicators:
            ind_rows.append([
                _p(_e(ind.get("indicator", "")), body),
                _p(_e(str(ind.get("severity", "none")).capitalize()), body),
                _p(_e(ind.get("baseline_status", "")), body),
                _p(_e(ind.get("change_vs_baseline", "")), body),
                _p(_e(ind.get("procedure_relationship", "")), body),
                _p(_e(ind.get("confidence", "")), body),
            ])
        t_ind = Table(ind_rows, colWidths=[1.35 * inch, 0.75 * inch, 1.45 * inch, 1.15 * inch, 1.75 * inch, 0.75 * inch], hAlign="LEFT")
        t_ind.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), blush_bg),
            ("GRID", (0, 0), (-1, -1), 0.5, soft_border),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(t_ind)
    story.append(Spacer(1, 4))
    story.append(_p(_e(assessment.get("temporary_vs_baseline_note", "")), body))
    story.append(_p("3. Precautions &amp; Ingredients to Avoid", h2))
    story.append(_p(f"<b>Avoid:</b> {_e(', '.join(assessment.get('ingredients_to_avoid', [])))}", body))
    for p_item in assessment.get("precautions", []):
        story.append(_p(f"• {_e(p_item)}", body))

    story.append(_p("4. Gentle Recovery Product Options", h2))
    if recs:
        for r in recs:
            t_card = Table(
                [[[
                    _p(f"<b>#{r['rank']} {_e(r.get('brand_name', ''))} — {_e(r.get('product_name', ''))}</b> (${r.get('price_usd', 0):.2f})", body),
                    _p(_e(r.get("reasoning", "")), body),
                ]]],
                colWidths=[7.2 * inch],
                hAlign="LEFT",
            )
            t_card.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), cream_bg),
                    ("BOX", (0, 0), (-1, -1), 0.6, soft_border),
                    ("PADDING", (0, 0), (-1, -1), 8),
                ])
            )
            story.append(t_card)
            story.append(Spacer(1, 5))
    else:
        story.append(_p("Over-the-counter products paused or none recommended; follow your treating clinician's care instructions.", body))

    doc.build(story)
    return path
