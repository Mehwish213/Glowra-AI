"""HTML/SVG component renderers for all GLOWRA-AI screens."""
from __future__ import annotations

import base64
import html
import io
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus
from PIL import Image

import config

SCAN_STAGES = [
    ("Checking Image Quality", "Evaluating resolution, exposure, and sharpness"),
    ("Detecting Facial Region", "Locating facial landmarks and framing skin region"),
    ("Validating Skin Assessment", "Verifying facial scope and symptom context"),
    ("Running EfficientNet-B0 Model", "Computing 4-class dermatological probabilities"),
    ("Gemini Visual Cross-Check", "Cross-checking visual findings and Pakistani brand matches"),
    ("Preparing Skin Report", "Structuring clinical summary, AM/PM routine, and PDF report"),
]


def _esc(val) -> str:
    return html.escape(str(val)) if val is not None else ""


def pil_to_data_uri(img: Image.Image, max_side: int = 560) -> str:
    im = img.convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@lru_cache(maxsize=1)
def _face_3d_data_uri() -> str:
    p = Path(__file__).resolve().parent / "assets" / "face_3d.png"
    if not p.exists():
        return ""
    im = Image.open(p).convert("RGB")
    im.thumbnail((640, 640))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def brand_header_html() -> str:
    return """
    <div class="sa-brand">
      <svg width="32" height="32" viewBox="0 0 36 36" fill="none" aria-hidden="true" style="flex-shrink:0;">
        <path d="M18 5C14.5 11.5 14.5 19.5 18 27C21.5 19.5 21.5 11.5 18 5Z" stroke="#141E46" stroke-width="1.8" fill="rgba(230,62,122,0.16)"/>
        <path d="M18 27C11.5 23 7.5 17 8.5 10.5C13.5 12.5 16.5 18.5 18 27Z" stroke="#141E46" stroke-width="1.8" fill="rgba(253,235,242,0.75)"/>
        <path d="M18 27C24.5 23 28.5 17 27.5 10.5C22.5 12.5 19.5 18.5 18 27Z" stroke="#141E46" stroke-width="1.8" fill="rgba(253,235,242,0.75)"/>
        <path d="M7 26.5C12.5 29.5 23.5 29.5 29 26.5" stroke="#E63E7A" stroke-width="1.8" stroke-linecap="round"/>
      </svg>
      <span class="sa-brand-text">GLOWRA-<span class="sa-brand-ai">AI</span></span>
    </div>
    """


# ===================================================================== SCREEN 1: HOME
def render_home_hero_right() -> str:
    face_uri = _face_3d_data_uri()
    face_img = (
        f'<img class="sa-3d-face-img" src="{face_uri}" alt="3D Facial Skin Visualization"/>'
        if face_uri
        else ""
    )
    return f"""
    <div id="sa-3d-hero-stage" class="sa-3d-stage">
      <div id="sa-three-canvas-host"></div>

      <!-- Top status pill -->
      <div style="position:relative; z-index:3; display:flex; justify-content:space-between; align-items:center; gap:8px;">
        <span class="sa-eyebrow" style="background:rgba(255,255,255,0.85); color:var(--sa-ink); border-color:rgba(20,30,70,0.12);">
          ✦ 3D Holographic Scanner
        </span>
        <div class="sa-float-glass" style="padding:6px 14px; font-size:12px; display:flex; align-items:center; gap:6px;">
          <span style="width:8px; height:8px; border-radius:50%; background:#22C55E; display:inline-block;"></span>
          <strong>Skin Health :</strong> <span style="color:var(--sa-muted);">Ready</span>
        </div>
      </div>

      <!-- Center 3D Holographic Frame + Floating Metrics Panel -->
      <div class="sa-holo-parallax">
        <div class="sa-holo-frame">
          {face_img}
          <div class="sa-cheek-mesh"></div>
          <div class="sa-scan-line"></div>
          <div class="sa-holo-corner sa-hc-tl"></div>
          <div class="sa-holo-corner sa-hc-tr"></div>
          <div class="sa-holo-corner sa-hc-bl"></div>
          <div class="sa-holo-corner sa-hc-br"></div>
        </div>

        <div class="sa-metrics-glass">
          <div style="font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:var(--sa-muted); display:flex; justify-content:space-between;">
            <span>Skin Metrics</span>
            <span style="color:#E63E7A;">Preview</span>
          </div>
          <div class="sa-metric-item">
            <div style="display:flex; justify-content:space-between; font-size:12px; font-weight:700; color:var(--sa-ink);">
              <span>💧 Hydration</span><span>92%</span>
            </div>
            <div style="height:5px; background:#E6EEF8; border-radius:99px; margin-top:5px; overflow:hidden;">
              <div style="width:92%; height:100%; background:linear-gradient(90deg,#5CE1E6,#3B82F6); border-radius:99px;"></div>
            </div>
          </div>
          <div class="sa-metric-item">
            <div style="display:flex; justify-content:space-between; font-size:12px; font-weight:700; color:var(--sa-ink);">
              <span>💎 Pore Clarity</span><span>87%</span>
            </div>
            <div style="height:5px; background:#FCE6EF; border-radius:99px; margin-top:5px; overflow:hidden;">
              <div style="width:87%; height:100%; background:linear-gradient(90deg,#FF70A6,#E63E7A); border-radius:99px;"></div>
            </div>
          </div>
          <div class="sa-metric-item">
            <div style="display:flex; justify-content:space-between; font-size:12px; font-weight:700; color:var(--sa-ink);">
              <span>✨ Skin Tone</span><span>90%</span>
            </div>
            <div style="height:5px; background:#F2E8FF; border-radius:99px; margin-top:5px; overflow:hidden;">
              <div style="width:90%; height:100%; background:linear-gradient(90deg,#C084FC,#A855F7); border-radius:99px;"></div>
            </div>
          </div>
          <div class="sa-metric-item">
            <div style="display:flex; justify-content:space-between; font-size:12px; font-weight:700; color:var(--sa-ink);">
              <span>🛡️ Sensitivity</span><span style="color:#16A34A;">Low</span>
            </div>
            <div style="height:5px; background:#E6F7EC; border-radius:99px; margin-top:5px; overflow:hidden;">
              <div style="width:28%; height:100%; background:#22C55E; border-radius:99px;"></div>
            </div>
          </div>
        </div>
      </div>

      <!-- Bottom Pakistani Brands 3D Products Bar -->
      <div class="sa-float-glass" style="display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;">
        <div style="display:flex; align-items:center; gap:10px;">
          <svg width="26" height="32" viewBox="0 0 26 32" fill="none">
            <rect x="9" y="2" width="8" height="6" rx="2" fill="#141E46"/>
            <rect x="6" y="9" width="14" height="21" rx="5" fill="#FCE6EF" stroke="#E63E7A" stroke-width="1.3"/>
          </svg>
          <div>
            <div style="font-size:13px; font-weight:700; color:var(--sa-ink);">Pakistani Brands</div>
            <div style="font-size:11.5px; color:var(--sa-muted);">Tailored Picks &amp; AM/PM Routine</div>
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:12px;">
          <!-- Mini 3D Serum + Tube + Jar -->
          <svg width="110" height="36" viewBox="0 0 110 36" fill="none">
            <rect x="14" y="4" width="6" height="5" rx="1.5" fill="#141E46"/>
            <rect x="10" y="10" width="14" height="22" rx="4" fill="#FFD6E7" stroke="#E63E7A" stroke-width="1.2"/>
            <path d="M44 6 H60 L58 28 H46 Z" fill="#FFF9FB" stroke="#141E46" stroke-width="1.2"/>
            <rect x="48" y="28" width="8" height="4" rx="1" fill="#E63E7A"/>
            <rect x="74" y="14" width="24" height="18" rx="5" fill="#FCE6EF" stroke="#E63E7A" stroke-width="1.2"/>
            <rect x="76" y="10" width="20" height="5" rx="2" fill="#141E46"/>
          </svg>
        </div>
      </div>
    </div>
    """


def render_home_how_it_works() -> str:
    steps = [
        ("1", "Upload Your Photo", "Share a clear, well-lit photo of your face or skin area."),
        ("2", "Get AI Analysis", "Quality gate, EfficientNet-B0 & Gemini Vision cross-check."),
        ("3", "See Detailed Results", "View 4-class confidence scores, symptom insights & referral guidance."),
        ("4", "Choose Products", "Explore 3 Pakistani skincare picks & daily AM/PM routine."),
    ]
    cards = "".join(
        f"""
        <div class="sa-mini-card" style="display:flex; gap:14px; align-items:flex-start;">
          <div style="width:32px; height:32px; border-radius:50%; background:linear-gradient(135deg,#1E2C66,#E63E7A);
                      color:#FFF; font-weight:700; font-size:14px; display:flex; align-items:center; justify-content:center; flex-shrink:0;">
            {num}
          </div>
          <div>
            <div style="font-weight:700; font-size:15px; color:var(--sa-ink); margin-bottom:4px;">{title}</div>
            <div style="font-size:13px; color:var(--sa-muted); line-height:1.45;">{desc}</div>
          </div>
        </div>
        """
        for num, title, desc in steps
    )
    return f"""
    <div class="sa-card" style="margin-top:26px; padding:26px 28px;">
      <div style="text-align:center; margin-bottom:20px;">
        <span style="font-family:var(--sa-serif); font-size:30px; font-weight:700; color:var(--sa-ink);">How It Works</span>
      </div>
      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:16px;">
        {cards}
      </div>
      <div style="margin-top:20px; text-align:center;">
        <span style="display:inline-block; background:rgba(253,235,242,0.85); border:1px solid var(--sa-border-pink);
                     border-radius:999px; padding:8px 18px; font-size:12.5px; color:var(--sa-muted);">
          ⓘ {_esc(config.DISCLAIMER)}
        </span>
      </div>
    </div>
    """


# ===================================================================== SCREEN 2: ASSESSMENT LEFT
def render_assessment_left() -> str:
    face_uri = _face_3d_data_uri()
    face_img = (
        f'<img class="sa-3d-face-img" src="{face_uri}" alt="3D Facial Skin Reference"/>'
        if face_uri
        else ""
    )
    return f"""
    <div class="sa-3d-stage" style="min-height:610px;">
      <div>
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
          <span class="sa-eyebrow">✦ 3D Facial Skin Mapping</span>
          <span class="sa-float-glass" style="padding:6px 12px; font-size:12px; font-weight:700; color:var(--sa-ink);">
            EfficientNet-B0 + Gemini Vision
          </span>
        </div>
        <h2 class="sa-h2" style="margin-top:14px;">Prepare Your Skin Scan</h2>
        <p class="sa-subtitle" style="font-size:14px;">
          Our quality gate checks lighting, sharpness, and facial framing before running deep-learning inference.
        </p>
      </div>

      <div style="display:flex; justify-content:center; margin:12px 0;">
        <div class="sa-holo-frame" style="width:270px; height:295px;">
          {face_img}
          <div class="sa-cheek-mesh"></div>
          <div class="sa-scan-line"></div>
          <div class="sa-holo-corner sa-hc-tl"></div>
          <div class="sa-holo-corner sa-hc-tr"></div>
          <div class="sa-holo-corner sa-hc-bl"></div>
          <div class="sa-holo-corner sa-hc-br"></div>
        </div>
      </div>

      <div>
        <div class="sa-float-glass" style="margin-bottom:10px;">
          <div style="font-size:12.5px; font-weight:700; color:var(--sa-ink); margin-bottom:4px;">
            Photo Quality Checklist
          </div>
          <div style="font-size:12px; color:var(--sa-muted);">
            Minimum 96px side · Balanced brightness · Sharp focus · Face or facial close-up
          </div>
        </div>
        <div class="sa-tips-grid">
          <div class="sa-tip-item"><span>☀️</span><span>Even natural daylight</span></div>
          <div class="sa-tip-item"><span>🎯</span><span>Sharp, unblurred focus</span></div>
          <div class="sa-tip-item"><span>🧼</span><span>Clean skin, no heavy filters</span></div>
          <div class="sa-tip-item"><span>📷</span><span>Face, cheek, forehead, or chin</span></div>
        </div>
      </div>
    </div>
    """


# ===================================================================== SCREEN 3: AI SCANNING
def render_scanning_stage(
    img_data_uri: str | None,
    active_idx: int,
    pct: int,
    status_note: str,
    error_title: str | None = None,
    error_msg: str | None = None,
) -> str:
    radius = 44
    circumference = 2 * 3.14159 * radius
    offset = circumference * (1 - max(0, min(100, pct)) / 100.0)

    img_html = (
        f'<img src="{img_data_uri}" alt="Uploaded facial skin scan" />'
        if img_data_uri
        else '<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;color:#FDEBF2;">No photo</div>'
    )

    stages_html = []
    for i, (title, sub) in enumerate(SCAN_STAGES):
        if error_title and i == active_idx:
            cls = "sa-stage-row active"
            badge = '<span style="color:#E63E7A; font-weight:700; font-size:12.5px;">⛔ Halted</span>'
        elif i < active_idx or (pct == 100 and not error_title):
            cls = "sa-stage-row done"
            badge = '<span style="color:var(--sa-ink); font-weight:700; font-size:12.5px;">✓ Done</span>'
        elif i == active_idx:
            cls = "sa-stage-row active"
            badge = '<span style="color:#E63E7A; font-weight:700; font-size:12.5px;">● Running</span>'
        else:
            cls = "sa-stage-row"
            badge = '<span style="color:#8E94AC; font-size:12px;">Queued</span>'

        stages_html.append(
            f"""
            <div class="{cls}">
              <div>
                <div style="font-weight:700; font-size:14px; color:var(--sa-ink);">{i+1}. {_esc(title)}</div>
                <div style="font-size:12px; color:var(--sa-muted);">{_esc(sub)}</div>
              </div>
              {badge}
            </div>
            """
        )

    error_banner = ""
    if error_title:
        error_banner = f"""
        <div class="sa-alert-error" style="margin-top:16px;">
          <div style="font-weight:700; font-size:15px; margin-bottom:4px;">⛔ {_esc(error_title)}</div>
          <div>{_esc(error_msg)}</div>
        </div>
        """

    return f"""
    <div class="sa-scan-wrapper">
      <div class="sa-scan-grid-layout">
        <div style="text-align:center;">
          <div class="sa-scan-viewport">
            {img_html}
            <div class="sa-scan-mesh"></div>
            <div class="sa-scan-line"></div>
            <div class="sa-holo-corner sa-hc-tl"></div>
            <div class="sa-holo-corner sa-hc-tr"></div>
            <div class="sa-holo-corner sa-hc-bl"></div>
            <div class="sa-holo-corner sa-hc-br"></div>
            <div class="sa-landmark-dot" style="top:34%; left:34%;"></div>
            <div class="sa-landmark-dot" style="top:34%; left:64%;"></div>
            <div class="sa-landmark-dot" style="top:50%; left:49%;"></div>
            <div class="sa-landmark-dot" style="top:60%; left:30%;"></div>
            <div class="sa-landmark-dot" style="top:60%; left:68%;"></div>
            <div class="sa-landmark-dot" style="top:76%; left:49%;"></div>
          </div>

          <div style="display:flex; justify-content:center; gap:12px; margin-top:18px; flex-wrap:wrap;">
            <div class="sa-float-glass" style="padding:8px 14px; font-size:12px;">
              <strong>Model:</strong> EfficientNet-B0
            </div>
            <div class="sa-float-glass" style="padding:8px 14px; font-size:12px;">
              <strong>Cross-Check:</strong> Gemini Vision
            </div>
          </div>
        </div>

        <div>
          <div style="display:flex; align-items:center; gap:20px; margin-bottom:20px;">
            <div style="position:relative; width:104px; height:104px; flex-shrink:0;">
              <svg width="104" height="104" viewBox="0 0 104 104">
                <circle cx="52" cy="52" r="{radius}" stroke="#F3DCE6" stroke-width="8" fill="none"/>
                <circle cx="52" cy="52" r="{radius}" stroke="#E63E7A" stroke-width="8" fill="none"
                        stroke-linecap="round" stroke-dasharray="{circumference:.2f}"
                        stroke-dashoffset="{offset:.2f}" transform="rotate(-90 52 52)"
                        style="transition: stroke-dashoffset 0.35s ease;"/>
              </svg>
              <div style="position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
                          font-weight:700; font-size:19px; color:var(--sa-ink);">
                {pct}%
              </div>
            </div>
            <div>
              <span class="sa-eyebrow">Live Pipeline</span>
              <h2 class="sa-h2" style="margin-top:8px;">Analyzing Your Skin</h2>
              <p class="sa-subtitle" style="font-size:13.5px;">{_esc(status_note)}</p>
            </div>
          </div>

          <div class="sa-stage-list">
            {''.join(stages_html)}
          </div>
          {error_banner}
        </div>
      </div>
    </div>
    """


# ===================================================================== SCREEN 4: RESULTS DASHBOARD
def render_results_top_and_bars(
    report: dict,
    pred,
    adv,
    img_data_uri: str | None,
    extra_reasons: list[str],
) -> str:
    dc = report["detected_condition"]
    rf = report["red_flag_status"]

    urgent_html = ""
    if rf.get("urgent_care_flag"):
        urgent_html = """
        <div class="sa-alert-urgent">
          <div style="font-weight:700; font-size:16px; margin-bottom:4px;">🚨 Seek Urgent Medical Care</div>
          <div style="font-size:14px; line-height:1.5;">
            You reported trouble breathing and/or swelling near the eyes or lips.
            Please contact emergency services or visit urgent care now instead of relying on this tool.
          </div>
        </div>
        """

    conf_pct = dc["confidence"] * 100.0
    low_conf_badge = (
        f'<span style="background:#FFE8EE; color:#9E174D; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600;">⚠️ Low Confidence (&lt;{config.LOW_CONFIDENCE_THRESHOLD:.0%})</span>'
        if dc["low_confidence"]
        else '<span style="background:#E8F7EE; color:#166534; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600;">✓ High Confidence</span>'
    )

    if adv is None:
        cross_badge = '<span style="background:#F3E8EE; color:var(--sa-muted); padding:4px 12px; border-radius:999px; font-size:12.5px; font-weight:600;">Gemini Cross-Check Unavailable</span>'
    elif adv.image_consistent_with_model:
        cross_badge = '<span style="background:#E8F7EE; color:#166534; padding:4px 12px; border-radius:999px; font-size:12.5px; font-weight:600;">✅ AI Cross-Check: Consistent</span>'
    else:
        cross_badge = '<span style="background:#FFF3DF; color:#8A5300; padding:4px 12px; border-radius:999px; font-size:12.5px; font-weight:600;">⚠️ AI Cross-Check: Inconsistent</span>'

    thumb_html = (
        f'<img src="{img_data_uri}" style="width:190px; height:190px; object-fit:cover; border-radius:22px; box-shadow:0 14px 32px rgba(20,30,70,0.18); border:3px solid #FFFFFF;" alt="Analyzed face"/>'
        if img_data_uri
        else ""
    )

    bars_html = []
    for c in config.CLASS_NAMES:
        p = pred.scores[c] * 100.0
        is_top = c == pred.top_class
        fill_cls = "sa-prob-fill" if is_top else "sa-prob-fill secondary"
        label_style = "font-weight:700; color:var(--sa-ink);" if is_top else "font-weight:500; color:var(--sa-muted);"
        bars_html.append(
            f"""
            <div class="sa-prob-row">
              <div style="display:flex; justify-content:space-between; font-size:14px; {label_style}">
                <span>{_esc(config.DISPLAY_NAMES[c])}</span>
                <span>{p:.1f}%</span>
              </div>
              <div class="sa-prob-track">
                <div class="{fill_cls}" style="width:{min(100.0, max(0.0, p)):.1f}%;"></div>
              </div>
            </div>
            """
        )

    return f"""
    {urgent_html}
    <div class="sa-dash-hero">
      <div style="text-align:center;">{thumb_html}</div>
      <div>
        <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px;">
          <span class="sa-eyebrow">✓ Analysis Completed</span>
          {low_conf_badge}
          {cross_badge}
        </div>
        <div style="font-size:13px; color:var(--sa-muted); text-transform:uppercase; letter-spacing:0.05em;">Predicted Skin Condition</div>
        <div style="display:flex; align-items:baseline; gap:16px; flex-wrap:wrap; margin:4px 0 10px;">
          <span style="font-family:var(--sa-serif); font-size:44px; font-weight:700; color:var(--sa-ink); line-height:1;">
            {_esc(dc['class'])}
          </span>
          <span style="font-size:22px; font-weight:700; color:#E63E7A;">{conf_pct:.1f}% Confidence</span>
        </div>
        <p class="sa-subtitle" style="font-size:13.5px;">
          {_esc(config.DISCLAIMER)}
        </p>
      </div>
    </div>

    <div class="sa-card" style="margin-bottom:20px;">
      <h3 style="font-family:var(--sa-serif); font-size:24px; margin:0 0 14px; color:var(--sa-ink);">
        Four-Class Model Confidence Breakdown
      </h3>
      {''.join(bars_html)}
    </div>
    """


def render_results_detail_cards(report: dict, adv, extra_reasons: list[str]) -> str:
    ic = report["image_checks"]
    ans = report["user_assessment"]
    rf = report["red_flag_status"]

    def _fmt(v) -> str:
        return ", ".join(str(x) for x in v) if isinstance(v, list) else str(v)

    derm_needed = (adv.recommend_dermatologist if adv else False) or bool(extra_reasons)
    derm_reasons = []
    if adv and adv.dermatologist_reason:
        derm_reasons.append(adv.dermatologist_reason)
    if extra_reasons:
        derm_reasons.append("Local safety rules triggered: " + "; ".join(extra_reasons) + ".")
    derm_text = " ".join(derm_reasons).strip() if derm_reasons else (
        "No urgent escalation flags triggered. Consult a dermatologist for persistent or worsening concerns."
    )

    if adv:
        gemini_text = f"<strong>Visual Impression:</strong> {_esc(adv.gemini_visual_impression)}<br><br>{_esc(adv.consistency_explanation)}"
        if not adv.image_consistent_with_model and adv.alternative_possibility:
            gemini_text += f"<br><br><strong>Possible Alternative:</strong> {_esc(adv.alternative_possibility)}"
    else:
        gemini_text = "Gemini visual cross-check was unavailable for this run. EfficientNet-B0 scores remain valid."

    rf_text = ("🚩 " + ", ".join(rf["selected"])) if rf["any_red_flag"] else "None reported"
    face_label = "Yes (face detected & cropped)" if ic["face_cropped"] else "Full uploaded frame used"

    cards = [
        ("Image Quality Status", f"Blur score: {ic['blur_score']} · Brightness: {ic['mean_brightness']} · {face_label}"),
        ("Selected Skin Type", _fmt(ans["Skin type"])),
        ("Reported Symptoms", _fmt(ans["Symptoms"])),
        ("Pain Level (0–10)", _fmt(ans["Pain severity (0-10)"])),
        ("Symptom Duration", _fmt(ans["Symptom duration"])),
        ("Red-Flag Status", rf_text),
    ]

    mini_cards_html = "".join(
        f"""
        <div class="sa-mini-card">
          <div style="font-size:11.5px; text-transform:uppercase; letter-spacing:0.05em; color:var(--sa-muted); font-weight:600; margin-bottom:6px;">
            {_esc(title)}
          </div>
          <div style="font-size:14.5px; font-weight:600; color:var(--sa-ink); line-height:1.45;">
            {_esc(val)}
          </div>
        </div>
        """
        for title, val in cards
    )

    derm_bg = "background:linear-gradient(135deg,#FFF0F5,#FFE2ED); border-color:rgba(230,62,122,0.35);" if derm_needed else ""
    derm_title = "🩺 Dermatologist Referral Recommended" if derm_needed else "🩺 Dermatologist Referral Guidance"

    return f"""
    <div class="sa-info-grid">
      {mini_cards_html}
    </div>
    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:16px; margin-top:16px;">
      <div class="sa-mini-card">
        <div style="font-size:12px; text-transform:uppercase; letter-spacing:0.05em; color:#E63E7A; font-weight:700; margin-bottom:8px;">
          Gemini Visual Assessment
        </div>
        <div style="font-size:14px; color:var(--sa-ink); line-height:1.55;">{gemini_text}</div>
      </div>
      <div class="sa-mini-card" style="{derm_bg}">
        <div style="font-size:12px; text-transform:uppercase; letter-spacing:0.05em; color:#E63E7A; font-weight:700; margin-bottom:8px;">
          {derm_title}
        </div>
        <div style="font-size:14px; color:var(--sa-ink); line-height:1.55;">{_esc(derm_text)}</div>
      </div>
    </div>
    """


# ===================================================================== SCREEN 5: PRODUCTS
def _bottle_svg(category: str, rank: int) -> str:
    cat = (category or "").lower()
    accent = "#141E46" if rank == 1 else ("#E63E7A" if rank == 2 else "#3B4A8A")
    if "cleanser" in cat or "wash" in cat:
        return f"""
        <svg width="110" height="145" viewBox="0 0 110 145" fill="none">
          <ellipse cx="55" cy="134" rx="34" ry="7" fill="rgba(20,30,70,0.14)"/>
          <path d="M48 16 H68 V22 H57 V32 H53 V22 H48 Z" fill="#141E46"/>
          <rect x="45" y="32" width="20" height="10" rx="3" fill="#F8D3E1"/>
          <rect x="29" y="42" width="52" height="88" rx="14" fill="rgba(255,255,255,0.85)" stroke="{accent}" stroke-width="1.8"/>
          <rect x="35" y="58" width="40" height="54" rx="8" fill="rgba(253,235,242,0.82)"/>
          <line x1="42" y1="76" x2="68" y2="76" stroke="{accent}" stroke-width="1.4"/>
          <line x1="46" y1="86" x2="64" y2="86" stroke="#E63E7A" stroke-width="1.2" opacity="0.75"/>
        </svg>
        """
    if "moisturizer" in cat or "cream" in cat or "mask" in cat:
        return f"""
        <svg width="120" height="145" viewBox="0 0 120 145" fill="none">
          <ellipse cx="60" cy="132" rx="40" ry="8" fill="rgba(20,30,70,0.14)"/>
          <rect x="28" y="48" width="64" height="18" rx="6" fill="{accent}"/>
          <rect x="22" y="64" width="76" height="62" rx="18" fill="rgba(255,255,255,0.88)" stroke="{accent}" stroke-width="1.8"/>
          <rect x="32" y="76" width="56" height="36" rx="10" fill="rgba(253,235,242,0.85)"/>
          <line x1="42" y1="92" x2="78" y2="92" stroke="#E63E7A" stroke-width="1.4"/>
        </svg>
        """
    return f"""
    <svg width="110" height="145" viewBox="0 0 110 145" fill="none">
      <ellipse cx="55" cy="134" rx="32" ry="7" fill="rgba(20,30,70,0.14)"/>
      <rect x="49" y="14" width="12" height="18" rx="6" fill="#141E46"/>
      <rect x="43" y="30" width="24" height="12" rx="4" fill="#F8D3E1"/>
      <path d="M36 46 C36 42 74 42 74 46 L78 58 V120 C78 126 72 130 66 130 H44 C38 130 32 126 32 120 V58 Z"
            fill="rgba(255,255,255,0.85)" stroke="{accent}" stroke-width="1.8"/>
      <rect x="38" y="64" width="34" height="52" rx="8" fill="rgba(253,235,242,0.85)"/>
      <line x1="44" y1="84" x2="66" y2="84" stroke="{accent}" stroke-width="1.4"/>
      <line x1="48" y1="94" x2="62" y2="94" stroke="#E63E7A" stroke-width="1.2" opacity="0.75"/>
    </svg>
    """


def render_products_screen(recs: list[dict], adv) -> str:
    header = """
    <div style="text-align:center; max-width:700px; margin:0 auto 12px;">
      <span class="sa-eyebrow">✦ Pakistani Skincare Brands &amp; AM/PM Regimen</span>
      <h2 class="sa-h1" style="font-size:40px; margin:12px 0 8px;">Your Personalized Skincare Picks</h2>
      <p class="sa-subtitle">
        Tailored Pakistani &amp; pharmacy skincare picks matched to your skin condition, skin type, symptoms, and custom instructions.
      </p>
    </div>
    """

    if adv is None:
        return header + """
        <div class="sa-card" style="text-align:center; max-width:640px; margin:24px auto;">
          <h3 style="font-family:var(--sa-serif); font-size:24px; margin:0 0 8px;">Skincare Recommendations Unavailable</h3>
          <p class="sa-subtitle">The Gemini advisor could not be reached, so personalized ingredient and routine guidance is unavailable.</p>
        </div>
        """

    if not recs:
        msg = (
            "Your skin looks healthy; targeted treatment products aren't necessary. Gentle cleansing, moisturizing, and daily sunscreen are enough."
            if not adv.treatment_products_needed
            else "No specific treatment recommendations were generated for this case."
        )
        return header + f"""
        <div class="sa-card" style="text-align:center; max-width:640px; margin:24px auto;">
          <h3 style="font-family:var(--sa-serif); font-size:24px; margin:0 0 8px;">No Active Treatment Needed</h3>
          <p class="sa-subtitle">{_esc(msg)}</p>
        </div>
        """

    # AM / PM Routine Banner
    am_steps = "".join(f"<li>{_esc(s)}</li>" for s in (getattr(adv, "am_routine", None) or []))
    pm_steps = "".join(f"<li>{_esc(s)}</li>" for s in (getattr(adv, "pm_routine", None) or []))
    routine_html = ""
    if am_steps or pm_steps:
        routine_html = f"""
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:16px; margin:18px 0 6px;">
          <div class="sa-mini-card" style="background:rgba(255,255,255,0.92);">
            <div style="font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#E63E7A; margin-bottom:8px;">
              ☀️ Morning (AM) Routine
            </div>
            <ol style="margin:0 0 0 18px; padding:0; font-size:13.5px; color:var(--sa-ink); line-height:1.6;">{am_steps or '<li>Gentle cleanser & SPF</li>'}</ol>
          </div>
          <div class="sa-mini-card" style="background:rgba(255,255,255,0.92);">
            <div style="font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:var(--sa-ink); margin-bottom:8px;">
              🌙 Evening (PM) Routine
            </div>
            <ol style="margin:0 0 0 18px; padding:0; font-size:13.5px; color:var(--sa-ink); line-height:1.6;">{pm_steps or '<li>Gentle cleanser & moisturizer</li>'}</ol>
          </div>
        </div>
        """

    cards_html = []
    for r in recs[:3]:
        badge_bg = "#141E46" if r["rank"] == 1 else "#E63E7A"
        badge_txt = f"#{r['rank']} {_esc(r['label'])}" + (" 🏆" if r["rank"] == 1 else "")
        actives = "".join(
            f'<span style="background:#E8F7EE; color:#166534; padding:4px 10px; border-radius:999px; font-size:11.5px; font-weight:600;">✓ {_esc(a)}</span>'
            for a in r.get("target_actives", [])
        )
        avoids = "".join(
            f'<span style="background:#FFE4EC; color:#9E174D; padding:4px 10px; border-radius:999px; font-size:11.5px; font-weight:600;">✕ {_esc(a)}</span>'
            for a in r.get("avoid_ingredients", [])
        )
        role = r.get("step_role", "Skincare Step")
        brand = r.get("brand_name", "Pakistani Skincare")
        title = r.get("product_title", "Tailored Formulation")
        usage = r.get("usage_note", "")
        q_term = quote_plus(f"{brand} {title}")
        shop_naheed = f"https://www.naheed.pk/catalogsearch/result/?q={q_term}"
        shop_google = f"https://www.google.com/search?q={quote_plus(brand + ' ' + title + ' buy Pakistan')}"

        cards_html.append(
            f"""
            <div class="sa-product-card">
              <div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                  <span style="background:{badge_bg}; color:#FFFFFF; font-size:11.5px; font-weight:700; padding:5px 12px; border-radius:999px;">
                    {badge_txt}
                  </span>
                  <span style="font-size:12px; color:var(--sa-muted); font-weight:600;">{_esc(role)}</span>
                </div>

                <div class="sa-bottle-pedestal">
                  {_bottle_svg(role + " " + title, r["rank"])}
                </div>

                <div style="font-size:11.5px; text-transform:uppercase; letter-spacing:0.06em; color:#E63E7A; font-weight:700;">
                  {_esc(brand)}
                </div>
                <h3 style="font-family:var(--sa-serif); font-size:23px; font-weight:700; color:var(--sa-ink); margin:4px 0 8px; line-height:1.2;">
                  {_esc(title)}
                </h3>

                <p style="font-size:13.5px; color:var(--sa-ink-soft); line-height:1.55; margin:0 0 12px;">
                  {_esc(r['reasoning'])}
                </p>

                <div style="margin-bottom:10px;">
                  <div style="font-size:11px; font-weight:700; text-transform:uppercase; color:#166534; margin-bottom:5px;">Look For (Actives)</div>
                  <div style="display:flex; flex-wrap:wrap; gap:5px;">{actives}</div>
                </div>
              </div>

              <div>
                <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
                  <a href="{shop_naheed}" target="_blank" rel="noopener noreferrer"
                     style="flex:1; text-align:center; background:#141E46; color:#FFFFFF; text-decoration:none;
                            font-size:12px; font-weight:700; padding:9px 12px; border-radius:999px;">
                    Shop on Naheed.pk ↗
                  </a>
                  <a href="{shop_google}" target="_blank" rel="noopener noreferrer"
                     style="flex:1; text-align:center; background:#FFFFFF; color:var(--sa-ink); text-decoration:none;
                            border:1px solid rgba(20,30,70,0.18); font-size:12px; font-weight:700; padding:9px 12px; border-radius:999px;">
                    Find in Pakistan ↗
                  </a>
                </div>

                <details class="sa-details-drawer" open>
                  <summary>Usage &amp; Ingredients Guide ▾</summary>
                  <div style="margin-top:8px; color:var(--sa-ink-soft); line-height:1.5;">
                    <p style="margin:0 0 8px;"><strong>How to Use:</strong> {_esc(usage)}</p>
                    {f'<div style="font-size:11px; font-weight:700; text-transform:uppercase; color:#9E174D; margin-bottom:4px;">Avoid</div><div style="display:flex; flex-wrap:wrap; gap:5px;">{avoids}</div>' if avoids else ''}
                  </div>
                </details>
              </div>
            </div>
            """
        )

    patch_html = (
        f"""
        <div style="margin-top:22px; text-align:center;">
          <span style="display:inline-block; background:rgba(255,255,255,0.92); border:1px solid var(--sa-border-pink);
                       border-radius:999px; padding:10px 20px; font-size:13px; color:var(--sa-ink);">
            🧪 <strong>Patch Test Reminder:</strong> {_esc(adv.patch_test_reminder)}
          </span>
        </div>
        """
        if adv and adv.patch_test_reminder
        else ""
    )

    return header + routine_html + f'<div class="sa-products-grid">{"".join(cards_html)}</div>' + patch_html


# ===================================================================== SCREEN 6: PRODUCT COMPATIBILITY CHECKER
def render_compatibility_result(
    res,
    skin_context: dict,
) -> str:
    verdict_styles = {
        "Suitable": ("#166534", "#E8F7EE", "✅ Suitable for Your Skin"),
        "Use with Caution": ("#92400E", "#FEF3C7", "⚠️ Use with Caution"),
        "Not Recommended": ("#9E174D", "#FFE4EC", "⛔ Not Recommended"),
    }
    fg, bg, badge_label = verdict_styles.get(res.verdict, ("#141E46", "#FDEBF2", res.verdict))
    pname = res.detected_product_name or "Evaluated Product"
    source_label = "Evaluated Skincare Product"

    helpful_pills = "".join(
        f'<span style="background:#E8F7EE; color:#166534; padding:5px 11px; border-radius:999px; font-size:12px; font-weight:600;">✓ {_esc(i)}</span>'
        for i in res.helpful_ingredients
    ) or '<span style="color:var(--sa-muted); font-size:12.5px;">None specifically highlighted</span>'

    risk_pills = "".join(
        f'<span style="background:#FFE4EC; color:#9E174D; padding:5px 11px; border-radius:999px; font-size:12px; font-weight:600;">⚠ {_esc(i)}</span>'
        for i in res.risk_ingredients
    ) or '<span style="color:var(--sa-muted); font-size:12.5px;">No major irritant flags detected</span>'

    alt_html = ""
    alts = getattr(res, "safer_alternatives", None) or []
    if alts:
        alt_cards = "".join(
            f"""
            <div class="sa-mini-card" style="padding:14px 16px; display:flex; flex-direction:column; justify-content:space-between; gap:8px;">
              <div>
                <div style="font-size:11px; font-weight:700; color:#E63E7A; text-transform:uppercase;">{_esc(a.brand_name)}</div>
                <div style="font-weight:700; font-size:14.5px; color:var(--sa-ink); margin:2px 0;">{_esc(a.product_name)}</div>
                <div style="font-size:12.5px; color:var(--sa-muted);">{_esc(a.category)}</div>
              </div>
              <a href="https://www.naheed.pk/catalogsearch/result/?q={quote_plus(a.brand_name + ' ' + a.product_name)}"
                 target="_blank" rel="noopener noreferrer"
                 style="display:inline-block; text-align:center; background:#141E46; color:#FFFFFF; text-decoration:none;
                        font-size:11.5px; font-weight:700; padding:7px 10px; border-radius:999px;">
                Shop in Pakistan ↗
              </a>
            </div>
            """
            for a in alts
        )
        alt_html = f"""
        <div style="margin-top:20px;">
          <h4 style="font-family:var(--sa-serif); font-size:22px; color:var(--sa-ink); margin:0 0 10px;">
            Safer Pakistani Brand Alternatives
          </h4>
          <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:12px;">
            {alt_cards}
          </div>
        </div>
        """

    ctx_summary = (
        f"Condition: {skin_context.get('predicted_condition', 'Not run')} · "
        f"Skin Type: {skin_context.get('skin_type', 'Unspecified')}"
    )

    return f"""
    <div class="sa-card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
        <span style="background:{bg}; color:{fg}; padding:6px 14px; border-radius:999px; font-size:13px; font-weight:700;">
          {_esc(badge_label)}
        </span>
        <span style="font-size:12.5px; color:var(--sa-muted); font-weight:600;">{_esc(ctx_summary)}</span>
      </div>

      <div style="font-size:12px; text-transform:uppercase; letter-spacing:0.05em; color:#E63E7A; font-weight:700;">
        {_esc(source_label)}
      </div>
      <h3 style="font-family:var(--sa-serif); font-size:30px; color:var(--sa-ink); margin:2px 0 12px;">
        {_esc(pname)}
      </h3>

      <div style="margin-bottom:16px;">
        <div style="display:flex; justify-content:space-between; font-size:13.5px; font-weight:700; color:var(--sa-ink);">
          <span>Skin Compatibility Score</span>
          <span>{int(res.compatibility_score)} / 100</span>
        </div>
        <div class="sa-prob-track">
          <div class="sa-prob-fill" style="width:{min(100, max(0, int(res.compatibility_score)))}%; background:{fg};"></div>
        </div>
      </div>

      <p style="font-size:14.5px; color:var(--sa-ink-soft); line-height:1.6; margin:0 0 16px;">
        {_esc(res.summary)}
      </p>

      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:14px; margin-bottom:16px;">
        <div class="sa-mini-card" style="padding:14px;">
          <div style="font-size:11.5px; font-weight:700; text-transform:uppercase; color:#166534; margin-bottom:8px;">
            Helpful Ingredients
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:6px;">{helpful_pills}</div>
        </div>
        <div class="sa-mini-card" style="padding:14px;">
          <div style="font-size:11.5px; font-weight:700; text-transform:uppercase; color:#9E174D; margin-bottom:8px;">
            Potential Risk / Irritants
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:6px;">{risk_pills}</div>
        </div>
      </div>

      <div class="sa-mini-card" style="padding:14px 16px; background:rgba(253,235,242,0.55);">
        <div style="font-size:12px; font-weight:700; color:var(--sa-ink); margin-bottom:4px;">Usage Guidance</div>
        <div style="font-size:13.5px; color:var(--sa-ink-soft); line-height:1.5;">{_esc(res.usage_advice)}</div>
      </div>

      {alt_html}

      <div style="margin-top:14px; font-size:12.5px; color:var(--sa-muted);">
        🧪 <strong>Patch Test:</strong> {_esc(res.patch_test_reminder)}
      </div>
    </div>
    """


# ===================================================================== ROUTINE & INGREDIENT CONFLICT CHECKER
def render_routine_conflict_result(res) -> str:
    styles = {
        "Safe to Layer": ("#166534", "#E8F7EE", "✅ Safe to Layer Together"),
        "Needs Alternation": ("#92400E", "#FEF3C7", "⚠️ Needs Alternation / Spacing"),
        "High Irritation Risk": ("#9E174D", "#FFE4EC", "⛔ High Irritation Risk"),
    }
    fg, bg, label = styles.get(res.overall_status, ("#141E46", "#FDEBF2", res.overall_status))
    conflicts_html = "".join(f"<li>{_esc(c)}</li>" for c in (res.conflicts or [])) or "<li>No major active-ingredient clashes detected.</li>"
    am_html = "".join(f"<li>{_esc(s)}</li>" for s in (res.safe_am_order or [])) or "<li>Follow gentle cleanser + SPF.</li>"
    pm_html = "".join(f"<li>{_esc(s)}</li>" for s in (res.safe_pm_schedule or [])) or "<li>Follow gentle cleanser + moisturizer.</li>"

    return f"""
    <div class="sa-card">
      <div style="margin-bottom:12px;">
        <span style="background:{bg}; color:{fg}; padding:6px 14px; border-radius:999px; font-size:13px; font-weight:700;">
          {_esc(label)}
        </span>
      </div>
      <p style="font-size:14.5px; color:var(--sa-ink-soft); line-height:1.6; margin:0 0 14px;">{_esc(res.summary)}</p>

      <div class="sa-mini-card" style="padding:14px 16px; margin-bottom:14px;">
        <div style="font-size:11.5px; font-weight:700; text-transform:uppercase; color:{fg}; margin-bottom:6px;">
          Detected Ingredient Interactions
        </div>
        <ul style="margin:0 0 0 18px; padding:0; font-size:13.5px; color:var(--sa-ink); line-height:1.55;">{conflicts_html}</ul>
      </div>

      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:14px; margin-bottom:14px;">
        <div class="sa-mini-card" style="padding:14px 16px;">
          <div style="font-size:11.5px; font-weight:700; text-transform:uppercase; color:#E63E7A; margin-bottom:6px;">
            ☀️ Safe Morning (AM) Order
          </div>
          <ol style="margin:0 0 0 18px; padding:0; font-size:13px; color:var(--sa-ink); line-height:1.55;">{am_html}</ol>
        </div>
        <div class="sa-mini-card" style="padding:14px 16px;">
          <div style="font-size:11.5px; font-weight:700; text-transform:uppercase; color:var(--sa-ink); margin-bottom:6px;">
            🌙 Safe Evening (PM) Schedule
          </div>
          <ol style="margin:0 0 0 18px; padding:0; font-size:13px; color:var(--sa-ink); line-height:1.55;">{pm_html}</ol>
        </div>
      </div>

      <div style="font-size:13px; color:var(--sa-muted);">
        💡 <strong>Layering Tip:</strong> {_esc(res.tips)}
      </div>
    </div>
    """


# ===================================================================== SKIN PROGRESS TRACKER (BEFORE / AFTER)
def progress_chart(prev_report: dict, curr_report: dict):
    import plotly.graph_objects as go

    classes = [config.DISPLAY_NAMES[c] for c in config.CLASS_NAMES]
    prev_scores = [prev_report.get("class_scores", {}).get(c, 0.0) * 100 for c in classes]
    curr_scores = [curr_report.get("class_scores", {}).get(c, 0.0) * 100 for c in classes]

    fig = go.Figure(
        data=[
            go.Bar(name="Previous Scan", x=classes, y=prev_scores, marker_color="#D8BFD0"),
            go.Bar(name="Current Scan", x=classes, y=curr_scores, marker_color="#141E46"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title=dict(text="Before vs. After Class Probabilities (%)", x=0.02, font=dict(size=15, color="#141E46")),
        yaxis=dict(range=[0, 108], title="Confidence (%)", gridcolor="#F3E2EA"),
        height=300,
        margin=dict(l=20, r=20, t=50, b=36),
        plot_bgcolor="#FFF9FB",
        paper_bgcolor="#FFF9FB",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=13, color="#141E46"),
    )
    return fig


def render_progress_comparison(prev_report: dict, curr_report: dict) -> str:
    p_dc = prev_report.get("detected_condition", {})
    c_dc = curr_report.get("detected_condition", {})
    p_dt = prev_report.get("generated_at_utc", "Previous")
    c_dt = curr_report.get("generated_at_utc", "Current")

    rows = []
    for c in config.CLASS_NAMES:
        name = config.DISPLAY_NAMES[c]
        pv = prev_report.get("class_scores", {}).get(name, 0.0) * 100
        cv = curr_report.get("class_scores", {}).get(name, 0.0) * 100
        diff = cv - pv
        sign = "+" if diff >= 0 else ""
        # For Normal, increase is positive; for conditions, decrease is positive
        good = (diff >= 0) if name == "Normal" else (diff <= 0)
        color = "#166534" if good else "#9E174D"
        rows.append(
            f"""
            <div class="sa-mini-card" style="padding:14px 16px;">
              <div style="font-size:12px; color:var(--sa-muted); font-weight:600;">{_esc(name)}</div>
              <div style="font-size:20px; font-weight:700; color:var(--sa-ink); margin:4px 0;">
                {pv:.1f}% → {cv:.1f}%
              </div>
              <div style="font-size:12.5px; font-weight:700; color:{color};">
                {sign}{diff:.1f}% change
              </div>
            </div>
            """
        )

    p_sym = prev_report.get("user_assessment", {}).get("Symptoms", "None")
    c_sym = curr_report.get("user_assessment", {}).get("Symptoms", "None")
    p_sym_s = ", ".join(p_sym) if isinstance(p_sym, list) else str(p_sym)
    c_sym_s = ", ".join(c_sym) if isinstance(c_sym, list) else str(c_sym)

    return f"""
    <div class="sa-card" style="margin-bottom:18px;">
      <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:14px;">
        <div>
          <span class="sa-eyebrow">Before → After Comparison</span>
          <h3 style="font-family:var(--sa-serif); font-size:28px; color:var(--sa-ink); margin:8px 0 4px;">
            {_esc(p_dc.get('class', '—'))} ({p_dc.get('confidence', 0)*100:.1f}%)
            → {_esc(c_dc.get('class', '—'))} ({c_dc.get('confidence', 0)*100:.1f}%)
          </h3>
          <div style="font-size:12.5px; color:var(--sa-muted);">
            Previous: {_esc(p_dt)} &nbsp;|&nbsp; Current: {_esc(c_dt)}
          </div>
        </div>
      </div>

      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin-bottom:14px;">
        {''.join(rows)}
      </div>

      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px;">
        <div class="sa-mini-card" style="padding:12px 14px;">
          <div style="font-size:11.5px; font-weight:700; color:var(--sa-muted); text-transform:uppercase;">Previous Symptoms</div>
          <div style="font-size:13.5px; color:var(--sa-ink); margin-top:4px;">{_esc(p_sym_s)}</div>
        </div>
        <div class="sa-mini-card" style="padding:12px 14px;">
          <div style="font-size:11.5px; font-weight:700; color:#E63E7A; text-transform:uppercase;">Current Symptoms</div>
          <div style="font-size:13.5px; color:var(--sa-ink); margin-top:4px;">{_esc(c_sym_s)}</div>
        </div>
      </div>
    </div>
    """
