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
    p = config.BASE_DIR / "assets" / "face_3d.png"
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
      <svg width="34" height="34" viewBox="0 0 36 36" fill="none" aria-hidden="true" style="flex-shrink:0;">
        <defs>
          <linearGradient id="glowraLogoGrad" x1="4" y1="4" x2="32" y2="32" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stop-color="#231F20"/>
            <stop offset="55%" stop-color="#8B5E73"/>
            <stop offset="100%" stop-color="#B84A6A"/>
          </linearGradient>
        </defs>
        <rect x="2" y="2" width="32" height="32" rx="10" fill="url(#glowraLogoGrad)"/>
        <path d="M18 7.5C18 7.5 12.5 14 12.5 18.5C12.5 21.54 14.96 24 18 24C21.04 24 23.5 21.54 23.5 18.5C23.5 14 18 7.5 18 7.5Z" fill="#FFFFFF" fill-opacity="0.95"/>
        <circle cx="18" cy="19" r="2.2" fill="#B84A6A"/>
      </svg>
      <span class="sa-brand-text">GLOWRA-<span class="sa-brand-ai">AI</span></span>
    </div>
    """


def render_post_proc_hero() -> str:
    face_uri = _face_3d_data_uri()
    face_el = (
        f'<img src="{face_uri}" alt="Skin Recovery" style="width:185px; height:185px; object-fit:cover; border-radius:50%; border:4px solid #FFFFFF; box-shadow:0 12px 28px rgba(35,31,32,0.10);" />'
        if face_uri
        else ""
    )
    return f"""
    <div class="sa-pp-hero">
      <div>
        <span class="sa-eyebrow">Post-Procedure Skin Assessment</span>
        <h1 style="font-family:var(--sa-serif); font-size:clamp(30px, 3.6vw, 42px); font-weight:700; color:var(--sa-ink); margin:10px 0 8px; line-height:1.12;">
          Track Your Skin Recovery
        </h1>
        <p style="font-size:14.5px; color:var(--sa-ink-soft); margin:0 0 16px; max-width:560px; line-height:1.55;">
          Compare your skin condition before and after the procedure and get personalized insights.
        </p>
        <div style="display:flex; flex-wrap:wrap; gap:10px;">
          <span style="background:#FFFFFF; border:1px solid var(--sa-border); border-radius:999px; padding:6px 14px; font-size:12.5px; font-weight:600; color:var(--sa-ink);">🛡️ Safe &amp; Reliable</span>
          <span style="background:#FFFFFF; border:1px solid var(--sa-border); border-radius:999px; padding:6px 14px; font-size:12.5px; font-weight:600; color:var(--sa-ink);">✨ AI Powered</span>
          <span style="background:#FFFFFF; border:1px solid var(--sa-border); border-radius:999px; padding:6px 14px; font-size:12.5px; font-weight:600; color:var(--sa-ink);">💗 Expert Care</span>
        </div>
      </div>
      <div style="display:flex; justify-content:center; align-items:center;">
        {face_el}
      </div>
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
    <div id="sa-how-it-works" class="sa-card" style="margin-top:26px; padding:26px 28px;">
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


# ===================================================================== SCREEN 2: ASSESSMENT (HERO, PREVIEW, QUALITY, FOOTER)
def render_assessment_hero() -> str:
    face_uri = _face_3d_data_uri()
    face_el = (
        f'<img src="{face_uri}" alt="Skin Assessment" style="width:190px; height:190px; object-fit:cover; border-radius:50%; border:4px solid #FFFFFF; box-shadow:0 12px 28px rgba(35,31,32,0.10);" />'
        if face_uri
        else ""
    )
    shield_svg = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#B84A6A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/></svg>'
    sparkle_svg = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#B84A6A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>'
    heart_svg = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#B84A6A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></svg>'
    return f"""
    <div class="sa-pp-hero">
      <div>
        <span class="sa-eyebrow">✦ AI-Assisted Skin Assessment</span>
        <h1 style="font-family:var(--sa-serif); font-size:clamp(30px, 3.6vw, 42px); font-weight:700; color:var(--sa-ink); margin:10px 0 8px; line-height:1.12;">
          Understand Your Skin, Better.
        </h1>
        <p style="font-size:14.5px; color:var(--sa-ink-soft); margin:0 0 16px; max-width:560px; line-height:1.55;">
          Upload a clear facial photo for quality-gated EfficientNet-B0 classification, Gemini visual cross-checking, and personalized Pakistani skincare picks.
        </p>
        <div style="display:flex; flex-wrap:wrap; gap:10px;">
          <span style="display:inline-flex; align-items:center; gap:6px; background:#FFFFFF; border:1px solid var(--sa-border); border-radius:999px; padding:6px 14px; font-size:12.5px; font-weight:600; color:var(--sa-ink);">{shield_svg} Quality-Gated</span>
          <span style="display:inline-flex; align-items:center; gap:6px; background:#FFFFFF; border:1px solid var(--sa-border); border-radius:999px; padding:6px 14px; font-size:12.5px; font-weight:600; color:var(--sa-ink);">{sparkle_svg} Dual AI Cross-Check</span>
          <span style="display:inline-flex; align-items:center; gap:6px; background:#FFFFFF; border:1px solid var(--sa-border); border-radius:999px; padding:6px 14px; font-size:12.5px; font-weight:600; color:var(--sa-ink);">{heart_svg} Personalized Routine</span>
        </div>
      </div>
      <div style="display:flex; justify-content:center; align-items:center;">
        {face_el}
      </div>
    </div>
    """


def render_assessment_preview_html(img: Image.Image | None = None) -> str:
    eye_svg = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#B84A6A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>'
    cam_svg = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#8B5E73" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/></svg>'
    cls = "sa-assess-preview-card has-image" if img is not None else "sa-assess-preview-card"
    if img is None:
        body = f"""
        <div style="flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; padding:18px 10px; border:1px dashed var(--sa-border); border-radius:12px; background:#FAF7F5;">
          <div style="margin-bottom:8px;">{cam_svg}</div>
          <div style="font-size:12.5px; font-weight:600; color:var(--sa-ink);">No photo selected</div>
          <div style="font-size:11.5px; color:var(--sa-muted); margin-top:3px;">JPG, PNG, WEBP · Min 96×96px</div>
        </div>
        """
        state_pill = '<span style="font-size:11px; color:var(--sa-muted); font-weight:600;">Empty</span>'
    else:
        uri = pil_to_data_uri(img, max_side=360)
        w, h = img.size
        body = f"""
        <div style="flex:1; display:flex; align-items:center; justify-content:center; overflow:hidden; border-radius:12px; background:#FAF7F5; border:1px solid var(--sa-border);">
          <img src="{uri}" alt="Uploaded face preview" style="width:100%; max-height:165px; object-fit:cover; display:block;" />
        </div>
        """
        state_pill = f'<span style="font-size:11px; color:#B84A6A; font-weight:700;">Selected · {w}×{h}px</span>'
    return f"""
    <div class="{cls}">
      <div style="display:flex; align-items:center; justify-content:space-between; gap:7px; margin-bottom:10px;">
        <div style="display:flex; align-items:center; gap:7px;">
          {eye_svg}
          <span style="font-size:13.5px; font-weight:700; color:var(--sa-ink);">Image Preview</span>
        </div>
        {state_pill}
      </div>
      {body}
    </div>
    """


def render_assessment_quality_html(
    img: Image.Image | None = None,
    quality_res=None,
    face_found: bool | None = None,
) -> str:
    check_row = (
        '<div style="display:flex; align-items:center; gap:8px; font-size:12.5px; color:var(--sa-ink);">'
        '<span style="width:18px; height:18px; border-radius:50%; background:{bg}; color:{fg}; display:inline-flex; align-items:center; justify-content:center; font-size:11px; font-weight:700; flex-shrink:0;">{icon}</span>'
        '<span>{text}</span></div>'
    )

    if img is None or quality_res is None:
        badge = '<span class="sa-assess-badge-idle">Waiting for Photo</span>'
        rows = "".join([
            check_row.format(bg="#FFFFFF", fg="#8B5E73", icon="•", text="Clear face or skin area"),
            check_row.format(bg="#FFFFFF", fg="#8B5E73", icon="•", text="Balanced natural lighting"),
            check_row.format(bg="#FFFFFF", fg="#8B5E73", icon="•", text="Minimum 96×96px resolution"),
        ])
        note = '<div style="font-size:11.5px; color:var(--sa-muted); margin-top:4px;">Instant OpenCV quality check runs as soon as you upload.</div>'
    else:
        w, h = img.size
        size_ok = min(w, h) >= config.MIN_IMAGE_SIDE
        light_ok = config.DARK_THRESHOLD <= quality_res.brightness <= config.BRIGHT_THRESHOLD
        sharp_ok = quality_res.blur_score >= config.BLUR_THRESHOLD

        if quality_res.passed:
            badge = '<span class="sa-assess-badge-ok">Good Quality ✓</span>'
            note = f'<div style="font-size:11.5px; color:#166534; margin-top:4px;">Ready for AI skin analysis ({w}×{h}px).</div>'
        else:
            badge = '<span class="sa-assess-badge-warn">Needs Attention ⚠️</span>'
            note = f'<div style="font-size:11.5px; color:#92400E; margin-top:4px;">{_esc(quality_res.message)}</div>'

        face_label = "Clear face detected" if face_found else "Close-up / skin frame"
        rows = "".join([
            check_row.format(
                bg="#DCFCE7" if face_found else "#FCEBF1",
                fg="#166534" if face_found else "#B84A6A",
                icon="✓" if face_found else "i",
                text=face_label,
            ),
            check_row.format(
                bg="#DCFCE7" if light_ok else "#FEF3C7",
                fg="#166534" if light_ok else "#92400E",
                icon="✓" if light_ok else "!",
                text=f"Good lighting ({quality_res.brightness:.0f})" if light_ok else f"Check lighting ({quality_res.brightness:.0f})",
            ),
            check_row.format(
                bg="#DCFCE7" if (size_ok and sharp_ok) else "#FEF3C7",
                fg="#166534" if (size_ok and sharp_ok) else "#92400E",
                icon="✓" if (size_ok and sharp_ok) else "!",
                text=f"Proper size & focus ({w}×{h}px)" if (size_ok and sharp_ok) else f"Check sharpness / size ({w}×{h}px)",
            ),
        ])

    return f"""
    <div class="sa-assess-quality-card">
      <div style="display:flex; align-items:center; gap:8px;">
        <span style="width:20px; height:20px; border-radius:50%; background:#B84A6A; color:#FFFFFF; display:inline-flex; align-items:center; justify-content:center; font-size:11px; font-weight:700;">✓</span>
        <span style="font-size:13.5px; font-weight:700; color:var(--sa-ink);">Image Quality Check</span>
      </div>
      {badge}
      <div style="display:flex; flex-direction:column; gap:8px; margin-top:2px;">
        {rows}
      </div>
      {note}
    </div>
    """


def render_assessment_footer() -> str:
    shield_svg = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#B84A6A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/></svg>'
    eye_off_svg = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#B84A6A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9.88 9.88a3 3 0 1 0 4.24 4.24"/><path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c7 0 10 7 10 7a13.16 13.16 0 0 1-1.67 2.68"/><path d="M6.61 6.61A13.526 13.526 0 0 0 2 12s3 7 10 7a9.74 9.74 0 0 0 5.39-1.61"/><line x1="2" x2="22" y1="2" y2="22"/></svg>'
    sparkles_svg = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#B84A6A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>'
    info_svg = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#B84A6A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>'

    items = [
        (sparkles_svg, "GLOWRA-AI", "AI-assisted skin assessment"),
        (eye_off_svg, "In-Session Processing", "Photos are not permanently stored by GLOWRA-AI"),
        (shield_svg, "Gemini Vision Check", "Sent to Google Gemini API for visual verification"),
        (info_svg, "Educational Disclaimer", "Not a medical diagnosis; consult a dermatologist"),
    ]
    cols = "".join(
        f"""
        <div style="display:flex; align-items:flex-start; gap:10px;">
          <span style="width:34px; height:34px; border-radius:10px; background:#FFFFFF; border:1px solid var(--sa-border); display:inline-flex; align-items:center; justify-content:center; flex-shrink:0;">{icon}</span>
          <div>
            <div style="font-size:13px; font-weight:700; color:var(--sa-ink);">{title}</div>
            <div style="font-size:11.5px; color:var(--sa-muted); line-height:1.4;">{sub}</div>
          </div>
        </div>
        """
        for icon, title, sub in items
    )
    return f'<div class="sa-assess-footer">{cols}</div>'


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
          {error_banner or '<div style="margin-top:12px; padding:10px 14px; border-radius:12px; background:var(--sa-surface-soft); border:1px solid var(--sa-border); font-size:12.5px; color:var(--sa-ink-soft);">✨ This may take a few moments. Please do not close this tab.</div>'}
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
    cc_status = (
        "unable_to_verify"
        if adv is None
        else getattr(adv, "cross_check_status", "consistent" if adv.image_consistent_with_model else "inconsistent")
    )

    if dc["low_confidence"]:
        low_conf_badge = (
            f'<span style="background:#FFE8EE; color:#9E174D; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600;">'
            f'⚠️ Low Confidence (&lt;{config.LOW_CONFIDENCE_THRESHOLD:.0%})</span>'
        )
    elif cc_status == "inconsistent":
        low_conf_badge = (
            '<span style="background:#FFF3DF; color:#8A5300; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600;">'
            '⚠️ Review Recommended (Cross-Check Disagrees)</span>'
        )
    elif cc_status == "unable_to_verify":
        low_conf_badge = (
            '<span style="background:#F3E8EE; color:var(--sa-muted); padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600;">'
            'ℹ️ Secondary Verification Pending</span>'
        )
    else:
        low_conf_badge = (
            '<span style="background:#E8F7EE; color:#166534; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600;">'
            '✓ High Confidence</span>'
        )

    cross_note_html = ""
    if cc_status == "consistent":
        cross_badge = '<span style="background:#E8F7EE; color:#166534; padding:4px 12px; border-radius:999px; font-size:12.5px; font-weight:600;">✅ AI Cross-Check: Consistent</span>'
    elif cc_status == "inconsistent":
        cross_badge = '<span style="background:#FFF3DF; color:#8A5300; padding:4px 12px; border-radius:999px; font-size:12.5px; font-weight:600;">⚠️ AI Cross-Check: Inconsistent</span>'
        alt = f" Possible alternative: {adv.alternative_possibility}." if adv and adv.alternative_possibility else ""
        exp = (adv.consistency_explanation if adv and adv.consistency_explanation else "Secondary visual assessment disagrees with the classifier.")
        cross_note_html = (
            f'<div style="margin:8px 0 10px; padding:10px 12px; border-radius:12px; background:#FFF7ED; '
            f'border:1px solid #FDBA74; color:#9A3412; font-size:13px; line-height:1.45;">'
            f'<strong>Why it disagrees:</strong> {_esc(exp)}{_esc(alt)}</div>'
        )
    else:
        cross_badge = '<span style="background:#F3E8EE; color:var(--sa-muted); padding:4px 12px; border-radius:999px; font-size:12.5px; font-weight:600;">ℹ️ AI Cross-Check: Unable to Verify</span>'
        reason = (
            adv.consistency_explanation
            if adv and getattr(adv, "consistency_explanation", "")
            else "Insufficient visual detail or secondary verification service was unavailable."
        )
        cross_note_html = (
            f'<div style="margin:8px 0 10px; padding:10px 12px; border-radius:12px; background:rgba(243,232,238,0.65); '
            f'border:1px solid var(--sa-border); color:var(--sa-ink-soft); font-size:13px; line-height:1.45;">'
            f'<strong>Verification Note:</strong> {_esc(reason)}</div>'
        )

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

    alt_callout = ""
    if cc_status == "inconsistent" and adv and getattr(adv, "alternative_possibility", ""):
        alt_callout = (
            f'<div style="display:inline-flex; align-items:center; gap:8px; margin:2px 0 8px; padding:6px 14px; '
            f'border-radius:12px; background:#FCEBF1; border:1px solid #B84A6A; color:#231F20; font-size:13.5px; font-weight:700;">'
            f'🔍 Visual Cross-Check Suggests: <span style="color:#B84A6A;">{_esc(adv.alternative_possibility)}</span></div>'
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
        <div style="font-size:13px; color:var(--sa-muted); text-transform:uppercase; letter-spacing:0.05em;">Predicted Skin Condition (EfficientNet-B0)</div>
        <div style="display:flex; align-items:baseline; gap:16px; flex-wrap:wrap; margin:4px 0 6px;">
          <span style="font-family:var(--sa-serif); font-size:44px; font-weight:700; color:var(--sa-ink); line-height:1;">
            {_esc(dc['class'])}
          </span>
          <span style="font-size:22px; font-weight:700; color:#B84A6A;">{conf_pct:.1f}% Confidence</span>
        </div>
        {alt_callout}
        {cross_note_html}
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
          <div class="sa-mini-card">
            <div style="font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#E63E7A; margin-bottom:8px;">
              ☀️ Morning (AM) Routine
            </div>
            <ol style="margin:0 0 0 18px; padding:0; font-size:13.5px; color:var(--sa-ink); line-height:1.6;">{am_steps or '<li>Gentle cleanser & SPF</li>'}</ol>
          </div>
          <div class="sa-mini-card">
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
        img_url = r.get("image_url")
        pedestal_content = (
            f'<img src="{_esc(img_url)}" alt="{_esc(title)}" style="max-height:160px; max-width:100%; object-fit:contain; border-radius:14px;" />'
            if img_url
            else _bottle_svg(role + " " + title, r["rank"])
        )
        price_disp = r.get("price_display") or "Price unavailable"
        retailer = r.get("retailer") or "Unverified retailer"
        avail = r.get("availability") or "Purchase link unavailable"
        orig_note = ""
        if r.get("is_imported") and r.get("original_price"):
            orig_note = f"Imported · Orig ${r['original_price']:.2f} {r.get('original_currency', 'USD')}"
            if r.get("fx_updated_at"):
                orig_note += f" (FX: {r['fx_updated_at'][:16]})"
        elif r.get("description"):
            orig_note = r["description"][:110]

        buy_url = r.get("purchase_url")
        if buy_url:
            cta_html = (
                f'<a href="{_esc(buy_url)}" target="_blank" rel="noopener noreferrer" '
                'style="display:block; width:100%; text-align:center; background:#141E46; color:#FFFFFF; text-decoration:none; '
                'font-size:12.5px; font-weight:700; padding:10px 14px; border-radius:999px; margin-bottom:10px;">'
                'Buy Now →</a>'
            )
        else:
            cta_html = (
                '<div style="width:100%; text-align:center; background:rgba(20,30,70,0.06); color:var(--sa-muted); '
                'font-size:12px; font-weight:600; padding:9px 12px; border-radius:999px; margin-bottom:10px;">'
                'Purchase link unavailable</div>'
            )

        multi_opts = r.get("retailer_options") or []
        multi_html = ""
        if len(multi_opts) > 1:
            rows = "".join(
                f'<div style="display:flex; justify-content:space-between; align-items:center; gap:6px; font-size:11.5px; margin-top:4px;">'
                f'<span>{_esc(o["retailer"])} · <strong>{_esc(o["price_display"])}</strong> ({_esc(o["availability"])})</span>'
                f'<a href="{_esc(o["purchase_url"])}" target="_blank" rel="noopener noreferrer" style="color:#E63E7A; font-weight:700; text-decoration:none;">Buy ↗</a>'
                f'</div>'
                for o in multi_opts
            )
            multi_html = f'<div style="margin-bottom:10px; padding:8px 10px; border-radius:10px; background:rgba(255,255,255,0.65); border:1px solid var(--sa-border);"><div style="font-size:11px; font-weight:700; color:var(--sa-muted);">Available Retailers</div>{rows}</div>'

        role_low = (role + " " + title).lower()
        if "cleans" in role_low or "wash" in role_low:
            cat_key = "cleanser"
        elif "spf" in role_low or "sun" in role_low:
            cat_key = "sunscreen"
        elif "moistur" in role_low or "cream" in role_low or "barrier" in role_low:
            cat_key = "moisturizer"
        else:
            cat_key = "treatment"

        cards_html.append(
            f"""
            <div class="sa-product-card" data-cat="{cat_key}">
              <div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                  <span style="background:{badge_bg}; color:#FFFFFF; font-size:11.5px; font-weight:700; padding:5px 12px; border-radius:999px;">
                    {badge_txt}
                  </span>
                  <span style="font-size:12px; color:var(--sa-muted); font-weight:600;">{_esc(role)}</span>
                </div>

                <div class="sa-bottle-pedestal">
                  {pedestal_content}
                </div>

                <div style="font-size:11.5px; text-transform:uppercase; letter-spacing:0.06em; color:#E63E7A; font-weight:700;">
                  {_esc(brand)}
                </div>
                <h3 style="font-family:var(--sa-serif); font-size:23px; font-weight:700; color:var(--sa-ink); margin:4px 0 6px; line-height:1.2;">
                  {_esc(title)}
                </h3>

                <div style="display:flex; justify-content:space-between; align-items:baseline; gap:8px; margin-bottom:6px;">
                  <span style="font-size:18px; font-weight:800; color:var(--sa-ink);">{_esc(price_disp)}</span>
                  <span style="font-size:11.5px; font-weight:600; color:var(--sa-muted);">{_esc(avail)}</span>
                </div>
                <div style="font-size:11.5px; color:var(--sa-muted); margin-bottom:10px;">
                  Retailer: <strong>{_esc(retailer)}</strong>{(' · ' + _esc(orig_note)) if orig_note else ''}
                </div>

                <p style="font-size:13.5px; color:var(--sa-ink-soft); line-height:1.55; margin:0 0 12px;">
                  {_esc(r['reasoning'])}
                </p>

                <div style="margin-bottom:10px;">
                  <div style="font-size:11px; font-weight:700; text-transform:uppercase; color:#166534; margin-bottom:5px;">Look For (Actives)</div>
                  <div style="display:flex; flex-wrap:wrap; gap:5px;">{actives}</div>
                </div>
              </div>

              <div>
                {cta_html}
                {multi_html}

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

    filter_bar = """
    <div class="sa-filter-bar" role="group" aria-label="Filter recommendations by category">
      <button type="button" class="sa-filter-pill active" onclick="window.__saFilterProds && window.__saFilterProds('all', this)">All Picks</button>
      <button type="button" class="sa-filter-pill" onclick="window.__saFilterProds && window.__saFilterProds('cleanser', this)">Cleansers</button>
      <button type="button" class="sa-filter-pill" onclick="window.__saFilterProds && window.__saFilterProds('moisturizer', this)">Moisturizers</button>
      <button type="button" class="sa-filter-pill" onclick="window.__saFilterProds && window.__saFilterProds('sunscreen', this)">Sunscreens</button>
      <button type="button" class="sa-filter-pill" onclick="window.__saFilterProds && window.__saFilterProds('treatment', this)">Serums &amp; Treatments</button>
    </div>
    <script>
      window.__saFilterProds = function(cat, btn) {
        document.querySelectorAll('.sa-filter-pill').forEach(b => b.classList.remove('active'));
        if (btn) btn.classList.add('active');
        document.querySelectorAll('.sa-product-card[data-cat]').forEach(c => {
          c.style.display = (cat === 'all' || c.dataset.cat === cat) ? 'flex' : 'none';
        });
      };
    </script>
    """

    return header + routine_html + filter_bar + f'<div class="sa-products-grid">{"".join(cards_html)}</div>' + patch_html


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
        def _alt_card(a):
            buy = getattr(a, "purchase_url", None)
            pdisp = getattr(a, "price_display", "") or "Price unavailable"
            avail = getattr(a, "availability", "") or "Purchase link unavailable"
            cta = (
                f'<a href="{_esc(buy)}" target="_blank" rel="noopener noreferrer" '
                'style="display:inline-block; text-align:center; background:#141E46; color:#FFFFFF; text-decoration:none; '
                'font-size:11.5px; font-weight:700; padding:7px 10px; border-radius:999px;">Buy Now →</a>'
                if buy
                else '<span style="display:inline-block; text-align:center; background:rgba(20,30,70,0.06); color:var(--sa-muted); '
                     'font-size:11.5px; font-weight:600; padding:7px 10px; border-radius:999px;">Purchase link unavailable</span>'
            )
            return f"""
            <div class="sa-mini-card" style="padding:14px 16px; display:flex; flex-direction:column; justify-content:space-between; gap:8px;">
              <div>
                <div style="font-size:11px; font-weight:700; color:#E63E7A; text-transform:uppercase;">{_esc(a.brand_name)}</div>
                <div style="font-weight:700; font-size:14.5px; color:var(--sa-ink); margin:2px 0;">{_esc(a.product_name)}</div>
                <div style="font-size:12.5px; color:var(--sa-muted);">{_esc(a.category)} · <strong>{_esc(pdisp)}</strong></div>
                <div style="font-size:11.5px; color:var(--sa-muted); margin-top:2px;">{_esc(avail)}</div>
              </div>
              {cta}
            </div>
            """

        alt_cards = "".join(_alt_card(a) for a in alts)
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
