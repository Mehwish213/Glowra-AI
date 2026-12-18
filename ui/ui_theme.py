"""Design tokens, Three.js head/script, and Blush-Pink + Deep-Navy 3D CSS for GLOWRA-AI."""

HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,600;0,700;1,600;1,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js" defer></script>
"""

THREE_JS_SCRIPT = """
() => {
  function initSkinCare3D() {
    const host = document.getElementById('sa-three-canvas-host');
    const stage = document.getElementById('sa-3d-hero-stage');
    if (!host || !stage || host.dataset.inited === '1') return;
    if (typeof THREE === 'undefined') {
      setTimeout(initSkinCare3D, 250);
      return;
    }
    host.dataset.inited = '1';

    const width = host.clientWidth || 560;
    const height = host.clientHeight || 520;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(0, 0, 6.2);

    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    host.innerHTML = '';
    host.appendChild(renderer.domElement);

    const ambient = new THREE.AmbientLight(0xffffff, 1.1);
    scene.add(ambient);
    const pinkLight = new THREE.PointLight(0xff70a6, 2.2, 20);
    pinkLight.position.set(3, 2, 4);
    scene.add(pinkLight);
    const blueLight = new THREE.PointLight(0x5ce1e6, 2.2, 20);
    blueLight.position.set(-3, -1, 4);
    scene.add(blueLight);

    const rig = new THREE.Group();
    scene.add(rig);

    // Holographic blue & pink orbital rings
    const ringMatBlue = new THREE.MeshBasicMaterial({
      color: 0x72efdd, transparent: true, opacity: 0.68
    });
    const ringMatPink = new THREE.MeshBasicMaterial({
      color: 0xff70a6, transparent: true, opacity: 0.52
    });

    const ring1 = new THREE.Mesh(new THREE.TorusGeometry(2.05, 0.018, 16, 120), ringMatBlue);
    ring1.rotation.x = Math.PI * 0.42;
    ring1.rotation.y = 0.18;
    rig.add(ring1);

    const ring2 = new THREE.Mesh(new THREE.TorusGeometry(1.72, 0.014, 16, 100), ringMatPink);
    ring2.rotation.x = Math.PI * 0.46;
    ring2.rotation.y = -0.22;
    ring2.position.y = -0.45;
    rig.add(ring2);

    const ring3 = new THREE.Mesh(new THREE.TorusGeometry(2.35, 0.01, 12, 120), ringMatBlue);
    ring3.rotation.x = Math.PI * 0.36;
    ring3.position.y = 0.35;
    rig.add(ring3);

    // Floating 3D iridescent glass bubbles
    const bubbleGeo = new THREE.SphereGeometry(1, 28, 28);
    const bubbleMat = new THREE.MeshPhongMaterial({
      color: 0xffd6e7,
      emissive: 0x3b1d36,
      emissiveIntensity: 0.15,
      specular: 0xffffff,
      shininess: 110,
      transparent: true,
      opacity: 0.62
    });
    const bubbles = [];
    const coords = [
      [-2.35, 1.45, -0.6, 0.24],
      [2.45, 1.7, -0.4, 0.30],
      [2.55, -1.55, 0.2, 0.22],
      [-2.15, -1.65, 0.3, 0.16],
      [1.85, 2.05, -0.9, 0.13]
    ];
    coords.forEach(([x, y, z, s], idx) => {
      const m = new THREE.Mesh(bubbleGeo, bubbleMat);
      m.position.set(x, y, z);
      m.scale.setScalar(s);
      m.userData = { baseY: y, phase: idx * 1.3 };
      rig.add(m);
      bubbles.push(m);
    });

    // Subtle mouse parallax
    let targetRX = 0, targetRY = 0;
    stage.addEventListener('mousemove', (e) => {
      const rect = stage.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
      const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
      targetRY = nx * 0.14;
      targetRX = -ny * 0.10;
      const frame = stage.querySelector('.sa-holo-parallax');
      if (frame) {
        frame.style.transform = `perspective(1100px) rotateY(${nx * 4.5}deg) rotateX(${-ny * 3.5}deg)`;
      }
    });
    stage.addEventListener('mouseleave', () => {
      targetRX = 0; targetRY = 0;
      const frame = stage.querySelector('.sa-holo-parallax');
      if (frame) frame.style.transform = 'perspective(1100px) rotateY(0deg) rotateX(0deg)';
    });

    const onResize = () => {
      const w = host.clientWidth || 560;
      const h = host.clientHeight || 520;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', onResize);

    const clock = new THREE.Clock();
    function animate() {
      requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      ring1.rotation.z = t * 0.28;
      ring2.rotation.z = -t * 0.34;
      ring3.rotation.z = t * 0.18;
      rig.rotation.x += (targetRX - rig.rotation.x) * 0.06;
      rig.rotation.y += (targetRY - rig.rotation.y) * 0.06;
      bubbles.forEach((b) => {
        b.position.y = b.userData.baseY + Math.sin(t * 1.2 + b.userData.phase) * 0.14;
      });
      renderer.render(scene, camera);
    }
    animate();
  }

  function initSidebarToggle() {
    const sidebar = document.getElementById('sa-sidebar');
    const main = document.getElementById('sa-main-content');
    const toggle = document.getElementById('sa-sidebar-toggle');
    const mobileBtn = document.getElementById('sa-mobile-menu-btn');
    if (sidebar && toggle && toggle.dataset.inited !== '1') {
      toggle.dataset.inited = '1';
      toggle.addEventListener('click', () => {
        const isCollapsed = sidebar.classList.toggle('collapsed');
        if (main) main.classList.toggle('sidebar-collapsed', isCollapsed);
      });
    }
    if (sidebar && mobileBtn && mobileBtn.dataset.inited !== '1') {
      mobileBtn.dataset.inited = '1';
      mobileBtn.addEventListener('click', () => {
        sidebar.classList.toggle('mobile-open');
      });
    }
    const tips = {
      'sa-btn-home': 'Home',
      'sa-btn-assess': 'Skin Assessment',
      'sa-btn-post-proc': 'Post-Procedure Assessment',
      'sa-btn-scan': 'AI Scan',
      'sa-btn-results': 'Results Dashboard',
      'sa-btn-products': 'Personalized Products',
      'sa-btn-compat': 'Product Suitability Check',
      'sa-btn-progress': 'Progress Tracking',
      'sa-btn-cta': 'Start Skin Analysis'
    };
    Object.entries(tips).forEach(([id, label]) => {
      const el = document.getElementById(id);
      if (el && !el.title) el.title = label;
    });
  }

  function initThemeToggle() {
    const saved = localStorage.getItem('glowra-theme');
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const isDark = saved ? (saved === 'dark') : prefersDark;
    const root = document.documentElement;
    root.classList.toggle('sa-dark', isDark);
    document.body.classList.toggle('sa-dark', isDark);
    root.setAttribute('data-theme', isDark ? 'dark' : 'light');
    const btn = document.querySelector('#sa-theme-toggle-btn button') || document.getElementById('sa-theme-toggle-btn');
    if (btn) {
      btn.textContent = isDark ? '☀️' : '🌙';
    }
  }

  initSkinCare3D();
  initThemeToggle();
  const obs = new MutationObserver(() => {
    initSkinCare3D();
    initThemeToggle();
  });
  obs.observe(document.body, { childList: true, subtree: true });
}
"""

CUSTOM_CSS = """
:root {
  --sa-bg: #FAF7F5;
  --sa-surface: #FFFFFF;
  --sa-surface-soft: #FCEBF1;
  --sa-blush: #FCEBF1;
  --sa-blush-deep: #F3D4DF;
  --sa-cream: #FAF7F5;
  --sa-white: #FFFFFF;
  --sa-navy: #231F20;
  --sa-navy-light: #3A3236;
  --sa-ink: #231F20;
  --sa-ink-soft: #4A4246;
  --sa-pink: #B84A6A;
  --sa-mauve: #8B5E73;
  --sa-pink-soft: rgba(184, 74, 106, 0.10);
  --sa-cyan: #8B5E73;
  --sa-muted: #6B6368;
  --sa-border: #EADDE1;
  --sa-border-pink: rgba(184, 74, 106, 0.28);
  --sa-shadow-sm: 0 2px 10px rgba(35, 31, 32, 0.04);
  --sa-shadow-md: 0 8px 24px rgba(35, 31, 32, 0.06);
  --sa-shadow-lg: 0 14px 36px rgba(35, 31, 32, 0.09);
  --sa-serif: 'Cormorant Garamond', Georgia, serif;
  --sa-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

:root.sa-dark,
:root[data-theme="dark"],
body.sa-dark {
  --sa-bg: #141213;
  --sa-surface: #1E1B1C;
  --sa-surface-soft: #262224;
  --sa-ink: #F4EFEF;
  --sa-ink-soft: #DED6D8;
  --sa-muted: #ABA1A5;
  --sa-navy: #F4EFEF;
  --sa-pink: #D4728E;
  --sa-border: rgba(255, 255, 255, 0.12);
  --sa-border-pink: rgba(212, 114, 142, 0.35);
}

body, .gradio-container {
  background: var(--sa-bg) !important;
  font-family: var(--sa-sans) !important;
  color: var(--sa-ink) !important;
}

html, body, .gradio-container {
  overflow-x: clip !important;
}

.gradio-container {
  --block-background-fill: transparent !important;
  --block-border-width: 0px !important;
  --block-label-background-fill: transparent !important;
  --block-label-border-width: 0px !important;
  --block-label-padding: 0 0 6px 0 !important;
  --block-label-text-color: var(--sa-navy) !important;
  --input-background-fill: #FFFFFF !important;
  --checkbox-background-color: #FFFFFF !important;
  --checkbox-border-color: rgba(20, 30, 70, 0.30) !important;
  max-width: 1320px !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 18px 24px 48px !important;
  min-height: 100vh !important;
  box-sizing: border-box !important;
}

footer { display: none !important; }

/* Floating Glassmorphic Top Navigation Bar (Single-Row Segmented Pill) */
#sa-navbar, .sa-nav-shell {
  background: rgba(255, 255, 255, 0.80) !important;
  backdrop-filter: blur(20px) !important;
  -webkit-backdrop-filter: blur(20px) !important;
  border: 1px solid rgba(255, 255, 255, 0.94) !important;
  box-shadow: var(--sa-shadow-sm) !important;
  border-radius: 999px !important;
  padding: 6px 10px 6px 16px !important;
  margin: 0 auto 22px !important;
  width: 100% !important;
  box-sizing: border-box !important;
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 8px !important;
  position: relative !important;
  z-index: 100 !important;
}

#sa-navbar > *, #sa-nav-brand {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
}

#sa-nav-pills, .sa-nav-pills {
  flex: 0 1 auto !important;
  width: auto !important;
  max-width: 100% !important;
  min-width: 0 !important;
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 2px !important;
  background: rgba(253, 235, 242, 0.78) !important;
  border: 1px solid rgba(255, 255, 255, 0.92) !important;
  border-radius: 999px !important;
  padding: 4px !important;
  box-shadow: inset 0 1px 3px rgba(20, 30, 70, 0.05) !important;
  overflow-x: auto !important;
  overflow-y: hidden !important;
  scrollbar-width: none !important;
  -ms-overflow-style: none !important;
}
#sa-nav-pills::-webkit-scrollbar, .sa-nav-pills::-webkit-scrollbar {
  display: none !important;
}

#sa-nav-pills > *, .sa-nav-pills > * {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
  margin: 0 !important;
}

#sa-nav-right, .sa-nav-right {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 10px !important;
}
#sa-nav-right > *, .sa-nav-right > * {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
}

#sa-main-content {
  width: 100% !important;
  min-width: 0 !important;
}

.sa-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: rgba(255, 255, 255, 0.92);
  border: 1px solid rgba(20, 30, 70, 0.08);
  border-radius: 999px;
  padding: 7px 14px;
  font-size: 12.5px;
  color: var(--sa-muted);
  white-space: nowrap;
}
.sa-status-pill strong {
  color: var(--sa-navy);
}
.sa-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #22C55E;
  box-shadow: 0 0 8px rgba(34, 197, 94, 0.6);
  display: inline-block;
}

.sa-brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: var(--sa-serif);
  font-size: 21px;
  font-weight: 700;
  color: var(--sa-navy);
  letter-spacing: -0.01em;
  white-space: nowrap;
}
.sa-brand-ai {
  color: var(--sa-pink);
  font-style: italic;
}

.sa-nav-btn, .sa-nav-btn-active {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
}

.sa-nav-btn button, button.sa-nav-btn {
  background: transparent !important;
  border: 1px solid transparent !important;
  color: var(--sa-muted) !important;
  font-weight: 600 !important;
  font-size: 11.5px !important;
  border-radius: 999px !important;
  padding: 6px 8px !important;
  min-height: 32px !important;
  height: auto !important;
  width: auto !important;
  white-space: nowrap !important;
  touch-action: manipulation !important;
  cursor: pointer !important;
  box-shadow: none !important;
  transition: background 0.18s ease, color 0.18s ease !important;
}
@media (hover: hover) {
  .sa-nav-btn button:hover, button.sa-nav-btn:hover {
    background: rgba(255, 255, 255, 0.72) !important;
    color: var(--sa-navy) !important;
  }
}
.sa-nav-btn-active button, button.sa-nav-btn-active {
  background: #B84A6A !important;
  color: #FFFFFF !important;
  font-weight: 700 !important;
  font-size: 11.5px !important;
  border: 1px solid #B84A6A !important;
  border-radius: 999px !important;
  padding: 6px 10px !important;
  min-height: 32px !important;
  height: auto !important;
  width: auto !important;
  white-space: nowrap !important;
  touch-action: manipulation !important;
  cursor: pointer !important;
  box-shadow: 0 4px 12px rgba(184, 74, 106, 0.25) !important;
}

/* Primary Charcoal-Rose & Secondary White-Ivory CTA Buttons */
.sa-btn-primary button, button.sa-btn-primary, button.primary {
  background: #B84A6A !important;
  color: #FFFFFF !important;
  border: 1px solid #B84A6A !important;
  border-radius: 999px !important;
  font-family: var(--sa-sans) !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
  padding: 10px 22px !important;
  white-space: nowrap !important;
  min-height: 42px !important;
  height: auto !important;
  box-shadow: var(--sa-shadow-sm) !important;
  transition: transform 0.15s ease, background 0.15s ease, box-shadow 0.15s ease !important;
}
.sa-btn-primary button:hover, button.sa-btn-primary:hover, button.primary:hover {
  background: #9D3C5A !important;
  border-color: #9D3C5A !important;
  transform: translateY(-1px) !important;
  box-shadow: var(--sa-shadow-md) !important;
}

.sa-btn-secondary button, button.sa-btn-secondary {
  background: var(--sa-surface) !important;
  color: var(--sa-ink) !important;
  border: 1px solid var(--sa-border) !important;
  border-radius: 999px !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
  padding: 10px 20px !important;
  min-height: 42px !important;
  box-shadow: var(--sa-shadow-sm) !important;
  transition: all 0.15s ease !important;
}
.sa-btn-secondary button:hover {
  background: var(--sa-surface-soft) !important;
  border-color: var(--sa-pink) !important;
}

/* Cards & Form Section Groups */
.sa-card {
  background: var(--sa-surface);
  border: 1px solid var(--sa-border);
  border-radius: 16px;
  box-shadow: var(--sa-shadow-md);
  padding: 24px;
}

.sa-form-panel {
  background: var(--sa-surface) !important;
  backdrop-filter: none !important;
  border: 1px solid var(--sa-border) !important;
  border-radius: 16px !important;
  box-shadow: var(--sa-shadow-md) !important;
  padding: 24px !important;
  overflow: visible !important;
}

.sa-section-card {
  background: var(--sa-surface) !important;
  border: 1px solid var(--sa-border) !important;
  border-radius: 16px !important;
  padding: 20px 22px !important;
  margin-bottom: 16px !important;
  box-shadow: var(--sa-shadow-sm) !important;
  overflow: visible !important;
}
.sa-pp-hero {
  background: linear-gradient(125deg, #FFFFFF 0%, #FCEBF1 100%);
  border: 1px solid var(--sa-border);
  border-radius: 20px;
  padding: 26px 30px;
  margin-bottom: 18px;
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(0, 0.65fr);
  gap: 24px;
  align-items: center;
  box-shadow: var(--sa-shadow-sm);
}
@media (max-width: 900px) {
  .sa-pp-hero { grid-template-columns: 1fr; padding: 20px; }
}
.sa-pp-step-head {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 12px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--sa-border);
}
.sa-pp-step-num {
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: #B84A6A;
  color: #FFFFFF;
  font-size: 13px;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.sa-pp-safety-callout {
  background: #FCEBF1;
  border: 1px solid rgba(184, 74, 106, 0.25);
  border-radius: 14px;
  padding: 16px;
  display: flex;
  align-items: center;
  gap: 12px;
  color: #231F20;
  font-size: 13px;
  line-height: 1.5;
}
.sa-home-mode-card {
  background: var(--sa-surface);
  border: 1px solid var(--sa-border);
  border-radius: 16px;
  padding: 18px 20px;
  box-shadow: var(--sa-shadow-sm);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10px;
}
.sa-filter-bar {
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 8px;
  margin: 14px 0 4px;
}
.sa-filter-pill {
  padding: 6px 14px;
  border-radius: 999px;
  border: 1px solid var(--sa-border);
  background: var(--sa-surface);
  color: var(--sa-ink);
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}
.sa-filter-pill.active {
  background: #B84A6A;
  border-color: #B84A6A;
  color: #FFFFFF;
}
.sa-pp-footer {
  background: #FCEBF1;
  border: 1px solid var(--sa-border);
  border-radius: 16px;
  padding: 18px 22px;
  margin-top: 20px;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 16px;
}

/* Typography */
.sa-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: var(--sa-blush);
  border: 1px solid var(--sa-border-pink);
  color: var(--sa-pink);
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  padding: 5px 12px;
  border-radius: 999px;
}

@media (min-width: 1024px) {
  .sa-sticky-col {
    position: sticky !important;
    top: 84px !important;
    align-self: flex-start !important;
  }
}

.sa-h1 {
  font-family: var(--sa-serif);
  font-size: clamp(40px, 4.6vw, 58px);
  font-weight: 700;
  line-height: 1.04;
  color: var(--sa-navy);
  margin: 14px 0 14px;
  letter-spacing: -0.02em;
}
.sa-h1 em {
  font-style: italic;
  color: var(--sa-pink);
  font-weight: 700;
  text-decoration: underline;
  text-decoration-color: rgba(230, 62, 122, 0.45);
  text-underline-offset: 6px;
  text-decoration-thickness: 2.5px;
}

.sa-h2 {
  font-family: var(--sa-serif);
  font-size: clamp(28px, 3vw, 38px);
  font-weight: 700;
  line-height: 1.12;
  color: var(--sa-navy);
  margin: 0 0 8px;
}

.sa-subtitle {
  font-size: 15.5px;
  line-height: 1.6;
  color: var(--sa-muted);
  margin: 0;
}

/* Feature Cards Row */
.sa-feature-pill {
  background: rgba(255, 255, 255, 0.88);
  border: 1px solid rgba(255, 255, 255, 0.96);
  border-radius: 20px;
  padding: 16px 12px;
  text-align: center;
  box-shadow: var(--sa-shadow-sm);
  transition: transform 0.22s ease, box-shadow 0.22s ease;
}
.sa-feature-pill:hover {
  transform: translateY(-3px);
  box-shadow: var(--sa-shadow-md);
}

/* ================================================================
   3D HOLOGRAPHIC FACIAL SCANNER STAGE (HERO & SCREEN 2)
   ================================================================ */
.sa-3d-stage {
  position: relative;
  min-height: 540px;
  border-radius: 32px;
  background: radial-gradient(circle at 50% 42%, rgba(255, 255, 255, 0.72) 0%, rgba(252, 224, 236, 0.65) 55%, rgba(246, 203, 222, 0.78) 100%);
  border: 1px solid rgba(255, 255, 255, 0.92);
  box-shadow: var(--sa-shadow-lg), inset 0 2px 16px rgba(255, 255, 255, 0.85);
  padding: 24px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

#sa-three-canvas-host {
  position: absolute;
  inset: 0;
  z-index: 1;
  pointer-events: none;
}

.sa-holo-parallax {
  position: relative;
  z-index: 2;
  transition: transform 0.16s ease-out;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 14px;
  margin: 8px 0;
}

.sa-holo-frame {
  position: relative;
  width: 300px;
  height: 330px;
  border-radius: 28px;
  padding: 10px;
  background: linear-gradient(145deg, rgba(255,255,255,0.45), rgba(92,225,230,0.14), rgba(230,62,122,0.12));
  border: 1.5px solid rgba(255, 255, 255, 0.85);
  box-shadow:
    0 24px 54px rgba(20, 30, 70, 0.16),
    0 0 28px rgba(92, 225, 230, 0.25),
    inset 0 0 20px rgba(255, 255, 255, 0.65);
  overflow: hidden;
}

.sa-holo-frame img.sa-3d-face-img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  border-radius: 20px;
  display: block;
}

.sa-cheek-mesh {
  position: absolute;
  right: 26%;
  top: 46%;
  width: 68px;
  height: 68px;
  border-radius: 14px;
  background-image:
    linear-gradient(to right, rgba(255,255,255,0.68) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(255,255,255,0.68) 1px, transparent 1px);
  background-size: 14px 14px;
  transform: perspective(220px) rotateY(-18deg) rotateX(10deg);
  opacity: 0.72;
  pointer-events: none;
  animation: saNodePulse 3s ease-in-out infinite;
}

.sa-holo-corner {
  position: absolute;
  width: 24px;
  height: 24px;
  border-style: solid;
  border-color: var(--sa-pink);
  z-index: 4;
}
.sa-hc-tl { top: 14px; left: 14px; border-width: 2.5px 0 0 2.5px; border-radius: 8px 0 0 0; }
.sa-hc-tr { top: 14px; right: 14px; border-width: 2.5px 2.5px 0 0; border-radius: 0 8px 0 0; border-color: var(--sa-cyan); }
.sa-hc-bl { bottom: 14px; left: 14px; border-width: 0 0 2.5px 2.5px; border-radius: 0 0 0 8px; border-color: var(--sa-cyan); }
.sa-hc-br { bottom: 14px; right: 14px; border-width: 0 2.5px 2.5px 0; border-radius: 0 0 8px 0; }

.sa-metrics-glass {
  width: 184px;
  background: rgba(255, 255, 255, 0.76);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.94);
  border-radius: 22px;
  padding: 14px 14px;
  box-shadow: 0 18px 40px rgba(20, 30, 70, 0.14);
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.sa-metric-item {
  background: rgba(255, 255, 255, 0.75);
  border-radius: 14px;
  padding: 8px 10px;
  border: 1px solid rgba(20, 30, 70, 0.06);
}

.sa-float-glass {
  position: relative;
  z-index: 3;
  background: rgba(255, 255, 255, 0.80);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border: 1px solid rgba(255, 255, 255, 0.95);
  border-radius: 18px;
  padding: 10px 16px;
  box-shadow: 0 10px 26px rgba(20, 30, 70, 0.09);
}

.sa-tips-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  margin-top: 12px;
}
.sa-tip-item {
  background: rgba(255, 255, 255, 0.78);
  border: 1px solid rgba(255, 255, 255, 0.94);
  border-radius: 14px;
  padding: 9px 12px;
  font-size: 12.5px;
  color: var(--sa-navy);
  display: flex;
  align-items: center;
  gap: 8px;
}

/* Form Controls & Consistent Design System */
.sa-form-panel,
.sa-form-panel .block,
.sa-form-panel .form,
.sa-form-panel .wrap,
.sa-form-panel .secondary-wrap,
.sa-form-panel .row,
.sa-form-panel .gr-row,
.gradio-container .contain {
  overflow: visible !important;
}
.sa-form-panel .block,
.sa-form-panel .form,
.sa-form-panel fieldset {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 4px 0 !important;
}
.sa-form-panel .accordion,
.sa-form-panel .accordion > div {
  overflow: visible !important;
}
.sa-form-panel label,
.sa-form-panel [data-testid="block-label"],
.sa-form-panel .label-wrap,
.sa-section-card [data-testid="block-label"],
.gradio-container [data-testid="block-label"] {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 0 6px 0 !important;
  margin: 0 !important;
}
.sa-form-panel label span,
.sa-form-panel .label-wrap span,
.sa-form-panel [data-testid="block-label"] span,
.sa-section-card [data-testid="block-label"] span,
.gradio-container [data-testid="block-label"] span {
  font-family: var(--sa-sans) !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
  color: var(--sa-ink) !important;
  background: transparent !important;
  padding: 0 !important;
}
.sa-section-head {
  padding-bottom: 8px;
  border-bottom: 1px solid var(--sa-border);
  margin: 6px 0 4px;
}
.sa-section-head h3 {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
  color: var(--sa-navy);
}
.sa-section-head p {
  margin: 2px 0 0;
  font-size: 12.5px;
  color: var(--sa-muted);
}
.sa-upload-zone .image-container,
.sa-upload-zone [data-testid="image"],
.gradio-container [data-testid="image"] {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  overflow: visible !important;
}
.gradio-container [data-testid="image"] [data-testid="block-label"] {
  position: static !important;
  background: transparent !important;
  border: none !important;
  padding: 0 0 6px 0 !important;
  margin: 0 !important;
}
[data-testid="image"] .upload-container {
  background: linear-gradient(145deg, #FFFFFF 0%, #FDF4F7 100%) !important;
  border: 1.5px dashed rgba(184, 74, 106, 0.45) !important;
  border-radius: 16px !important;
  padding: 18px 14px !important;
  min-height: 150px !important;
  height: auto !important;
  pointer-events: auto !important;
  overflow: visible !important;
}
[data-testid="image"] .source-selection {
  margin-top: 6px !important;
}
[data-testid="image"] input[type="file"] {
  pointer-events: auto !important;
}
.sa-form-panel select,
.sa-form-panel input[type="text"],
.sa-form-panel textarea,
.sa-form-panel .wrap-inner,
.sa-form-panel .secondary-wrap {
  background: #FFFFFF !important;
  border: 1px solid var(--sa-border) !important;
  border-radius: 12px !important;
  color: var(--sa-navy) !important;
  box-shadow: none !important;
}
.sa-form-panel .wrap-inner:focus-within,
.sa-form-panel input[type="text"]:focus,
.sa-form-panel textarea:focus,
.sa-form-panel select:focus {
  border-color: var(--sa-pink) !important;
  box-shadow: 0 0 0 3px rgba(230, 62, 122, 0.12) !important;
}
.sa-form-panel .wrap-inner {
  cursor: pointer !important;
  min-height: 44px !important;
  display: flex !important;
  align-items: center !important;
  padding: 6px 12px !important;
}
.sa-form-panel .wrap-inner input,
.sa-form-panel .wrap-inner span {
  color: var(--sa-navy) !important;
  opacity: 1 !important;
  font-size: 13.5px !important;
}

/* Uniform 2-Column Checkbox Grids & Crisp Checkbox Styling */
.sa-form-panel fieldset .wrap,
.sa-form-panel [data-testid="checkbox-group"] .wrap {
  display: grid !important;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)) !important;
  gap: 10px !important;
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}
.sa-form-panel fieldset .wrap label,
.sa-form-panel [data-testid="checkbox-group"] .wrap label {
  background: #FFFFFF !important;
  border: 1px solid var(--sa-border) !important;
  border-radius: 12px !important;
  padding: 9px 12px !important;
  min-height: 42px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  gap: 8px !important;
  cursor: pointer !important;
  transition: border-color 0.15s ease, background 0.15s ease !important;
}
.sa-form-panel fieldset .wrap label:hover,
.sa-form-panel [data-testid="checkbox-group"] .wrap label:hover {
  border-color: rgba(230, 62, 122, 0.45) !important;
  background: #FFF9FB !important;
}
.sa-form-panel input[type="checkbox"] {
  width: 16px !important;
  height: 16px !important;
  border: 1.5px solid rgba(20, 30, 70, 0.35) !important;
  border-radius: 4px !important;
  flex-shrink: 0 !important;
}

.sa-form-panel .wrap,
.sa-form-panel .secondary-wrap,
.sa-form-panel [data-testid="dropdown"] {
  position: relative !important;
}

/* Global Dropdown Menu: anchored cleanly below its trigger, high z-index & clean scroll */
ul.options,
.options[role="listbox"],
[data-testid="dropdown-options"] {
  position: absolute !important;
  top: calc(100% + 4px) !important;
  left: 0 !important;
  right: 0 !important;
  width: 100% !important;
  z-index: 99999 !important;
  max-height: 240px !important;
  overflow-y: auto !important;
  background: #FFFFFF !important;
  border: 1px solid rgba(20, 30, 70, 0.14) !important;
  border-radius: 14px !important;
  box-shadow: 0 18px 40px rgba(20, 30, 70, 0.16) !important;
  padding: 6px !important;
}
ul.options li.item,
.options[role="listbox"] li.item {
  border-radius: 10px !important;
  padding: 8px 12px !important;
  color: var(--sa-navy) !important;
  font-size: 13.5px !important;
  cursor: pointer !important;
}
ul.options li.item:hover,
ul.options li.item.active,
ul.options li.item[aria-selected="true"],
.options[role="listbox"] li.item:hover {
  background: var(--sa-blush) !important;
  color: var(--sa-navy) !important;
}
.sa-form-panel input[type="checkbox"]:checked {
  background-color: var(--sa-pink) !important;
  border-color: var(--sa-pink) !important;
}
.sa-form-panel input[type="range"] {
  accent-color: var(--sa-pink) !important;
}

.sa-rf-notice {
  margin-top: 8px;
  padding: 10px 14px;
  border-radius: 12px;
  font-size: 12.5px;
  line-height: 1.45;
}
.sa-rf-notice-neutral {
  background: rgba(255, 255, 255, 0.85);
  border: 1px solid var(--sa-border);
  color: var(--sa-muted);
}
.sa-rf-notice-warn {
  background: #FFF7ED;
  border: 1px solid #FDBA74;
  color: #9A3412;
}
.sa-rf-notice-urgent {
  background: #FEE2E2;
  border: 1px solid #F87171;
  color: #991B1B;
}

/* Alerts */
.sa-alert-error {
  background: #FFF0F3;
  border: 1px solid rgba(230, 62, 122, 0.35);
  border-left: 4px solid #E63E7A;
  border-radius: 16px;
  padding: 14px 18px;
  color: #6B1133;
  font-size: 13.5px;
  margin-bottom: 12px;
}
.sa-alert-urgent {
  background: linear-gradient(135deg, #FFE8EE 0%, #FFD6E1 100%);
  border: 1px solid rgba(214, 40, 88, 0.45);
  border-radius: 20px;
  padding: 18px 22px;
  color: #6B1133;
  box-shadow: 0 10px 28px rgba(214, 40, 88, 0.14);
  margin-bottom: 20px;
}

/* ================================================================
   SCREEN 3: AI SCANNING INTERFACE
   ================================================================ */
.sa-scan-wrapper {
  background: var(--sa-surface);
  border: 1px solid var(--sa-border);
  border-radius: 18px;
  padding: 28px;
  box-shadow: var(--sa-shadow-md);
}
.sa-scan-grid-layout {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 28px;
  align-items: center;
}
.sa-scan-viewport {
  position: relative;
  width: 100%;
  max-width: 360px;
  aspect-ratio: 1 / 1;
  margin: 0 auto;
  border-radius: 18px;
  overflow: hidden;
  background: #231F20;
  box-shadow: var(--sa-shadow-md);
}
.sa-scan-viewport img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.sa-scan-mesh {
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(to right, rgba(255, 255, 255, 0.14) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(255, 255, 255, 0.14) 1px, transparent 1px);
  background-size: 28px 28px;
  pointer-events: none;
}
.sa-scan-line {
  position: absolute;
  left: 0;
  right: 0;
  height: 2px;
  background: linear-gradient(90deg, transparent, #B84A6A, #FFFFFF, #B84A6A, transparent);
  animation: saScanSweep 2.6s ease-in-out infinite;
  pointer-events: none;
}
.sa-landmark-dot {
  position: absolute;
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: #FFFFFF;
  border: 2px solid #5CE1E6;
  box-shadow: 0 0 12px rgba(92, 225, 230, 0.95);
  animation: saNodePulse 1.8s ease-in-out infinite;
}
.sa-stage-list { display: flex; flex-direction: column; gap: 10px; }
.sa-stage-row {
  display: flex; align-items: center; justify-content: space-between;
  padding: 12px 16px; border-radius: 16px;
  background: rgba(255, 255, 255, 0.78);
  border: 1px solid rgba(20, 30, 70, 0.08);
  transition: all 0.25s ease;
}
.sa-stage-row.active {
  background: #FFFFFF;
  border-color: var(--sa-pink);
  box-shadow: 0 10px 24px rgba(230, 62, 122, 0.14);
  transform: translateX(4px);
}
.sa-stage-row.done {
  background: rgba(253, 235, 242, 0.85);
  border-color: rgba(20, 30, 70, 0.14);
}

/* ================================================================
   SCREEN 4: RESULTS DASHBOARD
   ================================================================ */
.sa-dash-hero {
  display: grid;
  grid-template-columns: 200px 1fr;
  gap: 28px;
  align-items: center;
  background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(253,235,242,0.92) 100%);
  border: 1px solid rgba(255,255,255,0.95);
  border-radius: 28px;
  padding: 26px;
  box-shadow: var(--sa-shadow-md);
  margin-bottom: 24px;
}
.sa-prob-row { margin-bottom: 14px; }
.sa-prob-track {
  height: 11px; background: #F2E2EA; border-radius: 999px; overflow: hidden; margin-top: 6px;
}
.sa-prob-fill {
  height: 100%; border-radius: 999px;
  background: linear-gradient(90deg, #E63E7A 0%, #141E46 100%);
  transition: width 0.6s ease;
}
.sa-prob-fill.secondary {
  background: linear-gradient(90deg, #E8D5E0 0%, #C8B4C3 100%);
}
.sa-info-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 20px;
}
.sa-mini-card {
  background: rgba(255, 255, 255, 0.90);
  border: 1px solid var(--sa-border);
  border-radius: 20px;
  padding: 18px 20px;
  box-shadow: var(--sa-shadow-sm);
}

/* ================================================================
   SCREEN 5: PRODUCTS
   ================================================================ */
.sa-products-grid {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 20px; margin-top: 22px; align-items: stretch;
}
.sa-product-card {
  background: var(--sa-surface);
  border: 1px solid var(--sa-border);
  border-radius: 16px;
  padding: 20px;
  box-shadow: var(--sa-shadow-md);
  display: flex; flex-direction: column; justify-content: space-between;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.sa-product-card:hover {
  transform: translateY(-4px);
  box-shadow: var(--sa-shadow-lg);
}
.sa-bottle-pedestal {
  height: 180px;
  border-radius: 22px;
  background: radial-gradient(circle at 50% 35%, #FFFFFF 0%, #FDEBF2 72%, #F5D0DF 100%);
  display: flex; align-items: center; justify-content: center;
  margin-bottom: 18px;
  box-shadow: inset 0 2px 10px rgba(255,255,255,0.9), 0 10px 24px rgba(20,30,70,0.08);
}
.sa-details-drawer {
  margin-top: 14px;
  background: rgba(255, 255, 255, 0.85);
  border: 1px solid var(--sa-border);
  border-radius: 16px;
  padding: 10px 14px;
  font-size: 12.5px;
}
.sa-details-drawer summary {
  cursor: pointer; font-weight: 700; color: var(--sa-navy); list-style: none;
}

@keyframes saScanSweep {
  0%   { top: 6%; opacity: 0.35; }
  50%  { top: 90%; opacity: 1; }
  100% { top: 6%; opacity: 0.35; }
}
@keyframes saNodePulse {
  0%, 100% { transform: scale(1); opacity: 0.8; }
  50%      { transform: scale(1.18); opacity: 1; }
}

/* Floating Bottom-Right Q&A Chatbot Widget (Native Gradio Toggle) */
#sa-qa-widget {
  position: fixed !important;
  bottom: 20px !important;
  right: 20px !important;
  left: auto !important;
  top: auto !important;
  z-index: 950 !important;
  width: auto !important;
  min-width: 0 !important;
  max-width: fit-content !important;
  display: flex !important;
  flex-direction: column !important;
  align-items: flex-end !important;
  gap: 10px !important;
  pointer-events: none !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
}
#sa-qa-drawer, #sa-qa-fab-btn {
  pointer-events: auto !important;
}
#sa-qa-drawer {
  width: 370px !important;
  max-width: calc(100vw - 28px) !important;
  background: rgba(255, 255, 255, 0.97) !important;
  border: 1px solid rgba(230, 62, 122, 0.25) !important;
  border-radius: 24px !important;
  box-shadow: 0 24px 60px rgba(20, 30, 70, 0.24) !important;
  padding: 14px !important;
}
#sa-qa-header-row {
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  padding-bottom: 8px !important;
  border-bottom: 1px solid rgba(20, 30, 70, 0.08) !important;
}
#sa-qa-close-btn, #sa-qa-close-btn button {
  width: 32px !important;
  min-width: 32px !important;
  height: 32px !important;
  padding: 0 !important;
  border-radius: 50% !important;
  border: 1px solid rgba(20, 30, 70, 0.12) !important;
  background: #FFF9FB !important;
  color: var(--sa-navy) !important;
  font-size: 13px !important;
  font-weight: 700 !important;
  cursor: pointer !important;
}
#sa-qa-fab-btn {
  width: 58px !important;
  min-width: 58px !important;
  flex: 0 0 auto !important;
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}
#sa-qa-fab-btn button, button#sa-qa-fab-btn {
  width: 58px !important;
  min-width: 58px !important;
  height: 58px !important;
  padding: 0 !important;
  border-radius: 50% !important;
  background: linear-gradient(135deg, #1E2C66 0%, #E63E7A 100%) !important;
  color: #FFFFFF !important;
  border: 2px solid rgba(255, 255, 255, 0.92) !important;
  font-size: 22px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  cursor: pointer !important;
  touch-action: manipulation !important;
  box-shadow: 0 12px 28px rgba(20, 30, 70, 0.30) !important;
  transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
#sa-qa-fab-btn button:hover, button#sa-qa-fab-btn:hover {
  transform: translateY(-2px) scale(1.05) !important;
  box-shadow: 0 16px 34px rgba(230, 62, 122, 0.35) !important;
}

/* Global single-tap button responsiveness & accessible interactive states */
button, .gradio-container button {
  touch-action: manipulation !important;
  cursor: pointer !important;
  -webkit-tap-highlight-color: transparent;
}
button:active:not(:disabled), .gradio-container button:active:not(:disabled) {
  transform: scale(0.98) !important;
}
button:focus-visible, .gradio-container button:focus-visible, a:focus-visible {
  outline: 2px solid var(--sa-pink) !important;
  outline-offset: 2px !important;
}
button:disabled, .gradio-container button:disabled, button[aria-busy="true"] {
  opacity: 0.65 !important;
  cursor: wait !important;
}

@media (max-width: 1220px) {
  .gradio-container {
    padding: 12px 14px 44px !important;
  }
  #sa-navbar {
    border-radius: 22px !important;
    flex-wrap: wrap !important;
    padding: 10px 14px !important;
    gap: 8px !important;
  }
  #sa-nav-pills {
    order: 3;
    width: 100% !important;
    flex-wrap: wrap !important;
    justify-content: center !important;
    border-radius: 18px !important;
  }
  button, .sa-nav-btn button, .sa-nav-btn-active button, .sa-btn-primary button, .sa-btn-secondary button {
    min-height: 44px !important;
  }
  .sa-scan-grid-layout, .sa-products-grid, .sa-info-grid, .sa-dash-hero, .sa-holo-parallax, .sa-tips-grid {
    grid-template-columns: 1fr !important;
    flex-direction: column !important;
  }
}

@media (max-width: 767px) {
  .gradio-container .row {
    flex-direction: column !important;
    gap: 12px !important;
  }
  #sa-navbar, #sa-nav-pills, #sa-nav-right {
    flex-direction: row !important;
    flex-wrap: wrap !important;
    justify-content: center !important;
  }
  .sa-h1 {
    font-size: 34px !important;
  }
  .sa-holo-frame {
    width: 240px !important;
    height: 265px !important;
  }
}

/* Light/Dark Toggle Button & Dark Mode Palette */
#sa-theme-toggle-btn {
  width: 38px !important;
  min-width: 38px !important;
  flex: 0 0 auto !important;
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}
#sa-theme-toggle-btn button, button#sa-theme-toggle-btn {
  width: 38px !important;
  min-width: 38px !important;
  height: 38px !important;
  min-height: 38px !important;
  padding: 0 !important;
  border-radius: 50% !important;
  border: 1px solid rgba(20, 30, 70, 0.12) !important;
  background: rgba(255, 255, 255, 0.92) !important;
  color: var(--sa-navy) !important;
  font-size: 16px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  cursor: pointer !important;
  touch-action: manipulation !important;
  box-shadow: var(--sa-shadow-sm) !important;
  transition: transform 0.2s ease, background 0.2s ease !important;
}
#sa-theme-toggle-btn button:hover, button#sa-theme-toggle-btn:hover {
  transform: translateY(-1px) !important;
}

/* Standard Assessment Upload / Preview / Quality / Footer Cards */
.sa-assess-preview-card {
  background: #FFFFFF;
  border: 1px dashed var(--sa-border);
  border-radius: 16px;
  padding: 14px 16px;
  min-height: 225px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  transition: border-color 0.2s ease, background 0.2s ease;
}
.sa-assess-preview-card.has-image {
  border-style: solid;
  border-color: #B84A6A;
  background: linear-gradient(180deg, #FFFFFF 0%, #FDF4F7 100%);
}
.sa-assess-quality-card {
  background: linear-gradient(180deg, #FDF4F7 0%, #FCEBF1 100%);
  border: 1px solid var(--sa-border);
  border-radius: 16px;
  padding: 16px 18px;
  min-height: 225px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.sa-assess-badge-ok {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #DCFCE7;
  color: #166534;
  border: 1px solid #BBF7D0;
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 12px;
  font-weight: 700;
  width: fit-content;
}
.sa-assess-badge-warn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #FEF3C7;
  color: #92400E;
  border: 1px solid #FDE68A;
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 12px;
  font-weight: 700;
  width: fit-content;
}
.sa-assess-badge-idle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #FFFFFF;
  color: var(--sa-muted);
  border: 1px solid var(--sa-border);
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 12px;
  font-weight: 600;
  width: fit-content;
}
.sa-assess-time-pill {
  background: #FCEBF1;
  border: 1px solid var(--sa-border);
  border-radius: 14px;
  padding: 10px 16px;
  font-size: 12.5px;
  color: var(--sa-ink);
  display: flex;
  align-items: center;
  gap: 8px;
}
.sa-assess-footer {
  margin-top: 18px;
  background: linear-gradient(135deg, #FDF4F7 0%, #FCEBF1 100%);
  border: 1px solid var(--sa-border);
  border-radius: 18px;
  padding: 16px 22px;
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
}
@media (max-width: 900px) {
  .sa-assess-footer {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
@media (max-width: 520px) {
  .sa-assess-footer {
    grid-template-columns: 1fr;
  }
}

body.sa-dark,
body.sa-dark .gradio-container {
  --block-label-text-color: #F4EFEF !important;
  --input-background-fill: #262224 !important;
  --checkbox-background-color: #262224 !important;
  --checkbox-border-color: rgba(255, 255, 255, 0.28) !important;
  background: #141213 !important;
  color: #F4EFEF !important;
}
body.sa-dark .sa-section-card {
  background: #221E20 !important;
  border-color: rgba(255, 255, 255, 0.10) !important;
}
body.sa-dark .sa-btn-primary button,
body.sa-dark button.sa-btn-primary {
  background: #B84A6A !important;
  border-color: #B84A6A !important;
}
body.sa-dark .sa-form-panel fieldset .wrap label,
body.sa-dark .sa-form-panel [data-testid="checkbox-group"] .wrap label {
  background: #161F42 !important;
  border-color: rgba(255, 255, 255, 0.16) !important;
  color: #F8FAFC !important;
}
body.sa-dark .sa-section-head h3 {
  color: #F8FAFC !important;
}

body.sa-dark #sa-navbar,
body.sa-dark .sa-card,
body.sa-dark .sa-form-panel,
body.sa-dark .sa-mini-card,
body.sa-dark .sa-product-card,
body.sa-dark .sa-feature-pill,
body.sa-dark .sa-float-glass,
body.sa-dark .sa-metrics-glass,
body.sa-dark .sa-metric-item,
body.sa-dark .sa-tip-item,
body.sa-dark .sa-stage-row,
body.sa-dark .sa-dash-hero,
body.sa-dark .sa-scan-wrapper,
body.sa-dark #sa-qa-drawer {
  background: rgba(20, 28, 58, 0.88) !important;
  border-color: rgba(255, 255, 255, 0.12) !important;
  color: #F8FAFC !important;
}

body.sa-dark #sa-nav-pills {
  background: rgba(12, 18, 40, 0.85) !important;
  border-color: rgba(255, 255, 255, 0.10) !important;
}
body.sa-dark .sa-nav-btn button {
  color: #CBD5E1 !important;
}
body.sa-dark .sa-nav-btn-active button {
  background: #233060 !important;
  color: #FFFFFF !important;
  border-color: rgba(255, 255, 255, 0.18) !important;
}

body.sa-dark .sa-status-pill,
body.sa-dark #sa-theme-toggle-btn button,
body.sa-dark button#sa-theme-toggle-btn {
  background: rgba(24, 34, 70, 0.92) !important;
  border-color: rgba(255, 255, 255, 0.14) !important;
  color: #E2E8F0 !important;
}
body.sa-dark .sa-status-pill strong,
body.sa-dark .sa-brand,
body.sa-dark .sa-h1,
body.sa-dark .sa-h2,
body.sa-dark h1, body.sa-dark h2, body.sa-dark h3, body.sa-dark h4,
body.sa-dark .sa-form-panel label span {
  color: #F8FAFC !important;
}
body.sa-dark .sa-subtitle,
body.sa-dark p {
  color: #CBD5E1 !important;
}
body.sa-dark .sa-3d-stage {
  background: radial-gradient(circle at 50% 42%, rgba(30, 42, 88, 0.72) 0%, rgba(18, 24, 52, 0.90) 100%) !important;
  border-color: rgba(255, 255, 255, 0.14) !important;
}
body.sa-dark .sa-bottle-pedestal {
  background: radial-gradient(circle at 50% 35%, #233060 0%, #151D3D 100%) !important;
}
body.sa-dark .sa-details-drawer {
  background: rgba(15, 22, 48, 0.9) !important;
  border-color: rgba(255, 255, 255, 0.12) !important;
  color: #E2E8F0 !important;
}
body.sa-dark .sa-details-drawer summary {
  color: #FF70A6 !important;
}
body.sa-dark .sa-form-panel select,
body.sa-dark .sa-form-panel input[type="text"],
body.sa-dark .sa-form-panel textarea,
body.sa-dark .sa-form-panel .wrap-inner,
body.sa-dark ul.options,
body.sa-dark .options[role="listbox"] {
  background: #161F42 !important;
  border-color: rgba(255, 255, 255, 0.16) !important;
  color: #F8FAFC !important;
}
body.sa-dark .sa-form-panel .wrap-inner input,
body.sa-dark .sa-form-panel .wrap-inner span,
body.sa-dark ul.options li.item {
  color: #F8FAFC !important;
}
body.sa-dark ul.options li.item:hover {
  background: rgba(230, 62, 122, 0.25) !important;
}
body.sa-dark .sa-btn-secondary button {
  background: rgba(28, 39, 78, 0.9) !important;
  color: #F8FAFC !important;
  border-color: rgba(255, 255, 255, 0.18) !important;
}
"""
