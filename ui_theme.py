"""
Drop-in look-and-feel for the barcode recovery Streamlit app.

Usage in app.py:
    import ui_theme as ui
    st.set_page_config(page_title="Barcode Recovery", page_icon="📦", layout="wide")
    ui.inject_theme()
    ui.hero("Barcode Recovery & Sorting", "Reads damaged EAN-13 labels and routes only what it can verify")
    ...
Palette matches the project deck: indigo / purple, green = auto-route, amber = manual review.
"""
import html
import streamlit as st

INDIGO, PURPLE, LILAC = "#26254A", "#4B3FA8", "#CECBF6"
GREEN, GREEN_BG = "#0F6E56", "#E1F5EE"
AMBER, AMBER_BG = "#B5600B", "#FDF0DC"
RED, RED_BG = "#A32D2D", "#FCEBEB"
MUTED = "#5F5E5A"

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', system-ui, sans-serif; }}

/* page frame */
.block-container {{ padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1180px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDeployButton"], [data-testid="stAppDeployButton"], .stAppDeployButton, .stDeployButton, #MainMenu, footer {{ display: none !important; }}

/* hero */
.hero {{ background: linear-gradient(135deg, {INDIGO} 0%, {PURPLE} 100%); color: #fff;
  border-radius: 18px; padding: 28px 32px; margin-bottom: 22px;
  box-shadow: 0 8px 24px rgba(38,37,74,.25); }}
.hero h1 {{ margin: 0; font-size: 1.9rem; font-weight: 700; letter-spacing: -.01em; color: #fff; }}
.hero p  {{ margin: 6px 0 0; font-size: 1rem; color: {LILAC}; }}

/* cards */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {{ border-radius: 14px; }}
.card {{ background: #fff; border-radius: 14px; padding: 16px 18px; border: 1px solid #E6E6F0;
  box-shadow: 0 2px 8px rgba(26,26,46,.06); }}
.card h4 {{ margin: 0 0 4px; font-size: .78rem; font-weight: 600; letter-spacing: .06em;
  text-transform: uppercase; color: {MUTED}; }}
.card .val {{ font-size: 1.25rem; font-weight: 700; color: #1A1A2E; }}
.card .sub {{ font-size: .85rem; color: {MUTED}; margin-top: 2px; }}

/* decision banner */
.banner {{ border-radius: 16px; padding: 20px 24px; display: flex; gap: 16px; align-items: center;
  margin: 8px 0 18px; }}
.banner .ico {{ font-size: 2rem; line-height: 1; }}
.banner .t {{ font-size: 1.35rem; font-weight: 700; margin: 0; }}
.banner .d {{ font-size: .95rem; margin: 2px 0 0; opacity: .9; }}
.banner.ok   {{ background: {GREEN_BG}; color: {GREEN}; border: 1px solid {GREEN}33; }}
.banner.warn {{ background: {AMBER_BG}; color: {AMBER}; border: 1px solid {AMBER}33; }}
.banner.bad  {{ background: {RED_BG};   color: {RED};   border: 1px solid {RED}33; }}

/* pills */
.pill {{ display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: .8rem;
  font-weight: 600; margin: 0 6px 6px 0; border: 1px solid transparent; }}
.pill.ok   {{ background: {GREEN_BG}; color: {GREEN}; }}
.pill.warn {{ background: {AMBER_BG}; color: {AMBER}; }}
.pill.bad  {{ background: {RED_BG};   color: {RED}; }}
.pill.info {{ background: #EEEDFE; color: {PURPLE}; }}


/* app bar (header) */
.appbar {{ position: relative; overflow: hidden; background: linear-gradient(120deg, {INDIGO} 0%, #3A3190 55%, {PURPLE} 100%);
  border-radius: 20px; padding: 26px 30px 22px; margin-bottom: 18px; color: #fff;
  box-shadow: 0 10px 30px rgba(38,37,74,.28); }}
.appbar .ring {{ position: absolute; border: 1px solid rgba(206,203,246,.28); border-radius: 50%; pointer-events: none; }}
.appbar .r1 {{ width: 300px; height: 300px; right: -70px; top: -150px; }}
.appbar .r2 {{ width: 190px; height: 190px; right: 150px; bottom: -120px; }}
.appbar .row {{ position: relative; display: flex; align-items: center; justify-content: space-between; gap: 20px; flex-wrap: wrap; }}
.appbar .brand {{ display: flex; align-items: center; gap: 16px; }}
.appbar .logo {{ width: 56px; height: 56px; border-radius: 15px; background: rgba(255,255,255,.14);
  border: 1px solid rgba(255,255,255,.25); display: flex; align-items: center; justify-content: center; }}
.appbar h1 {{ margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -.01em; color: #fff; line-height: 1.15; }}
.appbar .tag {{ margin: 4px 0 0; font-size: .95rem; color: {LILAC}; }}
.appbar .status {{ display: flex; gap: 10px; flex-wrap: wrap; }}
.appbar .stat {{ background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.2); border-radius: 12px;
  padding: 8px 14px; min-width: 110px; }}
.appbar .stat small {{ display: block; font-size: .68rem; letter-spacing: .08em; text-transform: uppercase; color: {LILAC}; }}
.appbar .stat b {{ font-size: .95rem; font-weight: 600; color: #fff; }}
.appbar .chips {{ position: relative; margin-top: 16px; display: flex; gap: 8px; flex-wrap: wrap; }}
.appbar .chip {{ font-size: .78rem; font-weight: 600; padding: 4px 12px; border-radius: 999px;
  background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22); color: #fff; }}

/* progress track */
.track {{ display: flex; align-items: center; background: #fff; border: 1px solid #E6E6F0; border-radius: 16px;
  padding: 14px 20px; margin: 4px 0 22px; box-shadow: 0 2px 8px rgba(26,26,46,.05); }}
.tstep {{ display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: .92rem; color: {MUTED}; white-space: nowrap; }}
.tstep .tn {{ width: 30px; height: 30px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
  font-size: .8rem; font-weight: 700; background: #EEEDFE; color: {PURPLE}; }}
.tstep.done {{ color: #1A1A2E; }} .tstep.done .tn {{ background: {PURPLE}; color: #fff; }}
.tstep.active {{ color: {PURPLE}; }} .tstep.active .tn {{ background: {PURPLE}; color: #fff; box-shadow: 0 0 0 4px #CECBF655; }}
.tstep.ok {{ color: {GREEN}; }} .tstep.ok .tn {{ background: {GREEN}; color: #fff; }}
.tstep.warn {{ color: {AMBER}; }} .tstep.warn .tn {{ background: {AMBER}; color: #fff; box-shadow: 0 0 0 4px {AMBER}22; }}
.tline {{ flex: 1; height: 3px; border-radius: 3px; background: #E6E6F0; margin: 0 14px; min-width: 24px; }}
.tline.done {{ background: linear-gradient(90deg, {PURPLE}, #7F77DD); }}

/* footer */
.appfoot {{ margin-top: 40px; background: {INDIGO}; color: #D8D6F5; border-radius: 20px; padding: 26px 30px 18px; position: relative; overflow: hidden; }}
.appfoot .ring {{ position: absolute; border: 1px solid rgba(206,203,246,.18); border-radius: 50%; width: 260px; height: 260px; left: -90px; bottom: -150px; }}
.appfoot .cols {{ position: relative; display: grid; grid-template-columns: 1.3fr 1fr 1.3fr; gap: 28px; }}
@media (max-width: 800px) {{ .appfoot .cols {{ grid-template-columns: 1fr; }} }}
.appfoot h5 {{ margin: 0 0 8px; font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; color: #fff; font-weight: 700; }}
.appfoot p {{ margin: 0; font-size: .86rem; line-height: 1.55; color: #D8D6F5; }}
.appfoot .fchip {{ display: inline-block; font-size: .75rem; font-weight: 600; padding: 3px 10px; margin: 0 6px 6px 0;
  border-radius: 999px; background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.18); color: #fff; }}
.appfoot .warn {{ background: rgba(181,96,11,.22); border: 1px solid rgba(240,178,96,.4); border-radius: 12px; padding: 10px 12px; color: #FBE3BF; font-size: .82rem; line-height: 1.5; }}
.appfoot .bottom {{ position: relative; margin-top: 18px; padding-top: 12px; border-top: 1px solid rgba(255,255,255,.14);
  display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; font-size: .78rem; color: #A9A6D6; }}

/* stage stepper */
.steps {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 4px 0 14px; }}
.step {{ flex: 1 1 140px; border-radius: 12px; padding: 10px 12px; background: #fff;
  border: 1px solid #E6E6F0; font-size: .85rem; color: {MUTED}; }}
.step b {{ display: block; color: #1A1A2E; font-size: .9rem; }}
.step .n {{ display: inline-flex; width: 22px; height: 22px; border-radius: 50%; align-items: center;
  justify-content: center; background: #E6E6F0; color: {MUTED}; font-weight: 700; font-size: .75rem; margin-bottom: 6px; }}
.step.used {{ border-color: {PURPLE}; background: #F3F2FD; }}
.step.used .n {{ background: {PURPLE}; color: #fff; }}
.step.skipped {{ opacity: .55; }}

/* image captions */
.cap {{ text-align: center; font-size: .8rem; font-weight: 600; color: {MUTED};
  letter-spacing: .05em; text-transform: uppercase; margin-top: 4px; }}

/* streamlit widgets */
.stButton > button {{ border-radius: 10px; font-weight: 600; padding: .5rem 1rem; transition: all .15s ease; }}
.stButton > button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {{
  background: #fff; color: {PURPLE}; border: 1.5px solid {LILAC}; }}
.stButton > button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover {{
  background: #F3F2FD; border-color: {PURPLE}; color: {INDIGO}; transform: translateY(-1px); }}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {{
  background: {PURPLE}; color: #fff; border: 0; }}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{ background: {INDIGO}; color: #fff; }}
button[data-baseweb="tab"] {{ font-weight: 600; }}
section[data-testid="stFileUploaderDropzone"] {{ border-radius: 14px; border: 2px dashed {LILAC}; background: #FAFAFF; }}
div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #E6E6F0; border-radius: 14px;
  padding: 12px 16px; box-shadow: 0 2px 8px rgba(26,26,46,.05); }}
div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] > div {{ font-size: 1.15rem; font-weight: 700;
  white-space: normal; overflow: visible; text-overflow: clip; word-break: break-all; }}
div[data-testid="stMetricLabel"] {{ font-size: .75rem; letter-spacing: .06em; text-transform: uppercase; color: {MUTED}; }}
img {{ border-radius: 10px; }}
[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid #E6E6F0; }}
</style>
"""

def inject_theme():
    """Call once, right after st.set_page_config()."""
    st.markdown(_CSS, unsafe_allow_html=True)

def hero(title, subtitle=""):
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)

def decision_banner(status, title, detail=""):
    """status: 'ok' (auto-route) | 'warn' (manual review) | 'bad' (error)."""
    icon = {"ok": "✅", "warn": "🧑‍💼", "bad": "⛔"}.get(status, "ℹ️")
    st.markdown(f'<div class="banner {status}"><div class="ico">{icon}</div><div>'
                f'<p class="t">{html.escape(title)}</p><p class="d">{html.escape(detail)}</p></div></div>',
                unsafe_allow_html=True)

def pills(items):
    """items: list of (label, kind) with kind in ok/warn/bad/info."""
    st.markdown("".join(f'<span class="pill {k}">{html.escape(t)}</span>' for t, k in items),
                unsafe_allow_html=True)

def info_card(label, value, sub=""):
    st.markdown(f'<div class="card"><h4>{html.escape(label)}</h4><div class="val">{html.escape(str(value))}</div>'
                f'<div class="sub">{html.escape(sub)}</div></div>', unsafe_allow_html=True)

def stage_stepper(stages):
    """stages: list of (name, detail, state) with state 'used' | 'skipped' | 'idle'."""
    cells = "".join(f'<div class="step {s}"><span class="n">{i}</span><b>{html.escape(n)}</b>{html.escape(d)}</div>'
                    for i, (n, d, s) in enumerate(stages, 1))
    st.markdown(f'<div class="steps">{cells}</div>', unsafe_allow_html=True)

def captioned_image(img, caption):
    try:
        st.image(img, width="stretch")           # newer Streamlit
    except TypeError:
        st.image(img, use_container_width=True)  # older Streamlit
    st.markdown(f'<div class="cap">{html.escape(caption)}</div>', unsafe_allow_html=True)


_LOGO = ('<svg width="30" height="30" viewBox="0 0 30 30" fill="#fff" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
         '<rect x="2" y="4" width="2" height="22" rx="1"/><rect x="6" y="4" width="4" height="22" rx="1"/>'
         '<rect x="12" y="4" width="2" height="22" rx="1"/><rect x="16" y="4" width="3" height="22" rx="1"/>'
         '<rect x="21" y="4" width="2" height="22" rx="1"/><rect x="25" y="4" width="3" height="22" rx="1"/></svg>')

def app_header(title, subtitle="", chips=(), status=()):
    """Top banner. chips: list of strings. status: list of (label, value) shown at the right,
    e.g. [("Model", "U-Net · mps"), ("Manifest", "100 rows")]."""
    chips_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    stat_html = "".join(f'<div class="stat"><small>{html.escape(k)}</small><b>{html.escape(str(v))}</b></div>' for k, v in status)
    st.markdown(
        f'<div class="appbar"><div class="ring r1"></div><div class="ring r2"></div>'
        f'<div class="row"><div class="brand"><div class="logo">{_LOGO}</div><div>'
        f'<h1>{html.escape(title)}</h1><p class="tag">{html.escape(subtitle)}</p></div></div>'
        f'<div class="status">{stat_html}</div></div>'
        f'<div class="chips">{chips_html}</div></div>', unsafe_allow_html=True)

def progress_track(steps):
    """steps: list of (label, state) with state in done | active | ok | warn | todo.
    Example: [("Capture","done"),("Recover","done"),("Verify","warn"),("Route","todo")]"""
    parts = []
    for i, (label, state) in enumerate(steps):
        parts.append(f'<div class="tstep {state}"><span class="tn">{i + 1}</span>{html.escape(label)}</div>')
        if i < len(steps) - 1:
            parts.append(f'<div class="tline {"done" if state in ("done", "ok") else ""}"></div>')
    st.markdown(f'<div class="track">{"".join(parts)}</div>', unsafe_allow_html=True)

def app_footer(project="EAN-13 Barcode Recovery & Courier Sorting",
               team="Khyati Kalia · Kishor S", guide="Dr. V. Padmapriya",
               institute="BMS College of Engineering, MCA · Mini Project MMC306",
               built_with=("ZXing-C++", "OpenCV", "PyTorch U-Net", "SQLite", "Streamlit"),
               disclaimer="Research prototype. EAN-13 only, trained on synthetic damage. Not for production routing.",
               version="v0.2"):
    chips = "".join(f'<span class="fchip">{html.escape(b)}</span>' for b in built_with)
    st.markdown(
        f'<div class="appfoot"><div class="ring"></div><div class="cols">'
        f'<div><h5>Project</h5><p><b style="color:#fff">{html.escape(project)}</b><br>'
        f'Recovers damaged barcodes and verifies every read before routing.</p></div>'
        f'<div><h5>Built with</h5>{chips}</div>'
        f'<div><h5>Please note</h5><div class="warn">{html.escape(disclaimer)}</div></div></div>'
        f'<div class="bottom"><span>{html.escape(team)} · Guide: {html.escape(guide)}</span>'
        f'<span>{html.escape(institute)} · {html.escape(version)}</span></div></div>', unsafe_allow_html=True)
