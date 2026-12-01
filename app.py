"""EAN-13 Barcode Recovery & Automated Courier Sorting System (Public Demo).

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pipeline import (
    DEFAULT_MIN_SCORE,
    PIN_ROUTING_TABLE,
    check_digit_ok,
    load_model,
    pick_device,
    route_by_pincode,
    run_pipeline,
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
_DEFAULT_MODEL_PATH = ROOT / "models" / "frozen" / "unet_v2_final.pt"
FREEZE_JSON = ROOT / "results" / "freeze.json"
DEMO_SAMPLES_DIR = ROOT / "demo_samples"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

# ---------------------------------------------------------------------------
# Page config & CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EAN-13 Barcode Recovery & Courier Sorting",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    header[data-testid="stHeader"] { display: none; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 55%, #F1F5F9 100%);
        border: 1px solid #DBEAFE;
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-desc {
        font-size: 0.96rem;
        color: #475569;
        margin: 0 0 0.9rem 0;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #FFFFFF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
    }

    /* Numbered stepper */
    .stepper {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1.25rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .step-item {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex: 0 0 auto;
    }
    .step-circle {
        width: 28px;
        height: 28px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.82rem;
        font-weight: 700;
        border: 2px solid #CBD5E1;
        background: #F8FAFC;
        color: #64748B;
    }
    .step-label {
        font-size: 0.88rem;
        font-weight: 600;
        color: #64748B;
    }
    .step-done .step-circle {
        background: #2563EB;
        border-color: #2563EB;
        color: #FFFFFF;
    }
    .step-done .step-label { color: #0F172A; }
    .step-fail .step-circle {
        background: #FEF3C7;
        border-color: #D97706;
        color: #92400E;
    }
    .step-fail .step-label { color: #92400E; }
    .step-line {
        flex: 1 1 auto;
        height: 2px;
        background: #E2E8F0;
        margin: 0 0.75rem;
    }
    .step-line-done { background: #2563EB; }

    /* Sample grid badge slot (fixed height for uniform rows) */
    .sample-badge-slot {
        height: 1.35rem;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.25rem;
    }
    .sample-fail-badge {
        display: inline-block;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 600;
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
    .sample-grid-note {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.5rem;
    }

    /* Result card */
    .result-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.35rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.55rem;
    }
    .badge-green { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .badge-amber { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
    .badge-demo  { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; font-size: 0.74rem; padding: 0.15rem 0.55rem; }
    .reason-line {
        font-size: 0.9rem;
        color: #334155;
        margin: 0.15rem 0 0.85rem 0;
    }
    .value-label {
        font-size: 0.74rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }
    .decoded-value {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #0F172A;
        margin: 0.2rem 0 0.65rem 0;
    }
    .decoded-value-muted {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 1.65rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        color: #64748B;
        margin: 0.2rem 0 0.65rem 0;
    }
    .path-line {
        font-size: 0.88rem;
        color: #334155;
        margin-bottom: 0.75rem;
    }
    .chips-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.5rem 0 1rem 0;
    }
    .chip {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.28rem 0.6rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid #E2E8F0;
        background: #F8FAFC;
        color: #475569;
    }
    .chip-pass { background: #F0FDF4; border-color: #BBF7D0; color: #166534; }
    .chip-fail { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }

    /* Consistency bar with threshold marker */
    .cons-wrap { margin-top: 0.5rem; }
    .cons-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: #334155;
        margin-bottom: 0.35rem;
        font-weight: 500;
    }
    .cons-track {
        position: relative;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: visible;
    }
    .cons-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.2s ease;
    }
    .cons-marker {
        position: absolute;
        top: -4px;
        width: 2px;
        height: 18px;
        background: #0F172A;
        border-radius: 1px;
    }

    /* Info card & footer */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .footer-banner {
        margin-top: 2rem;
        padding: 0.85rem 1rem;
        border-radius: 10px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        color: #475569;
        font-size: 0.82rem;
        text-align: center;
    }

    /* Full-width upload and camera controls */
    [data-testid="stFileUploader"], [data-testid="stCameraInput"] {
        width: 100% !important;
    }

    /* Responsive stacking under 768px */
    @media (max-width: 768px) {
        .block-container { padding: 1rem 0.85rem 2rem 0.85rem; }
        .hero-banner { padding: 1.15rem 1.1rem; }
        .hero-title { font-size: 1.35rem; }
        .stepper { padding: 0.7rem 0.65rem; gap: 0.25rem; }
        .step-label { font-size: 0.74rem; }
        .step-line { margin: 0 0.3rem; }
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            width: 100% !important;
            flex: 1 1 100% !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model loading (cached, sha256-verified, optional MODEL_URL download)
# ---------------------------------------------------------------------------
def _get_model_url() -> str:
    url = os.environ.get("MODEL_URL", "").strip()
    if url:
        return url
    try:
        secret_url = st.secrets.get("MODEL_URL", "")
        if secret_url:
            return str(secret_url).strip()
    except Exception:
        pass
    return ""


def _download_model(url: str, dest: Path, expected_sha256: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "barcode-recovery-demo/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"Downloaded weights SHA-256 mismatch (expected {expected_sha256}, got {actual})."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


@st.cache_resource
def _load_verified_model(path_str: str, expected_sha256: str, model_url: str):
    p = Path(path_str)
    if not p.is_file():
        if not model_url:
            raise FileNotFoundError(
                f"Model checkpoint not found at '{p}' and MODEL_URL is not configured."
            )
        _download_model(model_url, p, expected_sha256)

    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for '{p}' (expected {expected_sha256}, got {actual})."
        )
    dev = pick_device()
    m = load_model(str(p), dev)
    return m, dev


def get_model():
    try:
        with open(FREEZE_JSON, encoding="utf-8") as fh:
            expected_sha256 = json.load(fh)["sha256"]
    except Exception as exc:
        st.error(f"Configuration error: unable to read results/freeze.json ({exc}).")
        st.stop()
        return None, "cpu"

    model_path = Path(os.environ.get("MODEL_PATH", str(_DEFAULT_MODEL_PATH)))
    model_url = _get_model_url()
    try:
        return _load_verified_model(str(model_path), expected_sha256, model_url)
    except Exception as exc:
        st.error(
            "Unable to load the verified U-Net recovery model.\n\n"
            f"Details: {exc}\n\n"
            "Set MODEL_PATH to a valid frozen checkpoint or set MODEL_URL to download it."
        )
        st.stop()
        return None, "cpu"


# ---------------------------------------------------------------------------
# In-memory DEMO SQLite manifest
# ---------------------------------------------------------------------------
@st.cache_resource
def get_demo_db():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE shipments (
            awb TEXT PRIMARY KEY,
            carrier TEXT NOT NULL,
            order_id TEXT NOT NULL,
            consignee_city TEXT NOT NULL,
            consignee_pin TEXT NOT NULL,
            mode TEXT NOT NULL
        )
        """
    )
    demo_records = [
        ("5901234567817", "SwiftPost (DEMO)", "ORD-1001", "New Delhi", "110001", "DEMO"),
        ("4006381333931", "SwiftPost (DEMO)", "ORD-1002", "Mumbai", "400001", "DEMO"),
        ("1234567890111", "MetroFreight (DEMO)", "ORD-1003", "Bengaluru", "560001", "DEMO"),
        ("8900000000111", "MetroFreight (DEMO)", "ORD-1004", "Chennai", "600001", "DEMO"),
        ("5001234567951", "AeroParcel (DEMO)", "ORD-1005", "Kolkata", "700001", "DEMO"),
        ("3001234567830", "AeroParcel (DEMO)", "ORD-1006", "Hyderabad", "500001", "DEMO"),
        ("2000000000268", "SwiftPost (DEMO)", "ORD-1007", "Pune", "411001", "DEMO"),
        ("1000000000139", "MetroFreight (DEMO)", "ORD-1008", "Ahmedabad", "380001", "DEMO"),
        ("0012345678974", "AeroParcel (DEMO)", "ORD-1009", "Jaipur", "302001", "DEMO"),
        ("0999999999924", "SwiftPost (DEMO)", "ORD-1010", "Lucknow", "226001", "DEMO"),
        ("8000000000057", "MetroFreight (DEMO)", "ORD-1011", "Kochi", "682001", "DEMO"),
        ("7000000000034", "AeroParcel (DEMO)", "ORD-1012", "Indore", "452001", "DEMO"),
    ]
    conn.executemany(
        "INSERT INTO shipments (awb, carrier, order_id, consignee_city, consignee_pin, mode) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        demo_records,
    )
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Helpers: stepper state, honest messaging, upload decoding, result card
# ---------------------------------------------------------------------------
SOURCE_LABELS = {
    "direct": "Direct ZXing",
    "enhanced": "OpenCV Enhanced + ZXing",
    "recovered": "U-Net Recovery + ZXing",
    None: "Unreadable",
}


def _compute_step_states(res: dict | None, model_thr: float) -> list[str]:
    """Return states ('pending' | 'done' | 'fail') for [Capture, Recover, Verify, Route]."""
    if res is None:
        return ["pending", "pending", "pending", "pending"]

    s_capture = "done"
    source = res.get("source")
    if source is None:
        return [s_capture, "fail", "pending", "pending"]

    s_recover = "done"
    score = res.get("score")
    verify_failed = (
        res.get("check_digit") is False
        or (score is not None and score < model_thr)
        or res.get("db_verified") is False
    )
    if verify_failed:
        return [s_capture, s_recover, "fail", "pending"]

    s_verify = "done"
    if res.get("status") == "accepted" and res.get("route") is not None:
        return [s_capture, s_recover, s_verify, "done"]
    return [s_capture, s_recover, s_verify, "fail"]


def render_stepper(states: list[str]) -> None:
    labels = ["Capture", "Recover", "Verify", "Route"]
    parts = ['<div class="stepper">']
    for idx, (lbl, state) in enumerate(zip(labels, states)):
        cls = "step-item"
        if state == "done":
            cls += " step-done"
        elif state == "fail":
            cls += " step-fail"
        parts.append(
            f'<div class="{cls}">'
            f'<span class="step-circle">{idx + 1}</span>'
            f'<span class="step-label">{lbl}</span>'
            f"</div>"
        )
        if idx < len(labels) - 1:
            line_cls = "step-line step-line-done" if state == "done" else "step-line"
            parts.append(f'<div class="{line_cls}"></div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _honest_reason(res: dict, model_thr: float) -> str:
    status = res.get("status")
    route = res.get("route")
    source = res.get("source")
    score = res.get("score")

    if status == "accepted" and route is not None:
        return "All checks passed."
    if status == "accepted" and route is None:
        return "Held for manual review: destination PIN is missing or not in the routing table."
    if source is None:
        return "Held for manual review: no readable EAN-13 barcode was found after enhancement and U-Net recovery."
    if res.get("check_digit") is False:
        return "Held for manual review: the decoded value failed the EAN-13 check-digit guard."
    if score is not None and score < model_thr:
        return (
            f"Held for manual review: consistency score ({score:.2f}) is below "
            f"the {model_thr:.2f} threshold."
        )
    if res.get("db_verified") is False:
        return "Held for manual review: the value is not in the routing manifest."
    return "Held for manual review: verification checks did not pass."


def _chip_html(label: str, state) -> str:
    if state is True:
        return f'<span class="chip chip-pass">✓ {label}: PASS</span>'
    if state is False:
        return f'<span class="chip chip-fail">✗ {label}: FAIL</span>'
    return f'<span class="chip">— {label}: N/A</span>'


def _decode_upload_bytes(raw: bytes):
    if not raw:
        return None, "Uploaded file is empty."
    if len(raw) > MAX_UPLOAD_BYTES:
        return None, f"File size ({len(raw) / 1e6:.2f} MB) exceeds the 5 MB limit."
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None, "Could not decode image. Please upload a valid PNG or JPG file."
    return img, None


def render_result_card(res: dict, model_thr: float) -> None:
    status = res.get("status")
    route = res.get("route")
    source = res.get("source")
    candidate = res.get("candidate")
    score = res.get("score")
    is_auto_route = status == "accepted" and route is not None

    if is_auto_route:
        badge_html = (
            f'<span class="badge badge-green">AUTO-ROUTE · {route["lane"]} ({route["hub"]})</span>'
        )
        value_label = "Decoded Value"
        value_text = res.get("value") or "—"
        value_cls = "decoded-value"
    else:
        badge_html = '<span class="badge badge-amber">MANUAL REVIEW</span>'
        value_label = "Candidate value (not verified)" if candidate else "Decoded Value"
        value_text = candidate or "No barcode decoded"
        value_cls = "decoded-value-muted"

    reason_text = _honest_reason(res, model_thr)

    fmt_ok = True if res.get("format") == "EAN13" else (False if candidate else None)
    cd_ok = res.get("check_digit")
    cons_ok = (score >= model_thr) if score is not None else None
    db_ok = res.get("db_verified")

    chips_html = (
        '<div class="chips-row">'
        + _chip_html("EAN-13 Format", fmt_ok)
        + _chip_html("Check Digit", cd_ok)
        + _chip_html("Consistency", cons_ok)
        + _chip_html("DB Manifest", db_ok)
        + "</div>"
    )

    thr_pct = max(0.0, min(100.0, model_thr * 100.0))
    if score is not None:
        score_pct = max(0.0, min(100.0, float(score) * 100.0))
        bar_color = "#16A34A" if score >= model_thr else "#D97706"
        cons_readout = f"{score:.3f} (threshold {model_thr:.2f})"
    else:
        score_pct = 0.0
        bar_color = "#94A3B8"
        cons_readout = f"N/A on direct/enhanced path (threshold {model_thr:.2f})"

    cons_html = (
        '<div class="cons-wrap">'
        '<div class="cons-header">'
        "<span>Consistency Score</span>"
        f"<span>{cons_readout}</span>"
        "</div>"
        '<div class="cons-track">'
        f'<div class="cons-fill" style="width:{score_pct:.1f}%;background:{bar_color};"></div>'
        f'<div class="cons-marker" style="left:{thr_pct:.1f}%;" title="Threshold {model_thr:.2f}"></div>'
        "</div>"
        "</div>"
    )

    st.markdown(
        f"""
        <div class="result-card">
            {badge_html}
            <div class="reason-line">{reason_text}</div>
            <div class="value-label">{value_label}</div>
            <div class="{value_cls}">{value_text}</div>
            <div class="path-line"><strong>Path used:</strong> {SOURCE_LABELS.get(source, "Unreadable")}</div>
            {chips_html}
            {cons_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if res.get("recovered") is not None:
        img_col1, img_col2 = st.columns(2)
        img_col1.image(res["gray"], caption="Original Input", clamp=True, width="stretch")
        img_col2.image(res["recovered"], caption="U-Net Recovered", clamp=True, width="stretch")
    else:
        st.image(res["gray"], caption="Original Input", clamp=True, width="stretch")


# ---------------------------------------------------------------------------
# Hero & Startup
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">EAN-13 Barcode Recovery &amp; Courier Sorting</div>
        <div class="hero-desc">
            Recover damaged shipping barcodes with a 5-stage U-Net and verify every read before automated lane routing.
        </div>
        <div class="hero-pills">
            <span class="hero-pill">5-stage U-Net</span>
            <span class="hero-pill">3 safety checks</span>
            <span class="hero-pill">SQLite routing manifest</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

model, device = get_model()
model_thr = float(getattr(model, "min_consistency", DEFAULT_MIN_SCORE))
db_conn = get_demo_db()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_scan, tab_manifest, tab_about = st.tabs(["Scanner", "Demo Manifest", "About"])

with tab_scan:
    stepper_slot = st.empty()
    col_in, col_res = st.columns([1.05, 1.15], gap="large")

    img_bgr = None
    scan_res = None

    with col_in:
        st.subheader("Input")
        input_mode = st.radio(
            "Input method",
            ["Sample library", "Upload image", "Camera"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if input_mode == "Sample library":
            samples = sorted(DEMO_SAMPLES_DIR.glob("sample_*.png")) if DEMO_SAMPLES_DIR.exists() else []
            if not samples:
                st.info("No sample images found in demo_samples/.")
            else:
                for row_start in range(0, len(samples), 4):
                    cols = st.columns(4)
                    for offset, p in enumerate(samples[row_start : row_start + 4]):
                        idx = row_start + offset
                        is_fail_case = p.name.startswith("sample_07_")
                        with cols[offset]:
                            st.image(str(p), width="stretch")
                            if is_fail_case:
                                st.markdown(
                                    '<div class="sample-badge-slot"><span class="sample-fail-badge">Known failure</span></div>',
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.markdown('<div class="sample-badge-slot"></div>', unsafe_allow_html=True)
                            if st.button(f"#{idx + 1:02d}", key=f"sample_btn_{idx}", width="stretch"):
                                st.session_state["selected_sample"] = str(p)

                st.markdown(
                    '<div class="sample-grid-note">'
                    "Sample #07 is a known failure case where recovery produces a valid check digit "
                    "but the wrong barcode value (blocked by the manifest guard)."
                    "</div>",
                    unsafe_allow_html=True,
                )

                selected = st.session_state.get("selected_sample")
                if selected:
                    chosen_path = Path(selected)
                    if chosen_path.is_file():
                        img_bgr = cv2.imread(str(chosen_path))
                        if img_bgr is None:
                            st.error(f"Could not read sample file: {chosen_path.name}")

        elif input_mode == "Upload image":
            up = st.file_uploader(
                "Upload a PNG or JPG barcode image (max 5 MB)",
                type=["png", "jpg", "jpeg"],
            )
            if up is not None:
                img_bgr, err = _decode_upload_bytes(up.read())
                if err:
                    st.error(err)

        else:
            cam = st.camera_input("Capture barcode with webcam or phone camera")
            if cam is not None:
                img_bgr, err = _decode_upload_bytes(cam.read())
                if err:
                    st.error(err)

    if img_bgr is not None:
        try:
            scan_res = run_pipeline(img_bgr, model=model, device=device, db_manifest=db_conn)
        except Exception as exc:
            scan_res = None
            with col_res:
                st.error(f"Unable to process image: {exc}")

    with stepper_slot.container():
        render_stepper(_compute_step_states(scan_res, model_thr))

    with col_res:
        st.subheader("Result")
        if img_bgr is None:
            st.info("Select a sample, upload an image, or capture a photo to run the pipeline.")
        elif scan_res is not None:
            render_result_card(scan_res, model_thr)

with tab_manifest:
    st.markdown(
        '<div class="info-card">'
        '<h3 style="margin-top:0;">Courier Routing Manifest <span class="badge badge-demo">DEMO</span></h3>'
        '<p style="color:#475569;font-size:0.9rem;">In-memory SQLite demo manifest created at startup (no disk writes).</p>'
        "</div>",
        unsafe_allow_html=True,
    )
    df_manifest = pd.read_sql_query("SELECT * FROM shipments", db_conn)
    st.dataframe(df_manifest, width="stretch", hide_index=True)

    st.markdown("#### PIN-to-Lane Routing Table (DEMO)")
    route_rows = [
        {"PIN Prefix": f"{prefix}xxx", "Lane": lane, "Hub": hub, "Region": zone}
        for prefix, (lane, hub, zone) in PIN_ROUTING_TABLE.items()
    ]
    st.dataframe(pd.DataFrame(route_rows), width="stretch", hide_index=True)

with tab_about:
    st.markdown(
        """
        <div class="info-card">
            <h3 style="margin-top:0;">About &amp; Limitations</h3>
            <p style="background:#FEF3C7;color:#92400E;border:1px solid #FDE68A;padding:0.75rem 1rem;border-radius:8px;font-weight:600;">
                Research prototype. EAN-13 only. Trained on synthetic damage. Not for production routing.
            </p>
            <ul style="color:#334155;line-height:1.65;">
                <li><strong>Synthetic data:</strong> Trained and evaluated on synthetically degraded EAN-13 barcodes, not real camera-captured parcel labels.</li>
                <li><strong>EAN-13 only:</strong> Other symbologies (Code 128, QR, UPC-A, ITF-14) are not supported.</li>
                <li><strong>No rotation:</strong> Assumes horizontally aligned barcode crops without perspective skew or heavy rotation.</li>
                <li><strong>Demo database only:</strong> Routing uses a 12-row in-memory SQLite DEMO manifest rather than a live courier backend.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="footer-banner">'
    "Research prototype. EAN-13 only. Trained on synthetic damage. Not for production routing."
    "</div>",
    unsafe_allow_html=True,
)
