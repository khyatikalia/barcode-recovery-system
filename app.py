"""EAN-13 Barcode Recovery & Automated Courier Sorting System (Public Demo).

Run with:
    streamlit run app.py
"""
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
# Page config & minimal CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EAN-13 Barcode Recovery & Courier Sorting",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
    .how-strip {
        display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center;
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 0.75rem 1.1rem; margin: 0.75rem 0 1.25rem 0;
        font-size: 0.92rem; color: #334155;
    }
    .how-step { font-weight: 600; color: #1D4ED8; }
    .how-arrow { color: #94A3B8; font-weight: 600; }
    .result-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
        padding: 1.25rem; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .decoded-value {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 2rem; font-weight: 700; letter-spacing: 0.06em;
        color: #0F172A; margin: 0.25rem 0 0.75rem 0;
    }
    .badge {
        display: inline-block; padding: 0.3rem 0.75rem; border-radius: 999px;
        font-size: 0.85rem; font-weight: 600; margin-bottom: 0.75rem;
    }
    .badge-green { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .badge-amber { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
    .badge-demo  { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; font-size: 0.75rem; padding: 0.15rem 0.55rem; }
    .chips-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.75rem 0; }
    .chip {
        display: inline-flex; align-items: center; gap: 0.35rem;
        padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; font-weight: 500;
        border: 1px solid #E2E8F0; background: #F8FAFC; color: #334155;
    }
    .chip-pass { background: #F0FDF4; border-color: #BBF7D0; color: #166534; }
    .chip-fail { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }
    .footer-banner {
        margin-top: 2rem; padding: 0.85rem 1rem; border-radius: 8px;
        background: #F1F5F9; border: 1px solid #CBD5E1; color: #475569;
        font-size: 0.84rem; text-align: center;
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
# UI helpers
# ---------------------------------------------------------------------------
SOURCE_LABELS = {
    "direct": "Direct ZXing",
    "enhanced": "OpenCV Enhanced + ZXing",
    "recovered": "U-Net Recovery + ZXing",
    None: "Unreadable",
}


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
    decoded = res.get("value") or candidate or "No barcode decoded"
    score = res.get("score")

    if status == "accepted" and route:
        badge_html = (
            f'<span class="badge badge-green">AUTO-ROUTE · {route["lane"]} ({route["hub"]})</span>'
        )
    elif status == "accepted":
        badge_html = '<span class="badge badge-amber">MANUAL REVIEW · Missing Routing PIN</span>'
    else:
        badge_html = '<span class="badge badge-amber">MANUAL REVIEW</span>'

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

    st.markdown(
        f"""
        <div class="result-card">
            {badge_html}
            <div style="font-size:0.8rem;color:#64748B;text-transform:uppercase;letter-spacing:0.05em;">
                Decoded Value
            </div>
            <div class="decoded-value">{decoded}</div>
            <div style="font-size:0.9rem;color:#334155;">
                <strong>Path used:</strong> {SOURCE_LABELS.get(source, "Unreadable")}
            </div>
            {chips_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Consistency score progress bar against threshold
    st.markdown("**Consistency Score**")
    if score is not None:
        clamped = max(0.0, min(1.0, float(score)))
        st.progress(
            clamped,
            text=f"Score: {score:.3f} (threshold: {model_thr:.2f}) — "
                 + ("PASS" if score >= model_thr else "FAIL"),
        )
    else:
        st.progress(0.0, text=f"Not evaluated on direct/enhanced path (threshold: {model_thr:.2f})")

    if status != "accepted":
        st.warning(res.get("reason") or "Barcode could not be verified for auto-routing.")
    elif route:
        st.success(
            f"Routed to **{route['lane']}** ({route['hub']}, {route['region']}) — PIN `{route['pin']}`"
        )

    # Original and recovered image side by side
    if res.get("recovered") is not None:
        img_col1, img_col2 = st.columns(2)
        img_col1.image(res["gray"], caption="Original Input", clamp=True, width="stretch")
        img_col2.image(res["recovered"], caption="U-Net Recovered", clamp=True, width="stretch")
    else:
        st.image(res["gray"], caption="Input Image", clamp=True, width=384)


# ---------------------------------------------------------------------------
# App Header & Startup
# ---------------------------------------------------------------------------
st.title("EAN-13 Barcode Recovery & Courier Sorting")
st.caption(
    "Recover damaged EAN-13 shipping barcodes with a 5-stage U-Net and verify every read "
    "with check-digit, input-consistency, and manifest guards before routing."
)
st.markdown(
    """
    <div class="how-strip">
        <span class="how-step">1. Capture</span>
        <span class="how-arrow">→</span>
        <span class="how-step">2. Recover</span>
        <span class="how-arrow">→</span>
        <span class="how-step">3. Verify</span>
        <span class="how-arrow">→</span>
        <span class="how-step">4. Route</span>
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
    col_in, col_res = st.columns([1.05, 1.15], gap="large")

    with col_in:
        st.subheader("Input")
        input_mode = st.radio(
            "Input method",
            ["Sample library", "Upload image", "Camera"],
            horizontal=True,
            label_visibility="collapsed",
        )

        img_bgr = None

        if input_mode == "Sample library":
            samples = sorted(DEMO_SAMPLES_DIR.glob("sample_*.png")) if DEMO_SAMPLES_DIR.exists() else []
            if not samples:
                st.info("No sample images found in demo_samples/.")
            else:
                if "selected_sample" not in st.session_state:
                    st.session_state["selected_sample"] = str(samples[0])

                cols = st.columns(4)
                for idx, p in enumerate(samples):
                    is_fail_case = p.name.startswith("sample_07_")
                    label = f"#{idx + 1:02d}" + (" (failure case)" if is_fail_case else "")
                    with cols[idx % 4]:
                        st.image(str(p), width="stretch")
                        if st.button(label, key=f"sample_btn_{idx}", width="stretch"):
                            st.session_state["selected_sample"] = str(p)
                        if is_fail_case:
                            st.caption("Known failure case: recovery can produce a valid check-digit but wrong value.")

                chosen_path = Path(st.session_state["selected_sample"])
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

    with col_res:
        st.subheader("Result")
        if img_bgr is None:
            st.info("Select a sample, upload an image, or capture a photo to run the pipeline.")
        else:
            try:
                res = run_pipeline(img_bgr, model=model, device=device, db_manifest=db_conn)
                render_result_card(res, model_thr)
            except Exception as exc:
                st.error(f"Unable to process image: {exc}")

with tab_manifest:
    st.markdown(
        '### Courier Routing Manifest <span class="badge badge-demo">DEMO</span>',
        unsafe_allow_html=True,
    )
    st.caption("In-memory SQLite demo manifest created at startup (no disk writes).")
    df_manifest = pd.read_sql_query("SELECT * FROM shipments", db_conn)
    st.dataframe(df_manifest, width="stretch", hide_index=True)

    st.markdown("#### PIN-to-Lane Routing Table (DEMO)")
    route_rows = [
        {"PIN Prefix": f"{prefix}xxx", "Lane": lane, "Hub": hub, "Region": zone}
        for prefix, (lane, hub, zone) in PIN_ROUTING_TABLE.items()
    ]
    st.dataframe(pd.DataFrame(route_rows), width="stretch", hide_index=True)

with tab_about:
    st.subheader("About & Limitations")
    st.warning(
        "Research prototype. EAN-13 only. Trained on synthetic damage. Not for production routing."
    )
    st.markdown(
        """
        **Known Limitations**
        - **Synthetic data:** Trained and evaluated on synthetically degraded EAN-13 barcodes, not real camera-captured parcel labels.
        - **EAN-13 only:** Other symbologies (Code 128, QR, UPC-A, ITF-14) are not supported.
        - **No rotation:** Assumes horizontally aligned barcode crops without perspective skew or heavy rotation.
        - **Demo database only:** Routing uses a 12-row in-memory SQLite DEMO manifest rather than a live courier backend.
        """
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
