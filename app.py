"""EAN-13 Barcode Recovery & Automated Courier Sorting System

Run with:
    streamlit run app.py

Standing rules: do NOT edit pipeline.py, train.py or damage.py.
"""
import hashlib
import io
import json
import os
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from pipeline import (DEFAULT_MIN_SCORE, PIN_ROUTING_TABLE, check_digit_ok,
                      load_model, pick_device, route_by_pincode, run_pipeline)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
_DEFAULT_MODEL_PATH = ROOT / "models" / "frozen" / "unet_v2_final.pt"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(_DEFAULT_MODEL_PATH)))
FREEZE_JSON = ROOT / "results" / "freeze.json"
DEMO_SAMPLES_DIR = ROOT / "demo_samples"
DATASET_DIR = ROOT / "data" / "ean13_courier"
DB_PATH = DATASET_DIR / "ean13_manifest.db"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

# ---------------------------------------------------------------------------
# Page config & banner
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EAN-13 Barcode Recovery & Courier Sorting",
    page_icon="📦",
    layout="wide",
)

st.title("📦 EAN-13 Barcode Recovery & Automated Courier Sorting")
st.warning(
    "⚠️ **Research prototype. EAN-13 only. Trained on synthetic damage. Not for production routing.**"
)
st.caption(
    "Pipeline: ZXing direct → OpenCV enhance → ZXing enhanced → "
    "U-Net recovery → Check-digit guard → Consistency guard → DB guard → Route / Manual review."
)


# ---------------------------------------------------------------------------
# Model loading (cached, sha256-verified)
# ---------------------------------------------------------------------------
@st.cache_resource
def _load_verified_model(path_str: str, expected_sha256: str):
    """Load model and verify sha256. Raises if mismatch or file missing."""
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {p}\n"
            "Set MODEL_PATH env var to point to the correct checkpoint, "
            "or regenerate with: python3 train.py"
        )
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch!\n"
            f"  Expected : {expected_sha256}\n"
            f"  Got      : {actual}\n"
            f"  File     : {p}\n"
            "The file may be corrupted or is not the frozen checkpoint."
        )
    dev = pick_device()
    m = load_model(str(p), dev)
    return m, dev


def get_model():
    try:
        with open(FREEZE_JSON) as fh:
            freeze = json.load(fh)
        expected_sha256 = freeze["sha256"]
    except Exception as exc:
        st.error(f"Cannot read results/freeze.json: {exc}")
        st.stop()

    try:
        return _load_verified_model(str(MODEL_PATH), expected_sha256)
    except FileNotFoundError as exc:
        st.error(f"**Model not found.**\n\n{exc}")
        st.stop()
    except ValueError as exc:
        st.error(f"**Checkpoint verification failed.**\n\n{exc}")
        st.stop()


# ---------------------------------------------------------------------------
# DB connection
# ---------------------------------------------------------------------------
def get_db_connection():
    if DB_PATH.exists():
        return sqlite3.connect(str(DB_PATH), check_same_thread=False)
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
SOURCE_NAMES = {
    "direct": "Direct ZXing",
    "enhanced": "OpenCV Enhanced",
    "recovered": "U-Net + ZXing",
    None: "Unreadable",
}

OUTCOME_EMOJI = {"accepted": "✅", "manual_review": "⚠️"}


def _check_label(val):
    if val is True:
        return "✅ PASS"
    if val is False:
        return "❌ FAIL"
    return "—"


def render_pipeline_result(res, model_thr: float):
    """Display decoded value, guard checks, consistency score, decision."""
    st.markdown("---")

    # --- decision banner ---
    status = res.get("status")
    route = res.get("route")
    candidate = res.get("candidate")

    if status == "accepted" and route:
        st.success(
            f"### ✅ AUTO-ROUTE → **{route['lane']}** ({route['hub']})\n"
            f"**EAN-13:** `{res['value']}` · **PIN:** `{route['pin']}` ({route['region']})"
        )
    elif status == "accepted":
        st.warning(
            f"### ⚠️ ACCEPTED — Manual Dispatch (no routing PIN)\n"
            f"**EAN-13:** `{res['value']}`"
        )
    else:
        st.error(
            f"### ⚠️ MANUAL REVIEW REQUIRED\n"
            f"**Reason:** {res.get('reason', 'Unknown')}"
        )
        if candidate:
            st.info(f"Candidate read (blocked): `{candidate}`")

    # --- pipeline images ---
    c1, c2, c3 = st.columns(3)
    c1.image(res["gray"], caption="1. Input (gray)", clamp=True)
    if res.get("enhanced") is not None:
        c2.image(res["enhanced"], caption="2. CLAHE enhanced", clamp=True)
    else:
        c2.caption("Enhancement not needed (direct read).")
    if res.get("recovered") is not None:
        c3.image(res["recovered"], caption="3. U-Net recovered", clamp=True)
    else:
        c3.caption("U-Net not needed or no candidate.")

    # --- guard check badges ---
    st.markdown("**Safety-check results:**")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Read path", SOURCE_NAMES.get(res.get("source"), "—"))
    m2.metric("Format", res.get("format") or "—")
    cd = res.get("check_digit")
    m3.metric("Check digit", _check_label(cd))
    score = res.get("score")
    thr_str = f"(thr {model_thr:.2f})"
    if score is not None:
        score_lbl = f"{score:.3f} " + ("✅" if score >= model_thr else "❌") + f" {thr_str}"
    else:
        score_lbl = f"— (direct) {thr_str}"
    m4.metric("Consistency", score_lbl)
    db_match = res.get("db_verified")
    m5.metric("DB verified", _check_label(db_match) if db_match is not None else "—")

    # --- shipment card if matched ---
    if res.get("shipment"):
        s = res["shipment"]
        st.markdown("### 📋 Shipment Record")
        col_l, col_r = st.columns(2)
        with col_l:
            st.info(
                f"🚚 **Carrier:** {s.get('carrier', '—')}\n\n"
                f"🏷️ **AWB:** `{s.get('awb', '—')}`\n\n"
                f"📦 **Order:** `{s.get('order_id', '—')}`"
            )
        with col_r:
            pin_val = s.get("consignee_pin") or s.get("pin") or "—"
            st.info(
                f"📍 **Consignee PIN:** {pin_val}\n\n"
                f"📅 **Ship date:** {s.get('ship_date', '—')}"
            )


# ---------------------------------------------------------------------------
# Main — load model & DB
# ---------------------------------------------------------------------------
model, device = get_model()
model_thr = float(getattr(model, "min_consistency", DEFAULT_MIN_SCORE))
db_conn = get_db_connection()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_scan, tab_manifest, tab_routing = st.tabs([
    "1. Scanner & Pipeline",
    "2. Courier Manifest Database",
    "3. PIN-to-Lane Routing",
])

# =============================================================================
# TAB 1 – Scanner
# =============================================================================
with tab_scan:
    st.subheader("Scan Barcode → Recover → Verify → Route")

    source_mode = st.radio(
        "Input source:",
        ["🗂️ Try a sample", "📁 Upload image", "📷 Camera"],
        horizontal=True,
    )

    img_bgr = None

    # ---- sample picker ----
    if source_mode == "🗂️ Try a sample":
        samples = {}
        if DEMO_SAMPLES_DIR.exists():
            for p in sorted(DEMO_SAMPLES_DIR.glob("sample_*.png")):
                label = p.stem.replace("_", " ")
                samples[label] = p
        if not samples:
            st.warning(
                "No demo samples found in demo_samples/. "
                "Run `python3 generate_demo_samples.py` to create them."
            )
        else:
            chosen = st.selectbox("Pick a sample image:", list(samples.keys()))
            if chosen:
                img_bgr = cv2.imread(str(samples[chosen]))
                st.image(
                    cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Sample: {chosen}",
                    width=384,
                )

    # ---- file upload ----
    elif source_mode == "📁 Upload image":
        up = st.file_uploader(
            "Upload an EAN-13 barcode image (PNG or JPG, max 5 MB):",
            type=["png", "jpg", "jpeg"],
        )
        if up:
            raw = up.read()
            if len(raw) > MAX_UPLOAD_BYTES:
                st.error(f"File is {len(raw)/1e6:.1f} MB — maximum is 5 MB.")
            else:
                img_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    # ---- camera ----
    else:
        cam = st.camera_input("Capture barcode with webcam or phone camera")
        if cam:
            raw = cam.read()
            img_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    # ---- run pipeline ----
    if img_bgr is not None:
        with st.spinner("Running pipeline…"):
            res = run_pipeline(img_bgr, model=model, device=device, db_manifest=db_conn)
        render_pipeline_result(res, model_thr)

# =============================================================================
# TAB 2 – Manifest Database
# =============================================================================
with tab_manifest:
    st.subheader("Courier Manifest Database")

    with st.expander("📤 Upload custom manifest (.xlsx / .csv)", expanded=False):
        uploaded_doc = st.file_uploader(
            "Upload Excel or CSV with shipment barcode records:",
            type=["xlsx", "xls", "csv"],
            key="user_manifest_upload",
        )
        if uploaded_doc is not None:
            try:
                if uploaded_doc.name.endswith(".csv"):
                    new_df = pd.read_csv(uploaded_doc)
                else:
                    new_df = pd.read_excel(uploaded_doc)
                col_map = {}
                for c in new_df.columns:
                    cl = str(c).strip().lower()
                    if cl in ("barcode", "ean13", "tracking_number") and "awb" not in new_df.columns:
                        col_map[c] = "awb"
                    elif cl in ("pin", "pincode", "postal_code") and "consignee_pin" not in new_df.columns:
                        col_map[c] = "consignee_pin"
                if col_map:
                    new_df = new_df.rename(columns=col_map)
                if "awb" not in new_df.columns:
                    st.error("Uploaded file must have an 'awb' or 'barcode' column.")
                else:
                    DATASET_DIR.mkdir(parents=True, exist_ok=True)
                    store_conn = sqlite3.connect(str(DB_PATH))
                    new_df.to_sql("shipments", store_conn, if_exists="replace", index=False)
                    store_conn.commit()
                    store_conn.close()
                    st.success(f"Stored {len(new_df)} records.")
                    db_conn = get_db_connection()
            except Exception as exc:
                st.error(f"Error: {exc}")

    if db_conn:
        df = pd.read_sql_query("SELECT * FROM shipments", db_conn)
        st.write(f"Registered shipments: **{len(df)}**")
        q = st.text_input("Search (EAN-13, city, PIN…):")
        if q:
            mask = df.apply(lambda col: col.astype(str).str.contains(q, case=False, regex=False)).any(axis=1)
            df = df[mask]
        st.dataframe(df)
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        st.download_button("⬇ Download as Excel", buf.getvalue(),
                           "manifest.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        st.info("No manifest database connected. Upload a manifest above.")

# =============================================================================
# TAB 3 – Routing table
# =============================================================================
with tab_routing:
    st.subheader("PIN-to-Lane Routing Configuration")
    st.markdown(
        "First 3 digits of a 6-digit Indian PIN code determine the sorting district and lane."
    )
    rows = [
        {
            "PIN Prefix": f"{prefix}xxx",
            "Lane": lane,
            "Hub": hub,
            "Zone": zone,
        }
        for prefix, (lane, hub, zone) in PIN_ROUTING_TABLE.items()
    ]
    st.table(pd.DataFrame(rows))
