"""EAN-13 Barcode Recovery & Automated Courier Sorting System (Public Demo).

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import os
import random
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
from roi import draw_roi_box, find_barcode_roi, is_tight_barcode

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
        background: linear-gradient(135deg, #4F46E5 0%, #2563EB 52%, #0EA5E9 100%);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 16px;
        padding: 1.6rem 1.85rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px -6px rgba(37, 99, 235, 0.28);
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-desc {
        font-size: 0.96rem;
        color: rgba(255, 255, 255, 0.9);
        margin: 0 0 0.95rem 0;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        display: inline-block;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.18);
        color: #FFFFFF;
        border: 1px solid rgba(255, 255, 255, 0.35);
        backdrop-filter: blur(4px);
    }

    /* Numbered stepper */
    .stepper {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: linear-gradient(90deg, #FFFFFF 0%, #F8FAFF 100%);
        border: 1px solid #E0E7FF;
        border-radius: 14px;
        padding: 0.9rem 1.35rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 2px 8px rgba(79, 70, 229, 0.05);
    }
    .step-item {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex: 0 0 auto;
    }
    .step-circle {
        width: 30px;
        height: 30px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.82rem;
        font-weight: 700;
        border: 2px solid #C7D2FE;
        background: #EEF2FF;
        color: #4F46E5;
    }
    .step-label {
        font-size: 0.88rem;
        font-weight: 600;
        color: #64748B;
    }
    .step-done .step-circle {
        background: linear-gradient(135deg, #4F46E5, #0EA5E9);
        border-color: transparent;
        color: #FFFFFF;
        box-shadow: 0 2px 8px rgba(79, 70, 229, 0.35);
    }
    .step-done .step-label { color: #1E1B4B; }
    .step-fail .step-circle {
        background: linear-gradient(135deg, #F59E0B, #EA580C);
        border-color: transparent;
        color: #FFFFFF;
        box-shadow: 0 2px 8px rgba(245, 158, 11, 0.35);
    }
    .step-fail .step-label { color: #B45309; }
    .step-line {
        flex: 1 1 auto;
        height: 3px;
        border-radius: 999px;
        background: #E2E8F0;
        margin: 0 0.75rem;
    }
    .step-line-done { background: linear-gradient(90deg, #4F46E5, #0EA5E9); }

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
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 600;
        background: #FFF7ED;
        color: #C2410C;
        border: 1px solid #FDBA74;
    }
    .sample-grid-note {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.6rem;
        padding: 0.5rem 0.75rem;
        background: #FFFBEB;
        border-left: 3px solid #F59E0B;
        border-radius: 6px;
    }

    /* Result card */
    .result-card {
        background: #FFFFFF;
        border: 1px solid #E0E7FF;
        border-top: 4px solid #4F46E5;
        border-radius: 12px;
        padding: 1.35rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
        margin-bottom: 1rem;
    }
    .result-card-auto { border-top-color: #10B981; }
    .result-card-review { border-top-color: #F59E0B; }
    .badge {
        display: inline-block;
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }
    .badge-green { background: #D1FAE5; color: #065F46; border: 1px solid #34D399; }
    .badge-amber { background: #FEF3C7; color: #92400E; border: 1px solid #FBBF24; }
    .badge-demo  { background: #E0E7FF; color: #3730A3; border: 1px solid #A5B4FC; font-size: 0.74rem; padding: 0.15rem 0.55rem; }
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

    /* Routing box inside result card */
    .routing-box {
        margin-top: 0.9rem;
        padding: 0.85rem 1rem;
        border-radius: 10px;
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        color: #14532D;
    }
    .routing-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #166534;
        margin-bottom: 0.45rem;
    }
    .routing-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.4rem 1rem;
        font-size: 0.86rem;
        margin-bottom: 0.55rem;
    }
    .routing-flow {
        font-size: 0.85rem;
        font-weight: 600;
        color: #065F46;
        background: #FFFFFF;
        border: 1px solid #A7F3D0;
        border-radius: 8px;
        padding: 0.45rem 0.75rem;
    }

    /* Info card & footer */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E0E7FF;
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 2px 8px rgba(79, 70, 229, 0.04);
    }
    .footer-banner {
        margin-top: 2rem;
        padding: 0.9rem 1rem;
        border-radius: 10px;
        background: linear-gradient(90deg, #EEF2FF 0%, #F0F9FF 100%);
        border: 1px solid #C7D2FE;
        color: #3730A3;
        font-size: 0.82rem;
        font-weight: 500;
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
DEMO_CITIES = [
    ("110001", "New Delhi", "Delhi NCR Hub", "Delhi NCR"),
    ("400001", "Mumbai", "Mumbai Central Hub", "Maharashtra"),
    ("560001", "Bengaluru", "Bengaluru Sorting Hub", "Karnataka"),
    ("600001", "Chennai", "Chennai Sorting Hub", "Tamil Nadu"),
    ("700001", "Kolkata", "Kolkata Sorting Hub", "West Bengal"),
    ("500001", "Hyderabad", "Hyderabad Sorting Hub", "Telangana"),
    ("411001", "Pune", "Pune Sorting Hub", "Maharashtra"),
    ("380001", "Ahmedabad", "Ahmedabad Sorting Hub", "Gujarat"),
    ("302001", "Jaipur", "Jaipur Sorting Hub", "Rajasthan"),
]
DEMO_CARRIERS = ["SwiftPost (DEMO)", "MetroFreight (DEMO)", "AeroParcel (DEMO)"]
DEMO_CONTENTS = [
    "Electronics Accessories",
    "Apparel & Footwear",
    "Books & Stationery",
    "Home & Kitchen",
    "Health & Personal Care",
    "Hardware Components",
]
DEMO_SHIPPERS = [
    ("Apex Fulfillment", "Gurugram", "122001"),
    ("Vanguard Logistics", "Bhiwandi", "421302"),
    ("Southern Hub Depot", "Hosur", "635109"),
    ("Eastern Parcel Hub", "Howrah", "711101"),
]
DEMO_NAMES = [
    "Aarav Sharma", "Priya Nair", "Rohan Kulkarni", "Ananya Iyer",
    "Vikram Patel", "Neha Verma", "Karthik Reddy", "Meera Joshi",
    "Siddharth Bose", "Kavya Menon", "Arjun Malhotra", "Divya Gupta",
]
DEMO_SAMPLE_AWBS = [
    "5901234567817",
    "4006381333931",
    "1234567890111",
    "8900000000111",
    "5001234567951",
    "3001234567830",
    "2000000000268",
    "1000000000139",
    "0012345678974",
    "0999999999924",
    "8000000000057",
    "7000000000034",
]


def _build_demo_record(idx: int, awb: str) -> tuple:
    rng = random.Random(f"2026:{awb}")
    pin, city, hub, state = rng.choice(DEMO_CITIES)
    zone = rng.choice(["A", "B", "C", "D"])
    aisle = rng.randint(1, 8)
    bay = rng.randint(1, 24)
    pickup_location = f"Zone {zone}, Aisle {aisle}, Bay {bay}"
    city_code = city[:3].upper()
    route_code = f"DEMO-{city_code}-{pin[:3]}-{zone}{aisle:02d}"
    carrier = rng.choice(DEMO_CARRIERS)
    order_id = f"ORD-{1001 + idx}"
    weight_kg = round(rng.uniform(0.3, 4.8), 2)
    contents = rng.choice(DEMO_CONTENTS)
    payment_mode = rng.choice(["COD", "PREPAID"])
    cod_amount = rng.randint(350, 2950) if payment_mode == "COD" else 0
    ship_date = f"2026-11-{10 + (idx % 18):02d}"
    shipper_name, shipper_city, shipper_pin = rng.choice(DEMO_SHIPPERS)
    consignee_name = DEMO_NAMES[idx % len(DEMO_NAMES)]
    consignee_phone = f"+91-98{rng.randint(10000000, 99999999)}"
    consignee_address = f"{rng.randint(12, 480)}, Sector {rng.randint(1, 45)}, {city}"
    return (
        awb,
        pickup_location,
        city,
        hub,
        route_code,
        city,
        state,
        pin,
        carrier,
        order_id,
        weight_kg,
        contents,
        payment_mode,
        cod_amount,
        ship_date,
        shipper_name,
        shipper_city,
        shipper_pin,
        consignee_name,
        consignee_phone,
        consignee_address,
        "DEMO",
    )


@st.cache_resource
def get_demo_db():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE shipments (
            awb TEXT PRIMARY KEY,
            pickup_location TEXT NOT NULL,
            destination_city TEXT NOT NULL,
            destination_hub TEXT NOT NULL,
            route_code TEXT NOT NULL,
            consignee_city TEXT NOT NULL,
            consignee_state TEXT NOT NULL,
            consignee_pin TEXT NOT NULL,
            carrier TEXT NOT NULL,
            order_id TEXT NOT NULL,
            weight_kg REAL NOT NULL,
            contents TEXT NOT NULL,
            payment_mode TEXT NOT NULL,
            cod_amount INTEGER NOT NULL,
            ship_date TEXT NOT NULL,
            shipper_name TEXT NOT NULL,
            shipper_city TEXT NOT NULL,
            shipper_pin TEXT NOT NULL,
            consignee_name TEXT NOT NULL,
            consignee_phone TEXT NOT NULL,
            consignee_address TEXT NOT NULL,
            mode TEXT NOT NULL
        )
        """
    )
    demo_records = [_build_demo_record(i, awb) for i, awb in enumerate(DEMO_SAMPLE_AWBS)]
    conn.executemany(
        "INSERT INTO shipments "
        "(awb, pickup_location, destination_city, destination_hub, route_code, "
        "consignee_city, consignee_state, consignee_pin, carrier, order_id, "
        "weight_kg, contents, payment_mode, cod_amount, ship_date, "
        "shipper_name, shipper_city, shipper_pin, consignee_name, "
        "consignee_phone, consignee_address, mode) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        demo_records,
    )
    conn.commit()
    return conn


def _clean_code_str(val, zfill_len: int | None = None) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    if zfill_len and s.isdigit() and len(s) < zfill_len:
        s = s.zfill(zfill_len)
    return s


def normalize_manifest_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize uploaded Excel/CSV column names and barcode/PIN formatting in memory."""
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded manifest has no rows.")

    df = raw_df.copy()
    col_map = {}
    existing_lower = {str(c).strip().lower(): c for c in df.columns}
    for orig_col in df.columns:
        cl = str(orig_col).strip().lower()
        if cl in ("barcode", "ean13", "ean", "ean_13", "tracking_number", "tracking_id") and "awb" not in existing_lower:
            col_map[orig_col] = "awb"
            existing_lower["awb"] = orig_col
        elif cl in ("pin", "pincode", "postal_code", "zip") and "consignee_pin" not in existing_lower:
            col_map[orig_col] = "consignee_pin"
            existing_lower["consignee_pin"] = orig_col
        elif cl in ("pickup", "pickup_loc") and "pickup_location" not in existing_lower:
            col_map[orig_col] = "pickup_location"
            existing_lower["pickup_location"] = orig_col
        elif cl in ("city", "dest_city") and "destination_city" not in existing_lower:
            col_map[orig_col] = "destination_city"
            existing_lower["destination_city"] = orig_col
        elif cl in ("hub", "dest_hub") and "destination_hub" not in existing_lower:
            col_map[orig_col] = "destination_hub"
            existing_lower["destination_hub"] = orig_col
        elif cl in ("route", "lane_code") and "route_code" not in existing_lower:
            col_map[orig_col] = "route_code"
            existing_lower["route_code"] = orig_col

    if col_map:
        df = df.rename(columns=col_map)

    if "awb" not in df.columns:
        raise ValueError("Uploaded Excel/CSV must include an 'awb' or 'barcode' column.")

    df["awb"] = df["awb"].apply(lambda v: _clean_code_str(v, zfill_len=13))
    df = df[df["awb"] != ""].drop_duplicates(subset=["awb"], keep="first").reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid barcode/AWB rows found in uploaded file.")

    if "consignee_pin" in df.columns:
        df["consignee_pin"] = df["consignee_pin"].apply(lambda v: _clean_code_str(v, zfill_len=6))
    return df


def build_manifest_db_from_df(df: pd.DataFrame) -> sqlite3.Connection:
    """Create an in-memory SQLite shipments database from a normalized DataFrame."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    df.to_sql("shipments", conn, if_exists="replace", index=False)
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
        return "No barcode region found. Move closer, improve lighting, and retry."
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


def render_result_card(
    res: dict,
    model_thr: float,
    attempt_label: str | None = None,
    roi_overlay: np.ndarray | None = None,
) -> None:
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
        value_text = candidate or "No barcode region found"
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
        bar_bg = "linear-gradient(90deg, #10B981, #06B6D4)" if score >= model_thr else "linear-gradient(90deg, #F59E0B, #EF4444)"
        cons_readout = f"{score:.3f} (threshold {model_thr:.2f})"
    else:
        score_pct = 0.0
        bar_bg = "#94A3B8"
        cons_readout = f"N/A on direct/enhanced path (threshold {model_thr:.2f})"

    cons_html = (
        '<div class="cons-wrap">'
        '<div class="cons-header">'
        "<span>Consistency Score</span>"
        f"<span>{cons_readout}</span>"
        "</div>"
        '<div class="cons-track">'
        f'<div class="cons-fill" style="width:{score_pct:.1f}%;background:{bar_bg};"></div>'
        f'<div class="cons-marker" style="left:{thr_pct:.1f}%;" title="Threshold {model_thr:.2f}"></div>'
        "</div>"
        "</div>"
    )

    routing_html = ""
    if is_auto_route:
        shipment = res.get("shipment") or {}
        esc = lambda v: html.escape(str(v)) if v not in (None, "") else "—"
        pickup_loc = shipment.get("pickup_location") or "—"
        dest_city = shipment.get("destination_city") or shipment.get("consignee_city") or route.get("region", "—")
        dest_hub = shipment.get("destination_hub") or route.get("hub", "—")
        route_code = shipment.get("route_code") or f"ROUTE-{route.get('pin_prefix', '000')}"
        pay_mode = shipment.get("payment_mode", "PREPAID")
        cod_amt = shipment.get("cod_amount", 0)
        pay_str = f"COD (INR {cod_amt})" if str(pay_mode).upper() == "COD" else pay_mode
        manifest_tag = "DEMO" if str(shipment.get("mode", "")).upper() == "DEMO" else "EXCEL"

        standard_keys = {
            "awb", "pickup_location", "destination_city", "destination_hub", "route_code",
            "consignee_city", "consignee_state", "consignee_pin", "carrier", "order_id",
            "weight_kg", "contents", "payment_mode", "cod_amount", "ship_date",
            "shipper_name", "shipper_city", "shipper_pin", "consignee_name",
            "consignee_phone", "consignee_address", "mode",
        }
        extra_items = [
            f'<div><strong>{esc(k)}:</strong> {esc(v)}</div>'
            for k, v in shipment.items()
            if k not in standard_keys and v not in (None, "")
        ]
        extra_html = (
            '<div class="routing-title" style="margin-top:0.85rem;">Additional Excel Fields</div>'
            f'<div class="routing-grid">{"".join(extra_items)}</div>'
            if extra_items
            else ""
        )

        routing_html = (
            '<div class="routing-box">'
            f'<div class="routing-title">Routing ({manifest_tag})</div>'
            '<div class="routing-grid">'
            f'<div><strong>Pickup:</strong> {esc(pickup_loc)}</div>'
            f'<div><strong>Route code:</strong> {esc(route_code)}</div>'
            f'<div><strong>Destination city:</strong> {esc(dest_city)} ({esc(route["pin"])})</div>'
            f'<div><strong>Destination hub:</strong> {esc(dest_hub)}</div>'
            "</div>"
            f'<div class="routing-flow">{esc(pickup_loc)} → {esc(dest_hub)} → {esc(dest_city)}</div>'
            f'<div class="routing-title" style="margin-top:0.85rem;">Shipment Dispatch Details ({manifest_tag})</div>'
            '<div class="routing-grid">'
            f'<div><strong>Courier:</strong> {esc(shipment.get("carrier"))}</div>'
            f'<div><strong>Order ID:</strong> {esc(shipment.get("order_id"))}</div>'
            f'<div><strong>Weight / Contents:</strong> {esc(shipment.get("weight_kg"))} kg · {esc(shipment.get("contents"))}</div>'
            f'<div><strong>Payment / Date:</strong> {esc(pay_str)} · {esc(shipment.get("ship_date"))}</div>'
            f'<div><strong>Origin:</strong> {esc(shipment.get("shipper_name"))} ({esc(shipment.get("shipper_city"))} - {esc(shipment.get("shipper_pin"))})</div>'
            f'<div><strong>Consignee:</strong> {esc(shipment.get("consignee_name"))} ({esc(shipment.get("consignee_phone"))})</div>'
            "</div>"
            f'<div style="font-size:0.82rem;color:#14532D;"><strong>Delivery Address:</strong> '
            f'{esc(shipment.get("consignee_address"))}, {esc(shipment.get("consignee_state"))} - {esc(route["pin"])}</div>'
            f"{extra_html}"
            "</div>"
        )

    attempt_html = (
        f'<div class="path-line"><strong>Scan attempt:</strong> {attempt_label}</div>'
        if attempt_label
        else ""
    )
    card_cls = "result-card result-card-auto" if is_auto_route else "result-card result-card-review"
    card_html = (
        f'<div class="{card_cls}">'
        f"{badge_html}"
        f'<div class="reason-line">{reason_text}</div>'
        f'<div class="value-label">{value_label}</div>'
        f'<div class="{value_cls}">{value_text}</div>'
        f'<div class="path-line"><strong>Path used:</strong> {SOURCE_LABELS.get(source, "Unreadable")}</div>'
        f"{attempt_html}"
        f"{chips_html}"
        f"{cons_html}"
        f"{routing_html}"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)

    if roi_overlay is not None:
        st.image(
            cv2.cvtColor(roi_overlay, cv2.COLOR_BGR2RGB),
            caption="Detected Barcode Region (ROI Box)",
            width="stretch",
        )

    if res.get("recovered") is not None:
        img_col1, img_col2 = st.columns(2)
        img_col1.image(res["gray"], caption="Model Input (3:1 Crop)", clamp=True, width="stretch")
        img_col2.image(res["recovered"], caption="U-Net ML Recovered", clamp=True, width="stretch")
    elif res.get("enhanced") is not None:
        img_col1, img_col2 = st.columns(2)
        img_col1.image(res["gray"], caption="Pipeline Input", clamp=True, width="stretch")
        img_col2.image(res["enhanced"], caption="OpenCV Enhanced", clamp=True, width="stretch")
    else:
        st.image(res["gray"], caption="Pipeline Input (Direct ZXing)", clamp=True, width="stretch")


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
custom_df = st.session_state.get("custom_manifest_df")
if custom_df is not None:
    db_conn = build_manifest_db_from_df(custom_df)
    active_manifest_label = f"Uploaded Excel/CSV ({len(custom_df)} rows)"
else:
    db_conn = get_demo_db()
    active_manifest_label = "DEMO (12 rows)"

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_scan, tab_manifest, tab_about = st.tabs(["Scanner", "Demo Manifest", "About"])

with tab_scan:
    stepper_slot = st.empty()
    col_in, col_res = st.columns([1.05, 1.15], gap="large")

    img_bgr = None
    scan_res = None
    scan_source_id = None

    with col_in:
        st.subheader("Input")
        st.caption(f"Connected: Direct ZXing + OpenCV CLAHE + U-Net ML Model ({device}) · Manifest: {active_manifest_label}")
        input_mode = st.radio(
            "Input method",
            ["Sample library", "Upload image", "Camera"],
            horizontal=True,
            key="input_mode",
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
                                st.session_state["scan_trigger"] = st.session_state.get("scan_trigger", 0) + 1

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
                        scan_source_id = f"sample:{chosen_path.name}:{st.session_state.get('scan_trigger', 0)}"
                        if img_bgr is None:
                            st.error(f"Could not read sample file: {chosen_path.name}")

        elif input_mode == "Upload image":
            st.caption("Hold the camera steady and frame the barcode horizontally so it fills most of the view.")
            up = st.file_uploader(
                "Upload a PNG or JPG barcode image (max 5 MB)",
                type=["png", "jpg", "jpeg"],
            )
            if up is not None:
                raw_bytes = up.read()
                img_bgr, err = _decode_upload_bytes(raw_bytes)
                digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
                scan_source_id = f"upload:{up.name}:{digest}"
                if err:
                    st.error(err)

        else:
            st.caption("Hold the camera steady and frame the barcode horizontally so it fills most of the view.")
            cam = st.camera_input("Capture barcode with webcam or phone camera", key="camera_capture")
            if cam is not None:
                raw_bytes = cam.read()
                img_bgr, err = _decode_upload_bytes(raw_bytes)
                digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
                scan_source_id = f"camera:{digest}"
                if err:
                    st.error(err)

    attempt_label = None
    roi_overlay = None
    if img_bgr is not None:
        try:
            if input_mode == "Sample library":
                scan_res = run_pipeline(img_bgr, model=model, device=device, db_manifest=db_conn)
            elif is_tight_barcode(img_bgr):
                attempt_label = "Tight barcode (ROI crop skipped)"
                scan_res = run_pipeline(img_bgr, model=model, device=device, db_manifest=db_conn)
            else:
                crop, roi_box, roi_found = find_barcode_roi(img_bgr)
                if roi_found:
                    roi_overlay = draw_roi_box(img_bgr, roi_box)
                    attempt_label = "Attempt 1 (ROI crop)"
                    scan_res = run_pipeline(crop, model=model, device=device, db_manifest=db_conn)
                    if scan_res.get("source") is None and scan_res.get("candidate") is None:
                        attempt_label = "Attempt 2 (Full frame fallback)"
                        scan_res = run_pipeline(img_bgr, model=model, device=device, db_manifest=db_conn)
                else:
                    attempt_label = "Attempt 1 (Full frame — no ROI box detected)"
                    scan_res = run_pipeline(img_bgr, model=model, device=device, db_manifest=db_conn)

            if "scan_log" not in st.session_state:
                st.session_state["scan_log"] = []
            if scan_source_id and st.session_state.get("_last_logged_source") != scan_source_id:
                st.session_state["_last_logged_source"] = scan_source_id
                is_auto = scan_res.get("status") == "accepted" and scan_res.get("route") is not None
                ship = scan_res.get("shipment") or {}
                st.session_state["scan_log"].append(
                    {
                        "Value": scan_res.get("value") or scan_res.get("candidate") or "—",
                        "Path": SOURCE_LABELS.get(scan_res.get("source"), "Unreadable"),
                        "Decision": "Auto-route" if is_auto else "Manual review",
                        "Destination": f"{ship.get('destination_city')} ({ship.get('route_code')})" if is_auto else "—",
                    }
                )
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
            render_result_card(scan_res, model_thr, attempt_label=attempt_label, roi_overlay=roi_overlay)

    st.markdown("---")
    log_col1, log_col2 = st.columns([4, 1])
    log_col1.subheader("Scan log (session)")
    if log_col2.button("Clear scan log", key="clear_scan_log", width="stretch"):
        st.session_state["scan_log"] = []
    scan_log = st.session_state.get("scan_log", [])
    if scan_log:
        st.dataframe(pd.DataFrame(scan_log), width="stretch", hide_index=True)
    else:
        st.caption("No scans recorded in this session yet.")

with tab_manifest:
    is_custom_manifest = st.session_state.get("custom_manifest_df") is not None
    badge_txt = "UPLOADED" if is_custom_manifest else "DEMO"
    st.markdown(
        '<div class="info-card">'
        f'<h3 style="margin-top:0;">Courier Routing Manifest <span class="badge badge-demo">{badge_txt}</span></h3>'
        '<p style="color:#475569;font-size:0.9rem;">Upload an Excel (.xlsx/.xls) or CSV manifest in memory to look up scanned barcodes and display all shipment details (no disk writes).</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    up_col, tpl_col, rst_col = st.columns([2.2, 1.1, 0.9])
    with up_col:
        uploaded_manifest = st.file_uploader(
            "Upload Excel or CSV manifest (must include 'awb' or 'barcode' column):",
            type=["xlsx", "xls", "csv"],
            key="manifest_file_upload",
        )
        if uploaded_manifest is not None:
            raw_m = uploaded_manifest.read()
            m_digest = hashlib.sha256(raw_m).hexdigest()[:12]
            if st.session_state.get("_last_manifest_digest") != m_digest:
                try:
                    if uploaded_manifest.name.lower().endswith(".csv"):
                        raw_df = pd.read_csv(io.BytesIO(raw_m))
                    else:
                        raw_df = pd.read_excel(io.BytesIO(raw_m))
                    norm_df = normalize_manifest_df(raw_df)
                    st.session_state["custom_manifest_df"] = norm_df
                    st.session_state["_last_manifest_digest"] = m_digest
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load manifest file: {exc}")

    with tpl_col:
        st.write("")
        st.write("")
        demo_tpl_df = pd.read_sql_query("SELECT * FROM shipments", get_demo_db())
        tpl_buf = io.BytesIO()
        demo_tpl_df.to_excel(tpl_buf, index=False)
        st.download_button(
            "Download Excel Template",
            data=tpl_buf.getvalue(),
            file_name="barcode_manifest_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )

    with rst_col:
        st.write("")
        st.write("")
        if is_custom_manifest and st.button("Reset to DEMO", key="reset_demo_manifest", width="stretch"):
            st.session_state.pop("custom_manifest_df", None)
            st.session_state.pop("_last_manifest_digest", None)
            st.rerun()

    df_manifest = pd.read_sql_query("SELECT * FROM shipments", db_conn)

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric(f"Registered Parcels ({badge_txt})", len(df_manifest))
    cod_total = int(pd.to_numeric(df_manifest["cod_amount"], errors="coerce").fillna(0).sum()) if "cod_amount" in df_manifest.columns else 0
    m_col2.metric("Total COD", f"INR {cod_total:,}")
    carriers_n = int(df_manifest["carrier"].nunique()) if "carrier" in df_manifest.columns else 0
    m_col3.metric("Carriers", carriers_n)
    hubs_n = int(df_manifest["destination_hub"].nunique()) if "destination_hub" in df_manifest.columns else 0
    m_col4.metric("Destination Hubs", hubs_n)

    search_q = st.text_input("Search manifest (AWB, city, hub, recipient, PIN):", key="manifest_search")
    if search_q:
        mask = df_manifest.apply(
            lambda col: col.astype(str).str.contains(search_q, case=False, regex=False)
        ).any(axis=1)
        df_manifest = df_manifest[mask]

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
