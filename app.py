"""EAN-13 Barcode Recovery & Automated Courier Sorting System.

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

import ui_theme as ui
from generate_barcodes import render_ean13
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
# Page config & UI Kit Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Barcode Recovery & Sorting",
    page_icon="📦",
    layout="wide",
)
ui.inject_theme()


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
        ui.decision_banner("bad", "Configuration error", f"Unable to read results/freeze.json ({exc}).")
        st.stop()
        return None, "cpu"

    model_path = Path(os.environ.get("MODEL_PATH", str(_DEFAULT_MODEL_PATH)))
    model_url = _get_model_url()
    try:
        return _load_verified_model(str(model_path), expected_sha256, model_url)
    except Exception as exc:
        ui.decision_banner(
            "bad",
            "Model checkpoint unavailable",
            f"{exc} Set MODEL_PATH or MODEL_URL to load the verified frozen checkpoint.",
        )
        st.stop()
        return None, "cpu"


# ---------------------------------------------------------------------------
# In-memory DEMO SQLite manifest & Excel/CSV loader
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
# Helpers: pipeline stepper, pills, honest reason, upload decode, result view
# ---------------------------------------------------------------------------
SOURCE_LABELS = {
    "direct": "Direct ZXing",
    "enhanced": "OpenCV Enhanced + ZXing",
    "recovered": "U-Net Recovery + ZXing",
    None: "Unreadable",
}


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


def _honest_reason(res: dict, model_thr: float) -> str:
    status = res.get("status")
    route = res.get("route")
    source = res.get("source")
    score = res.get("score")

    if status == "accepted" and route is not None:
        return "All safety checks passed."
    if status == "accepted" and route is None:
        return "Held for manual review: destination PIN is missing or not in the routing table."
    if source is None:
        return "No barcode region found. Move closer, improve lighting, and retry."
    if res.get("check_digit") is False:
        return "Held for manual review: decoded value failed the EAN-13 check-digit guard."
    if score is not None and score < model_thr:
        return (
            f"Held for manual review: consistency score ({score:.2f}) is below "
            f"the {model_thr:.2f} threshold."
        )
    if res.get("db_verified") is False:
        return "Held for manual review: value not found in the active manifest."
    return "Held for manual review: verification checks did not pass."


def _build_stage_stepper_items(res: dict | None, model_thr: float) -> list[tuple[str, str, str]]:
    """Build 4 (name, detail, state) tuples for ui.stage_stepper."""
    if res is None:
        return [
            ("Direct read", "ZXing scan", "idle"),
            ("Enhance", "OpenCV CLAHE", "idle"),
            ("AI recovery", "U-Net + re-read", "idle"),
            ("Guards", "CD · Cons · DB", "idle"),
        ]

    source = res.get("source")
    is_auto = res.get("status") == "accepted" and res.get("route") is not None

    if source == "direct":
        s_direct = ("Direct read", "ZXing succeeded", "used")
        s_enhance = ("Enhance", "not needed", "skipped")
        s_ai = ("AI recovery", "not needed", "skipped")
    elif source == "enhanced":
        s_direct = ("Direct read", "ZXing failed", "used")
        s_enhance = ("Enhance", "OpenCV succeeded", "used")
        s_ai = ("AI recovery", "not needed", "skipped")
    elif source == "recovered":
        s_direct = ("Direct read", "ZXing failed", "used")
        s_enhance = ("Enhance", "OpenCV clean-up", "used")
        s_ai = ("AI recovery", "U-Net + re-read", "used")
    else:
        s_direct = ("Direct read", "ZXing failed", "used")
        s_enhance = ("Enhance", "OpenCV failed", "used")
        s_ai = ("AI recovery", "no decode", "used")

    if source is None:
        s_guards = ("Guards", "no candidate", "skipped")
    elif is_auto:
        s_guards = ("Guards", "all checks passed", "used")
    else:
        s_guards = ("Guards", "blocked for review", "idle")

    return [s_direct, s_enhance, s_ai, s_guards]


def _build_pills(res: dict, model_thr: float) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    cd = res.get("check_digit")
    if cd is True:
        items.append(("Check digit valid", "ok"))
    elif cd is False:
        items.append(("Check digit invalid", "bad"))
    else:
        items.append(("Check digit N/A", "warn"))

    score = res.get("score")
    if score is not None:
        items.append((f"Consistency {score:.2f}", "ok" if score >= model_thr else "bad"))
    else:
        items.append(("Consistency N/A (direct)", "info"))

    db_ok = res.get("db_verified")
    if db_ok is True:
        items.append(("In manifest", "ok"))
    elif db_ok is False:
        items.append(("Not in manifest", "bad"))
    else:
        items.append(("Manifest N/A", "warn"))

    source = res.get("source")
    if source == "recovered":
        items.append(("AI recovery used", "info"))
    elif source == "enhanced":
        items.append(("OpenCV enhanced", "info"))
    elif source == "direct":
        items.append(("Direct read", "info"))
    else:
        items.append(("Unreadable", "bad"))
    return items


def render_scan_result(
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
    reason_text = _honest_reason(res, model_thr)

    # 1. Pipeline images
    st.markdown("#### Pipeline images")
    if roi_overlay is not None and res.get("recovered") is not None:
        c1, c2, c3 = st.columns(3)
        with c1:
            ui.captioned_image(cv2.cvtColor(roi_overlay, cv2.COLOR_BGR2RGB), "Detected ROI")
        with c2:
            ui.captioned_image(res["gray"], "Model Input (3:1)")
        with c3:
            ui.captioned_image(res["recovered"], "U-Net Reconstructed")
    elif res.get("recovered") is not None:
        c1, c2 = st.columns(2)
        with c1:
            ui.captioned_image(res["gray"], "Original Input")
        with c2:
            ui.captioned_image(res["recovered"], "U-Net Reconstructed")
    elif res.get("enhanced") is not None:
        c1, c2 = st.columns(2)
        with c1:
            ui.captioned_image(res["gray"], "Original Input")
        with c2:
            ui.captioned_image(res["enhanced"], "OpenCV Enhanced")
    elif roi_overlay is not None:
        c1, c2 = st.columns(2)
        with c1:
            ui.captioned_image(cv2.cvtColor(roi_overlay, cv2.COLOR_BGR2RGB), "Detected ROI")
        with c2:
            ui.captioned_image(res["gray"], "Pipeline Input")
    else:
        ui.captioned_image(res["gray"], "Pipeline Input")

    # 2. Pipeline path stepper
    st.markdown("#### Pipeline path")
    ui.stage_stepper(_build_stage_stepper_items(res, model_thr))

    # 3. Decision banner & pills
    if is_auto_route:
        val_display = res.get("value") or "—"
        ui.decision_banner(
            "ok",
            f"AUTO-ROUTE to {route['lane']} · {route['hub']}",
            f"Value {val_display} verified against active manifest ({reason_text})",
        )
    else:
        cand_msg = f"Candidate value {candidate} (unverified). " if candidate else ""
        ui.decision_banner("warn", "MANUAL REVIEW", f"{cand_msg}{reason_text}")

    ui.pills(_build_pills(res, model_thr))
    if attempt_label:
        st.caption(f"Scan attempt: {attempt_label}")

    # 4. Exact metrics: decoded value, consistency score, DB match
    m1, m2, m3 = st.columns(3)
    if is_auto_route:
        m1.metric("Decoded value", res.get("value") or "—")
    else:
        m1.metric("Candidate (unverified)" if candidate else "Decoded value", candidate or "—")

    if score is not None:
        delta = score - model_thr
        m2.metric("Consistency score", f"{score:.3f}", f"{delta:+.3f} vs {model_thr:.2f} thr")
    else:
        m2.metric("Consistency score", "N/A", "Direct / enhanced read")

    db_ok = res.get("db_verified")
    m3.metric(
        "DB match",
        "VERIFIED" if db_ok is True else ("NOT FOUND" if db_ok is False else "N/A"),
        SOURCE_LABELS.get(source, "Unreadable"),
    )

    # 5. Routing & Shipment Details (auto-route only)
    if is_auto_route:
        shipment = res.get("shipment") or {}
        manifest_tag = "DEMO" if str(shipment.get("mode", "")).upper() == "DEMO" else "EXCEL"
        pickup_loc = shipment.get("pickup_location") or "—"
        dest_city = shipment.get("destination_city") or shipment.get("consignee_city") or route.get("region", "—")
        dest_hub = shipment.get("destination_hub") or route.get("hub", "—")
        route_code = shipment.get("route_code") or f"ROUTE-{route.get('pin_prefix', '000')}"
        pay_mode = shipment.get("payment_mode", "PREPAID")
        cod_amt = shipment.get("cod_amount", 0)
        pay_str = f"COD (INR {cod_amt})" if str(pay_mode).upper() == "COD" else str(pay_mode)

        with st.container(border=True):
            st.markdown(f"**Routing & Shipment Details ({manifest_tag})**")
            r1, r2 = st.columns(2)
            with r1:
                ui.info_card("Destination PIN", route["pin"], f"{dest_city} · {dest_hub}")
            with r2:
                ui.info_card("Sorting Lane", route["lane"], f"{route_code} · {pickup_loc}")

            st.caption(f"Route flow: {pickup_loc} → {dest_hub} → {dest_city}")

            d1, d2 = st.columns(2)
            with d1:
                ui.info_card(
                    "Courier & Order",
                    f"{shipment.get('carrier', '—')}",
                    f"Order {shipment.get('order_id', '—')} · {shipment.get('weight_kg', '—')} kg · {shipment.get('contents', '—')}",
                )
            with d2:
                ui.info_card(
                    "Consignee & Payment",
                    f"{shipment.get('consignee_name', '—')} ({pay_str})",
                    f"{shipment.get('consignee_address', '—')}, {shipment.get('consignee_state', '—')} · Ph: {shipment.get('consignee_phone', '—')}",
                )

            standard_keys = {
                "awb", "pickup_location", "destination_city", "destination_hub", "route_code",
                "consignee_city", "consignee_state", "consignee_pin", "carrier", "order_id",
                "weight_kg", "contents", "payment_mode", "cod_amount", "ship_date",
                "shipper_name", "shipper_city", "shipper_pin", "consignee_name",
                "consignee_phone", "consignee_address", "mode",
            }
            extra_items = {
                k: v for k, v in shipment.items() if k not in standard_keys and v not in (None, "")
            }
            if extra_items:
                st.markdown("**Additional Excel Fields**")
                st.dataframe(
                    pd.DataFrame([extra_items]),
                    width="stretch",
                    hide_index=True,
                )


# ---------------------------------------------------------------------------
# App Initialization & Sidebar
# ---------------------------------------------------------------------------
model, device = get_model()
model_thr = float(getattr(model, "min_consistency", DEFAULT_MIN_SCORE))

custom_df = st.session_state.get("custom_manifest_df")
if custom_df is not None:
    db_conn = build_manifest_db_from_df(custom_df)
    active_manifest_label = f"Uploaded Excel/CSV ({len(custom_df)} rows)"
else:
    db_conn = get_demo_db()
    active_manifest_label = "DEMO (12 rows)"

with st.sidebar:
    st.markdown("### 📦 Barcode Recovery")
    input_mode = st.radio(
        "Input source",
        ["Dataset sample", "Upload image", "Camera"],
        key="input_mode",
        label_visibility="collapsed",
    )
    st.caption(f"ML Pipeline: Direct ZXing + OpenCV + U-Net ({device})")
    st.caption(f"Manifest: {active_manifest_label}")
    st.markdown("---")
    st.caption(
        "Research prototype. EAN-13 only. Trained on synthetic damage. "
        "Not for production routing."
    )

ui.hero(
    "Barcode Recovery & Sorting",
    "Reads damaged EAN-13 labels and routes only what it can verify",
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_scan, tab_manifest, tab_routing = st.tabs([
    "Live Scanner",
    "Manifest Database",
    "PIN-to-Lane Routing",
])

# ===========================================================================
# TAB 1: Live Scanner
# ===========================================================================
with tab_scan:
    img_bgr = None
    scan_res = None
    scan_source_id = None
    attempt_label = None
    roi_overlay = None

    if input_mode == "Dataset sample":
        samples = sorted(DEMO_SAMPLES_DIR.glob("sample_*.png")) if DEMO_SAMPLES_DIR.exists() else []
        if not samples:
            st.info("No sample images found in demo_samples/.")
        else:
            for row_start in range(0, len(samples), 4):
                cols = st.columns(4)
                for offset, p in enumerate(samples[row_start : row_start + 4]):
                    idx = row_start + offset
                    is_fail = p.name.startswith("sample_07_")
                    label = f"#{idx + 1:02d}" + (" (failure)" if is_fail else "")
                    with cols[offset]:
                        st.image(str(p), width="stretch")
                        if st.button(label, key=f"sample_btn_{idx}", width="stretch"):
                            st.session_state["selected_sample"] = str(p)
                            st.session_state["scan_trigger"] = st.session_state.get("scan_trigger", 0) + 1

            if st.button(
                "Anti-Hallucination Test: Valid EAN-13 not in Manifest (8901234567890)",
                key="anti_hallucination_btn",
                width="stretch",
            ):
                st.session_state["selected_sample"] = "__hallucination_test__"
                st.session_state["scan_trigger"] = st.session_state.get("scan_trigger", 0) + 1

            st.caption(
                "Sample #07 is a known failure case where U-Net recovery produces a valid check digit "
                "but the wrong barcode value (blocked by the manifest guard)."
            )

            selected = st.session_state.get("selected_sample")
            if selected == "__hallucination_test__":
                test_arr = render_ean13("890123456789", size=(384, 128))
                img_bgr = cv2.cvtColor(test_arr, cv2.COLOR_GRAY2BGR)
                scan_source_id = f"hallucination:{st.session_state.get('scan_trigger', 0)}"
            elif selected:
                chosen_path = Path(selected)
                if chosen_path.is_file():
                    img_bgr = cv2.imread(str(chosen_path))
                    scan_source_id = f"sample:{chosen_path.name}:{st.session_state.get('scan_trigger', 0)}"
                    if img_bgr is None:
                        ui.decision_banner("bad", "Sample unreadable", f"Could not read {chosen_path.name}.")

    elif input_mode == "Upload image":
        st.caption("Hold the camera steady and frame the barcode horizontally so it fills most of the view.")
        up = st.file_uploader(
            "Drop a barcode image (PNG or JPG, max 5 MB)",
            type=["png", "jpg", "jpeg"],
        )
        if up is not None:
            raw_bytes = up.read()
            img_bgr, err = _decode_upload_bytes(raw_bytes)
            digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
            scan_source_id = f"upload:{up.name}:{digest}"
            if err:
                ui.decision_banner("bad", "Upload error", err)

    else:
        st.caption("Hold the camera steady and frame the barcode horizontally so it fills most of the view.")
        cam = st.camera_input("Capture barcode with webcam or phone camera", key="camera_capture")
        if cam is not None:
            raw_bytes = cam.read()
            img_bgr, err = _decode_upload_bytes(raw_bytes)
            digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
            scan_source_id = f"camera:{digest}"
            if err:
                ui.decision_banner("bad", "Camera image error", err)

    if img_bgr is not None:
        try:
            if input_mode == "Dataset sample":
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
            render_scan_result(scan_res, model_thr, attempt_label=attempt_label, roi_overlay=roi_overlay)
        except Exception as exc:
            ui.decision_banner("bad", "Processing error", f"Unable to process image: {exc}")
    else:
        ui.stage_stepper(_build_stage_stepper_items(None, model_thr))
        st.info("Select a sample in the grid above, upload an image, or capture a photo to run the pipeline.")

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

# ===========================================================================
# TAB 2: Manifest Database
# ===========================================================================
with tab_manifest:
    is_custom_manifest = st.session_state.get("custom_manifest_df") is not None
    badge_txt = "UPLOADED" if is_custom_manifest else "DEMO"
    ui.pills([(f"Active manifest: {badge_txt}", "info")])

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
                    ui.decision_banner("bad", "Manifest upload error", str(exc))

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

# ===========================================================================
# TAB 3: PIN-to-Lane Routing & Limitations
# ===========================================================================
with tab_routing:
    st.markdown("#### PIN-to-Lane Routing Table (DEMO)")
    st.caption("First 3 digits of a 6-digit Indian PIN code map to a regional sorting district and lane.")
    route_rows = [
        {"PIN Prefix": f"{prefix}xxx", "Lane": lane, "Hub": hub, "Region": zone}
        for prefix, (lane, hub, zone) in PIN_ROUTING_TABLE.items()
    ]
    st.dataframe(pd.DataFrame(route_rows), width="stretch", hide_index=True)

    st.markdown("#### Research Prototype & Limitations")
    ui.decision_banner(
        "warn",
        "Research prototype. EAN-13 only. Trained on synthetic damage. Not for production routing.",
        "Synthetic data · EAN-13 only · No rotation · Demo/uploaded in-memory database only.",
    )
