# EAN-13 Barcode Recovery & Automated Courier Sorting

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://barcode-recovery-system-f.streamlit.app)
[![Weights Release](https://img.shields.io/badge/Model%20Weights-GitHub%20Release%20v1.0-2563EB?logo=github)](https://github.com/khyatikalia/barcode-recovery-system/releases/tag/v1.0)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

An end-to-end computer vision and deep learning system that reconstructs damaged, smudged, blurred, and partially torn **EAN-13** shipping barcodes using a **5-stage U-Net** (`5.14M` parameters) and routes parcels only after every read passes a **5-layer anti-hallucination guard chain**.

> **Core design principle:** *The neural network proposes; independent guards decide.*  
> Image restoration networks can hallucinate clean-looking bars that decode to a valid check digit but the **wrong** shipment ID. Every recovered value is verified against the original damaged pixels and the active shipment manifest before auto-routing; anything unverified goes to manual review with a plain-language reason.

---

## Live Demo

- **Web App:** [https://barcode-recovery-system-f.streamlit.app](https://barcode-recovery-system-f.streamlit.app)
- **Frozen Weights (`v1.0`):** [`unet_v2_final.pt`](https://github.com/khyatikalia/barcode-recovery-system/releases/tag/v1.0) (`20.6 MB`, SHA-256 verified at startup)

| Home & 12-Sample Grid | U-Net Auto-Route (`#03`) |
| :---: | :---: |
| ![Home Page](docs/screenshots/fig_01_home_page.png) | ![Auto-Route Sample 03](docs/screenshots/fig_04_auto_route_sample03.png) |
| **Manifest Guard Block (`#07` Known Failure)** | **Excel / CSV Manifest Database** |
| ![Known Failure Sample 07](docs/screenshots/fig_06_known_failure_sample07.png) | ![Manifest Database](docs/screenshots/fig_02_tab_manifest.png) |

---

## Key Results (Verified)

### 1. Held-Out Test Set (`750` unseen damaged barcodes)
Evaluated with [`evaluate.py`](evaluate.py) on `data/test/damaged` using `models/frozen/unet_v2_final.pt` (`min_consistency = 0.600762`, `db_manifest=None`):

| Pipeline Stage | Correct Auto-Accepted | Rate | Notes |
| :--- | :---: | :---: | :--- |
| Plain ZXing (baseline) | `163 / 750` | `21.7%` | Fails on heavy blur, smudges, missing bars, tears |
| + OpenCV Enhancement (`CLAHE` + unsharp) | `185 / 750` | `24.7%` | +3.0 pp over baseline |
| **+ U-Net Recovery + Safety Guards (Final)** | **`460 / 750`** | **`61.3%`** | **`98.9%` precision (`460 / 465`), `50.4 ms` mean latency** |

- **U-Net path safety:** `0 / 275` wrong auto-accepts (`3 / 3` U-Net wrong candidates blocked by the consistency guard).
- **Manual review:** `285 / 750` (`38.0%`) held safely (`50` unreadable/disagreement + `235` blocked by consistency guard).
- **Classical path finding:** All `5 / 750` (`0.7%`) wrong auto-accepts came from direct/enhanced ZXing reads (where the consistency guard is not yet applied — documented as expected-failure tests `TC10`/`TC11` in [`tests/test_guard_coverage.py`](tests/test_guard_coverage.py)).

### 2. Generalization & Adversarial Guard Studies
- **Overfitting check ([`results/overfit_check.csv`](results/overfit_check.csv)):** On ZXing-failed images at `min_consistency = 0.600762`, U-Net decode rate was `93.0%` (`304 / 327`) on validation vs `92.4%` (`1,348 / 1,459`) on the fresh disjoint `val2` set.
- **20,000-barcode direct/enhanced & adversarial DB study ([`results/db_guard_adversarial_summary.json`](results/db_guard_adversarial_summary.json), earlier `models/unet.pt`):** `28 / 5,216` (`0.54%`) direct/enhanced wrong reads reduced to **`0 / 2,608` (`0.0%`)** real wrong accepts across random, neighbour, sequential, dense-valid-neighbour, and 10%-missing manifests.

---

## How the Pipeline Works

```mermaid
flowchart LR
    A[Photo / Upload / Sample] --> B[ROI Crop & Deskew<br/>roi.py]
    B --> C[Direct ZXing]
    C -->|Miss| D[OpenCV Denoise<br/>+ CLAHE + Unsharp]
    D -->|Miss| E[5-Stage U-Net<br/>384x128]
    C -->|Hit| F[G2: Check Digit]
    D -->|Hit| F
    E --> G[G1: Raw vs Otsu<br/>Agreement]
    G --> F
    F --> H[G3: Consistency Score<br/>>= 0.6008 vs Input]
    H --> I[G4: SQLite Manifest<br/>+ G5: PIN Routing]
    I -->|Pass| J[AUTO-ROUTE]
    G & F & H & I -->|Fail| K[MANUAL REVIEW]
```

1. **ROI Detector ([`roi.py`](roi.py)):** For camera/uploaded photos, locates horizontal barcode edges via Scharr gradients + Otsu + wide morphological closing, deskews tilts (`<= 20 deg`), crops with 10% margin, and white-pads to `384x128` without aspect distortion (falls back once to full frame on no-decode).
2. **Reading Cascade ([`pipeline.py`](pipeline.py)):** Tries plain ZXing -> OpenCV `fastNlMeansDenoising` + `CLAHE` + unsharp mask -> 5-stage U-Net (`model.py`, `5,140,001` params, trained with bar-focused L1 loss).
3. **5 Safety Guards:**
   - **G1 (Binarization Agreement):** Raw and Otsu-binarized U-Net outputs must decode to the same value.
   - **G2 (GS1 Check Digit):** 13 digits passing modulo-10 EAN-13 validation.
   - **G3 (Input Consistency):** Pearson correlation (`>= 0.6008`) between the candidate's ideal 95-module bar pattern and the **original damaged input**.
   - **G4 (Manifest Lookup):** `awb` must exist in the in-memory SQLite `shipments` table (built-in DEMO or uploaded `.xlsx`/`.csv`).
   - **G5 (PIN-to-Lane Routing):** 6-digit `consignee_pin` must match one of 12 Indian sorting district prefixes.

---

## Repository Structure

```
barcode_recovery/
├── app.py                             # 3-tab Streamlit web app (Live Scanner, Manifest DB, PIN Routing)
├── ui_theme.py                        # Custom Streamlit CSS & component helpers
├── roi.py                             # Camera/upload barcode ROI detector, deskewer & 3:1 padder
├── pipeline.py                        # Core cascade: ZXing -> OpenCV -> U-Net -> G1-G5 guards
├── model.py                           # 5-stage U-Net architecture (5.14M params)
├── damage.py                          # 12 synthetic damage ops (physical, optics, sensor, tear)
├── generate_barcodes.py               # Clean 384x128 EAN-13 generator
├── prepare_dataset.py                 # Barcode-grouped train/test split & damaged dataset builder
├── train.py                           # Seeded training + validation threshold calibration
├── evaluate.py / evaluate_guard.py    # Held-out test evaluation & Wilson CI guard ablation
├── eval/                              # Reproducible evaluation harness (leakage, manifests, overfit)
├── tests/                             # 19 unit & AppTest integration tests
├── results/                           # Tracked CSV/JSON metrics, freeze.json & PROVENANCE.md
├── demo_samples/                      # 12 damaged EAN-13 sample PNGs for instant UI testing
├── demo_manifest.csv                  # Ready-to-upload sample manifest with custom columns
├── models/frozen/                     # Tracked training history & split manifest (weights in Release)
├── .streamlit/config.toml             # Light indigo/purple UI theme
├── requirements.txt                   # App & Cloud deployment dependencies
└── requirements-deploy.txt            # Pinned CPU-only deployment requirements
```

---

## Quickstart (Local)

```bash
# 1. Clone and install
git clone https://github.com/khyatikalia/barcode-recovery-system.git
cd barcode-recovery-system
pip install -r requirements.txt

# 2. Download frozen weights from Release v1.0 (or set MODEL_URL env var)
mkdir -p models/frozen
curl -L -o models/frozen/unet_v2_final.pt \
  https://github.com/khyatikalia/barcode-recovery-system/releases/download/v1.0/unet_v2_final.pt

# 3. Run the Streamlit app
python3 -m streamlit run app.py
```

### Run Tests & Verification

```bash
# Unit & Streamlit AppTest suite (19 tests: 17 pass, 2 expected failures documenting G3 gap)
python3 -m unittest discover -s tests -v

# End-to-end CPU training/checkpoint sanity check
python3 sanity_check.py

# Held-out test set evaluation (requires data/test/damaged)
python3 evaluate.py --data data --model models/frozen/unet_v2_final.pt
```

### Deploy on Streamlit Community Cloud

1. Connect `khyatikalia/barcode-recovery-system` (`main` -> `app.py`) on [share.streamlit.io](https://share.streamlit.io/) with **Python 3.11**.
2. Add to **App Settings -> Secrets**:
   ```toml
   MODEL_URL = "https://github.com/khyatikalia/barcode-recovery-system/releases/download/v1.0/unet_v2_final.pt"
   ```
   `app.py` downloads the checkpoint automatically on startup and verifies its SHA-256 (`306f77683fe4502ba60cf452821c282e2d4075939e48c0b59f3ba99b16f356f7`) against [`results/freeze.json`](results/freeze.json).

---

## Known Limitations

- **Synthetic data only:** Trained and evaluated on synthetically degraded `384x128` barcodes (`damage.py`), not real warehouse camera photos.
- **EAN-13 only:** Other symbologies (Code 128, QR, UPC-A) are not decoded.
- **Direct/enhanced guard gap:** `consistency_score()` currently runs only on U-Net outputs (`TC10`/`TC11` track extending it to classical reads).
- **Recall vs. safety trade-off:** The strict `0.6008` consistency threshold blocks all `3/3` wrong U-Net candidates on test, while routing `45.8%` (`232/507`) of correct U-Net reads to manual review.
