"""Streamlit AppTest for app.py: loads the app, scans samples, and verifies routing UI.

Run from repo root:
    python3 -m unittest discover -s tests
"""
import os
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "models" / "frozen" / "unet_v2_final.pt"


class TestAppStreamlit(unittest.TestCase):
    """Real Streamlit AppTest loading app.py and scanning samples."""

    def test_app_renders_and_scans_without_exceptions(self):
        ckpt = pathlib.Path(os.environ.get("MODEL_PATH", str(DEFAULT_CKPT)))
        if not ckpt.is_file() and not os.environ.get("MODEL_URL"):
            self.skipTest(f"Frozen weights missing at {ckpt} and MODEL_URL not set.")

        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"App raised exception on initial load: {at.exception}")
        self.assertTrue(len(at.markdown) > 0)

        # 1. Auto-routed sample (#03): shows ui.decision_banner, ui.pills, ui.stage_stepper, and routing cards
        btn_03 = [b for b in at.button if b.key == "sample_btn_2"]
        self.assertTrue(btn_03, "Missing button sample_btn_2")
        btn_03[0].click().run()
        self.assertFalse(at.exception, f"App raised exception on sample_btn_2: {at.exception}")
        md_03 = "\n".join(m.value for m in at.markdown)
        self.assertIn("AUTO-ROUTE", md_03)
        self.assertIn("Routing & Shipment Details (DEMO)", md_03)
        self.assertIn("Destination PIN", md_03)
        self.assertIn("Sorting Lane", md_03)
        self.assertIn("Check digit valid", md_03)

        # 2. Manual-review sample (#07 known failure): shows unverified candidate, NO routing details
        btn_07 = [b for b in at.button if b.key == "sample_btn_6"]
        self.assertTrue(btn_07, "Missing button sample_btn_6")
        btn_07[0].click().run()
        self.assertFalse(at.exception, f"App raised exception on sample_btn_6: {at.exception}")
        md_07 = "\n".join(m.value for m in at.markdown)
        self.assertIn("MANUAL REVIEW", md_07)
        self.assertIn("unverified", md_07)
        self.assertNotIn("Routing & Shipment Details (DEMO)", md_07)
        self.assertNotIn("Destination PIN", md_07)

        # 3. Unreadable manual-review sample (#12): NO routing details
        btn_12 = [b for b in at.button if b.key == "sample_btn_11"]
        self.assertTrue(btn_12, "Missing button sample_btn_11")
        btn_12[0].click().run()
        self.assertFalse(at.exception, f"App raised exception on sample_btn_11: {at.exception}")
        md_12 = "\n".join(m.value for m in at.markdown)
        self.assertIn("MANUAL REVIEW", md_12)
        self.assertNotIn("Routing & Shipment Details (DEMO)", md_12)

        # 4. Anti-hallucination test button
        ah_btn = [b for b in at.button if b.key == "anti_hallucination_btn"]
        self.assertTrue(ah_btn, "Missing anti_hallucination_btn")
        ah_btn[0].click().run()
        self.assertFalse(at.exception, f"App raised exception on anti_hallucination_btn: {at.exception}")
        md_ah = "\n".join(m.value for m in at.markdown)
        self.assertIn("MANUAL REVIEW", md_ah)
        self.assertIn("Not in manifest", md_ah)

        # 5. Scan log populated (4 scans) and clears cleanly
        self.assertEqual(len(at.session_state["scan_log"]), 4)
        clear_btn = [b for b in at.button if b.key == "clear_scan_log"]
        self.assertTrue(clear_btn, "Missing clear_scan_log button")
        clear_btn[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["scan_log"]), 0)

        # 6. Switch to Camera mode and verify it renders without exceptions
        radios = [r for r in at.radio if r.key == "input_mode"]
        self.assertTrue(radios, "Missing input_mode radio")
        radios[0].set_value("Camera").run()
        self.assertFalse(at.exception, f"App raised exception on Camera mode: {at.exception}")
        captions = "\n".join(c.value for c in at.caption)
        self.assertIn("Direct ZXing", captions)
        self.assertIn("U-Net", captions)

    def test_excel_manifest_normalization_and_lookup(self):
        import io
        import pandas as pd
        from app import build_manifest_db_from_df, normalize_manifest_df
        from generate_barcodes import render_ean13
        from pipeline import run_pipeline

        df_raw = pd.DataFrame([
            {
                "barcode": 8901234567890,
                "pin": 560001,
                "city": "Bengaluru",
                "hub": "Bengaluru Sorting Hub",
                "pickup": "Zone A, Aisle 2, Bay 9",
                "custom_notes": "Handle with care",
            }
        ])
        buf = io.BytesIO()
        df_raw.to_excel(buf, index=False)
        buf.seek(0)
        df_loaded = pd.read_excel(buf)
        norm = normalize_manifest_df(df_loaded)
        conn = build_manifest_db_from_df(norm)

        img = render_ean13("890123456789", size=(384, 128))
        res = run_pipeline(img, model=None, device="cpu", db_manifest=conn)
        self.assertEqual(res["status"], "accepted")
        self.assertTrue(res["db_verified"])
        self.assertEqual(res["shipment"]["custom_notes"], "Handle with care")
        self.assertEqual(res["shipment"]["pickup_location"], "Zone A, Aisle 2, Bay 9")


if __name__ == "__main__":
    unittest.main(verbosity=2)
