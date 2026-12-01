"""Streamlit AppTest for app.py: loads the app and checks it renders without exceptions.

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

        # Click three sample thumbnails (sample_03, sample_07 known failure, sample_12)
        for btn_key in ("sample_btn_2", "sample_btn_6", "sample_btn_11"):
            matching = [b for b in at.button if b.key == btn_key]
            self.assertTrue(matching, f"Missing button {btn_key}")
            matching[0].click().run()
            self.assertFalse(at.exception, f"App raised exception on {btn_key}: {at.exception}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
