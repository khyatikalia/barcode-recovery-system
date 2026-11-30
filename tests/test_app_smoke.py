"""AppTest: load app.py, scan three demo samples, verify decision renders without exceptions.

Run from repo root:
    python3 -m unittest discover -s tests
"""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEMO_SAMPLES_DIR = ROOT / "demo_samples"


class TestAppLoadAndScan(unittest.TestCase):
    """Basic smoke-test: import app-level helpers and scan sample images through the pipeline."""

    def _run_pipeline_on_sample(self, img_path: pathlib.Path):
        import cv2
        from pipeline import load_model, run_pipeline, DEFAULT_MIN_SCORE
        import hashlib, json

        freeze_path = ROOT / "results" / "freeze.json"
        ckpt_path = ROOT / "models" / "frozen" / "unet_v2_final.pt"

        if not ckpt_path.is_file():
            self.skipTest(f"Checkpoint not found: {ckpt_path}")
        if not freeze_path.is_file():
            self.skipTest(f"freeze.json not found: {freeze_path}")

        with open(freeze_path) as fh:
            freeze = json.load(fh)
        expected_sha = freeze["sha256"]
        actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        self.assertEqual(actual_sha, expected_sha, "Checkpoint SHA-256 mismatch")

        model = load_model(str(ckpt_path), device="cpu")
        img = cv2.imread(str(img_path))
        self.assertIsNotNone(img, f"Could not load image: {img_path}")
        result = run_pipeline(img, model=model, device="cpu", db_manifest=None)

        # Required fields in result
        self.assertIn("status", result)
        self.assertIn(result["status"], ("accepted", "manual_review"))
        self.assertIn("reason", result)
        # Decision must be non-empty string
        self.assertIsInstance(result["reason"], str)
        return result

    def test_sample_01(self):
        samples = sorted(DEMO_SAMPLES_DIR.glob("sample_01_*.png"))
        if not samples:
            self.skipTest("No sample_01 found in demo_samples/")
        res = self._run_pipeline_on_sample(samples[0])
        self.assertIn(res["status"], ("accepted", "manual_review"))

    def test_sample_02(self):
        samples = sorted(DEMO_SAMPLES_DIR.glob("sample_02_*.png"))
        if not samples:
            self.skipTest("No sample_02 found in demo_samples/")
        res = self._run_pipeline_on_sample(samples[0])
        self.assertIn(res["status"], ("accepted", "manual_review"))

    def test_sample_03(self):
        samples = sorted(DEMO_SAMPLES_DIR.glob("sample_03_*.png"))
        if not samples:
            self.skipTest("No sample_03 found in demo_samples/")
        res = self._run_pipeline_on_sample(samples[0])
        self.assertIn(res["status"], ("accepted", "manual_review"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
