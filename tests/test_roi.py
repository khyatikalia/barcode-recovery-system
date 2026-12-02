"""Unit tests for roi.py barcode region detector, deskewing, and 3:1 padding."""
import pathlib
import sys
import unittest

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generate_barcodes import render_ean13
from roi import TARGET_H, TARGET_W, draw_roi_box, find_barcode_roi, is_tight_barcode, pad_to_3x1


class TestBarcodeROI(unittest.TestCase):
    def test_tight_barcode_is_skipped(self):
        tight = np.full((128, 384, 3), 255, dtype=np.uint8)
        self.assertTrue(is_tight_barcode(tight))
        crop, box, found = find_barcode_roi(tight)
        self.assertFalse(found)
        self.assertEqual(box, (0, 0, 384, 128))
        self.assertEqual(crop.shape, tight.shape)

    def test_pad_to_3x1_preserves_aspect_with_white_padding(self):
        sq = np.zeros((100, 100, 3), dtype=np.uint8)
        padded = pad_to_3x1(sq, TARGET_W, TARGET_H)
        self.assertEqual(padded.shape, (TARGET_H, TARGET_W, 3))
        # Left & right margins must be white (255)
        self.assertTrue((padded[:, :10] == 255).all())
        self.assertTrue((padded[:, -10:] == 255).all())
        # Center must contain the black square
        self.assertTrue((padded[10:-10, 140:240] == 0).all())

    def test_find_barcode_roi_locates_and_deskews_in_large_photo(self):
        barcode = render_ean13("123456789011", size=(384, 128))
        barcode_bgr = cv2.cvtColor(barcode, cv2.COLOR_GRAY2BGR)
        # Rotate 5 degrees and place on 1280x720 textured grey canvas
        M = cv2.getRotationMatrix2D((192, 64), 5.0, 1.0)
        rot = cv2.warpAffine(barcode_bgr, M, (384, 128), borderValue=(200, 200, 200))
        canvas = np.full((720, 1280, 3), 200, dtype=np.uint8)
        canvas[280:408, 450:834] = rot

        crop, box, found = find_barcode_roi(canvas)
        self.assertTrue(found)
        self.assertIsNotNone(box)
        self.assertEqual(crop.shape, (TARGET_H, TARGET_W, 3))

        vis = draw_roi_box(canvas, box)
        self.assertEqual(vis.shape, canvas.shape)

    def test_blank_image_returns_not_found(self):
        blank = np.full((720, 1280, 3), 240, dtype=np.uint8)
        crop, box, found = find_barcode_roi(blank)
        self.assertFalse(found)
        self.assertIsNone(box)


if __name__ == "__main__":
    unittest.main(verbosity=2)
