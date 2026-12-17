"""Smoke tests: python -m unittest discover -s tests"""
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import copperplate_engraving as ce  # noqa: E402


def synthetic_portrait(h=480, w=360):
    img = np.full((h, w, 3), 150, np.uint8)
    cv2.ellipse(img, (w // 2, int(h * 0.38)), (int(w * 0.22), int(h * 0.20)), 0, 0, 360, (200, 190, 185), -1)
    cv2.ellipse(img, (w // 2, h), (int(w * 0.42), int(h * 0.35)), 0, 0, 360, (40, 40, 45), -1)
    cv2.circle(img, (int(w * 0.43), int(h * 0.36)), 6, (20, 20, 20), -1)
    cv2.circle(img, (int(w * 0.57), int(h * 0.36)), 6, (20, 20, 20), -1)
    return img


class CopperplateSmokeTest(unittest.TestCase):
    def setUp(self):
        self.params = ce.EngravingParams(work_dim=400)
        self.img = synthetic_portrait()

    def test_output_shape_and_range(self):
        out = ce.engrave_portrait(self.img, self.params)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(max(out.shape), 400)
        self.assertEqual(out.ndim, 2)
        # Corners sit outside the oval vignette: pure paper white.
        self.assertEqual(int(out[0, 0]), 255)
        # There is real ink in the frame.
        self.assertLess(out.mean(), 245)

    def test_deterministic(self):
        a = ce.engrave_portrait(self.img, self.params)
        b = ce.engrave_portrait(self.img, self.params)
        self.assertTrue(np.array_equal(a, b))

    def test_cli_reports_nonfinite_setting_without_overwriting_a_print(self):
        with TemporaryDirectory() as directory:
            photo = Path(directory) / "input.png"
            output = Path(directory) / "print.png"
            self.assertTrue(cv2.imwrite(str(photo), self.img))
            output.write_bytes(b"existing print")
            error = StringIO()
            with redirect_stderr(error):
                code = ce.main([str(photo), str(output), "--detail", "nan", "-q"])
            self.assertEqual(code, 1)
            self.assertIn("detail must be finite", error.getvalue())
            self.assertEqual(output.read_bytes(), b"existing print")

    def test_grayscale_input(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        out = ce.engrave_portrait(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), self.params)
        self.assertEqual(max(out.shape), 400)

    def test_mask_range(self):
        fg = ce.estimate_foreground_mask(self.img)
        self.assertEqual(fg.shape, self.img.shape[:2])
        self.assertGreaterEqual(fg.min(), 0.0)
        self.assertLessEqual(fg.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
