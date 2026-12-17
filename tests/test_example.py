"""Regression test on the reference portrait in examples/obama.jpg.

Run with: python -m unittest discover -s tests
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import copperplate_engraving as ce  # noqa: E402

EXAMPLE = os.path.join(ROOT, "examples", "obama.jpg")


class ReferencePortraitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = ce.resize_to_work_dim(ce.load_bgr(EXAMPLE), 800)
        cls.fg = ce.estimate_foreground_mask(cls.img)

    def at(self, fx, fy):
        h, w = self.fg.shape
        return float(self.fg[int(fy * h), int(fx * w)])

    def test_backdrop_is_background(self):
        # Plain grey studio backdrop: top corners and beside the head.
        for fx, fy in [(0.03, 0.03), (0.97, 0.03), (0.06, 0.35), (0.94, 0.35), (0.05, 0.60)]:
            self.assertLess(self.at(fx, fy), 0.2, f"backdrop at ({fx}, {fy})")

    def test_face_shirt_and_suit_are_foreground(self):
        # Face, shirt collar, tie and the dark suit that runs off the frame
        # edges (the regression this example guards against).
        for fx, fy in [(0.50, 0.40), (0.50, 0.70), (0.40, 0.88),
                       (0.05, 0.92), (0.95, 0.92), (0.15, 0.98), (0.85, 0.98)]:
            self.assertGreater(self.at(fx, fy), 0.8, f"figure at ({fx}, {fy})")

    def test_render(self):
        out = ce.engrave_portrait(self.img, ce.EngravingParams(work_dim=800))
        h, w = out.shape
        self.assertEqual(max(h, w), 800)
        self.assertEqual(int(out[0, 0]), 255)            # outside the oval
        ys, xs = np.mgrid[0:h, 0:w]
        inside = ((xs - w / 2) / (0.44 * w)) ** 2 + ((ys - h / 2) / (0.47 * h)) ** 2 < 0.9
        coverage = 1.0 - out[inside].mean() / 255.0
        self.assertGreater(coverage, 0.15)                # real engraving ink
        self.assertLess(coverage, 0.70)                   # not crushed to black


if __name__ == "__main__":
    unittest.main()
