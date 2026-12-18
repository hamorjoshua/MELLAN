"""Numerical regressions for tonal fidelity, edges and print resolution."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engraving_core as core
from copperplate_engraving import EngravingParams as Params, engrave_portrait as render, screen_widths


class EngravingQuality(unittest.TestCase):
    def setUp(self):
        row = np.linspace(0, 255, 512).astype(np.uint8)
        self.ramp = np.tile(row, (239, 1))
        self.params = Params(work_dim=512, isolate=False, vignette=False)

    def test_coverage_conserves_hairlines_and_white_gaps(self):
        wave = np.linspace(0, 1, 10001, dtype=np.float32)
        for aa in (0.1, 0.25, 0.5):
            for width in (0, 0.02, 0.2, 0.5, 0.98, 1):
                stripe = core.coverage(wave, width, aa)
                self.assertAlmostEqual(float(stripe.mean()), width, places=4)
                if width in (0, 1):
                    self.assertTrue(np.all(stripe == width))

    def test_tones_progress_through_the_hatch_transitions(self):
        result = render(self.ramp, self.params)
        levels = result.reshape(len(result), 16, -1).mean(axis=(0, 2))
        self.assertTrue((np.diff(levels) > -2).all(), levels)
        self.assertGreater(levels[-1] - levels[0], 180)

    def test_laser_print_keeps_the_tone_of_the_normal_print(self):
        normal = render(self.ramp, self.params)
        ink = render(self.ramp, self.params, laser=core.Laser(long_edge=2, dpi=600))
        self.assertEqual(ink.dtype, bool)
        self.assertEqual(ink.shape, (560, 1200))
        self.assertAlmostEqual(ink.mean(), 1 - normal.mean() / 255, delta=0.03)
        lighter, darker = (render(self.ramp, self.params, laser=core.Laser.toned(2, tone)).mean()
                           for tone in ("lighter", "darker"))
        self.assertLess(lighter + 0.01, ink.mean())
        self.assertLess(ink.mean() + 0.01, darker)
        with self.assertRaisesRegex(ValueError, "raster"):
            render(self.ramp, self.params, vector=True, laser=core.Laser())

    def test_print_recomputes_strokes_at_the_same_design_size(self):
        normal = render(self.ramp, self.params)
        large = render(self.ramp, replace(self.params, print_scale=2))
        self.assertEqual(large.shape, (478, 1024))
        self.assertEqual(large.dtype, np.uint8)
        reduced = cv2.resize(large, normal.shape[::-1], interpolation=cv2.INTER_AREA)
        self.assertLess(cv2.absdiff(normal, reduced).mean(), 5)
        enlarged = cv2.resize(normal, large.shape[::-1], interpolation=cv2.INTER_LINEAR)
        self.assertGreater(cv2.absdiff(enlarged, large).mean(), 4)
        self.assertTrue(np.array_equal(large, render(self.ramp, replace(self.params, print_scale=2))))

    def test_bands_have_no_seams(self):
        shape = (139, 113)
        rng = np.random.default_rng(7)
        field = rng.random(shape, dtype=np.float32)

        def paint(band):
            return band.screen(17, 6.5, band.sample(field), 0.37)

        for scale in (1, 2):
            complete = paint(core.Band(shape, 0, shape[0] * scale, scale))
            expected = (255 * complete + 0.5).astype(np.uint8)
            np.testing.assert_array_equal(core.print_bands(shape, scale, paint), expected)

    def test_low_contrast_recovery_and_opt_out(self):
        gray = 110 + self.ramp // 4
        balanced = render(gray, self.params)
        original = render(gray, replace(self.params, auto_exposure=False))
        def contrast(print_):
            return print_[:, -60:].mean() - print_[:, :60].mean()
        self.assertGreater(contrast(balanced), contrast(original) + 60)
        flat = np.full_like(gray, 110)
        np.testing.assert_array_equal(core.balance_exposure(flat, np.ones_like(flat)), flat)

    def test_alpha_cutout_keeps_holes_and_ignores_hidden_rgb(self):
        cutout = np.full((80, 120, 4), 210, np.uint8)
        cutout[:, :, 3] = 0
        cutout[5:70, 5:80, 3] = 255
        cutout[20:55, 30:60, 3] = 0
        cutout[12, 12, 3] = 128
        photo = core.prepare_photo(cutout, 120, True)
        self.assertEqual(photo.fg[25, 40], 0)
        self.assertAlmostEqual(float(photo.fg[12, 12]), 128 / 255, places=5)
        params = replace(self.params, isolate=True)
        expected = render(cutout, params)
        cutout[cutout[:, :, 3] == 0, :3] = 0
        np.testing.assert_array_equal(render(cutout, params), expected)

    def test_top_crop_keeps_hair(self):
        img = np.full((360, 280, 3), 210, np.uint8)
        cv2.ellipse(img, (140, 80), (87, 135), 0, 0, 360, (42, 42, 42), -1)
        fg = core.estimate_foreground_mask(img)
        self.assertGreater(fg[1, 140], 0.9)
        self.assertLess(fg[1, 12], 0.1)

    def test_failed_segmentation_preserves_full_photo(self):
        tiny = np.full((6, 12, 3), 113, np.uint8)
        self.assertTrue(np.all(core.estimate_foreground_mask(tiny) == 1))

    def test_invalid_settings_are_rejected(self):
        for settings in (dict(line_period=0), dict(print_scale=3), dict(work_dim=0),
                         dict(primary_angle=float("inf")), dict(detail=float("nan")),
                         dict(detail=3), dict(technique="spiral", line_period=0.5)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                render(self.ramp, replace(self.params, **settings))

    def test_cross_hatching_redistributes_ink_without_tonal_reversals(self):
        darkness = np.linspace(0, 0.9, 1000)
        for gate, deep in [(0.2, 0.4), (0.56, 0.76), (0.85, 0.9)]:
            main, cross, third = screen_widths(darkness, gate, deep)
            ink = 1 - (1 - main) * (1 - cross) * (1 - third)
            self.assertTrue(np.all(np.diff(ink) >= -1e-6))
            self.assertTrue(np.all(cross[darkness <= gate] == 0))
            self.assertTrue(np.all(third[darkness <= deep] == 0))

    def test_zero_ruling_is_unmarked_paper(self):
        photo = np.zeros((128, 128, 4), np.uint8)
        photo[20:100, 20:100, 3] = 255
        blank = render(photo, replace(self.params, isolate=True, bg_density=0))
        self.assertTrue(np.all(blank[:, :50] == 255))
        self.assertLess(blank[175:300, 175:300].mean(), 55)

    def test_vignette_moves_with_subject_and_stays_on_paper(self):
        cutout = np.zeros((200, 200, 4), np.uint8)
        cutout[:, 106:156, 3] = 255
        params = replace(self.params, work_dim=200, isolate=True, vignette=True, bg_density=1)
        print_ = render(cutout, params)
        # With a right-heavy subject, the horizontal oval extends from 22 to 198.
        self.assertEqual(print_[100, 18], 255)
        self.assertEqual(print_[100, 194], 0)
        self.assertEqual(print_[100, 199], 255)

    def test_spiral_is_a_single_outline_at_both_sizes(self):
        from xml.etree import ElementTree
        p = replace(self.params, technique="spiral", vignette=True)
        svg = render(self.ramp, p, vector=True)
        path = ElementTree.fromstring(svg).find("{*}path").get("d")
        self.assertEqual((path.count("M"), path.count("Z")), (1, 1))
        self.assertEqual(svg, render(self.ramp, replace(p, print_scale=2, paper=True), vector=True))
        small = render(self.ramp, p)
        large = render(self.ramp, replace(p, print_scale=2))
        self.assertLess(cv2.absdiff(small, cv2.resize(large, small.shape[::-1],
                                                       interpolation=cv2.INTER_AREA)).mean(), 5)
        self.assertGreater(small[:, -150:].mean(), small[:, :150].mean()+40)
        with self.assertRaises(ValueError):
            render(self.ramp, p, regions={"hair": core.Region(self.ramp, 15, 0.65)})

    def test_spiral_keeps_the_curve_continuous_between_sample_batches(self):
        p = replace(self.params, technique="spiral", guided=False)
        with patch("copperplate_engraving.build_warp", side_effect=AssertionError("unused warp")):
            expected_raster = render(self.ramp, p)
            expected_svg = render(self.ramp, p, vector=True)
            # One turn per batch exercises every seam, including both end caps.
            with patch("copperplate_engraving._SPIRAL_BATCH_SAMPLES", 1):
                np.testing.assert_array_equal(render(self.ramp, p), expected_raster)
                self.assertEqual(render(self.ramp, p, vector=True), expected_svg)

    def test_techniques_preserve_distinct_stroke_patterns(self):
        results = [render(self.ramp, replace(self.params, technique=t)) for t in
                   ("classic", "banknote", "etching", "mellan", "spiral")]
        for i, result in enumerate(results):
            for other in results[:i]:
                self.assertGreater(cv2.absdiff(result, other).mean(), 0.2)
        with self.assertRaises(ValueError):
            render(self.ramp, replace(self.params, technique="unknown"))
