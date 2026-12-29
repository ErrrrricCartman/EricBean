"""低清修复的合成回归测试，不需要用户图片。"""
from tests.common import _initialise
from tests.lowres import degrade
from tests.test_lowres import sample

import unittest

import numpy as np
from scipy import ndimage as ndi

from core.cells import delta_e
from core.grid import Grid, to_lab
from core.palette import load_palette
from core.pattern import Options, convert
from core.restoration import _axis, _contours, eligible, restore_colours


class Restoration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _initialise()

    def test_reflection_and_one_sided_accent(self):
        rng = np.random.default_rng(45)
        colours = np.array([[20, 20, 30], [245, 235, 225], [80, 120, 180], [170, 45, 72]])
        left = colours[rng.integers(0, 4, (24, 14))].astype(float)
        clean = np.concatenate([left, left[:, ::-1]], 1)
        image = clean.copy()
        blurred = ndi.convolve1d(clean, [.1, .24, .32, .24, .1], axis=1)
        image[6:14, 3:10] = blurred[6:14, 3:10]
        image[17, 6] = [55, 255, 2]
        fg = np.ones(image.shape[:2], bool)
        lab, target = to_lab(image.astype(np.uint8)), to_lab(clean.astype(np.uint8))
        before = lab.copy()
        self.assertEqual(_axis(lab, fg)[0], 27)
        fixed = restore_colours(lab, fg)
        correct = delta_e(lab, target) < 5
        self.assertGreater(((delta_e(fixed, target) < 5) & ~correct).sum(), 20)
        np.testing.assert_array_equal(fixed[correct], lab[correct])
        np.testing.assert_array_equal(fixed[17, 6], lab[17, 6])
        np.testing.assert_array_equal(before, lab)

    def test_stable_near_colours_and_background(self):
        image = np.full((30, 32, 3), [249, 223, 159], np.uint8)
        image[:, 16:] = [253, 228, 147]
        fg = np.ones(image.shape[:2], bool)
        fg[:3] = False
        image[:3] = np.random.default_rng(8).integers(0, 255, (3, 32, 3))
        lab = to_lab(image)
        np.testing.assert_array_equal(restore_colours(lab, fg), lab)
        self.assertFalse(eligible(fg, np.zeros_like(fg), 10.))
        self.assertFalse(eligible(fg, np.ones_like(fg), 40.))

    def test_mixed_line_and_isolated_saturated_colour(self):
        image = np.full((22, 24, 3), 200, np.uint8)
        image[:, 10:13] = 40
        image[9:12, 10:13] = np.arange(60, 78, 2).reshape(3, 3, 1)
        image[10, 12] = [10, 255, 5]
        lab = to_lab(image)
        fg = np.ones(image.shape[:2], bool)
        fixed = _contours(lab, fg)
        # 过渡色与稳定色的 RGB 距离在 46 内才归并，超出就保留。
        np.testing.assert_allclose(fixed[10, 10], lab[5, 11])
        np.testing.assert_array_equal(fixed[10, 11], lab[10, 11])
        np.testing.assert_array_equal(fixed[10, 12], lab[10, 12])

    def test_opt_in_and_clean_bypass(self):
        pal = load_palette()
        for kind in ('清晰', '局部涂抹'):
            image, _, info = degrade(sample(), kind, 31)
            grid = Grid(info['pitch_x'], info['pitch_y'], info['origin_x'], info['origin_y'])
            default = convert(image, grid, pal)
            trial = convert(image, grid, pal, Options(restore=True))
            self.assertFalse(default.restored)
            self.assertEqual(trial.restored, kind != '清晰')
            np.testing.assert_array_equal(default.background.background, trial.background.background)
            if kind == '清晰':
                np.testing.assert_array_equal(default.pattern.cells, trial.pattern.cells)
            else:
                self.assertEqual(trial.class_counts.sum(), (trial.pattern.cells >= 0).sum())


if __name__ == "__main__":
    unittest.main()
