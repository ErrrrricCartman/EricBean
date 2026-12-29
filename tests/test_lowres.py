"""低清网格专项回归。只生成随机图形，不依赖本地用户图片。"""
from tests.common import _initialise
from tests.lowres import degrade
from tests.generator import grid_error

import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from core.grid import Grid, _blurred_grid, _edge_energy, detect
from core.cells import _denoise_chroma, sample_cells, delta_e
from core.grid import to_lab


def sample():
    rng = np.random.default_rng(51)
    grid = rng.integers(0, 5, size=(30, 32))
    colours = np.array([[50, 54, 61], [252, 253, 247], [236, 159, 184], [200, 204, 231], [88, 71, 100]])
    y, x = np.ogrid[-15:15, -16:16]
    return np.dstack([colours[grid], (x*x + y*y < 200) * 255]).astype(np.uint8)


class LowResolution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _initialise()

    def test_energy_crosses_strips(self):
        image = np.random.default_rng(5).integers(0, 256, (539, 188, 3), dtype=np.uint8)
        for axis in (0, 1):
            for step in (2, 3):
                data = image.swapaxes(0, axis).astype(float)
                energy = np.square(data[step:] - data[:-step]).sum((1, 2))
                np.testing.assert_allclose(_edge_energy(image, axis, step), energy / energy.sum(), rtol=2e-6)

    def test_recovery_and_roi(self):
        rgba = sample()
        image, _, info = degrade(rgba, "局部涂抹", 31)
        alias = Grid(4.71, 4.71, 0, 0, .1, .9)
        recovered = _blurred_grid(image, alias)
        self.assertLess(grid_error(SimpleNamespace(**info), recovered), .15)
        for roi in (None, (13, 15, image.shape[1] - 5, image.shape[0] - 10)):
            result = detect(image, roi)
            self.assertLess(grid_error(SimpleNamespace(**info), result.best), .15)

    def test_real_fine_detail(self):
        # 主要是大色块，但含少量浅色单格。不能只因检测到更强的周期就合并。
        for pitch in (4., 16/3, 8.):
            for multiple in (2, 3):
                base = np.repeat(np.repeat(sample(), multiple, axis=0), multiple, axis=1)
                base[10::6, 13::7] = [178, 195, 220, 255]
                x = np.floor((np.arange(round(pitch * base.shape[1])) + .5) / pitch).astype(int)
                y = np.floor((np.arange(round(pitch * base.shape[0])) + .5) / pitch).astype(int)
                rgb = base[y[:, None], x, :3]
                for sigma in (.25, .34, .4):
                    image = cv2.GaussianBlur(rgb, (0, 0), sigma * pitch)
                    with self.subTest(pitch=pitch, multiple=multiple, sigma=sigma):
                        self.assertIsNone(_blurred_grid(image, Grid(pitch, pitch, 0, 0, .2, .9)))

    def test_clean_or_unstructured(self):
        for rgb in (np.zeros((240, 488, 3), np.uint8), degrade(sample(), "清晰", 1)[0]):
            self.assertIsNone(_blurred_grid(rgb, Grid(4., 4., 0., 0., .15, .9)))

    def test_chroma_preserves_lightness_and_rare_colour(self):
        lab = np.random.default_rng(27).normal((76, -5, 11), (1, 2, 2), (30, 24, 3)).astype(np.float32)
        lab[1, 1] = [75, 50, 48]
        corrected = _denoise_chroma(lab)
        np.testing.assert_array_equal(lab[:, :, 0], corrected[:, :, 0])
        np.testing.assert_array_equal(lab[1, 1], corrected[1, 1])
        self.assertLess(corrected[2:, :, 1:].std((0, 1)).mean(), lab[2:, :, 1:].std((0, 1)).mean())

    def test_broad_blur_colour(self):
        rgba = sample()
        image, _, info = degrade(rgba, "强模糊", 10)
        grid = Grid(info["pitch_x"], info["pitch_y"], info["origin_x"], info["origin_y"])
        cells = sample_cells(image, grid)
        r, c = -cells.first_row, -cells.first_col
        actual = cells.lab[r:r+len(rgba), c:c+rgba.shape[1]]
        errors = delta_e(actual, to_lab(rgba[:, :, :3]))[rgba[:, :, 3] > 0]
        self.assertGreater((errors < 5).mean(), .90)


if __name__ == "__main__":
    unittest.main()
