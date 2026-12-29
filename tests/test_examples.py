"""用仓库自带的示例核对图纸、用量清单和工程存档。"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from core import chart
from core.cells import flatten_alpha
from core.export import load_project, read_image, save_all
from core.grid import detect
from core.palette import load_palette
from core.pattern import convert

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
USAGE = {"A8": 104, "M12": 61, "G5": 16, "A10": 11, "F14": 3, "H2": 1}


class DuckExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.palette = load_palette()
        cls.raw = (EXAMPLES / "sample.png").read_bytes()
        image = read_image(cls.raw)
        cls.grid = detect(flatten_alpha(image)).best
        cls.pattern = convert(image, cls.grid, cls.palette).pattern

    def test_chart_matches_original_cell_by_cell(self):
        rgb = flatten_alpha(read_image((EXAMPLES / "sample-chart.png").read_bytes()))
        grid = chart.find_grid(rgb)
        self.assertIsNotNone(grid)
        reading = chart.identify(chart.read_sheet(rgb, grid), self.palette)
        self.assertEqual(reading.brand, "MARD")
        np.testing.assert_array_equal(reading.beads, self.pattern.cells)

    def test_export_and_reopen(self):
        self.assertEqual(self.pattern.content_size, (16, 19))
        with TemporaryDirectory() as folder:
            png, csv_path, project = save_all(Path(folder), "duck", self.pattern, self.palette,
                                              self.grid, self.raw, "MARD", 2.6, 52)
            with Image.open(png) as image:
                self.assertEqual(image.format, "PNG")
                image.verify()
            with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                usage = {row["色号"]: int(row["颗数"]) for row in csv.DictReader(stream)}
            self.assertEqual(usage, USAGE)
            pattern, grid, raw, _ = load_project(project.read_text(encoding="utf-8"), self.palette)
            np.testing.assert_array_equal(pattern.cells, self.pattern.cells)
            self.assertEqual(raw, self.raw)
            self.assertEqual(grid, self.grid)


if __name__ == "__main__":
    unittest.main()
