"""速度验收：1200×2600 的图，从读图到出图纸（含渲染 PNG）< 10 秒。python -m tests.test_speed"""
import io
import sys
import time

import numpy as np
from PIL import Image

from core.cells import flatten_alpha
from core.export import read_image, render_pages
from core.grid import detect
from core.palette import load_palette
from core.pattern import convert
from tests.common import utf8_output


def main():
    utf8_output()
    palette, slowest = load_palette(), 0
    rng = np.random.default_rng(1)
    for pitch in (7.3, 12.6, 21.7, 43.1):
        cols, rows = int(1200 / pitch) - 6, int(2600 / pitch) - 6
        colours = rng.integers(0, 255, (12, 3))
        index = np.kron(rng.integers(0, 12, (rows // 3 + 1, cols // 3 + 1)), np.ones((3, 3), int))[:rows, :cols]
        index[0], index[-1], index[:, 0], index[:, -1] = 0, 0, 0, 0
        colours[0] = 20, 20, 30
        canvas = np.full((2600, 1200, 3), (225, 215, 245), np.uint8)
        y, x = np.floor((np.arange(2600) + .5) / pitch - 3).astype(int), np.floor((np.arange(1200) + .5) / pitch - 3).astype(int)
        inside = np.ix_((y >= 0) & (y < rows), (x >= 0) & (x < cols))
        canvas[inside] = colours[index[np.ix_(y[(y >= 0) & (y < rows)], x[(x >= 0) & (x < cols)])]]
        buffer = io.BytesIO()
        Image.fromarray(canvas).save(buffer, "JPEG", quality=85)
        started = time.perf_counter()
        image = read_image(buffer.getvalue())
        grid = detect(flatten_alpha(image)).best
        result = convert(image, grid, palette)
        made = time.perf_counter() - started
        pages = render_pages(result.pattern, palette)
        total = time.perf_counter() - started
        slowest = max(slowest, total)
        right = result.pattern.content_size == (cols, rows)
        print(f"1200×2600，格宽 {pitch}，图案 {result.pattern.content_size}（真值 {(cols, rows)}，{'一致' if right else '不一致'}）："
              f"出图纸 {made:.1f}s，连同渲染 {len(pages)} 页 PNG 共 {total:.1f}s", flush=True)
        if not right:
            sys.exit(1)
    print(("通过" if slowest < 10 else "未达标") + f"：最慢 {slowest:.1f} 秒，要求 < 10 秒")
    sys.exit(0 if slowest < 10 else 1)


if __name__ == "__main__":
    main()
