"""读现成图纸的验收：按各种样式画出带色号的图纸，读回来逐格比对。

用法：python -m tests.test_chart [种子 ...]，默认用验收种子 1 2 3。调参数请用 101 以上的种子。
"""
from tests.common import parallel

import io
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core import chart
from core.export import read_image, render_pages
from core.palette import load_palette
from core.pattern import EMPTY, Pattern

PALETTE = load_palette()
# 后面几种不在字形模板里，专门看没见过的字体行不行
FONTS = ["arial.ttf", "arialbd.ttf", "msyh.ttc", "segoeui.ttf", "calibrib.ttf", "consola.ttf",
         "trebuc.ttf", "bahnschrift.ttf", "framd.ttf", "malgun.ttf", "seguisb.ttf"]
KINDS = {"清晰": 40, "压缩": 40, "小格": 30, "颜色有偏差": 30, "不画格线": 20, "坐标带框": 20, "看不清字": 20, "小格又有色差": 30}   # 新的一类只能加在最后，前面的图才不变


def random_cells(rng, brand):
    """连成片的随机图案，颜色里故意放几对很接近的。"""
    rows, cols = rng.integers(14, 60, 2)
    usable = np.array([i for i, b in enumerate(PALETTE.beads) if b.codes.get(brand, "-") != "-" and b.codes.get(brand)])
    colours = list(rng.choice(usable, rng.integers(4, 16), replace=False))
    for bead in colours[:3]:
        gap = np.linalg.norm(PALETTE.lab[usable] - PALETTE.lab[bead], axis=1)
        colours.append(int(usable[np.argsort(gap)[rng.integers(1, 4)]]))
    y, x = np.mgrid[0:rows, 0:cols]
    field = np.stack([np.hypot((y - rng.uniform(0, rows)) * rng.uniform(.6, 1.6), x - rng.uniform(0, cols)) - rng.uniform(0, 5) for _ in range(len(colours) * 3)])
    cells = np.array(colours * 3)[field.argmin(0)]
    noise = rng.random(cells.shape) < .06
    cells[noise] = rng.choice(colours, noise.sum())
    outside = ((y - rows / 2 + .5) / (rows / 2)) ** 2 + ((x - cols / 2 + .5) / (cols / 2)) ** 2 > rng.uniform(.95, 1.3)
    cells[outside] = EMPTY
    return cells


def draw_chart(rng, kind):
    brand = str(rng.choice(["MARD", "MARD", "MARD", "COCO", "漫漫", "盼盼"]))
    cells = random_cells(rng, brand)
    rows, cols = cells.shape
    low, high = {"小格": (16, 22), "小格又有色差": (16, 22), "看不清字": (9, 13)}.get(kind, (24, 56))
    size = int(rng.integers(low, high))
    font = ImageFont.truetype("C:/Windows/Fonts/" + str(rng.choice(FONTS)), max(6, int(size * rng.uniform(.34, .44))))
    margin_x, margin_y = int(size * rng.uniform(1.2, 3)), int(size * rng.uniform(1.2, 5))
    width, height = 2 * margin_x + cols * size, margin_y + rows * size + int(size * rng.uniform(2, 7))
    page = tuple(int(v) for v in rng.choice([[255, 255, 255], [250, 246, 250], [240, 240, 240]]))
    blank = tuple(int(v) for v in rng.choice([[255, 255, 255], [244, 246, 251], [235, 235, 235]]))
    image = Image.new("RGB", (width, height), page)
    draw = ImageDraw.Draw(image)
    rgb = PALETTE.rgb.astype(float)
    if kind in ("颜色有偏差", "小格又有色差"):                 # 别的软件用的色值和我们的色卡不一样
        rgb = rgb + rng.normal(0, 5, rgb.shape)
    rgb = rgb.round().clip(0, 255).astype(int)
    draw.rectangle([margin_x, margin_y, margin_x + cols * size, margin_y + rows * size], fill=blank)
    for r in range(rows):
        for c in range(cols):
            if cells[r, c] == EMPTY:
                continue
            left, top = margin_x + c * size, margin_y + r * size
            fill = tuple(int(v) for v in rgb[cells[r, c]])
            draw.rectangle([left, top, left + size - 1, top + size - 1], fill=fill)
            light = fill[0] * .299 + fill[1] * .587 + fill[2] * .114 > 135
            draw.text((left + size / 2, top + size / 2), PALETTE.beads[cells[r, c]].code(brand), font=font, anchor="mm", fill=(20, 20, 20) if light else (255, 255, 255))
    ink = tuple(int(v) for v in rng.choice([[190, 190, 190], [120, 120, 120], [160, 160, 185]]))
    if kind == "不画格线":
        draw.rectangle([margin_x, margin_y, margin_x + cols * size, margin_y + rows * size], outline=ink)
    else:
        thick = rng.random() < .7
        for horizontal, count, length in ((False, cols, rows), (True, rows, cols)):
            for i in sorted(range(count + 1), key=lambda i: i % 10 == 0):
                at = (margin_y if horizontal else margin_x) + i * size
                start = margin_x if horizontal else margin_y
                line = [start, at, start + length * size, at] if horizontal else [at, start, at, start + length * size]
                major = thick and i % 10 == 0
                draw.line(line, fill=(150, 60, 130) if major else ink, width=max(1, size // 14) if major else 1)
    boxed = kind == "坐标带框"
    for horizontal, count in ((False, cols), (True, rows)):
        for i in range(count):
            for far in (False, True):
                a = (margin_y if horizontal else margin_x) + i * size
                b = (margin_x + cols * size if horizontal else margin_y + rows * size) if far else (margin_x if horizontal else margin_y) - size
                spot = (b, a) if horizontal else (a, b)
                if boxed:
                    draw.rectangle([*spot, spot[0] + size, spot[1] + size], fill=(228, 228, 232), outline=ink)
                draw.text((spot[0] + size / 2, spot[1] + size / 2), str(i + 1), font=font, anchor="mm", fill=(40, 40, 40))
    for k, bead in enumerate(np.unique(cells[cells != EMPTY])):                                # 用量表
        left, top = margin_x + (k % 6) * size * 4, margin_y + int((rows + 1.6 + k // 6 * 1.3) * size)
        draw.rectangle([left, top, left + size, top + size], fill=tuple(int(v) for v in rgb[bead]))
        draw.text((left + size * 1.2, top + size / 2), PALETTE.beads[bead].code(brand) + f" {(cells == bead).sum()}", font=font, anchor="lm", fill=(20, 20, 20))
    if kind in ("压缩", "颜色有偏差", "小格又有色差", "坐标带框") or rng.random() < .3:
        scale = rng.uniform(.75, 1.25) if min(rows, cols) and size > 26 else 1
        if kind == "压缩":
            image = image.resize((round(width * scale), round(height * scale)), Image.LANCZOS)
        else:
            scale = 1
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=int(rng.integers(60, 92)))
        image = Image.open(io.BytesIO(buffer.getvalue()))
    else:
        scale = 1
    return np.asarray(image.convert("RGB")), cells, brand, (margin_x * scale, margin_y * scale, size * scale)


def compare(image, cells, brand, place):
    """返回 (位置对不对, 空格判断正确率, 色号正确率, 品牌对不对, 说明, 整种颜色认错的提示情况)。"""
    grid = chart.find_grid(image)
    if grid is None:
        return False, 0., 0., False, "没找到格线"
    if place and abs(grid.pitch_x / place[2] - 1) > .02:
        return False, 0., 0., False, f"格宽 {grid.pitch_x:.1f}，应为 {place[2]:.1f}"
    try:
        sheet = chart.read_sheet(image, grid)
    except ValueError as error:
        return False, 0., 0., False, str(error)
    reading = chart.identify(sheet, PALETTE)
    row = round((sheet.grid.y_line(sheet.cells.first_row) - place[1]) / place[2])
    col = round((sheet.grid.x_line(sheet.cells.first_col) - place[0]) / place[2])
    full = np.full((cells.shape[0] + 40, cells.shape[1] + 40), EMPTY)
    if min(row, col) < -20 or row + reading.beads.shape[0] > cells.shape[0] + 20 or col + reading.beads.shape[1] > cells.shape[1] + 20:
        return False, 0., 0., False, f"范围不对 {reading.beads.shape}，应为 {cells.shape}"
    full[20 + row:20 + row + reading.beads.shape[0], 20 + col:20 + col + reading.beads.shape[1]] = reading.beads
    truth = np.pad(cells, 20, constant_values=EMPTY)
    filled = truth != EMPTY
    wrong = ((full != EMPTY) != filled).sum()
    both = filled & (full != EMPTY)
    whole = {d["bead"] for d in reading.doubts if d["count"] > 1}
    missed = caught = extra = 0                                 # 整种认错却没提示、提示了；没认错却提示
    for bead in np.unique(full[both]):
        real = truth[both & (full == bead)]
        if np.bincount(real).argmax() == bead:
            extra += bead in whole
        elif len(real) >= 3:
            caught, missed = caught + (bead in whole), missed + (bead not in whole)
    return wrong == 0, 1 - wrong / filled.sum(), float((full[both] == truth[both]).mean()), reading.brand == brand, f"多读或漏读 {wrong} 格" if wrong else "", (caught, missed, extra)


def one(job):
    kind, seed, i = job
    rng = np.random.default_rng([seed, list(KINDS).index(kind), i])
    return job, compare(*draw_chart(rng, kind))


def own_export():
    """自己导出的图纸图片要能原样读回来。"""
    rng = np.random.default_rng(7)
    good = True
    for brand in ("MARD", "漫漫"):
        cells = np.pad(random_cells(rng, brand)[:48, :48], 1, constant_values=EMPTY)
        page = render_pages(Pattern(cells, np.full(cells.shape, -1)), PALETTE, brand)[0][1]
        sheet = chart.read_sheet(np.asarray(page), chart.find_grid(np.asarray(page)))
        beads = chart.identify(sheet, PALETTE)
        a, b = beads.beads, cells
        a = a[np.ix_((a != EMPTY).any(1), (a != EMPTY).any(0))]
        b = b[np.ix_((b != EMPTY).any(1), (b != EMPTY).any(0))]
        good &= a.shape == b.shape and (a == b).all() and beads.brand == brand
    print(f"{'通过' if good else '失败'} | 本工具导出的图纸图片，导入后逐格一致")
    return good


def main(seeds, verbose=False):
    start, good = time.time(), own_export()
    need = {"清晰": (.95, .99), "压缩": (.95, .99), "小格": (.9, .97), "颜色有偏差": (.95, .98), "不画格线": (.85, .97), "坐标带框": (.9, .98), "看不清字": (.5, .6), "小格又有色差": (.9, .97)}
    everything = parallel(one, [(k, seed, i) for seed in seeds for k, n in KINDS.items() for i in range(n)])
    for seed in seeds:
        results = [r for r in everything if r[0][1] == seed]
        for kind, count in KINDS.items():
            rows = [r for (k, _, _), r in results if k == kind]
            exact, found = np.mean([r[0] for r in rows]), [r for r in rows if r[1] > 0]
            right = np.mean([r[2] for r in found]) if found else 0
            ok = exact >= need[kind][0] and right >= need[kind][1]
            good &= bool(ok)
            print(f"{'通过' if ok else '未达标'} | 种子{seed} {kind}：格子和空格全对 {sum(r[0] for r in rows)}/{count}；色号正确 {right:.2%}；品牌认对 {sum(r[3] for r in rows)}/{count}")
            if verbose:
                for (k, _, i), r in results:
                    if k == kind and (not r[0] or r[2] < .97):
                        print(f"      #{i} 空格 {r[1]:.1%} 色号 {r[2]:.1%} 品牌{'对' if r[3] else '错'} {r[4]}")
    # 整种颜色（3 格以上）认错时要提示。每个种子只有几种，所以合起来算；看不清字的图不靠文字定色号，不算
    tips = [(k, r[5]) for (k, _, _), r in everything if k != "看不清字" and len(r) > 5]
    caught, missed = (sum(t[i] for _, t in tips) for i in (0, 1))
    extra = {name: np.mean([t[2] for k, t in tips if (k == "小格又有色差") == odd]) for name, odd in (("小格又有色差", True), ("其余", False))}
    ok = caught >= .8 * (caught + missed) and extra["小格又有色差"] <= 1.5 and extra["其余"] <= .2
    good &= bool(ok)
    print(f"{'通过' if ok else '未达标'} | 整种颜色认错的 {caught + missed} 种里提示了 {caught} 种；没认错却提示：小格又有色差每张 {extra['小格又有色差']:.2f} 种，其余每张 {extra['其余']:.2f} 种")
    print(f"共 {time.time() - start:.0f}s")
    return good


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    numbers = [int(a) for a in sys.argv[1:] if a.isdigit()] or [1, 2, 3]
    sys.exit(0 if main(numbers, "-v" in sys.argv) else 1)
