"""导出 PNG / CSV / JSON，以及读图。"""
from __future__ import annotations

import base64
import csv
import io
import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps

from core.grid import Grid
from core.palette import Palette, PaletteError
from core.pattern import EMPTY, Pattern, physical_size

CELL = 40                   # 导出图纸每格像素
PAGE_LIMIT = 110            # 单页最多这么多格宽 / 高，再大就按拼板分页
FORMAT_VERSION = 1

FONT_FILES = ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "PingFang.ttc", "Hiragino Sans GB.ttc",
              "NotoSansCJK-Regular.ttc", "wqy-microhei.ttc", "DroidSansFallbackFull.ttf")
FONT_FOLDERS = (os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"), "/System/Library/Fonts",
                "/usr/share/fonts/opentype/noto", "/usr/share/fonts/noto-cjk", "/usr/share/fonts/truetype/wqy",
                "/usr/share/fonts/truetype/droid")


# ---------------------------------------------------------------- 读图

def read_image(data: bytes) -> np.ndarray:
    """读成 RGB 或 RGBA uint8：应用 EXIF 旋转，按内嵌色彩配置转成 sRGB，保留透明通道，不缩放。"""
    image = Image.open(io.BytesIO(data))
    image.load()
    profile = image.info.get("icc_profile")
    image = ImageOps.exif_transpose(image)
    has_alpha = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    if image.mode.startswith("I") or image.mode == "F":         # 16 位灰度
        values = np.asarray(image, np.float64)
        image = Image.fromarray((values / max(values.max(), 1) * 255).astype(np.uint8))
    alpha = image.convert("RGBA").getchannel("A") if has_alpha else None
    colour = image if image.mode in ("RGB", "CMYK", "L") else image.convert("RGB")
    if profile:
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            colour = ImageCms.profileToProfile(colour, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, ValueError, OSError):
            pass            # 配置损坏或与图片不匹配时按 sRGB 处理
    rgb = np.asarray(colour.convert("RGB"))
    if alpha is None:
        return rgb.copy()
    a = np.asarray(alpha)
    return rgb.copy() if (a == 255).all() else np.dstack([rgb, a])


# ---------------------------------------------------------------- PNG

def _font(size: int):
    for folder in FONT_FOLDERS:
        for name in FONT_FILES:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return ImageFont.truetype(path, size), True
    return ImageFont.load_default(size), False


def _ink(rgb) -> tuple[int, int, int]:
    """底色上用黑字还是白字。"""
    return (0, 0, 0) if rgb[0] * .299 + rgb[1] * .587 + rgb[2] * .114 > 140 else (255, 255, 255)


class _Painter:
    def __init__(self, pattern: Pattern, palette: Palette, brand: str, board: int):
        self.pattern, self.palette, self.brand, self.board = pattern, palette, brand, board
        self.code = {b: palette.beads[b].code(brand) for b, _ in pattern.usage()}
        self.small, self.chinese = _font(15)
        self.tiny = _font(11)[0]
        self.normal, self.title = _font(20)[0], _font(28)[0]

    def text(self, chinese: str, english: str) -> str:
        return chinese if self.chinese else english

    def grid(self, rows: range, cols: range) -> Image.Image:
        """画一块图纸。坐标从图案第一格数起，四周空位不编号。"""
        margin = CELL
        width, height = len(cols) * CELL + 2 * margin, len(rows) * CELL + 2 * margin
        image = Image.new("RGB", (width + 1, height + 1), "white")
        draw = ImageDraw.Draw(image)
        for y, r in enumerate(rows):
            for x, c in enumerate(cols):
                bead = int(self.pattern.cells[r, c])
                if bead == EMPTY:
                    continue
                left, top = margin + x * CELL, margin + y * CELL
                colour = tuple(int(v) for v in self.palette.rgb[bead])
                draw.rectangle([left, top, left + CELL, top + CELL], fill=colour)
                label = self.code[bead]
                draw.text((left + CELL / 2, top + CELL / 2), label, fill=_ink(colour),
                          font=self.small if len(label) <= 4 else self.tiny, anchor="mm")
        last_row, last_col = self.pattern.shape[0] - 2, self.pattern.shape[1] - 2
        for horizontal, axis, last in ((False, cols, last_col), (True, rows, last_row)):
            length = height - margin if not horizontal else width - margin
            order = []
            for i in range(len(axis) + 1):
                k = axis[0] + i - 1                         # 这条线左边（上边）有几格图案
                if 0 <= k <= last and k % self.board == 0:
                    order.append((3, i, 4, (214, 40, 40)))
                elif k > 0 and k % 10 == 0:
                    order.append((2, i, 3, (60, 60, 60)))
                elif k > 0 and k % 5 == 0:
                    order.append((1, i, 2, (110, 110, 110)))
                else:
                    order.append((0, i, 1, (190, 190, 190)))
            for _, i, thick, colour in sorted(order):
                at = margin + i * CELL
                line = [margin, at, length, at] if horizontal else [at, margin, at, length]
                draw.line(line, fill=colour, width=thick)
            for i, position in enumerate(axis):
                if 1 <= position <= last:
                    centre = margin + i * CELL + CELL / 2
                    for edge in (margin / 2, (width if horizontal else height) - margin / 2):
                        at = (edge, centre) if horizontal else (centre, edge)
                        draw.text(at, str(position), fill=(40, 40, 40), font=self.small, anchor="mm")
        return image

    def legend(self, width: int, bead_mm: float, title: str) -> Image.Image:
        """标题、尺寸和用量：色块 + 色号 + 颗数，按颗数从多到少。"""
        usage = self.pattern.usage()
        size = physical_size(self.pattern, bead_mm, self.board)
        item_width = 190
        per_row = max(1, (width - 40) // item_width)
        lines = -(-len(usage) // per_row)
        image = Image.new("RGB", (width, 100 + lines * 48 + 20), "white")
        draw = ImageDraw.Draw(image)
        rows, cols = self.pattern.shape
        total = sum(n for _, n in usage)
        draw.text((20, 14), title, fill="black", font=self.title)
        summary = self.text(
            f"图纸 {cols}×{rows}（含四周空位） 图案 {size['cols']}×{size['rows']}  成品 {size['width_cm']}×{size['height_cm']} cm"
            f"（{bead_mm} mm 豆）  拼板 {size['boards']} 块（{self.board}×{self.board}）  共 {total} 颗  {len(usage)} 色  色号 {self.brand}",
            f"Chart {cols}x{rows}  Pattern {size['cols']}x{size['rows']}  {size['width_cm']}x{size['height_cm']} cm  "
            f"Boards {size['boards']} ({self.board}x{self.board})  Beads {total}  Colours {len(usage)}")
        font, points = self.normal, 20
        while draw.textlength(summary, font=font) > width - 40 and points > 10:     # 有的字体偏宽，放不下就缩小
            points -= 1
            font = _font(points)[0]
        draw.text((20, 58), summary, fill=(60, 60, 60), font=font)
        for i, (bead, count) in enumerate(usage):
            left, top = 20 + i % per_row * item_width, 100 + i // per_row * 48
            colour = tuple(int(v) for v in self.palette.rgb[bead])
            draw.rectangle([left, top, left + 60, top + 36], fill=colour, outline=(120, 120, 120))
            draw.text((left + 30, top + 18), self.code[bead], fill=_ink(colour), font=self.small, anchor="mm")
            draw.text((left + 70, top + 18), f"× {count}", fill="black", font=self.normal, anchor="lm")
        return image


def render_pages(*args, **options) -> list[tuple[str, Image.Image]]:
    """同 each_page，一次画好全部页。页数多时很占内存，导出文件请用 each_page 画一页存一页。"""
    return list(each_page(*args, **options))


def each_page(pattern: Pattern, palette: Palette, brand: str = "MARD", bead_mm: float = 2.6, board: int = 52,
              title: str = "拼豆图纸") -> Iterator[tuple[str, Image.Image]]:
    """逐页给出 (文件名后缀, 图片)。放得下就一张，后缀为空；太大就"总览用量"一页，加每块拼板各一页。"""
    painter = _Painter(pattern, palette, brand, board)
    title = title if painter.chinese else "Bead pattern"
    rows, cols = pattern.shape
    if max(rows, cols) <= PAGE_LIMIT:
        chart = painter.grid(range(rows), range(cols))
        legend = painter.legend(max(chart.width, 1100), bead_mm, title)
        page = Image.new("RGB", (max(chart.width, legend.width), chart.height + legend.height), "white")
        page.paste(legend, (0, 0))
        page.paste(chart, (0, legend.height))
        yield "", page
        return

    size = physical_size(pattern, bead_mm, board)
    legend = painter.legend(1800, bead_mm, title)
    scale = max(1, min(1760 // cols, 2400 // rows))
    colour = np.where((pattern.cells == EMPTY)[..., None], 255, palette.rgb[np.where(pattern.cells == EMPTY, 0, pattern.cells)])
    overview = Image.fromarray(np.kron(colour.astype(np.uint8), np.ones((scale, scale, 1), np.uint8)))
    draw = ImageDraw.Draw(overview)
    for down in range(size["boards_down"]):
        for across in range(size["boards_across"]):
            left, top = (1 + across * board) * scale, (1 + down * board) * scale
            draw.rectangle([left, top, left + board * scale, top + board * scale], outline=(214, 40, 40), width=2)
            draw.text((left + 8, top + 6), f"{down + 1}-{across + 1}", fill=(214, 40, 40), font=painter.title,
                      stroke_width=3, stroke_fill="white")
    first = Image.new("RGB", (1800, legend.height + overview.height + 20), "white")
    first.paste(legend, (0, 0))
    first.paste(overview, (20, legend.height))
    yield "_0总览", first
    del first, overview, draw, colour
    for down in range(size["boards_down"]):
        for across in range(size["boards_across"]):
            top, left = 1 + down * board, 1 + across * board
            chart = painter.grid(range(top, min(top + board, rows - 1)), range(left, min(left + board, cols - 1)))
            page = Image.new("RGB", (chart.width, chart.height + 50), "white")
            page.paste(chart, (0, 50))
            ImageDraw.Draw(page).text((CELL, 12), painter.text(
                f"{title}  第 {down + 1} 行第 {across + 1} 块（共 {size['boards_down']} 行 {size['boards_across']} 列）",
                f"Board row {down + 1}, column {across + 1}"), fill="black", font=painter.normal)
            yield f"_{down + 1}-{across + 1}", page


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


# ---------------------------------------------------------------- CSV / JSON

def usage_csv(pattern: Pattern, palette: Palette, brand: str = "MARD") -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["色号", "HEX", "颗数"])
    for bead, count in pattern.usage():
        writer.writerow([palette.beads[bead].code(brand), palette.beads[bead].hex, count])
    return buffer.getvalue()


def project_json(pattern: Pattern, palette: Palette, grid: Grid | None = None, image: bytes | None = None, extra: dict | None = None) -> str:
    """完整工程。格子存 hex 下标，不依赖色卡顺序；原图一并存入，重新打开后仍能叠加核对。"""
    used = [b for b, _ in pattern.usage()]
    place = {b: i for i, b in enumerate(used)}
    return json.dumps({
        "format": "ericbean-project", "version": FORMAT_VERSION,
        "colours": [{"hex": palette.beads[b].hex, "codes": palette.beads[b].codes} for b in used],
        "cells": [[place.get(int(v), EMPTY) for v in row] for row in pattern.cells],
        "classes": pattern.classes.tolist(),
        "to_source": [float(v) for v in pattern.to_source],
        "grid": grid.to_dict() if grid else None,
        "image": base64.b64encode(image).decode() if image else None,
        "extra": extra or {},
    }, ensure_ascii=False)


def load_project(text: str, palette: Palette) -> tuple[Pattern, Grid | None, bytes | None, dict]:
    try:
        data = json.loads(text)
        if data.get("format") != "ericbean-project":
            raise PaletteError("这不是本工具导出的工程文件")
        if data["version"] > FORMAT_VERSION:
            raise PaletteError("工程文件来自更新的版本，无法打开")
        missing = [c["hex"] for c in data["colours"] if c["hex"] not in palette.index_of]
        if missing:
            raise PaletteError(f"当前色卡里没有工程用到的颜色：{'、'.join(missing[:5])}。请先导入当时的色卡")
        lookup = np.array([palette.index_of[c["hex"]] for c in data["colours"]] + [EMPTY])
        cells = np.array(data["cells"], int)
        classes = np.array(data["classes"], int)
        if cells.ndim != 2 or cells.shape != classes.shape or cells.min() < EMPTY or cells.max() >= len(lookup) - 1:
            raise PaletteError("工程文件里的图纸数据已损坏")
        grid = Grid(**data["grid"]) if data.get("grid") else None
        image = base64.b64decode(data["image"]) if data.get("image") else None
        return Pattern(lookup[cells], classes, tuple(data["to_source"])), grid, image, data.get("extra", {})
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        if isinstance(error, PaletteError):
            raise
        raise PaletteError("工程文件格式不对，无法打开") from error


def save_all(folder: Path, name: str, pattern: Pattern, palette: Palette, grid: Grid | None, image: bytes | None,
             brand: str, bead_mm: float, board: int) -> list[Path]:
    """命令行用：把全部导出文件写进文件夹。"""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix, page in each_page(pattern, palette, brand, bead_mm, board, name):
        written.append(folder / f"{name}_图纸{suffix}.png")
        page.save(written[-1])
    written.append(folder / f"{name}_用量.csv")
    written[-1].write_text(usage_csv(pattern, palette, brand), encoding="utf-8-sig")
    written.append(folder / f"{name}_工程.json")
    written[-1].write_text(project_json(pattern, palette, grid, image), encoding="utf-8")
    return written
