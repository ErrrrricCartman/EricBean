"""色号文字的字形模板，只用来认图纸格子里的“H7”“F21”这类短文字。

模板是几种常见字体的 0-9 A-Z 点阵，存在 data/glyphs.npz，运行时不依赖系统字体。
重新生成：python -m core.glyphs（要在装有这些字体的 Windows 上运行）。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FILE = Path(__file__).resolve().parent.parent / "data" / "glyphs.npz"
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
FONTS = ("arial.ttf", "arialbd.ttf", "msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf", "calibri.ttf", "calibrib.ttf",
         "verdana.ttf", "tahomabd.ttf", "consola.ttf", "consolab.ttf", "courbd.ttf", "times.ttf", "GOTHIC.TTF", "simhei.ttf")
# 只在小格子细读时用（定品牌、定大致字体用上面那些就够，全用上会慢一倍多）
MORE = ("corbel.ttf", "corbelb.ttf", "candara.ttf", "candarab.ttf", "micross.ttf", "ARIALN.TTF", "ARIALNB.TTF", "Deng.ttf", "Dengb.ttf",
        "YuGothM.ttc", "YuGothB.ttc", "msjh.ttc", "msjhbd.ttc", "lucon.ttf", "verdanab.ttf", "tahoma.ttf", "GOTHICB.TTF", "CascadiaMono.ttf", "STXIHEI.TTF")
TALL = 40                       # 模板里字体的字号
SIZE = (14, 28)                 # 比对时统一缩放到的 (高, 宽)


def build():
    from PIL import Image, ImageDraw, ImageFont
    sheets, advances, names = [], [], []
    for name in FONTS + MORE:
        path = Path("C:/Windows/Fonts") / name
        if not path.exists():
            continue
        font = ImageFont.truetype(str(path), TALL)
        sheet, advance = [], []
        for char in CHARS:
            image = Image.new("L", (64, 64))
            ImageDraw.Draw(image).text((12, 50), char, fill=255, font=font, anchor="ls")
            sheet.append(np.asarray(image))
            advance.append(font.getlength(char))
        sheets.append(sheet), advances.append(advance), names.append(name)
    np.savez_compressed(FILE, sheets=np.array(sheets, np.uint8), advances=np.array(advances, np.float32), names=names)
    print(f"{len(names)} 种字体 → {FILE}（{FILE.stat().st_size // 1024} KB）")


@lru_cache(1)
def _load():
    with np.load(FILE) as data:
        return data["sheets"].astype(np.float32) / 255, data["advances"], sum(str(n) in FONTS for n in data["names"])


def count(more: bool = False) -> int:
    """常用字体有几种；more 连同只在细读时用的。"""
    return len(_load()[0]) if more else _load()[2]


def like(font: int, look, other: int) -> np.ndarray:
    """把一种字体调好的样子（字号、宽窄、右移、下移、模糊）换算给另一种字体，让字一样高、一样宽、在同一个位置。"""
    sheets, advances, _ = _load()
    tall = [np.ptp(np.nonzero(sheets[f, CHARS.index("H")].max(1) > .5)[0]) + 1 for f in (font, other)]
    size = look[0] * tall[0] / tall[1]
    wide = advances[font, :10].mean() * look[0] * look[1] / (advances[other, :10].mean() * size)
    down = look[3] + (14.5 - tall[0] / 2) / TALL * look[0] - (14.5 - tall[1] / 2) / TALL * size   # 14.5：draw 把这么高的字放在正中间
    return np.array([size, wide, look[2], down, look[4]])


def normalize(ink: np.ndarray) -> tuple[np.ndarray, float] | None:
    """文字的墨迹图（0~1）裁到外接矩形、缩放到统一大小。返回 (单位向量, 宽高比)。"""
    strong = ink > .4
    rows, cols = np.nonzero(strong.any(1))[0], np.nonzero(strong.any(0))[0]
    if len(rows) < 3 or len(cols) < 2:
        return None
    crop = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].astype(np.float32)
    small = cv2.GaussianBlur(cv2.resize(crop, SIZE[::-1], interpolation=cv2.INTER_AREA), (3, 3), .8)
    vector = small.ravel() - small.mean()
    return vector / (np.linalg.norm(vector) + 1e-6), crop.shape[1] / crop.shape[0]


@lru_cache(8)
def templates(codes: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """每个色号在每种字体下的样子：(色号 × 字体 × 像素) 和 (色号 × 字体) 的宽高比。写不出来的色号全为 0。"""
    sheets, advances, _ = _load()
    vectors = np.zeros((len(codes), count(), SIZE[0] * SIZE[1]), np.float32)
    ratios = np.ones((len(codes), count()), np.float32)
    for i, code in enumerate(codes):
        spots = [CHARS.find(c) for c in code.upper()]
        if not spots or min(spots) < 0 or len(spots) > 5:
            continue
        for f in range(count()):
            canvas, x = np.zeros((64, 64 * len(spots) + 16), np.float32), 0.
            for k in spots:
                left = int(round(x))
                canvas[:, left:left + 64] = np.maximum(canvas[:, left:left + 64], sheets[f, k])
                x += advances[f, k]
            vectors[i, f], ratios[i, f] = normalize(canvas)
    return vectors, ratios


@lru_cache(4096)
def _written(code: str, font: int):
    """一个色号用某种字体写成的一行字，缩到一半大：(图, 横向中心)。写不出来的为 None。"""
    sheets, advances, _ = _load()
    spots = [CHARS.find(c) for c in code.upper()]
    if not spots or min(spots) < 0 or len(spots) > 5:
        return None
    canvas, x = np.zeros((64, 64 * len(spots) + 16), np.float32), 0.
    for k in spots:
        left = int(round(x))
        canvas[:, left:left + 64] = np.maximum(canvas[:, left:left + 64], sheets[font, k])
        x += advances[font, k]
    canvas = canvas[:, :int(x) // 2 * 2 + 32]
    return cv2.resize(canvas, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (12 + x / 2) / 2


DOWN, ACROSS = 7, 3             # 字在格子里的位置：上下试 7 处、左右试 3 处，相隔半个像素


def small(codes, font: int, size: float, side: int, offset: tuple[int, int] | None = None) -> np.ndarray:
    """小格子里的字该是什么样：按实际像素大小写在 side × side 的格子正中间，连同几种偏移。

    返回 (色号 × DOWN × ACROSS × side × side)，指定偏移时只取该位置。写不出来的全为 0。"""
    zoom = size / (TALL / 2)
    step, box = .5 / zoom, max(1, int(round(1 / zoom)))
    fine = np.zeros((len(codes), 2 * side + DOWN - 1, 2 * side + ACROSS - 1), np.float32)       # 每半个像素取一个点
    for n, code in enumerate(codes):
        if (line := _written(code, font)) is None:
            continue
        canvas = cv2.blur(line[0], (box, box), borderType=cv2.BORDER_CONSTANT)                  # 一个像素盖住这么大一块
        first = (.5 - side / 2) / zoom - .5
        matrix = np.array([[step, 0, line[1] + first - ACROSS // 2 * step], [0, step, 17.75 + first - DOWN // 2 * step]])
        fine[n] = cv2.warpAffine(canvas, matrix, fine.shape[:0:-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    if offset is not None:
        a, b = offset
        return fine[:, a:a + 2 * side:2, b:b + 2 * side:2]
    return np.stack([np.stack([fine[:, a:a + 2 * side:2, b:b + 2 * side:2] for b in range(ACROSS)], 1) for a in range(DOWN)], 1)


def draw(codes, font: int, side: int, size: float, stretch: float = 1., right: float = 0., down: float = 0., soft: float = 1.) -> np.ndarray:
    """同 small，但字号、宽窄、偏移（像素）、模糊程度都可以连续调。返回 (色号 × side × side)。"""
    tall = size / (TALL / 2)
    wide = tall * stretch
    result = np.zeros((len(codes), side, side), np.float32)
    for n, code in enumerate(codes):
        if (line := _written(code, font)) is None:
            continue
        canvas = cv2.GaussianBlur(line[0], (0, 0), sigmaX=max(.29 * soft / wide, .05), sigmaY=max(.29 * soft / tall, .05), borderType=cv2.BORDER_CONSTANT)
        matrix = np.array([[1 / wide, 0, line[1] + (.5 - side / 2 - right) / wide - .5], [0, 1 / tall, 17.25 + (.5 - side / 2 - down) / tall]])
        result[n] = cv2.warpAffine(canvas, matrix, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return result


if __name__ == "__main__":
    build()
