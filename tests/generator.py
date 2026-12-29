"""带真值的模拟图生成器。

``kind="base"`` 就是提示词附录里的生成器；其余种类是第 7 节要求补充的情况。
每张图由 (seed, index) 独立决定，所以可以并行生成，且结果与运行顺序无关。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

EXTENDED_KINDS = ("outlined", "diagonal", "inner_background", "white", "alpha", "rescaled", "stretched")
BLOCKY_KINDS = ("blocky", "blocky_outlined")      # 大色块为主、只有 0~4% 单格细节，最容易把几格认成一格
CLOSED_KINDS = ("outlined", "diagonal", "inner_background", "white", "alpha", "rescaled")


@dataclass
class Case:
    image: np.ndarray       # RGB 或 RGBA uint8
    pitch_x: float
    pitch_y: float
    origin_x: float         # 主体左上角格子的左上角
    origin_y: float
    cols: int
    rows: int
    index: np.ndarray       # rows × cols，-1 = 不属于主体
    palette: np.ndarray     # RGB
    kind: str
    label: str


def _ellipse(cols, rows):
    yy, xx = np.mgrid[0:rows, 0:cols]
    return ((xx - (cols - 1) / 2) / (cols / 2)) ** 2 + ((yy - (rows - 1) / 2) / (rows / 2)) ** 2 <= 1.0


def _outline(mask, thick: bool):
    """thick=True：轮廓上下左右相连；False：轮廓常常只有斜角相接。"""
    kernel = np.ones((3, 3), np.uint8) if thick else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    padded = np.pad(mask.astype(np.uint8), 1)
    return mask & ~cv2.erode(padded, kernel)[1:-1, 1:-1].astype(bool)


def make_case(seed: int, number: int, pitch_range=(6, 40), kind: str = "base", max_side: float = 1800,
              cells=(10, 60)) -> Case:
    rng = np.random.default_rng([seed, number, sum(map(ord, kind))])
    cols, rows = (int(v) for v in rng.integers(cells[0], cells[1], 2))
    target = rng.uniform(*pitch_range)
    target = max(pitch_range[0], min(target, max_side / max(cols, rows)))
    zoom_x = zoom_y = 1.0
    if kind == "rescaled":
        zoom_x = zoom_y = rng.uniform(.6, 1.6)
    elif kind == "stretched":
        zoom_x, zoom_y = (1., rng.uniform(1.06, 1.3)) if rng.random() < .5 else (rng.uniform(1.06, 1.3), 1.)
    pitch = target / min(zoom_x, zoom_y)

    palette = rng.integers(0, 255, (rng.integers(4, 12), 3))
    blocky = kind in BLOCKY_KINDS
    block = int(rng.integers(2, 5)) if blocky else 3
    low = rng.integers(0, len(palette), (rows // block + 1, cols // block + 1))
    index = np.kron(low, np.ones((block, block), int))[:rows, :cols].copy()
    speckle = rng.random((rows, cols)) < (rng.uniform(0, .04) if blocky else .35)
    index[speckle] = rng.integers(0, len(palette), speckle.sum())
    mask = _ellipse(cols, rows)

    ox, oy = rng.uniform(1.5, 4, 2) * pitch
    width, height = int(cols * pitch + 2 * ox), int(rows * pitch + 2 * oy)
    yy, xx = np.mgrid[0:height, 0:width]
    if kind == "white":
        background = np.full((height, width, 3), 255, np.float32)
        flat = np.array([255, 255, 255])
    else:       # 渐变 + 圆点（附录里是 BGR 顺序，这里换成 RGB）
        background = np.stack([210 + 25 * xx / width, 185 + 45 * yy / height, 250 - 0 * xx], -1).astype(np.float32)
        period = int(rng.uniform(1.7, 4) * pitch)
        dx, dy = xx % period - period / 2, yy % period - period / 2
        background[dx * dx + dy * dy < (period * .15) ** 2] = (245, 225, 245)
        flat = np.array([222, 207, 250])

    if kind not in ("base", "stretched", "blocky"):
        palette = np.vstack([palette, rng.integers(0, 50, (1, 3)), flat])
        dark, inner = len(palette) - 2, len(palette) - 1
        if kind in ("inner_background", "white"):       # 主体内部有与背景同色的区域
            blob = _ellipse(max(3, cols // 3), max(3, rows // 3))
            top, left = (rows - blob.shape[0]) // 2, (cols - blob.shape[1]) // 2
            index[top:top + blob.shape[0], left:left + blob.shape[1]][blob] = inner
        index[_outline(mask, thick=kind != "diagonal")] = dark

    cx, cy = np.floor((xx + .5 - ox) / pitch).astype(int), np.floor((yy + .5 - oy) / pitch).astype(int)
    inside = (cx >= 0) & (cx < cols) & (cy >= 0) & (cy < rows)
    cx, cy = cx.clip(0, cols - 1), cy.clip(0, rows - 1)
    inside &= mask[cy, cx]
    painted = palette[index[cy, cx]].astype(np.float32)
    sigma, quality = rng.uniform(.4, 1.2), int(rng.integers(60, 95))

    if kind == "alpha":
        rgb = np.where(inside[..., None], painted, 0).astype(np.float32)
        cover = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), sigma)
        rgb = cv2.GaussianBlur(rgb, (0, 0), sigma) / np.maximum(cover, 1e-3)[..., None]     # 预乘混合再还原
        image = np.dstack([rgb, cover * 255]).round().clip(0, 255).astype(np.uint8)
        image[image[..., 3] == 0] = 0
    else:
        shadow_at = np.roll(inside.astype(np.float32), (int(pitch * .3), int(pitch * .3)), (0, 1))
        shadow = cv2.GaussianBlur(shadow_at, (0, 0), pitch * .4)[..., None]
        if kind == "white":
            shadow = shadow * 0
        image = background * (1 - .35 * shadow)
        image[inside] = painted[inside]
        image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma).clip(0, 255).astype(np.uint8)
        if zoom_x != 1 or zoom_y != 1:
            size = round(width * zoom_x), round(height * zoom_y)
            zoom_x, zoom_y = size[0] / width, size[1] / height
            method = cv2.INTER_AREA if min(zoom_x, zoom_y) < 1 else int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
            image = cv2.resize(image, size, interpolation=method)
        bgr = cv2.imencode(".jpg", image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        image = cv2.imdecode(bgr, cv2.IMREAD_COLOR)[..., ::-1].copy()

    index = np.where(mask, index, -1)
    label = f"{kind}#{seed}/{number} {cols}x{rows} 格宽{pitch * zoom_x:.2f}/{pitch * zoom_y:.2f} 模糊{sigma:.2f} JPEG{quality}"
    return Case(image, pitch * zoom_x, pitch * zoom_y, ox * zoom_x, oy * zoom_y, cols, rows, index, palette, kind, label)


def grid_error(case: Case, grid) -> float:
    """主体范围内所有格线的最大误差，单位：格。格宽差 1% 以上直接算失败（返回 9）。"""
    if grid is None or abs(grid.pitch_x / case.pitch_x - 1) > .01 or abs(grid.pitch_y / case.pitch_y - 1) > .01:
        return 9.
    errors = []
    for true_origin, true_pitch, origin, pitch, count in (
            (case.origin_x, case.pitch_x, grid.origin_x, grid.pitch_x, case.cols),
            (case.origin_y, case.pitch_y, grid.origin_y, grid.pitch_y, case.rows)):
        lines = (true_origin + np.arange(count + 1) * true_pitch - origin) / pitch
        errors.append(np.abs(lines - np.round(lines)).max())
    return float(max(errors))
