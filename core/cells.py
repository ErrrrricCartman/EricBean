"""格子取色和背景判断。所有判断都在格子上做，不在像素上做。"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import ndimage
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.spatial import cKDTree
from scipy.special import ndtr
from skimage.color import deltaE_ciede2000, lab2rgb

from core.grid import STRIP, Grid, to_lab

SAMPLES = 9                 # 每格中央 50% 区域内每个方向的采样点数
LEAK_BELOW = 26.0           # 格宽小于它时做串色校正，包含 24 像素左右的模糊大格
IMPURE_SPREAD = 3.5         # 格内离散程度超过它算"颜色不纯"
FOUR_WAY = ndimage.generate_binary_structure(2, 1)      # 只连上下左右，不连斜角
EIGHT_WAY = ndimage.generate_binary_structure(2, 2)


def delta_e(a, b) -> np.ndarray:
    """ΔE2000，支持广播。"""
    return deltaE_ciede2000(np.asarray(a, np.float64), np.asarray(b, np.float64))


def pairwise_delta_e(a, b) -> np.ndarray:
    """CIEDE2000 会同时生成几十个浮点矩阵。按比较对数限制临时内存，保留双向计算。"""
    a, b = np.asarray(a), np.asarray(b)
    rows = max(1, 48_000 // max(1, len(b)))
    if len(a) <= rows:
        return delta_e(a[:, None], b[None])
    result = np.empty((len(a), len(b)), np.float64)
    for start in range(0, len(a), rows):
        result[start:start + rows] = delta_e(a[start:start + rows, None], b[None])
    return result


def flatten_alpha(image: np.ndarray, matte=(255, 0, 255)) -> np.ndarray:
    """RGBA 合成到纯色底上。检测网格时用洋红底，这样白色主体和透明区之间也有边界。"""
    if image.shape[2] == 3:
        return image
    alpha = image[..., 3:].astype(np.float32) / 255
    return (image[..., :3] * alpha + np.array(matte, np.float32) * (1 - alpha)).round().astype(np.uint8)


@dataclass
class Cells:
    """整张图按网格切出来的格子。下标 [r, c] 对应格线序号 first_row + r、first_col + c。"""
    grid: Grid
    first_row: int
    first_col: int
    lab: np.ndarray         # rows × cols × 3，格子颜色（各通道中位数）
    spread: np.ndarray      # rows × cols，格内离散程度
    alpha: np.ndarray       # rows × cols，0~1
    noise: float = 0.       # 压缩噪声强度（0~255 级），只有小格图才估计

    @property
    def shape(self):
        return self.spread.shape

    def rgb(self) -> np.ndarray:
        return (lab2rgb(self.lab.astype(np.float64)) * 255).round().clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 取色

def _cell_range(origin: float, pitch: float, low: float, high: float) -> tuple[int, int]:
    """中央 50% 区域完整落在 [low, high] 内的格子序号范围 [first, last]。"""
    first = int(np.ceil((low - origin) / pitch - .25 - 1e-6))
    last = int(np.floor((high - origin) / pitch - .75 + 1e-6))
    return first, last


def _sample_positions(origin: float, pitch: float, first: int, count: int, limit: int) -> np.ndarray:
    """每格中央 50% 内的像素下标，count × n。位置直接由 起点 + 序号 × 格宽 算出。"""
    n = int(np.clip(np.floor(pitch * .5), 1, SAMPLES))
    inside = .5 + (np.arange(n) + .5 - n / 2) / n * .5
    return np.floor(origin + (first + np.arange(count)[:, None] + inside) * pitch).astype(int).clip(0, limit - 1)


def sample_cells(image: np.ndarray, grid: Grid, roi=None) -> Cells:
    """读取网格覆盖到的所有格子（包括主体外的背景格）。image 为 RGB 或 RGBA uint8。"""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, width, height)
    first_col, last_col = _cell_range(grid.origin_x, grid.pitch_x, x0, x1)
    first_row, last_row = _cell_range(grid.origin_y, grid.pitch_y, y0, y1)
    cols, rows = last_col - first_col + 1, last_row - first_row + 1
    if cols < 1 or rows < 1:
        raise ValueError("网格范围内没有完整的格子")
    xs = _sample_positions(grid.origin_x, grid.pitch_x, first_col, cols, width)
    ys = _sample_positions(grid.origin_y, grid.pitch_y, first_row, rows, height)
    picked = image[ys.ravel()][:, xs.ravel()]
    rgb = picked[..., :3]
    lab = to_lab(rgb).reshape(rows, ys.shape[1], cols, xs.shape[1], 3).transpose(0, 2, 1, 3, 4).reshape(rows, cols, -1, 3)
    colour = np.median(lab, axis=2)
    spread = np.percentile(np.linalg.norm(lab - colour[:, :, None], axis=3), 80, axis=2)
    alpha = np.ones((rows, cols))
    if image.shape[2] == 4:
        values = picked[..., 3].reshape(rows, ys.shape[1], cols, xs.shape[1]).transpose(0, 2, 1, 3)
        alpha = np.median(values.reshape(rows, cols, -1), axis=2) / 255
    cells = Cells(grid, first_row, first_col, colour, spread, alpha)
    small = max(grid.pitch_x, grid.pitch_y) < LEAK_BELOW and min(grid.pitch_x, grid.pitch_y) >= 4
    if small and image.shape[2] == 3 and not _is_crisp(image):
        cells = correct_leak(image, cells)
    return cells


def _is_crisp(image: np.ndarray) -> bool:
    """相邻像素大多完全相同，说明是没有模糊、没有 JPEG 压缩的像素图，不需要校正。"""
    return float((image[:, 1:] == image[:, :-1]).all(axis=2).mean()) > .75


# ---------------------------------------------------------------- 小格串色校正

TO_YCC = np.array([[.299, .587, .114], [-.168736, -.331264, .5], [.5, -.418688, -.081312]])


def _blur_matrix(origin: float, pitch: float, first: int, count: int, low: int, high: int, sigma: float,
                 snap: bool = False) -> np.ndarray:
    """像素数 × 格数：每个像素的颜色由各格颜色按什么比例混合而成（高斯模糊模型）。"""
    edges = origin + (first + np.arange(count + 1)) * pitch
    if snap:
        edges = np.rint(edges)
    edges[0], edges[-1] = -np.inf, np.inf
    return np.diff(ndtr((edges[None] - (np.arange(low, high)[:, None] + .5)) / sigma), axis=1)


def _halve_and_restore(matrix: np.ndarray, start: int) -> np.ndarray:
    """JPEG 4:2:0 对色度做的事：每 2 个像素取平均，解码时再按 3:1 插值放大回来。"""
    if start % 2:                                       # 对齐到原图的偶数像素
        matrix = np.vstack([matrix[:1], matrix])
    if len(matrix) % 2:
        matrix = np.vstack([matrix, matrix[-1:]])
    half = (matrix[::2] + matrix[1::2]) / 2
    before, after = np.vstack([half[:1], half[:-1]]), np.vstack([half[1:], half[-1:]])
    restored = np.empty_like(matrix)
    restored[::2], restored[1::2] = .75 * half + .25 * before, .75 * half + .25 * after
    return restored[start % 2:]


def _unmix(planes, size: tuple[int, int], grid: Grid, rows: tuple[int, int], cols: tuple[int, int], top: int, left: int,
           sigma: float, halved: bool, snap: bool = False):
    """在给定模糊半径下解出每格颜色，返回 (每格颜色, 各通道平均残差)。

    planes 逐个给出每个通道的 高 × 宽 图；用生成器现算现给时，内存里同时只有一个通道。
    """
    height, width = size
    by_row = _blur_matrix(grid.origin_y, grid.pitch_y, rows[0], rows[1], top, top + height, sigma, snap)
    by_col = _blur_matrix(grid.origin_x, grid.pitch_x, cols[0], cols[1], left, left + width, sigma, snap)
    if halved:
        by_row = _halve_and_restore(by_row, top)[:height]
        by_col = _halve_and_restore(by_col, left)[:width]

    def inverse(m):         # 最小二乘的正规方程；极小的对角项防止边缘残缺格子导致奇异
        return np.linalg.solve(m.T @ m + 1e-6 * np.eye(m.shape[1]), m.T)

    solve_row, solve_col = inverse(by_row), inverse(by_col)
    colours, residual = [], []
    for plane in planes:
        colours.append(solve_row @ plane @ solve_col.T)
        gap = by_row @ colours[-1] @ by_col.T
        gap -= plane
        residual.append(np.abs(gap, out=gap).mean())
        del plane, gap                                  # 先放掉，再去算下一个通道
    return np.stack(colours), np.array(residual)


def _denoise_chroma(lab: np.ndarray) -> np.ndarray:
    """小格 JPEG 色度噪声较大。用图中亮度相近的重复颜色做轻量校正，保留原亮度。"""
    flat = lab.reshape(-1, 3)
    # 先合并相同的量化值，避免大块纯色令近邻搜索退化。只借用色度，不跨空间平滑。
    bins, index, count = np.unique(np.rint(flat), axis=0, return_inverse=True, return_counts=True)
    index = index.ravel()
    if len(bins) < 8:
        return lab
    coords = bins * [2.5, 1., 1.]
    tree = cKDTree(coords)
    correction = np.zeros_like(bins)
    for start in range(0, len(bins), 2048):
        part = slice(start, start + 2048)
        dist, near = tree.query(coords[part], k=min(32, len(bins)), distance_upper_bound=12.)
        near = np.minimum(near, len(bins) - 1)
        weight = np.exp(-dist ** 2 / 72) * np.minimum(count[near], 8)
        total = weight.sum(axis=1)
        mean = np.einsum("ij,ijk->ik", weight, bins[near]) / total[:, None]
        correction[part, 1:] = np.where((total >= 7)[:, None], mean[:, 1:] - bins[part, 1:], 0)
    return (flat + .65 * correction[index]).reshape(lab.shape)


def correct_leak(image: np.ndarray, cells: Cells) -> Cells:
    """格子很小时，模糊和 JPEG 色度减半会让相邻格子的颜色互相渗透，取中央的中位数也躲不开。

    做法：把图片看成"每格一个纯色，再做一次高斯模糊"，亮度和色度各选一个最能还原原图的
    模糊半径，用格子范围内的全部像素做最小二乘，直接解出每格原来的颜色。
    模糊半径在图中央最多 24×24 格的小块上选，选定后整图只解一次。
    """
    grid, (rows, cols) = cells.grid, cells.shape

    def window(first_row, row_count, first_col, col_count):
        top, left = max(0, int(grid.y_line(first_row))), max(0, int(grid.x_line(first_col)))
        bottom = min(image.shape[0], int(np.ceil(grid.y_line(first_row + row_count))))
        right = min(image.shape[1], int(np.ceil(grid.x_line(first_col + col_count))))

        def plane(channel):
            values = np.empty((bottom - top, right - left))
            for start in range(top, bottom, STRIP):
                part = image[start:min(start + STRIP, bottom), left:right, :3].astype(np.float64) @ TO_YCC.T
                values[start - top:start - top + len(part)] = part[..., channel]
            return values

        return plane, ((bottom - top, right - left), grid, (first_row, row_count), (first_col, col_count), top, left)

    trial_rows, trial_cols = min(rows, 24), min(cols, 24)
    trial_plane, trial = window(cells.first_row + (rows - trial_rows) // 2, trial_rows, cells.first_col + (cols - trial_cols) // 2, trial_cols)
    whole_plane, whole = window(cells.first_row, rows, cells.first_col, cols)

    solved, residual = np.zeros((3, rows, cols)), np.zeros(3)
    luma = [(sigma, False) for sigma in np.arange(.3, 1.61, .1)]
    chroma = [(sigma, False) for sigma in np.arange(.6, 2.41, .15)] + [(sigma, True) for sigma in np.arange(.3, 1.61, .1)]
    # 亮度最优解达到旧搜索上限时，才在试算窗口检验较宽的模糊半径。
    # 仅在残差明显下降时启用，避免普通 JPEG 过度校正。
    pitch = min(grid.pitch_x, grid.pitch_y)
    extended = [(float(v), False) for v in np.arange(1.8, .32 * pitch, .25)]
    broad = False
    snap = False
    for channels, models in (([0], luma), ([1, 2], chroma)):
        samples = [trial_plane(c) for c in channels]

        def loss(model):
            return _unmix(samples, *trial, *model, snap=snap)[1].sum()

        best = min(models, key=loss)
        if extended and (broad or (channels == [0] and best == luma[-1])):
            candidate = min(extended, key=loss)
            if loss(candidate) < .96 * loss(best):
                best = candidate
                broad = True
        # 先按最近邻放大、再压成 JPEG 时，边缘实际在整数像素。仅当亮度残差
        # 明显降低时使用取整后的边界，让后续色度也采用同一几何位置。
        if channels == [0] and pitch < 12 and not broad:
            original_loss = loss(best)
            snap = True
            candidate = min(luma, key=loss)
            if loss(candidate) < .90 * original_loss:
                best = candidate
            else:
                snap = False
        solved[channels], residual[channels] = _unmix((whole_plane(c) for c in channels), *whole, *best, snap=snap)
    rgb = (np.moveaxis(solved, 0, 2) @ np.linalg.inv(TO_YCC).T / 255).clip(0, 1)
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
    if pitch < 10 and residual.sum() > 2:
        lab = _denoise_chroma(lab)
    return replace(cells, lab=lab, noise=float(residual.sum()))


# ---------------------------------------------------------------- 照片模式

def _to_linear(rgb):
    v = rgb.astype(np.float64) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def _to_srgb(v):
    return np.where(v <= .0031308, v * 12.92, 1.055 * np.maximum(v, 0) ** (1 / 2.4) - .055)


def _overlap_matrix(count: int, size: int) -> np.ndarray:
    """count × size：把 size 个像素均分成 count 份时，每份对每个像素的面积权重（每行和为 1）。"""
    edges = np.linspace(0, size, count + 1)
    pixel = np.arange(size)
    share = np.minimum(edges[1:, None], pixel + 1) - np.maximum(edges[:-1, None], pixel)
    share = np.maximum(share, 0)
    return share / share.sum(1, keepdims=True)


def sample_photo(image: np.ndarray, cols: int, roi=None) -> Cells:
    """照片模式：横向 cols 格，每格在线性 RGB 下做面积平均。"""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, width, height)
    part = image[y0:y1, x0:x1]
    cols = int(np.clip(cols, 1, min(500, x1 - x0)))
    rows = int(np.clip(round((y1 - y0) / (x1 - x0) * cols), 1, y1 - y0))
    by_row, by_col = _overlap_matrix(rows, y1 - y0), _overlap_matrix(cols, x1 - x0)
    alpha = part[..., 3] / 255 if part.shape[2] == 4 else np.ones(part.shape[:2])
    cover = by_row @ alpha @ by_col.T
    linear = np.stack([by_row @ (_to_linear(part[..., k]) * alpha) @ by_col.T for k in range(3)], -1)
    rgb = _to_srgb(linear / np.maximum(cover, 1e-6)[..., None]).clip(0, 1).astype(np.float32)
    grid = Grid((x1 - x0) / cols, (y1 - y0) / rows, float(x0), float(y0))
    return Cells(grid, 0, 0, cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab), np.zeros((rows, cols)), cover)


# ---------------------------------------------------------------- 背景

@dataclass
class Island:
    """与主体不相连的小碎块。界面会全部标出来，由用户决定去留。"""
    cells: np.ndarray           # n × 2 的 [r, c]
    removed: bool               # 当前是否已按背景处理（颜色接近背景的默认去掉，其余默认保留）


@dataclass
class BackgroundResult:
    background: np.ndarray      # rows × cols bool
    islands: list[Island]
    samples: np.ndarray         # 背景色样本（Lab）
    full_bleed: bool            # 最外圈看起来就是图案，没有背景


def _border(shape) -> np.ndarray:
    ring = np.zeros(shape, bool)
    ring[0], ring[-1], ring[:, 0], ring[:, -1] = True, True, True, True
    return ring


def _background_samples(colours: np.ndarray, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最外圈颜色聚成最多 4 类，返回 (各类中位色, 各类占比)。"""
    pure = spread <= IMPURE_SPREAD
    if pure.sum() >= max(4, .2 * len(colours)):
        colours = colours[pure]
    if len(colours) > 600:
        colours = colours[np.linspace(0, len(colours) - 1, 600).astype(int)]
    if len(colours) < 2:
        return colours, np.ones(len(colours))
    distance = pairwise_delta_e(colours, colours)
    tree = linkage(squareform((distance + distance.T) / 2, checks=False), "average")
    labels = fcluster(tree, 5.0, "distance")
    if labels.max() > 4:
        labels = fcluster(tree, 4, "maxclust")
    groups = [colours[labels == k] for k in np.unique(labels)]
    return np.array([np.median(g, axis=0) for g in groups]), np.array([len(g) for g in groups]) / len(colours)


def find_background(cells: Cells, strength: float = .5, forced_background=None, forced_pattern=None) -> BackgroundResult:
    """从最外圈向里蔓延找背景。

    strength 0~1：越大越容易判为背景，0 表示完全不去背景。
    forced_*：用户手动标记的 bool 数组，优先级最高。自动判断完之后才套用，所以点哪格就只改哪格。
    """
    shape = cells.shape
    nothing = np.zeros(shape, bool)
    forced_background = nothing if forced_background is None else forced_background
    forced_pattern = nothing if forced_pattern is None else forced_pattern
    empty = np.zeros((0, 3))

    looks_like = nothing
    if (cells.alpha < .5).any():                        # 有透明通道：直接用透明度
        background, samples, full_bleed = cells.alpha < .5, empty, False
    elif strength <= 0:
        background, samples, full_bleed = nothing.copy(), empty, False
    else:
        background, looks_like, samples, full_bleed = _flood(cells, strength)

    islands = []
    # 碎块只按自动判断的结果找，用户改过去留之后仍然列出来，这样还能改回去
    for members in _small_components(~background):
        r, c = members[:, 0], members[:, 1]
        # 四面都是背景、颜色又接近背景的孤立小块，多半是背景圆点或阴影的残留
        if looks_like[r, c].mean() > .5:
            background[r, c] = True
        islands.append(Island(members, False))
    background = (background | forced_background) & ~forced_pattern
    for island in islands:
        island.removed = bool(background[island.cells[:, 0], island.cells[:, 1]].all())
    return BackgroundResult(background, islands, samples, full_bleed)


def _flood(cells: Cells, strength: float):
    lab, shape, ring = cells.lab, cells.shape, _border(cells.shape)
    scale = 2 * strength                                # 0.5 对应下面这些默认阈值
    # 格子很小的压缩图，格子颜色本身就有误差，阈值按噪声强度放宽
    near_sample = (6 + .3 * cells.noise) * scale
    near_neighbour = (3 + .2 * cells.noise) * scale
    ceiling = 16 * scale

    samples, _ = _background_samples(lab[ring], cells.spread[ring])
    to_sample = pairwise_delta_e(lab.reshape(-1, 3), samples).min(1).reshape(shape)
    # 最外圈大多数格子都离这 4 类背景色很远，说明颜色杂乱、图案铺满全图，没有背景可去
    full_bleed = bool((to_sample[ring] > near_sample).mean() > .5)
    if full_bleed:
        return np.zeros(shape, bool), np.zeros(shape, bool), samples, True

    similar = _similar_hue(lab, samples, scale, cells.noise)
    impure = (cells.spread > IMPURE_SPREAD) & similar
    by_sample = to_sample < near_sample
    may_drift = to_sample < ceiling
    # 右侧、下方邻居的色差，用于判断渐变是否连续
    step_right = delta_e(lab[:, 1:], lab[:, :-1]) < near_neighbour
    step_down = delta_e(lab[1:], lab[:-1]) < near_neighbour

    background = ring & (by_sample | may_drift | impure)
    while True:
        touching = np.zeros(shape, bool)                # 只看上下左右四个方向
        touching[1:] |= background[:-1]
        touching[:-1] |= background[1:]
        touching[:, 1:] |= background[:, :-1]
        touching[:, :-1] |= background[:, 1:]
        smooth = np.zeros(shape, bool)
        smooth[1:] |= background[:-1] & step_down
        smooth[:-1] |= background[1:] & step_down
        smooth[:, 1:] |= background[:, :-1] & step_right
        smooth[:, :-1] |= background[:, 1:] & step_right
        fresh = ~background & ((touching & (by_sample | impure)) | (smooth & may_drift))
        if not fresh.any():
            return background, may_drift | similar, samples, full_bleed
        background |= fresh


def _similar_hue(lab: np.ndarray, samples: np.ndarray, scale: float, noise: float) -> np.ndarray:
    """颜色不纯的格子是否像"背景 + 阴影 / 圆点"：不比背景更鲜艳，色相接近，也没有黑到像轮廓。"""
    result = np.zeros(lab.shape[:2], bool)
    for light, a, b in samples:
        chroma_offset = np.hypot(lab[..., 1] - a, lab[..., 2] - b)
        darker = light - lab[..., 0]
        result |= (chroma_offset < (9 + .3 * noise) * scale) & (darker > -12 * scale) & (darker < 32 * scale)
    return result


def _small_components(pattern: np.ndarray) -> list[np.ndarray]:
    """不与最大主体相连（斜角也算相连）的小碎块。"""
    labels, count = ndimage.label(pattern, EIGHT_WAY)
    if count < 2:
        return []
    sizes = np.bincount(labels.ravel())[1:]
    limit = max(4, .02 * sizes.max())
    return [np.argwhere(labels == i + 1) for i in np.argsort(-sizes, kind="stable")[1:] if sizes[i] <= limit]


def resize_outline(background: np.ndarray, step: int) -> tuple[np.ndarray, bool]:
    """图案外扩一圈（step=1）或缩小一圈（step=-1）。返回 (新的背景, 外扩时是否有地方被边缘挡住)。

    一圈只算上下左右直接挨着的格子，斜角不算：10×10 的方块变成 12×12 去掉四个顶点，再缩小正好变回来。
    只动外轮廓，图案内部的空洞保持原样。
    """
    if background.all():
        raise ValueError("还没有图案，不能外扩或缩小")
    padded = np.pad(background, 1, constant_values=True)
    labels, _ = ndimage.label(padded, FOUR_WAY)
    outside = labels == labels[0, 0]
    inner = (slice(1, -1), slice(1, -1))
    if step > 0:
        ring = outside & ndimage.binary_dilation(~padded, FOUR_WAY)
        return background & ~ring[inner], bool((ring & _border(ring.shape)).any())
    result = background | ndimage.binary_dilation(outside, FOUR_WAY)[inner]
    if result.all():
        raise ValueError("再缩小就没有图案了")
    return result, False
