"""读现成的拼豆图纸：带格线、每格写着色号的图片 → 可以继续改的图纸。

顺序：找格线 → 找图纸范围（去掉坐标、标题和用量表）→ 每格读底色和文字 → 底色与文字互相印证，定色号。
文字只在色卡已有的色号里挑，不做通用文字识别；格子太小、看不清字时只按底色配。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy import ndimage

from core import glyphs
from core.cells import FOUR_WAY, Cells, delta_e, find_background, pairwise_delta_e
from core.grid import Grid, to_lab
from core.palette import Palette, cluster_colours

EMPTY = -1
MIN_PITCH = 7                   # 格子再小就读不了
TEXT_PITCH = 15                 # 格子至少这么大才认字
SMALL_PITCH = 24                # 格子比这小时，字按原始像素大小比对
CLEAR_PITCH = 20                # 格子小于这么多像素时，约 3% 的图会有颜色认成相近色号，图上颜色和色卡有偏差时约两成（种子 101～106），要提醒核对
CALM = .2                       # 笔画少到这个程度的位置才可能有格线（0 = 最少处，1 = 最多处）
PLAIN = 20                      # 颜色差这么多（满分 40）才算明显的线，压缩噪点到不了
HALVED = .5                     # 按一半格宽重新对线，得分有原来的这么多倍，才认定格宽认大了一倍。认大的都在 .65 以上，没认大的都在 .03 以下（种子 101～106、111～113）
SPREAD = 2                      # 归类时允许的色差，是这张图同色格子自身不均匀程度的几倍
EXACT = .3                      # 图上的颜色和色卡差得再小，也按差了这么多来算
CLOSE = .06                     # 整种颜色的前两名色号只差这么点时，提示核对这一整种
CLOSE_SMALL = .25               # 同上，格子小的时候用（_refine_small 的分数尺度不同）
FONT_TRIES, MORE_TRIES = 6, 4   # 小格子细读时，从最像的几种常用字体、不常用字体开始调
SURE = .62                      # 文字吻合度低于它就提示核对


@dataclass
class Sheet:
    """图纸上读到的内容，还没配色号。行列从图纸第一格数起。"""
    grid: Grid
    cells: Cells                # 每格底色
    text: np.ndarray            # rows × cols，格子里有没有字
    vectors: np.ndarray         # 有字的格子的字形（按行优先顺序）
    ratios: np.ndarray
    background: np.ndarray      # rows × cols，空格
    inks: np.ndarray | None = None      # 格子小的时候：有字的格子里每个像素的墨迹浓淡 0~255，不缩放、不裁剪


@dataclass
class Reading:
    beads: np.ndarray           # rows × cols，色卡下标，-1 为空
    classes: np.ndarray
    class_lab: np.ndarray
    brand: str | None           # 图纸用的是哪家色号；没读到字时为 None
    doubts: list[dict]          # 没把握的：row、col（图纸内）、bead、delta、count（整种颜色都没把握时有多少颗，单独一格为 1）、maybe（还可能是哪个色号，没有为 None）


# ---------------------------------------------------------------- 格线

def _row_map(rgb, compute, *args):
    """横向比较只依赖同一行。转置图也先切再复制，避免整图的多份 RGB 临时数组。"""
    rows = max(1, 131_072 // max(1, rgb.shape[1]))
    if len(rgb) <= rows:
        return compute(rgb, *args)
    result = np.empty(rgb.shape[:2], np.uint8)
    for start in range(0, len(rgb), rows):
        result[start:start + rows] = compute(rgb[start:start + rows], *args)
    return result


def _line_map(rgb: np.ndarray, pitch: float = 99) -> np.ndarray:
    return _row_map(rgb, _line_rows, pitch)


def _line_rows(rgb: np.ndarray, pitch: float) -> np.ndarray:
    """每个像素像不像竖线：比左右两侧都深，或都浅。取值 0~40。

    格子很小时只和紧挨着的比，否则两条格线正中间也会被当成线。"""
    image = np.ascontiguousarray(rgb[..., :3])
    best = np.zeros(image.shape[:2], np.uint8)
    for w in (2, 3, 5) if pitch >= 16 else (2,):
        middle, left, right = (np.ascontiguousarray(image[:, a:b]) for a, b in ((w, -w), (0, -2 * w), (2 * w, None)))
        light = cv2.min(cv2.subtract(middle, left), cv2.subtract(middle, right))
        dark = cv2.min(cv2.subtract(left, middle), cv2.subtract(right, middle))
        best[:, w:-w] = cv2.max(best[:, w:-w], _strongest(cv2.max(light, dark)))
    return np.minimum(best, 40)


def _strongest(image: np.ndarray) -> np.ndarray:
    a, b, c = cv2.split(image)
    return cv2.max(cv2.max(a, b), c)


def _edge_map(rgb: np.ndarray) -> np.ndarray:
    return _row_map(rgb, _edge_rows)


def _edge_rows(rgb: np.ndarray) -> np.ndarray:
    """颜色突变的竖边，给没有画格线的图纸用。"""
    image = np.ascontiguousarray(rgb[..., :3])
    edge = np.zeros(image.shape[:2], np.uint8)
    edge[:, 1:] = _strongest(cv2.absdiff(np.ascontiguousarray(image[:, 1:]), np.ascontiguousarray(image[:, :-1])))
    return np.minimum(edge, 40)


def _periods(profile: np.ndarray, count: int = 4) -> list[tuple[float, float]]:
    """自相关找周期，返回 [(周期, 强度)]，强的在前。"""
    flat = profile - ndimage.uniform_filter1d(profile, 31)
    size = len(flat)
    if size < 4 * MIN_PITCH or not flat.any():
        return []
    spectrum = np.fft.rfft(flat, 2 * size)
    wave = np.fft.irfft(abs(spectrum) ** 2)[:size // 2]
    wave /= wave[0]
    peaks = [i for i in range(MIN_PITCH, len(wave) - 1) if wave[i] > wave[i - 1] and wave[i] >= wave[i + 1] and wave[i] > .12]
    if not peaks:
        return []
    top = max(wave[i] for i in peaks)
    good = [i for i in peaks if wave[i] > .45 * top][:count]
    result = []
    for i in good:
        a, b, c = wave[i - 1:i + 2]
        result.append((i + .5 * (a - c) / (a - 2 * b + c - 1e-9), float(b)))
    return result


def _calm(busy: np.ndarray, pitch: float) -> np.ndarray:
    """哪些位置在两行字之间。字写得宽时，相邻格子的横笔画会连成一条线，不排除就会把格线认到文字正中间。

    busy：每个位置上文字笔画的多少。整张没写字时起伏很小，哪里都行。"""
    bins = int(np.clip(pitch, 4, 20))                           # 不比像素更细，否则有的档一个像素都没有
    phase = ((np.arange(len(busy)) + .5) / pitch % 1 * bins).astype(int)
    count = np.bincount(phase, minlength=bins)
    folded = np.bincount(phase, busy, bins) / np.maximum(count, 1)
    low, high = folded[count > 0].min(), folded.max()
    return np.ones(len(busy), bool) if low > .5 * high else (folded < low + CALM * (high - low))[phase]


def _comb(profile: np.ndarray, pitch: float) -> tuple[float, float, float]:
    """在 pitch 附近精调格宽和起点，返回 (格宽, 起点, 得分)。

    得分看最弱的那一组线（每隔 2 条、3 条分组）：格宽取成真值的一半或三分之一时，总有一组线落空。"""
    size = len(profile)
    x = np.arange(size) + .5
    flat = profile - profile.mean()
    pitches = pitch * np.linspace(.985, 1.015, 201)
    power = sum(abs(np.array([flat @ np.exp(-2j * np.pi * n * x / p) for p in pitches])) for n in (1, 2, 3))
    best = float(pitches[power.argmax()])
    smooth = ndimage.maximum_filter1d(profile, 3)

    def level(o, p):
        at = np.arange(np.ceil(-o / p), (size - o) / p) * p + o
        return smooth[at.astype(int).clip(0, size - 1)]

    origins = np.arange(0, best, .5)
    levels = np.array([level(o, best).mean() for o in origins])
    top = levels >= levels.max() * .98
    origin = float(origins[levels.argmax()] if top.sum() > 6 else origins[top].mean() if np.ptp(origins[top]) < 4 else origins[levels.argmax()])
    for _ in range(3):                                          # 各条线的实际位置做最小二乘
        k = np.arange(np.ceil(-origin / best), np.floor((size - 1 - origin) / best) + 1)
        reach = max(2, int(best * .1))
        found, weight = [], []
        for n in k:
            centre = int(n * best + origin)
            low, high = max(0, centre - reach), min(size, centre + reach + 1)
            part = profile[low:high]
            found.append((part * (np.arange(low, high) + .5)).sum() / (part.sum() + 1e-9))
            weight.append(part.max(initial=0))
        weight = np.array(weight)
        keep = weight > .3 * np.percentile(weight, 80) + 1e-6
        if keep.sum() < 3:
            break
        best, origin = np.polyfit(k[keep], np.array(found)[keep], 1, w=np.sqrt(weight[keep]))
    lines = level(origin, best)
    strong = np.nonzero(lines > max(.003, .3 * np.percentile(lines, 65)))[0]
    if len(strong) < 4:
        return float(best), float(origin), 0.
    lines = lines[strong[0]:strong[-1] + 1]                     # 只看图纸那一段，页边空白不算
    weakest = min(lines[i::n].mean() for n in (2, 3) for i in range(n) if len(lines[i::n]))
    return float(best), float(origin), float(weakest - np.median(levels))


def _on_text(fit: tuple[float, float, float], busy: np.ndarray) -> bool:
    """定出来的线是不是正好压在文字上。"""
    lines = np.arange(fit[1] % fit[0], len(busy), fit[0]).astype(int)
    return bool(ndimage.binary_dilation(_calm(busy, fit[0]))[lines].mean() <= .5)


def _strokes(image: np.ndarray, length: float, least: int = 7) -> np.ndarray:
    """只留下够长的竖线，去掉文字的笔画。"""
    solid = (image > least).astype(np.uint8)
    solid = cv2.dilate(solid, np.ones((3, 1), np.uint8))        # 虚线、压缩噪点造成的小断口
    return cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((max(5, int(length)) | 1, 1), np.uint8))


def _fit_lines(rgb: np.ndarray, turned: np.ndarray, maker, busy) -> Grid | None:
    """busy：横向、纵向每个位置上文字笔画的多少，用来防止把文字认成格线。"""
    across, down = maker(rgb), maker(turned)
    fine = None
    first, second = _periods(across.mean(0)), _periods(down.mean(0))
    tried: list[float] = []
    fitted: list[Grid] = []
    redone: list[Grid] = []                                     # 去掉文字的位置重新定的
    for pitch, _ in sorted(first + second, key=lambda p: -p[1]):
        if pitch < MIN_PITCH or any(abs(pitch / t - 1) < .02 for t in tried):
            continue
        tried.append(pitch)
        maps = across, down
        if pitch < 16 and maker is _line_map:
            maps = fine = fine or (_line_map(rgb, pitch), _line_map(turned, pitch))
        profiles = [_strokes(m, 1.15 * pitch).mean(0, dtype=np.float32) for m in maps]
        fits = [_comb(p, pitch) for p in profiles]
        again = maker is _edge_map or any(_on_text(f, b) for f, b in zip(fits, busy))
        if again:
            fits = [_comb(p * _calm(b, f[0]), pitch) for p, b, f in zip(profiles, busy, fits)]
        (px, ox, sx), (py, oy, sy) = fits
        if abs(px / py - 1) > .04 or min(sx, sy) <= 0:
            continue
        (redone if again else fitted).append(Grid(px, py, ox, oy, min(sx, sy)).normalized())
    fitted = fitted or redone                                   # 有一个本来就没压着文字，就不用重新定的
    if not fitted:
        return None
    top = max(g.score for g in fitted)                          # 真格宽的整数倍也都压在线上，所以取够好的里面最小的
    return min((g for g in fitted if g.score > .35 * top), key=lambda g: g.pitch_x)


def _halved(rgb: np.ndarray, turned: np.ndarray, grid: Grid, busy) -> Grid | None:
    """格宽是不是认大了一倍；是就返回对半分的格线，证据不够返回 None。

    格子又小、颜色又被压缩过时，按颜色深浅找到的线隔一条清楚一条淡，会把两格认成一格。真是大格子的话，
    格子正中间只有文字的短笔画，不会有四分之三格那么长的线；认大了一倍，正中间的长线就和格线处一样多。
    横竖两个方向都要满足，新的线也不能压在文字上。"""
    fits = []
    for view, pitch, text in ((rgb, grid.pitch_x, busy[0]), (turned, grid.pitch_y, busy[1])):
        if pitch < 2 * MIN_PITCH:
            return None
        # 长度要有四分之三格：压缩噪点会把字的竖笔画拉长到半格多
        profile = _strokes(_edge_map(view), .75 * pitch, PLAIN).mean(0, dtype=np.float32)
        half = _comb(profile, pitch / 2)                        # 得分看两组线里弱的那一组，正好就是新添的线
        if half[2] <= 0 or _on_text(half, text):                # 绝大多数图到这里就结束了
            return None
        whole = _comb(profile, pitch)                           # 和同一份长线上重新对的整格比，原来的格宽本身可能偏了几个百分点
        if half[2] < HALVED * whole[2] or abs(2 * half[0] / whole[0] - 1) > .02:
            return None
        fits.append(half)
    (px, ox, sx), (py, oy, sy) = fits
    if abs(px / py - 1) > .04:
        return None
    return Grid(px, py, ox - .5, oy - .5, min(sx, sy)).normalized()     # 颜色突变记在两个像素交界的右边那个上，线的中心要往回半个像素


def find_grid(rgb: np.ndarray) -> Grid | None:
    """找图纸的格线。找不到返回 None。"""
    turned = rgb.transpose(1, 0, 2)
    busy = _edge_map(turned).mean(1), _edge_map(rgb).mean(1)    # 横向、纵向每个位置上笔画的多少
    line = _fit_lines(rgb, turned, _line_map, busy)
    if not line or line.score <= .2:
        edge = _fit_lines(rgb, turned, _edge_map, busy)         # 没画格线，或者线很淡：改看颜色交界，哪种清楚用哪种
        if edge and line:                                       # 格宽差出一截的，大的多半是真格宽的整数倍
            ratio = edge.pitch_x / line.pitch_x
            if edge.score > line.score * (.35 if ratio < .7 else 1 / .55) and ratio < 1.5:
                line = edge
        line = line or edge
        if not line or line.score <= .012:
            return None
    while finer := _halved(rgb, turned, line, busy):            # 认成四倍的要分两次
        line = finer
    return line


# ---------------------------------------------------------------- 图纸范围

def _sides(marks: np.ndarray, lines: np.ndarray, starts: np.ndarray, pitch: float) -> np.ndarray:
    """(线 × 段)：每条竖线在每一行格子里画了多长，0~1。"""
    reach = max(1, int(round(pitch * .06)))
    wide = cv2.dilate(marks, np.ones((1, 2 * reach + 1), np.uint8))
    height, width = marks.shape
    total = np.vstack([np.zeros((1, width), np.float32), np.cumsum(wide, 0, dtype=np.float32)])
    low = (starts[:-1] + pitch * .1).round().astype(int).clip(0, height)
    high = (starts[1:] - pitch * .1).round().astype(int).clip(0, height)
    x = lines.astype(int)
    inside = (x >= 0) & (x < width)
    share = (total[high] - total[low])[:, x.clip(0, width - 1)] / np.maximum(high - low, 1)[:, None]
    return (share * inside).T


def _main_block(mask: np.ndarray, joined: np.ndarray, least: float = .14, lined: bool = True):
    """最大一块连着的格子的行列范围；只沾到一点边的行列（坐标、图例）不算。"""
    labels, count = ndimage.label(joined, FOUR_WAY)
    if not count:
        return None
    main = (labels == np.bincount(labels.ravel())[1:].argmax() + 1) & mask

    def span(axis):
        busy = main.sum(axis)
        blocks, _ = ndimage.label(ndimage.binary_closing(np.pad(busy > least * busy.max(), 2), np.ones(3))[2:-2])
        at = np.nonzero(blocks == np.bincount(blocks, busy * (blocks > 0)).argmax())[0]
        return int(at[0]), int(at[-1] + 1)

    if not main.any():
        return None
    (top, bottom), (left, right) = span(1), span(0)
    if lined and np.median(main[top:bottom, left:right].mean(1)) > .8:    # 格线画满了整张图纸，那最外面的行列也该是满的
        row = np.nonzero(main[:, left:right].mean(1)[top:bottom] > .5)[0] + top
        col = np.nonzero(main[top:bottom].mean(0)[left:right] > .5)[0] + left
        top, bottom, left, right = int(row[0]), int(row[-1] + 1), int(col[0]), int(col[-1] + 1)
    return top, bottom, left, right, float(main[top:bottom, left:right].mean())


def _extent(rgb: np.ndarray, grid: Grid):
    """按格线找图纸范围：(行起, 行止, 列起, 列止, 有格线的比例)，止不含。"""
    height, width = rgb.shape[:2]
    cols = np.arange(np.ceil(-grid.origin_x / grid.pitch_x - .1), np.floor((width - grid.origin_x) / grid.pitch_x + .1) + 1)
    rows = np.arange(np.ceil(-grid.origin_y / grid.pitch_y - .1), np.floor((height - grid.origin_y) / grid.pitch_y + .1) + 1)
    if len(cols) < 3 or len(rows) < 3:
        return None
    turned = rgb.transpose(1, 0, 2)
    upright = _strokes(np.maximum(_line_map(rgb, grid.pitch_x), _edge_map(rgb)), .62 * grid.pitch_y)
    level = _strokes(np.maximum(_line_map(turned, grid.pitch_y), _edge_map(turned)), .62 * grid.pitch_x)
    v = _sides(upright, grid.x_line(cols), grid.y_line(rows), grid.pitch_y) > .5          # 竖线 × 行
    h = _sides(level, grid.y_line(rows), grid.x_line(cols), grid.pitch_x) > .5            # 横线 × 列
    solid = (v[:-1].astype(int) + v[1:]).T + h[:-1] + h[1:] >= 3
    joined = ndimage.binary_closing(np.pad(solid, 2), np.ones((3, 3)))[2:-2, 2:-2]
    block = _main_block(solid, joined)
    if block is None:
        return None
    top, bottom, left, right, share = block
    return int(rows[0]) + top, int(rows[0]) + bottom, int(cols[0]) + left, int(cols[0]) + right, share


# ---------------------------------------------------------------- 逐格读

def _patches(rgb: np.ndarray, grid: Grid, rows: tuple[int, int], cols: tuple[int, int], side: int) -> np.ndarray:
    """每格重采样成 side × side，得到 (行, 列, side, side, 3)。"""
    n_rows, n_cols = rows[1] - rows[0], cols[1] - cols[0]
    fx, fy = side / grid.pitch_x, side / grid.pitch_y
    left, top = grid.x_line(cols[0]), grid.y_line(rows[0])
    # 输出像素中心 → 原图像素中心
    matrix = np.array([[1 / fx, 0, left + .5 / fx - .5], [0, 1 / fy, top + .5 / fy - .5]], np.float64)
    flat = cv2.warpAffine(rgb[..., :3], matrix, (n_cols * side, n_rows * side),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return flat.reshape(n_rows, side, n_cols, side, 3).transpose(0, 2, 1, 3, 4)


def _read_patches(patches: np.ndarray, pitch: float):
    """每格的底色、底色不均匀程度、有没有字，以及字形；格子小时还有原始大小的墨迹。"""
    rows, cols, side = patches.shape[:3]
    at = (np.arange(side) + .5) / side
    y, x = np.meshgrid(at, at, indexing="ij")
    edge = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    # 只取上下两条：色号写得宽，左右两侧常被字占住。格子小的时候格线会渗进来，往里让一点
    inset = max(.11, 1 / pitch)
    level = np.minimum(y, 1 - y)
    ring = (level > inset) & (level < inset + .13) & (edge > .11)
    middle = (y > .2) & (y < .8) & (x > .07) & (x < .93)
    flat = patches.reshape(rows * cols, side, side, 3)
    colours, spread = np.empty((len(flat), 3)), np.empty(len(flat))
    text, vectors, ratios, inks = np.zeros(len(flat), bool), [], [], []
    kernel = max(2, int(middle.sum() * .03))
    small = TEXT_PITCH <= pitch < SMALL_PITCH
    for start in range(0, len(flat), 512):
        part = flat[start:start + 512].astype(np.float32)
        around = part[:, ring]
        base = np.median(around, axis=1)
        colours[start:start + 512] = base
        spread[start:start + 512] = np.median(abs(around - base[:, None]).max(-1), axis=1)
        offset = part - base[:, None, None]
        distance = np.linalg.norm(offset, axis=3)
        inner = distance[:, middle]
        strong = np.partition(inner, -kernel, axis=1)[:, -kernel]
        for i in np.nonzero(strong >= 38)[0]:
            weight = middle & (distance[i] >= .85 * strong[i])
            ink_colour = offset[i][weight].mean(0)
            ink = (offset[i] @ ink_colour / (ink_colour @ ink_colour + 1e-6)).clip(0, 1) * middle
            whole = (ink * 255).astype(np.uint8) if small else None
            if max(ink[:, x[0] < .13].max(), ink[:, x[0] > .87].max(), ink[y[:, 0] < .26].max(), ink[y[:, 0] > .74].max()) > .35:
                labels, _ = ndimage.label(ink > .35)            # 贴着格边、又不在中间高度的是格线，不是字
                for k, box in enumerate(ndimage.find_objects(labels), 1):
                    if box[1].stop <= .13 * side or box[1].start >= .87 * side or box[0].stop <= .3 * side or box[0].start >= .7 * side:
                        ink[labels == k] = 0
            if not .012 < (ink > .45).mean() < .45:
                continue
            shape = glyphs.normalize(ink)
            if shape is None:
                continue
            text[start + i] = True
            vectors.append(shape[0]), ratios.append(shape[1]), inks.append(whole)
    return (colours.reshape(rows, cols, 3), spread.reshape(rows, cols), text.reshape(rows, cols),
            np.array(vectors, np.float32).reshape(-1, glyphs.SIZE[0] * glyphs.SIZE[1]), np.array(ratios, np.float32), np.array(inks) if small and inks else None)


def _occupied(rgb: np.ndarray, grid: Grid, side: int):
    """没有格线时的图纸范围：有字、或者颜色和页面底色不同的格子连成的最大一块。"""
    height, width = rgb.shape[:2]
    cols = int(np.ceil(-grid.origin_x / grid.pitch_x - .1)), int(np.floor((width - grid.origin_x) / grid.pitch_x + .1))
    rows = int(np.ceil(-grid.origin_y / grid.pitch_y - .1)), int(np.floor((height - grid.origin_y) / grid.pitch_y + .1))
    if min(cols[1] - cols[0], rows[1] - rows[0]) < 2 or (cols[1] - cols[0]) * (rows[1] - rows[0]) > 250_000:
        return None
    colours, spread, text, *_ = _read_patches(_patches(rgb, grid, rows, cols, side), min(grid.pitch_x, grid.pitch_y))
    page = np.median(np.concatenate([rgb[[0, -1]].reshape(-1, 3), rgb[:, [0, -1]].reshape(-1, 3)]), axis=0)
    busy = text | (spread < 12) & (abs(colours - page).max(2) > 14)
    block = _main_block(busy, busy, .03, False)
    return block and (rows[0] + block[0], rows[0] + block[1], cols[0] + block[2], cols[0] + block[3], block[4])


def _is_axis(colours: np.ndarray, text: np.ndarray, vectors: list, alike_below: float) -> bool:
    """这一行（列）是不是坐标：几乎每格有字、底色都一样，而字各不相同。"""
    if text.mean() < .78 or len(text) < 4:
        return False
    lab = to_lab(colours[None].round().astype(np.uint8))[0]
    if np.percentile(np.linalg.norm(lab - np.median(lab, 0), axis=1), 85) > 5:
        return False
    shapes = np.array([v for v in vectors if v is not None])
    alike = shapes @ shapes.T
    return float(np.median(alike[np.triu_indices(len(shapes), 1)])) < alike_below and float(np.median(np.diag(alike, 1))) < .95


def read_sheet(rgb: np.ndarray, grid: Grid, roi=None) -> Sheet:
    """按给定的格线读出图纸范围内的每一格。roi 为原图像素范围。"""
    if min(grid.pitch_x, grid.pitch_y) < MIN_PITCH:
        raise ValueError("图上的格子太小了，读不出来。请换一张更清楚的图")
    if roi:
        x0, y0, x1, y1 = roi
        view = np.full_like(rgb, 255)
        view[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
        rgb = view
    pitch = min(grid.pitch_x, grid.pitch_y)
    side = int(np.clip(round(pitch), 16, 44))
    box = _extent(rgb, grid)
    if box is None or box[4] < .6:                              # 没画格线（或线太淡）：按格子里有没有东西来找
        box = _occupied(rgb, grid, side) or box
    if box is None:
        raise ValueError("没找到图纸的格子，请在“格子没对上？”里手动定位")
    top, bottom, left, right = box[:4]
    if (bottom - top) * (right - left) > 250_000:
        raise ValueError("格子太多了，请先裁剪图片")
    readable = pitch >= TEXT_PITCH
    patches = _patches(rgb, grid, (top, bottom), (left, right), side)
    colours, spread, text, vectors, ratios, inks = _read_patches(patches, pitch)
    shapes = np.full(text.shape, -1)
    shapes[text] = np.arange(text.sum())
    t, b, l, r = 0, text.shape[0], 0, text.shape[1]             # 削掉带格子的坐标行、坐标列

    def axis(rows, cols):
        return _is_axis(colours[rows, cols], text[rows, cols], [vectors[i] if i >= 0 else None for i in shapes[rows, cols]], .8 if readable else .9)

    for _ in range(2):                                          # 坐标外面可能还粘着用量表，所以往里多看几行，找到就把外面的都削掉
        if min(b - t, r - l) <= 4:
            break
        inner_r, inner_c = slice(t + 1, b - 1), slice(l + 1, r - 1)
        reach_r, reach_c = min(6, (b - t) // 3), min(6, (r - l) // 3)
        t2 = max((t + k + 1 for k in range(reach_r) if axis(t + k, inner_c)), default=t)
        b2 = min((b - k - 1 for k in range(reach_r) if axis(b - k - 1, inner_c)), default=b)
        l2 = max((l + k + 1 for k in range(reach_c) if axis(inner_r, l + k)), default=l)
        r2 = min((r - k - 1 for k in range(reach_c) if axis(inner_r, r - k - 1)), default=r)
        t, b, l, r = t2, b2, l2, r2
    window = slice(t, b), slice(l, r)
    order = shapes[window][text[window]]
    colours, spread, text = colours[window], spread[window], text[window]
    # 小格只用字形排除坐标。空切片仍持有整块底层数组，返回前彻底释放。
    if readable:
        vectors, ratios = vectors[order], ratios[order]
    else:
        vectors, ratios = np.empty((0, vectors.shape[1]), vectors.dtype), np.empty(0, ratios.dtype)
    inks = None if inks is None else inks[order]
    lab = to_lab(colours[None].reshape(1, -1, 3).round().astype(np.uint8))[0].reshape(*colours.shape).astype(np.float64)
    cells = Cells(grid, top + t, left + l, lab, spread.astype(np.float64), np.ones(text.shape))
    return Sheet(grid, cells, text, vectors, ratios, _blank(cells, text), inks)


def with_marks(sheet: Sheet, force_background=(), force_pattern=()) -> Sheet:
    """套用用户手动去掉、加上的格子（格线序号 [行, 列]），返回新的 Sheet。"""
    background = sheet.background.copy()
    for points, value in ((force_background, True), (force_pattern, False)):
        for row, col in points:
            row, col = int(row) - sheet.cells.first_row, int(col) - sheet.cells.first_col
            if 0 <= row < background.shape[0] and 0 <= col < background.shape[1]:
                background[row, col] = value
    return replace(sheet, background=background)


def _blank(cells: Cells, text: np.ndarray) -> np.ndarray:
    """哪些格子是空格。有字的图纸里没写字的就是空格，除非它的颜色明显和其他空格不同。"""
    if text.mean() < .04:                                       # 整张没写字：按普通图片去背景
        return find_background(cells, .5).background
    blank = ~text
    if blank.any():
        owner, centres = cluster_colours(cells.lab[blank], 5.)
        border = np.zeros(text.shape, bool)
        border[[0, -1]] = border[:, [0, -1]] = True
        pale = (centres[:, 0] > 80) & (np.linalg.norm(centres[:, 1:], axis=1) < 14)
        outer = np.array([(border[blank] & (owner == k)).any() for k in range(len(centres))])
        share = np.bincount(owner, minlength=len(centres)) / blank.sum()
        blank[blank] = (pale | outer | (share > .3))[owner]
    return blank


# ---------------------------------------------------------------- 定色号

def identify(sheet: Sheet, palette: Palette, brand: str | None = None) -> Reading:
    """给每格定色号。brand 指定图纸用哪家色号；None = 自己判断。"""
    keep = ~sheet.background
    if not keep.any():
        raise ValueError("没有读到要拼的格子")
    beads, classes = np.full(keep.shape, EMPTY), np.full(keep.shape, EMPTY)
    lab = sheet.cells.lab[keep]
    owner, centres = cluster_colours(lab, 2.5)
    spread = float(np.median(delta_e(lab, centres[owner])))     # 同一种颜色在图上有多不均匀：没压缩过的图几乎是 0
    if (tight := float(np.clip(SPREAD * spread, .5, 2.5))) < 2.5:
        owner, centres = cluster_colours(lab, tight)
    distance = pairwise_delta_e(centres, palette.lab)           # 类 × 豆子
    index = np.full(keep.shape, -1)                             # 每格对应第几个字形
    if len(sheet.vectors):
        index[sheet.text] = np.arange(len(sheet.vectors))
    index = index[keep]
    chosen = distance.argmin(1)
    sure = np.zeros(len(owner))                                 # 每格文字和所定色号的吻合度
    found = match = None
    if (index >= 0).mean() > .3:
        found, match, rival = _read_brand(sheet, palette, brand, owner, index, distance)
        clear = float(np.mean(match.sure[index >= 0]))
        if clear < .2 or clear < .5 and rival > .8 * match.score:       # 字糊得认不出来，只信颜色
            found, match, cell_bead = None, None, chosen[owner]
        else:
            cell_bead, sure = match.bead, match.sure
    else:
        cell_bead = chosen[owner]
    beads[keep] = cell_bead
    # 类 = 色号，界面上按它列出“图上是什么颜色、读成了哪个色号”
    used, class_of = np.unique(cell_bead, return_inverse=True)
    class_lab = np.array([np.median(lab[class_of == k], 0) for k in range(len(used))])
    classes[keep] = class_of
    gap = delta_e(lab, palette.lab[cell_bead])
    doubt = np.where(found is not None, np.where((sure < min(SURE, .75 * np.median(sure))) & (gap > 1.5), 1 - sure, 0) + np.maximum(gap - 14, 0) / 20, np.maximum(gap - 4, 0) / 20)
    where = np.argwhere(keep)

    def entry(i, count=1, maybe=None):
        return {"row": int(where[i, 0]), "col": int(where[i, 1]), "bead": int(cell_bead[i]), "delta": round(float(gap[i]), 1), "count": count, "maybe": maybe}

    whole = _shaky(match, owner, index, cell_bead, CLOSE if sheet.inks is None else CLOSE_SMALL) if match else []
    doubts = sorted((entry(i, len(cells), maybe) for i, cells, maybe in whole), key=lambda d: d["count"] == 1)       # 只有一颗的放在后面
    if whole:
        doubt[np.concatenate([cells for _, cells, _ in whole])] = 0
    doubts += [entry(i) for i in np.argsort(-doubt, kind="stable") if doubt[i] > 0]
    return Reading(beads, classes, class_lab, found, doubts)


def _shaky(match: Match, owner: np.ndarray, index: np.ndarray, cell_bead: np.ndarray, close: float) -> list[tuple[int, np.ndarray, int]]:
    """整种颜色都可能认错的：[(拿来看的那一格, 全部格子, 还可能是哪个色号)]，越没把握越靠前。

    整种一起认错时，每一格的字都和认成的色号差不多像，单看一格看不出来；但第二名的色号会紧跟在后面。"""
    has = index >= 0
    size = np.bincount(owner[has], minlength=len(match.total))
    main = np.full(len(size), EMPTY)                            # 每类的多数格子定成了哪个色号
    for k in np.nonzero(size)[0]:
        main[k] = np.bincount(cell_bead[has & (owner == k)]).argmax()
    result = []
    for bead in np.unique(main[size > 0]):
        same = np.nonzero(main == bead)[0]                      # 压缩会把一种颜色分成好几类，合起来看更准
        total = size[same] @ match.total[same] / size[same].sum()
        lead = total[bead] - np.delete(total, bead).max()
        if lead < close:
            total[bead] = -np.inf
            cells = np.nonzero(has & np.isin(owner, same) & (cell_bead == bead))[0]
            result.append((lead, int(cells[match.sure[cells].argmax()]), cells, int(total.argmax())))
    for bead in np.setdiff1d(cell_bead[has], main):             # 没有哪一类以它为主，全靠逐格改判出来的，也不牢靠
        cells = np.nonzero(has & (cell_bead == bead))[0]
        if len(cells) > 1:
            result.append((close, int(cells[match.sure[cells].argmax()]), cells, int(np.bincount(main[owner[cells]]).argmax())))
    return [r[1:] for r in sorted(result, key=lambda r: r[0])]


def _likeness(vectors: np.ndarray, seen: np.ndarray, forms: np.ndarray, ratios: np.ndarray) -> np.ndarray:
    """每个字形和每个色号、每种字体有多像。字数不同，宽窄就不同，所以宽高比也算进去。"""
    same = (vectors @ forms.reshape(ratios.size, -1).T).reshape(-1, *ratios.shape)
    return same - .5 * np.minimum(abs(np.log(np.maximum(seen, .05)[:, None, None] / ratios[None])), 1)


@dataclass
class TextGroups:
    """同一张图中各品牌共享的文字归属与颜色代价。"""
    owner: np.ndarray
    has: np.ndarray
    names: np.ndarray
    size: np.ndarray
    distance: np.ndarray
    drift: float


@dataclass
class SmallText:
    side: int
    region: np.ndarray
    single: np.ndarray
    mean: np.ndarray


def _read_brand(sheet: Sheet, palette: Palette, brand: str | None, owner, index, distance) -> tuple[str, Match, float]:
    """品牌得分只用同色格的汇总。共享字形统计，逐格改判留到品牌确定后。"""
    has = index >= 0
    # index 由行优先的有字格生成，删去其中一部分后仍按原顺序排列。
    selection = slice(None) if has.sum() == len(sheet.vectors) else index[has]
    vectors, shape = sheet.vectors[selection], sheet.ratios[selection]
    # 颜色差得越远越不像。图上的颜色和色卡几乎一样时（同一套色值），颜色本身就很可信；偏差大时多看字
    drift = max(EXACT, float(np.median(distance.min(1))))
    names, n_class = owner[has], len(distance)

    # 同一种底色的格子一起投票，字体也一起定
    size = np.bincount(names, minlength=n_class)
    groups = TextGroups(owner, has, names, size, distance, drift)
    mean = np.zeros((n_class, vectors.shape[1]), np.float32)
    np.add.at(mean, names, vectors)
    mean /= np.maximum(size, 1)[:, None]
    ratio = np.array([np.median(shape[names == k]) if size[k] else 1 for k in range(n_class)], np.float32)
    small = None
    if sheet.inks is not None:
        side = sheet.inks.shape[1]
        at = (np.arange(side) + .5) / side
        region = np.outer((at > .2) & (at < .8), (at > .07) & (at < .93))
        single = _unit(sheet.inks[selection], region)
        ink_mean = np.zeros((n_class, single.shape[1]), np.float32)
        np.add.at(ink_mean, names, single)
        ink_mean /= np.linalg.norm(ink_mean, axis=1, keepdims=True) + 1e-6
        small = SmallText(side, region, single, ink_mean)
    else:
        penalty = np.minimum(distance * .055 / drift, .8)

    best, rival = None, -np.inf
    for name in [brand] if brand in palette.brands else palette.brands:
        codes = tuple((b.codes.get(name) or "").strip("-") for b in palette.beads)
        votes = _likeness(mean, ratio, *glyphs.templates(codes)).max(2)
        if small:
            score, tries = _score_small(small, min(sheet.grid.pitch_x, sheet.grid.pitch_y), codes, groups, votes)
        else:
            votes = np.where(size[:, None] > 0, votes, 0) - penalty
            score, tries = float((votes.max(1) * np.sqrt(size)).sum()), None
        # 严格大于才替换，平分仍按原色卡顺序；第二名只需要分数。
        if best is None or score > best[0]:
            if best is not None:
                rival = best[0]
            best = score, name, codes, votes, tries
        else:
            rival = max(rival, score)
        del votes
    score, found, codes, votes, tries = best
    if small:
        match = _refine_small(groups, small, codes, votes, tries, score)
    else:
        match = _refine_brand(groups, codes, votes, penalty, vectors, shape, score)
    return found, match, 0 if rival == -np.inf else rival


def _refine_brand(groups: TextGroups, codes, total, penalty, vectors, shape, brand_score) -> Match:
    owner, has, names, size, distance = groups.owner, groups.has, groups.names, groups.size, groups.distance
    forms, ratios = glyphs.templates(codes)
    code = total.argmax(1)
    result, sure = code[owner], np.zeros(len(owner))
    # 颜色很接近的两种豆子可能被归成一类，所以再逐格看字更像哪一个
    picked, score = np.empty(len(names), int), np.empty(len(names))
    for k in np.nonzero(size)[0]:
        mine = np.nonzero(names == k)[0]
        near = np.union1d(np.argsort(distance[k])[:40], [code[k]])
        for part in np.array_split(mine, len(mine) // 2000 + 1):
            alike = _likeness(vectors[part], shape[part], forms[near], ratios[near]).max(2)
            single = alike - penalty[k, near]
            home = int(np.nonzero(near == code[k])[0][0])
            best = single.argmax(1)
            best = np.where(single[np.arange(len(part)), best] > single[:, home] + .1, best, home)
            picked[part], score[part] = near[best], alike[np.arange(len(part)), best]
    result[has], sure[has] = picked, score
    return Match(result, sure, brand_score, total)


def _unit(images: np.ndarray, region: np.ndarray) -> np.ndarray:
    """只看 region 里的像素，去掉平均值、化成单位长度。"""
    flat = images[..., region].astype(np.float32)
    flat = flat - flat.mean(-1, keepdims=True)
    return flat / (np.linalg.norm(flat, axis=-1, keepdims=True) + 1e-6)


@dataclass
class Match:
    """按一家的色号读字的结果。"""
    bead: np.ndarray            # 每格 → 色卡下标
    sure: np.ndarray            # 每格文字和所定色号的吻合度
    score: float                # 总分，用来比较品牌
    total: np.ndarray           # 类 × 豆子，每类像各个色号的程度


def _score_small(small: SmallText, pitch, codes, groups: TextGroups, other):
    """给字只有五六个像素高的小格子认品牌；认定品牌后再由 _refine_small 细读。

    一张图纸只用一种字体、一种字号，字在格子里的位置也一样。先用格子最多的几种颜色把这几样大致定下来，
    再按这个样子写出每个色号来比；归一化字形的比法不受字体估错影响，也算进来。"""
    side, region, mean = small.side, small.region, small.mean
    size, distance, drift = groups.size, groups.distance, groups.drift
    exists = np.array([bool(c) for c in codes])
    penalty = np.where(exists, np.minimum(distance * .065 / drift, .8), 2)
    weight = np.sqrt(size)

    big = np.argsort(-size)[:10]
    big = big[size[big] > 0]
    near = np.unique(np.argsort(penalty[big], axis=1)[:, :2])
    some, away = [codes[i] for i in near], penalty[np.ix_(big, near)][:, :, None, None]
    tries = []
    for font in range(glyphs.count()):
        for letter in pitch * np.geomspace(.28, .56, 7):
            forms = _unit(glyphs.small(some, font, letter, side), region)                       # 色号 × 上下 × 左右 × 像素
            total = ((np.einsum("kp,cabp->kcab", mean[big], forms) - away).max(1) * weight[big, None, None]).sum(0)
            a, b = np.unravel_index(total.argmax(), total.shape)
            tries.append((float(total[a, b]), font, letter, a, b))
    tries.sort(reverse=True)

    best = -np.inf
    for _, font, letter, a, b in tries[:2]:
        forms = _unit(glyphs.small(codes, font, letter, side, offset=(a, b)), region)
        total = np.where(size[:, None] > 0, mean @ forms.T + .5 * other, 0) - penalty
        score = float((total.max(1) * weight).sum())
        best = max(best, score)
    return best, tries


def _refine_small(groups: TextGroups, small: SmallText, codes, other, tries, score) -> Match:
    """品牌定了以后细读：把字号、宽窄、位置、模糊程度连续地调到和图上最贴合，再重新定每类的色号。

    H8 和 H9 只差一两个像素，粗略的字样分不出来，图上的颜色又和色卡有偏差时就会被颜色带偏。"""
    side, region, single, mean = small.side, small.region, small.single, small.mean
    owner, names, size, distance, drift = groups.owner, groups.names, groups.size, groups.distance, groups.drift
    exists = np.array([bool(c) for c in codes])
    far = np.where(exists, np.minimum(distance / drift, 40), 99)                                # 颜色差了多少，以这张图的普遍偏差为单位
    cost = np.minimum(.02 * far, .8) + np.where(exists, 0, 2) - .1 * other
    big = np.argsort(-size)[:14]
    big = big[size[big] > 0]
    choice = np.argsort(cost[big], axis=1)[:, :5]
    near, place = np.unique(choice, return_inverse=True)
    place, some = place.reshape(choice.shape), [codes[i] for i in near]
    away, row, weight = np.take_along_axis(cost[big], choice, 1), np.arange(len(big))[:, None], np.sqrt(size[big])

    def fit(font, look):
        alike = mean[big] @ _unit(glyphs.draw(some, font, side, *look), region).T
        return float(((alike[row, place] - away).max(1) * weight).sum())

    def climb(font, look, scale):
        value, step = fit(font, look), np.array([look[0] * .06, .08, .25, .25, .5]) * scale
        for _ in range(3):
            for i in range(len(look)):
                for way in (step[i], -step[i]):
                    trial = look.copy()
                    trial[i] += way
                    if .3 <= trial[4] <= 4 and (gain := fit(font, trial)) > value:
                        value, look = gain, trial
                        break
            step *= .6
        return value, font, look

    found = []
    for font in list(dict.fromkeys(t[1] for t in tries))[:FONT_TRIES]:
        _, _, letter, a, b = next(t for t in tries if t[1] == font)
        found.append(climb(font, np.array([letter, 1., (glyphs.ACROSS // 2 - b) * .5, (glyphs.DOWN // 2 - a) * .5, 1.]), 1))
    _, font, look = max(found, key=lambda f: f[0])
    more = [(f, glyphs.like(font, look, f)) for f in range(glyphs.count(), glyphs.count(True))]                 # 再看看不常用的字体里有没有更像的
    more.sort(key=lambda m: -fit(*m))
    found += [climb(*m, .6) for m in more[:MORE_TRIES]]
    _, font, look = max(found, key=lambda f: f[0])

    # 模板里没有的字体，字距总有点出入，所以每个色号允许再宽窄、左右挪一点，挪了要扣一点分
    forms, extra = [], []
    for stretch in (1., .9, 1.1):
        for shift in (0., -.6, .6):
            forms.append(_unit(glyphs.draw(codes, font, side, look[0], look[1] * stretch, look[2] + shift, *look[3:]), region))
            extra.append(0 if stretch == 1 and shift == 0 else .01)
    forms = np.array(forms)                                     # 样子 × 色号 × 像素
    alike = np.einsum("kp,vcp->vkc", mean, forms) - np.array(extra)[:, None, None]
    shape, alike = alike.argmax(0), alike.max(0)
    total = np.where(size[:, None] > 0, -np.log(1.03 - np.maximum(alike, 0) ** 2) + .6 * other, 0) - .13 * far

    code = total.argmax(1)
    has = groups.has
    result, sure = code[owner], np.zeros(len(owner))
    picked, score_of = np.empty(len(names), int), np.empty(len(names))
    for k in np.nonzero(size)[0]:                               # 颜色很接近的两种豆子可能被归成一类，所以再逐格看
        mine = np.nonzero(names == k)[0]
        near = np.union1d(np.argsort(distance[k])[:40], [code[k]])
        like = single[mine] @ forms[shape[k, near], near].T
        gain, home, at = like - np.minimum(.065 * far[k, near], .8), int(np.nonzero(near == code[k])[0][0]), np.arange(len(mine))
        top = gain.argmax(1)
        top = np.where(gain[at, top] > gain[:, home] + .1, top, home)
        picked[mine], score_of[mine] = near[top], like[at, top]
    result[has], sure[has] = picked, score_of
    return Match(result, sure, score, total)
