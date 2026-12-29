"""低清像素画的可选修复。所有证据来自当前图片，不读取答案、涂抹标注或文件名。"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.color import lab2rgb


def _length(a):
    return np.sqrt(np.sum(a * a, axis=-1))


def _axis(lab, fg):
    """在主体内寻找竖直对称轴。允许轴落在两列之间，返回两倍的列坐标。"""
    rows, cols = fg.shape
    # 高图只抽样部分行，列坐标保持不变。
    if rows > 128:
        sample = np.linspace(0, rows - 1, 128, dtype=int)
        fg, lab = fg[sample], lab[sample]
    count = fg.sum()
    if count < 40 or min(rows, cols) < 6:
        return 0, 0.
    # 只比较前景交集。分母为完整前景，避免单列或空背景主导分数。
    best = (0., 0)
    for axis in range(1, 2 * cols - 2):
        lo, hi = max(0, axis - cols + 1), (axis + 1) // 2
        if hi - lo < 3:
            continue
        left = slice(lo, hi)
        right = slice(axis - hi + 1, axis - lo + 1)
        overlap = fg[:, left] & fg[:, right][:, ::-1]
        if overlap.sum() * 2 <= count * best[0]:
            continue
        diff = lab[:, left] - lab[:, right][:, ::-1]
        score = 2 * (np.exp(-np.sum(diff * diff, axis=2) / 200) * overlap).sum() / count
        best = max(best, (float(score), axis))
    return best[1], best[0]


def _local(a):
    return ndi.gaussian_filter(a.astype(float), 1.05, mode="nearest")


def _blur_models(rgb):
    """在格子尺度模拟不同方向的拖抹。"""
    for kernel in ([.1, .24, .32, .24, .1], [.24, .52, .24]):
        for axis in (1, 0):
            soft = ndi.convolve1d(rgb, kernel, axis=axis, mode="nearest")
            yield ndi.convolve1d(soft, [.08, .84, .08], axis=1-axis, mode="nearest")
    yield ndi.gaussian_filter(rgb, (.95, .95, 0), mode="nearest")


def _support(rgb, fg):
    # 第六个近邻的距离。大片稳定色距离小，受损的过渡色距离大。
    # 重复色最多保留六次，避免纯色区域令近邻树退化。
    unique, inverse, counts = np.unique(rgb[fg], axis=0, return_inverse=True, return_counts=True)
    tree = cKDTree(np.repeat(unique, np.minimum(counts, 6), axis=0))
    radius = np.zeros(fg.shape)
    radius[fg] = tree.query(unique, k=[6])[0][:, 0][inverse.ravel()]
    scale = np.clip(np.median(radius[fg]), 1., 5.)
    return radius, float(scale)


def _reflect(lab, fg):
    axis, quality = _axis(lab, fg)
    if quality < .35:
        return lab.copy()
    mirror = axis - np.arange(fg.shape[1])
    col = mirror.clip(0, len(mirror) - 1)
    valid = fg & fg[:, col] & (col == mirror)
    rgb = lab2rgb(lab) * 255
    partner = rgb[:, col]
    difference = _length(rgb - partner)
    # 当前侧与另一侧直接比对，再与另一侧模拟涂抹后的结果比对。
    # 同时要求当前侧更模糊，不根据左右不一致本身改色。
    raw = _local(difference)
    errors = [_length(rgb - model) for model in _blur_models(partner)]
    residual = np.minimum.reduce([_local(error) for error in errors])
    sharp = _local(_length(rgb - ndi.gaussian_filter(rgb, (.78, .78, 0))))
    evidence = (raw - residual) / (raw + 5.)
    usable = valid & (evidence > .21) & (sharp < .78 * sharp[:, col]) & (residual < 27)
    radius, scale = _support(rgb, fg)
    suspect = radius > max(3., 1.5 * scale)
    # 局部一致也不能抹掉一颗孤立的异色装饰。
    usable &= np.minimum.reduce(errors) < 24 + .25 * difference
    usable &= suspect & (radius[:, col] < radius * 1.2)
    usable &= _local(suspect & valid) > .27
    fixed = lab.copy()
    fixed[usable] = lab[:, col][usable]
    return fixed


def _contours(lab, fg, continuity=True):
    """在混色区用本图重复出现的颜色反推原色。局部同色线段为候选提供额外支持。"""
    rgb = lab2rgb(lab) * 255
    radius, scale = _support(rgb, fg)
    stable = (radius < max(3., 1.4 * scale)) & fg
    suspect = (radius > max(4., 1.7 * scale)) & fg
    r, c = np.nonzero(suspect & (_local(suspect) > .30))
    if not len(r) or not stable.any():
        return lab.copy()
    centre = rgb[r, c]
    colour = np.pad(rgb, ((2, 2), (2, 2), (0, 0)), mode="edge")
    # 在局部统计中同时考察直线、斜线及两格范围内的颜色支持。
    choices = rgb[stable]
    # 合并非常接近的重复候选，以免大色块占满近邻。
    order = np.argsort(radius[stable], kind="stable")
    _, index = np.unique(np.round(choices[order] / 7), axis=0, return_index=True)
    index = order[index]
    anchors = choices[index]
    anchor_lab, density = lab[stable][index], radius[stable][index]
    tree = cKDTree(anchors)
    result = lab.copy()
    for start in range(0, len(r), 512):
        part = slice(start, start+512)
        near = np.stack([colour[r[part]+x, c[part]+y] for x in range(5) for y in range(5)], axis=1)
        current = centre[part, None]
        dist, ids = tree.query(centre[part], k=np.arange(1, min(12, len(anchors))+1))
        original = anchors[ids]
        # 邻色渗入应能解释偏色的方向；仅当回代后残差低才归并。
        step = current - original
        ray = near[:, None] - original[:, :, None]
        weight = np.sum(step[:, :, None] * ray, axis=-1) / (np.sum(ray * ray, axis=-1) + 1.)
        residual = _length(step[:, :, None] - np.clip(weight, 0, .55)[..., None] * ray).min(2)
        gap = _length(ray)
        support = np.exp(-.5 * (gap / (6 + scale))**2)
        line = np.zeros_like(dist)
        if continuity:
            for d in (1, 4, 5, 6):
                before = np.maximum(support[:, :, 12-d], .65 * support[:, :, 12-2*d])
                after = np.maximum(support[:, :, 12+d], .65 * support[:, :, 12+2*d])
                line = np.maximum(line, before * after)
        score = .23 * dist + residual + .55 * density[ids] - 7 * line - np.minimum(support.sum(2), 4)
        best = score.argmin(1)
        j = np.arange(len(best)), best
        take = (score[j] < 9 + 1.5 * scale) & (residual[j] < 6 + scale) & (dist[j] < 46)
        result[r[part][take], c[part][take]] = anchor_lab[ids[j][take]]
    return result


def eligible(fg: np.ndarray, spread: np.ndarray, pitch: float) -> bool:
    """仅处理压缩、模糊的小格图。限制对称轴搜索与邻域估计的规模。"""
    return (4 <= pitch < 26 and max(fg.shape) <= 512 and fg.size <= 100_000
            and fg.sum() >= 40 and np.count_nonzero(spread[fg] > .5) >= .1 * fg.sum())


def restore_colours(lab: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """为已筛选的低清像素图修复取色。前景形状保持不变。"""
    if fg.sum() < 40:
        return lab.copy()
    return _contours(_reflect(lab, fg), fg)
