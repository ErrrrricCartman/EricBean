"""网格检测：从像素图 / 马赛克图里找出亚像素精度的格宽和起点。

坐标约定：第 i 个像素占据 [i, i+1]，格线坐标是像素之间的位置，可以是小数。
第 k 条格线永远用 ``origin + k * pitch`` 直接计算，任何地方都不累加取整值。

流程（见 README「网格检测」）：
    颜色突变曲线 -> 粗扫格宽 -> 前 5 名及其倍数/约数 -> 亚像素精修
    -> 得分 = 线命中 F1 ×（1 - 不纯格子比例）
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

EDGE_FLOOR = 8.0        # 相隔 2 像素的 Lab 色差低于它视为噪点 / 渐变
EDGE_CAP = 30.0         # 高于它截断，避免强边缘压过一切
STRIP = 256             # 整张图的运算每次处理这么多行，少占内存；不影响结果
MIN_PITCH = 4.0
COARSE_STEP = 0.0025    # 粗扫时格宽按 0.25% 递增
IMPURE_DELTA = 8.0      # 格内采样点偏离中位色超过它算"不纯"

# 置信度阈值，用校准种子 101、102 和无网格的照片定出，过程见 README
LOW_SCORE = 0.05
LOW_ALIGNMENT = 0.80
CLOSE_RATIO = 0.50      # 第二名得分超过第一名的 50% 就算"接近"（比要求的 90% 更严）
ALIGNMENT_POWER = 3     # 吻合度在得分里的权重
STRETCH_GAIN = .05      # 横竖分开拟合的吻合度至少高这么多、得分也更高，才采用
HIDDEN_CONTRAST = 40     # 只有两侧色差超过它的边界才能当证据，弱边界容易受阴影和 JPEG 影响
HIDDEN_PROOF = 8, .65    # 这么多段边界、这么高比例只落在更细的格线上，就断定当前格子是几格并成的
HIDDEN_HINT = 2, .35     # 证据没那么充分时，只提示用户确认；一个单格细节正好留下 2 段
MAX_STRIPS = 80         # 逐段精修时每个方向最多取这么多条色带
MAX_STRETCH = 1.45      # 横竖格宽之比的上限，避免把倍数当成拉伸


@dataclass(frozen=True)
class Grid:
    """一组格线。横竖格宽通常相等，只有图片被拉伸过才不同。"""
    pitch_x: float
    pitch_y: float
    origin_x: float
    origin_y: float
    score: float = 0.0
    alignment: float = 0.0      # 边界段吻合度，判断置信度用

    def x_line(self, k):
        return self.origin_x + np.asarray(k) * self.pitch_x

    def y_line(self, k):
        return self.origin_y + np.asarray(k) * self.pitch_y

    def shifted(self, dx: float, dy: float) -> "Grid":
        return replace(self, origin_x=self.origin_x + dx, origin_y=self.origin_y + dy)

    def scaled(self, factor: float) -> "Grid":
        return replace(self, pitch_x=self.pitch_x * factor, pitch_y=self.pitch_y * factor,
                       origin_x=self.origin_x * factor, origin_y=self.origin_y * factor)

    def normalized(self) -> "Grid":
        """把起点移到 [0, 格宽) 内，格线集合不变。"""
        return replace(self, origin_x=self.origin_x % self.pitch_x, origin_y=self.origin_y % self.pitch_y)

    def to_dict(self) -> dict:
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class Detection:
    candidates: list[Grid]      # 最多 3 个互不相同的候选，按得分从高到低
    low_confidence: bool
    reasons: list[str]          # 低置信度的原因，直接给用户看

    @property
    def best(self) -> Grid | None:
        return self.candidates[0] if self.candidates else None


@dataclass(frozen=True)
class EdgeProfile:
    """一个方向上的颜色突变曲线。values[i] 对应坐标 i + 0.5。"""
    values: np.ndarray
    peak: np.ndarray        # 3 邻域最大值，查"这条线附近有没有峰"
    reference: float        # 典型峰高的一半
    low: int                # 主体大致范围：累计能量 1% ~ 99%
    high: int
    total: float


# ---------------------------------------------------------------- 突变曲线

def edge_profile(lab: np.ndarray, axis: int) -> EdgeProfile | None:
    """axis=1 得到竖线（x 方向）的曲线，axis=0 得到横线（y 方向）的曲线。"""
    sums = []
    for start in range(0, len(lab) - (0 if axis == 1 else 2), STRIP):           # 分段算只为省内存，结果和整张一起算完全相同
        if axis == 1:
            part = lab[start:start + STRIP]
            diff = part[:, 2:] - part[:, :-2]
        else:
            part = lab[start:start + STRIP + 2]
            diff = part[2:] - part[:-2]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        sums.append(np.where(dist > EDGE_FLOOR, np.minimum(dist, EDGE_CAP), 0).sum(1 - axis, dtype=np.float64))
    raw = np.concatenate([[0], np.sum(sums, 0) if axis == 1 else np.concatenate(sums), [0]])
    floor = cv2.erode(raw.astype(np.float32)[:, None], np.ones((5, 1)))[:, 0]
    values = np.maximum(raw - floor, 0)
    total = float(values.sum())
    if total <= 0:
        return None
    cumulative = np.cumsum(values) / total
    peak = cv2.dilate(values.astype(np.float32)[:, None], np.ones((3, 1)))[:, 0]
    tops = peak[(values.astype(np.float32) == peak) & (values > 0)]
    if len(tops) == 0:
        return None
    return EdgeProfile(values, peak, float(np.percentile(tops, 75) * .5 + 1e-9),
                       int(np.searchsorted(cumulative, .01)), int(np.searchsorted(cumulative, .99)), total)


# ---------------------------------------------------------------- 粗扫

def _coarse_score(profile: EdgeProfile, pitch: float) -> float:
    """把曲线按格宽折叠，找最佳起点，返回该格宽的 F1。"""
    n = len(profile.values)
    x = np.arange(n) + .5
    tolerance = max(1., .1 * pitch)
    bins = max(8, int(pitch * 2))
    phase = ((x % pitch) / pitch * bins).astype(int) % bins
    folded = np.bincount(phase, profile.values, bins)
    width = max(1, round(2 * tolerance / pitch * bins))
    width += 1 - width % 2
    wrapped = np.concatenate([[0], np.cumsum(np.r_[folded[bins - width // 2:], folded, folded[:width // 2]])])
    smooth = wrapped[width:] - wrapped[:-width]             # 循环滑动窗口求和
    best = smooth.argmax()
    chance = width / bins                                   # 随机曲线也会有这么多能量落在线上
    recall = max(0, (smooth[best] / profile.total - chance) / (1 - chance))
    origin = (best + .5) / bins * pitch
    k = np.arange(np.ceil((profile.low - origin) / pitch), np.floor((profile.high - origin) / pitch) + 1)
    lines = origin + k * pitch
    if len(lines) < 4:
        return 0.
    on = profile.peak[np.clip(lines.astype(int), 0, n - 1)]
    off = profile.peak[np.clip((lines + pitch / 2).astype(int), 0, n - 1)]
    ref = profile.reference
    precision = max(0, np.minimum(on / ref, 1).mean() - np.minimum(off / ref, 1).mean())
    return 2 * precision * recall / (precision + recall + 1e-9)


def _top_pitches(scores: np.ndarray, pitches: np.ndarray, count: int) -> list[float]:
    """得分最高且彼此相差 3% 以上的格宽。"""
    chosen: list[float] = []
    for i in scores.argsort(kind="stable")[::-1]:
        if all(abs(np.log(pitches[i] / q)) > .03 for q in chosen):
            chosen.append(float(pitches[i]))
        if len(chosen) == count:
            break
    return chosen


# ---------------------------------------------------------------- 精修

def _comb_refine(profiles: list[EdgeProfile], pitch: float) -> tuple[float, list[float]]:
    """梳状滤波：两轮由粗到细地扫格宽和起点。多个方向共用一个格宽，各有各的起点。"""
    origins = [0.] * len(profiles)
    for sigma, span, step in ((max(.08 * pitch, .8), .012, .0006), (max(.03 * pitch, .6), .0018, .0001)):
        curves = [cv2.GaussianBlur(np.minimum(p.values / (2 * p.reference), 1).astype(np.float32)[:, None],
                                   (1, 2 * int(3 * sigma) + 1), sigmaX=1, sigmaY=sigma)[:, 0] for p in profiles]
        best_total, best_pitch = -1., pitch
        for q in pitch * (1 + np.arange(-span, span + 1e-9, step)):
            phases = np.arange(0, q, max(.2, .25 * sigma))
            total, found = 0., []
            for curve in curves:
                n = len(curve)
                teeth = np.arange(int(n / q)) * q
                response = np.interp(phases[:, None] + teeth, np.arange(n) + .5, curve).sum(1)
                i = response.argmax()
                total += response[i]
                found.append(float(phases[i]))
            if total > best_total:
                best_total, best_pitch, origins = total, q, found
        pitch = float(best_pitch)
    return pitch, origins


def _line_points(profile: EdgeProfile, pitch: float, origin: float, tolerance: float) -> np.ndarray:
    """每条预测线附近的实际峰位：(亚像素位置, 线序号, 权重)。"""
    values, ref, n = profile.values, profile.reference, len(profile.values)
    points = []
    for k in range(int(np.ceil(-origin / pitch)), int(np.ceil((n - origin) / pitch))):
        line = origin + k * pitch
        a, b = int(max(0, line - tolerance * pitch)), int(min(n, line + tolerance * pitch + 1))
        window = values[a:b]
        if len(window) and window.max() > 0:
            i = a + int(window.argmax())
            u, v = max(0, i - 1), min(n, i + 2)
            centre = ((np.arange(u, v) + .5) * values[u:v]).sum() / values[u:v].sum()
            points.append((centre, k, min(window.max(), ref * 2) / ref))
    return np.array(points)


def _least_squares(profiles: list[EdgeProfile], pitch: float, origins: list[float]) -> tuple[float, list[float]]:
    """稳健加权最小二乘：所有方向的峰位一起拟合 位置 = 起点 + 序号 × 格宽。"""
    axes = len(profiles)
    for tolerance in (.2, .12):
        blocks = [_line_points(p, pitch, o, tolerance) for p, o in zip(profiles, origins)]
        if any(len(b) < 3 for b in blocks):
            return pitch, origins
        design = np.concatenate([np.c_[np.eye(axes)[[i] * len(b)], b[:, 1]] for i, b in enumerate(blocks)])
        target = np.concatenate([b[:, 0] for b in blocks])
        base = np.concatenate([b[:, 2] for b in blocks])
        weight = base.copy()
        for _ in range(8):
            root = np.sqrt(weight)
            solution = np.linalg.lstsq(design * root[:, None], target * root, rcond=None)[0]
            residual = np.abs(design @ solution - target)
            weight = base / np.maximum(1, (residual / .4) ** 2)
        origins, pitch = [float(v) for v in solution[:-1]], float(solution[-1])
    return pitch, origins


# ---------------------------------------------------------------- 最终得分

def _line_f1(profile: EdgeProfile, pitch: float, origin: float) -> float:
    """线上有没有峰（precision）与峰有没有落在线上（recall）的 F1。"""
    n, ref = len(profile.values), profile.reference
    capped = np.minimum(profile.values, 4 * ref)
    x = np.arange(n) + .5
    tolerance = max(.8, .08 * pitch)
    distance = np.abs((x - origin + pitch / 2) % pitch - pitch / 2)
    chance = min(.9, 2 * tolerance / pitch)
    recall = max(0, (capped[distance <= tolerance].sum() / capped.sum() - chance) / (1 - chance))
    k = np.arange(np.ceil((profile.low - origin) / pitch), np.floor((profile.high - origin) / pitch) + 1)
    lines = origin + k * pitch
    if len(lines) < 4:
        return 0.

    def hit(q):
        return np.minimum(profile.peak[np.clip(q.astype(int), 0, n - 1)] / (ref * .6), 1).mean()

    precision = max(0, hit(lines) - .5 * hit(lines + pitch / 2))
    return 2 * precision * recall / (precision + recall + 1e-9)


def _impure_share(lab: np.ndarray, pitch_x: float, pitch_y: float, origin_x: float, origin_y: float) -> float:
    """每格中央 5×5 个采样点，有 5 个以上偏离中位色就算不纯。返回不纯格子的比例。"""
    height, width = lab.shape[:2]
    left, top = np.arange(origin_x % pitch_x, width - pitch_x, pitch_x), np.arange(origin_y % pitch_y, height - pitch_y, pitch_y)
    if len(left) == 0 or len(top) == 0:
        return 1.
    u = np.array([.22, .36, .5, .64, .78])
    xs = np.clip((left[:, None] + u * pitch_x).ravel().astype(int), 0, width - 1)
    ys = np.clip((top[:, None] + u * pitch_y).ravel().astype(int), 0, height - 1)
    samples = lab[ys][:, xs].reshape(len(top), 5, len(left), 5, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 25, 3)
    deviation = np.linalg.norm(samples - np.median(samples, 1, keepdims=True), axis=2)
    return float((np.partition(deviation, 20, axis=1)[:, 20] > IMPURE_DELTA).mean())


def _cell_centres(lab: np.ndarray, grid: Grid) -> np.ndarray:
    """所有完整格子的中心色（中央 3×3 个采样点的中位数），用于比较相邻格子。"""
    height, width = lab.shape[:2]
    left = np.arange(grid.origin_x % grid.pitch_x, width - grid.pitch_x, grid.pitch_x)
    top = np.arange(grid.origin_y % grid.pitch_y, height - grid.pitch_y, grid.pitch_y)
    u = np.array([.35, .5, .65])
    xs = (left[:, None] + u * grid.pitch_x).ravel().astype(int).clip(0, width - 1)
    ys = (top[:, None] + u * grid.pitch_y).ravel().astype(int).clip(0, height - 1)
    samples = lab[ys][:, xs].reshape(len(top), 3, len(left), 3, 3).transpose(0, 2, 1, 3, 4)
    return np.median(samples.reshape(len(top), len(left), 9, 3), axis=2)


def _harmonic_factor(lab: np.ndarray, grid: Grid) -> float:
    """格宽认成真值的 1/2、1/3 时，每 2、3 条线里只有一条两侧颜色不同。返回 0~1，越小越像约数。"""
    centres = _cell_centres(lab, grid)
    factor = 1.
    for axis in (1, 0):
        change = np.minimum(np.linalg.norm(np.diff(centres, axis=axis), axis=2), EDGE_CAP)
        strength = change.sum(1 - axis)
        for m in (2, 3):
            if len(strength) >= 3 * m:
                groups = [strength[i::m].mean() for i in range(m)]
                factor = min(factor, sorted(groups)[-2] / (max(groups) + 1e-9) / .5)
    return float(np.clip(factor, 0, 1))


def _segments(lab: np.ndarray, pitch_a, origin_a, pitch_b, origin_b):
    """沿 b 方向每一格取一条平均色带，测量它跨过每条 a 方向格线时的亚像素位置。

    位置 = 从左格中心到右格中心这一段里，颜色朝"右格色 - 左格色"方向变化量的重心，
    对称模糊不影响重心，所以比找峰准得多。只保留两侧颜色确实不同、中间单调过渡的边界段，
    这样背景圆点、阴影、渐变都不会参与拟合。
    """
    size_b, size_a = lab.shape[:2]
    strips = np.arange(np.ceil(-origin_b / pitch_b), np.floor((size_b - origin_b) / pitch_b))
    lines = np.arange(np.ceil((pitch_a - origin_a) / pitch_a), np.floor((size_a - pitch_a - origin_a) / pitch_a) + 1)
    if len(strips) == 0 or len(lines) < 3:
        return None
    if len(strips) > MAX_STRIPS:                                                # 均匀抽样，足够拟合又不拖慢速度
        strips = strips[np.linspace(0, len(strips) - 1, MAX_STRIPS).astype(int)]
    rows = ((strips[:, None] + np.array([.3, .4, .5, .6, .7])) * pitch_b + origin_b).astype(int).clip(0, size_b - 1)
    band = lab[rows].mean(1)                                                    # 条带 × a × 3
    steps = int(np.clip(np.ceil(pitch_a), 8, 24))
    offsets = (np.arange(steps + 1) / steps - .5) * pitch_a
    at = (origin_a + lines * pitch_a)[:, None] + offsets - .5                   # 像素中心在 i+0.5
    base = np.floor(at).astype(int).clip(0, size_a - 2)
    part = (at - base).clip(0, 1)[None, :, :, None]
    curve = band[:, base] * (1 - part) + band[:, base + 1] * part               # 条带 × 线 × 采样 × 3
    step = curve[:, :, -1] - curve[:, :, 0]
    contrast = np.linalg.norm(step, axis=2)
    progress = np.einsum("slkc,slc->slk", np.diff(curve, axis=2), step) / np.maximum(contrast, 1e-6)[..., None] ** 2
    middle = (offsets[1:] + offsets[:-1]) / 2
    position = (progress * middle).sum(2)
    wobble = np.abs(progress).sum(2) - 1                                        # 单调过渡时为 0
    good = (contrast > 12) & (wobble < .25) & (np.abs(position) < .4 * pitch_a)
    width = np.sqrt(np.maximum((progress * (middle - position[..., None]) ** 2).sum(2), 0))     # 过渡带有多宽
    return lines.astype(int), position, contrast, good, width


def _segment_positions(lab: np.ndarray, pitch_a, origin_a, pitch_b, origin_b):
    """有效的边界段：(线序号, 实测位置, 权重)。"""
    found = _segments(lab, pitch_a, origin_a, pitch_b, origin_b)
    if found is None:
        return None
    lines, position, contrast, good, _ = found
    s, l = np.nonzero(good)
    return lines[l], origin_a + lines[l] * pitch_a + position[s, l], np.minimum(contrast[s, l], EDGE_CAP) / EDGE_CAP


def _hidden_edges(lab: np.ndarray, fine: Grid, multiple: int, skip_x: int, skip_y: int,
                  *, blurred: bool = False) -> tuple[int, float]:
    """粗网格 = 细网格的 multiple 倍时，找"只落在细网格线上、不在粗网格线上"的颜色边界。

    有一批这样的边界精确对齐，就证明粗网格把几个不同颜色的格子并成了一格。
    只统计局部最强（不弱于左右相邻两条线）而且陡峭的边界，排除粗格线的模糊尾巴和阴影。
    返回 (对齐的段数, 扣除随机命中后的对齐比例)。
    """
    aligned = total = 0
    chances = []
    for image, qa, oa, qb, ob, skip in ((lab, fine.pitch_x, fine.origin_x, fine.pitch_y, fine.origin_y, skip_x),
                                        (lab.transpose(1, 0, 2), fine.pitch_y, fine.origin_y, fine.pitch_x, fine.origin_x, skip_y)):
        found = _segments(image, qa, oa, qb, ob)
        if found is None:
            continue
        lines, position, contrast, good, width = found
        padded = np.pad(contrast, ((0, 0), (1, 1)))
        strongest = (contrast >= padded[:, :-2]) & (contrast >= padded[:, 2:])
        # 模糊图只用来否决合并，允许较宽较浅的细节，但排除近乎直线的坡（宽度约 0.29 格）。
        sharp = width < (max(.265 * qa, 1.2) if blurred else max(.2 * qa, 1.4))
        off = good & strongest & sharp & (contrast > (26 if blurred else HIDDEN_CONTRAST)) & (lines % multiple != skip)[None]
        tolerance = max(.1 * qa, .5)
        aligned += int((off & (np.abs(position) <= tolerance)).sum())
        total += int(off.sum())
        chances.append(min(.9, tolerance / (.4 * qa)))
    if not total:
        return 0, 0.
    chance = float(np.mean(chances))
    return aligned, (aligned / total - chance) / (1 - chance)


def _segment_refine(lab: np.ndarray, grid: Grid, shared: bool) -> Grid | None:
    """用逐段边界位置整体拟合格宽和起点。证据不足时返回 None。"""
    swapped = lab.transpose(1, 0, 2)
    size_y, size_x = lab.shape[:2]
    size_x, size_y = size_x / grid.pitch_x, size_y / grid.pitch_y
    for _ in range(3):
        mx = _segment_positions(lab, grid.pitch_x, grid.origin_x, grid.pitch_y, grid.origin_y)
        my = _segment_positions(swapped, grid.pitch_y, grid.origin_y, grid.pitch_x, grid.origin_x)
        if mx is None or my is None or min(len(mx[0]), len(my[0])) < 12:
            return None
        if min(len(np.unique(mx[0])), len(np.unique(my[0]))) < 3:
            return None
        nx, ny = len(mx[0]), len(my[0])
        kx, ky = np.r_[mx[0], np.zeros(ny)], np.r_[np.zeros(nx), my[0]]
        ones_x, ones_y = np.r_[np.ones(nx), np.zeros(ny)], np.r_[np.zeros(nx), np.ones(ny)]
        design = np.c_[ones_x, ones_y, kx + ky] if shared else np.c_[ones_x, ones_y, kx, ky]
        target, base = np.r_[mx[1], my[1]], np.r_[mx[2], my[2]]
        weight = base
        for _ in range(10):
            weighted = design * weight[:, None]                                 # 正规方程：点很多、未知数很少
            solution = np.linalg.solve(weighted.T @ design, weighted.T @ target)
            residual = np.abs(design @ solution - target)
            scale = max(.05, 1.5 * np.median(residual))
            weight = base / (1 + (residual / scale) ** 2) ** 2
        ox, oy, qx, qy = solution[0], solution[1], solution[2], solution[-1]
        if not (.97 < qx / grid.pitch_x < 1.03 and .97 < qy / grid.pitch_y < 1.03):
            return None
        previous, grid = grid, Grid(float(qx), float(qy), float(ox), float(oy))
        drift = max(abs(grid.pitch_x - previous.pitch_x) * size_x, abs(grid.pitch_y - previous.pitch_y) * size_y,
                    abs(grid.origin_x - previous.origin_x), abs(grid.origin_y - previous.origin_y))
        if drift < .05:
            break
    return grid


def _alignment(lab: np.ndarray, grid: Grid) -> float:
    """边界段吻合度：真实颜色边界正好落在格线上的比例，已扣除随机命中，0~1。

    JPEG 的 8×8 块边界会冒充格线骗过 F1，但它们不是两格之间的颜色过渡，骗不过这一项。
    """
    parts = []
    swapped = lab.transpose(1, 0, 2)
    for image, qa, oa, qb, ob in ((lab, grid.pitch_x, grid.origin_x, grid.pitch_y, grid.origin_y),
                                  (swapped, grid.pitch_y, grid.origin_y, grid.pitch_x, grid.origin_x)):
        segments = _segment_positions(image, qa, oa, qb, ob)
        if segments is None or len(segments[0]) == 0:
            return 0.
        line, position, weight = segments
        tolerance = max(.1 * qa, .5)
        chance = min(.9, tolerance / (.4 * qa))
        share = weight[np.abs(position - oa - line * qa) <= tolerance].sum() / weight.sum()
        parts.append(max(0., (share - chance) / (1 - chance)))
    return float(np.mean(parts))


def _evaluate(lab, px: EdgeProfile, py: EdgeProfile, grid: Grid, alignment: float | None = None, harmonic: float | None = None) -> Grid:
    """得分 = 线命中 F1 ×（1 - 不纯格子比例）× 约数惩罚 × 边界段吻合度的 3 次方。"""
    f1 = (_line_f1(px, grid.pitch_x, grid.origin_x) + _line_f1(py, grid.pitch_y, grid.origin_y)) / 2
    score = 0.
    if alignment is None:
        alignment = _alignment(lab, grid)
    if f1 > 0:
        score = f1 * (1 - _impure_share(lab, grid.pitch_x, grid.pitch_y, grid.origin_x, grid.origin_y))
        if harmonic is None:
            harmonic = _harmonic_factor(lab, grid)
        score *= harmonic * alignment ** ALIGNMENT_POWER
    return replace(grid, score=float(score), alignment=alignment).normalized()


def _polish(lab, px, py, grid: Grid, shared: bool) -> Grid:
    """逐段精修；吻合度没有变差就用精修后的。"""
    refined = _segment_refine(lab, grid, shared)
    alignment = _alignment(lab, grid)
    if refined is not None:
        refined_alignment = _alignment(lab, refined)
        if refined_alignment >= alignment:
            grid, alignment = refined, refined_alignment
    return _evaluate(lab, px, py, grid, alignment)


def _split_merged(lab, px, py, grid: Grid) -> tuple[Grid | None, bool]:
    """检查 grid 是否把 2、3、4 格并成了一格。返回 (真正的细网格或 None, 是否有疑点)。

    大色块为主、只有少量 1 格细节的图，按平均值打分时粗网格反而更好看，
    所以这里不看平均值，只看证据：有没有一批颜色边界精确落在"只有细网格才有"的线上。
    """
    doubtful = False
    for multiple in (2, 3, 4):
        fine = Grid(grid.pitch_x / multiple, grid.pitch_y / multiple, grid.origin_x, grid.origin_y)
        if min(fine.pitch_x, fine.pitch_y) < MIN_PITCH:
            break
        if _hidden_edges(lab, fine, multiple, 0, 0)[0] < HIDDEN_HINT[0]:
            continue
        # 粗网格的格宽往往偏了千分之几，先按细网格精修，再正式取证
        fine = _polish(lab, px, py, fine, shared=grid.pitch_x == grid.pitch_y)
        count, share = _hidden_edges(lab, fine, multiple,
                                     round((grid.origin_x - fine.origin_x) / fine.pitch_x) % multiple,
                                     round((grid.origin_y - fine.origin_y) / fine.pitch_y) % multiple)
        doubtful |= count >= HIDDEN_HINT[0] and share >= HIDDEN_HINT[1]
        if count >= HIDDEN_PROOF[0] and share >= HIDDEN_PROOF[1]:
            if multiple == 4:
                # 2 倍处的边界也落在 4 倍的线上：如果新增的线上没有证据，其实只需要拆成 2 格
                odd_x = round((grid.origin_x - fine.origin_x) / fine.pitch_x) % 2
                odd_y = round((grid.origin_y - fine.origin_y) / fine.pitch_y) % 2
                if _hidden_edges(lab, fine, 2, odd_x, odd_y)[0] < HIDDEN_HINT[0]:
                    fine = _polish(lab, px, py, Grid(fine.pitch_x * 2, fine.pitch_y * 2,
                                                     fine.x_line(odd_x), fine.y_line(odd_y)),
                                   shared=grid.pitch_x == grid.pitch_y)
            fine = _evaluate(lab, px, py, fine, fine.alignment, harmonic=1.)
            if fine.score > 0:
                return fine, False          # 只拆最小的倍数，调用方会对结果再查一次
    return None, doubtful


def _refine_shared(px, py, pitch: float) -> Grid:
    """从一个大致格宽出发，横竖共用格宽精修，梳状结果和最小二乘结果取线命中更高的。"""
    comb = _comb_refine([px, py], pitch)
    fitted = _least_squares([px, py], *comb)

    def f1(result):
        q, (ox, oy) = result
        return _line_f1(px, q, ox) + _line_f1(py, q, oy) if q > 1 else -1.

    q, (ox, oy) = max((comb, fitted), key=f1)
    return Grid(q, q, ox, oy)


def _refine_axis(profile: EdgeProfile, pitch: float) -> tuple[float, float]:
    comb = _comb_refine([profile], pitch)
    fitted = _least_squares([profile], *comb)
    q, (origin,) = max((comb, fitted), key=lambda r: _line_f1(profile, r[0], r[1][0]) if r[0] > 1 else -1.)
    return q, origin


# ---------------------------------------------------------------- 检测入口

def to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 sRGB -> 标准范围的 float32 CIE Lab (D65)。每个像素各算各的，分段算只为省内存。"""
    lab = np.empty(rgb.shape, np.float32)
    for start in range(0, len(rgb), STRIP):
        lab[start:start + STRIP] = cv2.cvtColor(rgb[start:start + STRIP].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    return lab


def _best_stretched(lab, px, py, pitches, sx, sy, found: list[Grid]) -> Grid | None:
    """横竖各自找格宽再两两组合，返回得分最高的非正方形网格。"""
    shared = [g.pitch_x for g in sorted(found, key=lambda g: -g.score)[:3]]
    axis_x = [_refine_axis(px, p) for p in _top_pitches(sx, pitches, 2) + shared]
    axis_y = [_refine_axis(py, p) for p in _top_pitches(sy, pitches, 2) + shared]
    best = None
    tried: list[Grid] = []
    for qx, ox in axis_x:
        for qy, oy in axis_y:
            rough = Grid(qx, qy, ox, oy)
            if not 1.01 < max(qx / qy, qy / qx) < MAX_STRETCH or any(same_grid(rough, g, .02) for g in tried):
                continue
            tried.append(rough)
            grid = _polish(lab, px, py, rough, shared=False)
            if best is None or grid.score > best.score:
                best = grid
    return best


def _squared(grid: Grid, shape) -> list[Grid]:
    """把横竖不同的格宽统一成其中一个，保持图片中心附近的格线不动。"""
    options = []
    for q in (grid.pitch_x, grid.pitch_y):
        kx = round((shape[1] / 2 - grid.origin_x) / grid.pitch_x)
        ky = round((shape[0] / 2 - grid.origin_y) / grid.pitch_y)
        options.append(Grid(q, q, grid.x_line(kx) - kx * q, grid.y_line(ky) - ky * q))
    return options


def _find_grids(rgb: np.ndarray) -> tuple[list[Grid], bool]:
    """返回 (所有精修过的候选，按得分从高到低; 第一名是否疑似把几格并成了一格)。"""
    short = min(rgb.shape[:2])
    if short / 6 <= MIN_PITCH:
        return [], False
    lab = to_lab(rgb)
    px, py = edge_profile(lab, 1), edge_profile(lab, 0)
    if px is None or py is None:
        return [], False
    pitches = np.exp(np.arange(np.log(MIN_PITCH), np.log(short / 6), COARSE_STEP))
    sx = np.array([_coarse_score(px, p) for p in pitches])
    sy = np.array([_coarse_score(py, p) for p in pitches])

    top = _top_pitches(sx + sy, pitches, 5)
    wanted = dict.fromkeys(top + [top[0] / 2, top[0] / 3, top[0] / 4, top[0] * 2, top[0] * 3])
    rough: list[Grid] = []
    for q in wanted:
        if MIN_PITCH <= q < short / 5:
            grid = _refine_shared(px, py, q)
            if not any(same_grid(grid, other, .02) for other in rough):
                rough.append(grid)
    found = [_polish(lab, px, py, grid, shared=True) for grid in rough]

    best_shared = max(found, key=lambda g: g.score, default=Grid(1, 1, 0, 0))
    if best_shared.alignment < .9:      # 共用格宽已经吻合得很好时，不必考虑拉伸
        stretched = _best_stretched(lab, px, py, pitches, sx, sy, found)
        if stretched is not None:
            cells = (px.high - px.low) / stretched.pitch_x, (py.high - py.low) / stretched.pitch_y
            regular = max((_polish(lab, px, py, g, shared=True) for g in _squared(stretched, lab.shape)),
                          key=lambda g: g.alignment)
            drift = max(abs(stretched.pitch_x / regular.pitch_x - 1) * cells[0],
                        abs(stretched.pitch_y / regular.pitch_y - 1) * cells[1]) / 2
            if regular.alignment >= stretched.alignment - STRETCH_GAIN or drift < .25:
                found.append(regular)   # 正方形格子解释得一样好，就不采用拉伸
            elif stretched.score > best_shared.score and stretched.alignment > best_shared.alignment + STRETCH_GAIN:
                found.append(stretched)
    found.sort(key=lambda g: -g.score)
    if not found or found[0].score <= 0:
        return found, False
    for _ in range(3):                      # 4、6、9 倍要拆不止一次
        fine, doubtful = _split_merged(lab, px, py, found[0])
        if fine is None:
            break
        # 被证伪的粗网格仍留作候选，但得分压到很低
        merged = replace(found[0], score=min(found[0].score, fine.score) * .1)
        rest = [g for g in found[1:] if not same_grid(g, fine)]
        limit = fine.score * .4             # 其他候选没有这种证据，不再与它竞争
        found = [fine] + sorted([merged] + [replace(g, score=min(g.score, limit)) for g in rest], key=lambda g: -g.score)
    return found, doubtful


def same_grid(a: Grid, b: Grid, phase: float = .15) -> bool:
    """格宽相差不到 3% 且起点相差不到 phase 格，视为同一个候选。"""
    limit = .03 if phase >= .15 else .0005
    if abs(np.log(a.pitch_x / b.pitch_x)) > limit or abs(np.log(a.pitch_y / b.pitch_y)) > limit:
        return False
    dx, dy = (a.origin_x - b.origin_x) / a.pitch_x, (a.origin_y - b.origin_y) / a.pitch_y
    return abs(dx - round(dx)) < phase and abs(dy - round(dy)) < phase


def _lossless_grid(rgb: np.ndarray) -> Grid | None:
    """无损的整数倍放大像素图：颜色变化的位置必然都是格宽的整数倍，用最大公约数直接求出。

    也覆盖 1:1 的小像素图（公约数为 1），仅限边长不超过 160 像素、颜色不超过 256 种的图，
    否则小尺寸的 JPEG 也会被当成"每格 1 像素"。
    """
    changes = []
    for axis in (1, 0):
        differs = (np.diff(rgb.astype(np.int16), axis=axis) != 0).any(axis=2).any(axis=1 - axis)
        changes.append(np.nonzero(differs)[0] + 1)
    if min(len(c) for c in changes) < 4:
        return None
    pitch = int(np.gcd.reduce(np.concatenate([np.diff(c) for c in changes])))
    if pitch == 1 and (max(rgb.shape[:2]) > 160 or len(np.unique(rgb.reshape(-1, 3), axis=0)) > 256):
        return None
    return Grid(pitch, pitch, float(changes[0][0] % pitch), float(changes[1][0] % pitch), 1., 1.)


def _edge_energy(rgb: np.ndarray, axis: int, step: int) -> np.ndarray:
    """跨两三个像素测边缘，减小 JPEG 块缝的影响。分条计算以控制峰值内存。"""
    values = np.zeros(rgb.shape[axis] - step, np.float64)
    for start in range(0, len(rgb) - (step if axis == 0 else 0), STRIP):
        if axis == 1:
            band = rgb[start:start + STRIP].astype(np.float32)
            diff = band[:, step:] - band[:, :-step]
            values += np.einsum("ijk,ijk->j", diff, diff)
        else:
            band = rgb[start:start + STRIP + step].astype(np.float32)
            diff = band[step:] - band[:-step]
            values[start:start + len(diff)] = np.einsum("ijk,ijk->i", diff, diff)
    return values / max(values.sum(), 1.)


def _blurred_grid(rgb: np.ndarray, fine: Grid, warnings: list[str] | None = None) -> Grid | None:
    """宽的模糊坡会在几个小窗口内都像居中的边界。用整图的梯度周期独立复核。

    只有细格本身几乎没有周期信号、两轴另有相同强峰，且粗格下确实能
    测到宽而对齐的过渡带时才改选。压缩块产生的伪周期不一定整除格宽。
    """
    q = fine.pitch_x
    if fine.pitch_y != q or q > 12 or fine.score > .38 or min(rgb.shape[:2]) < 96:
        return None
    lo, hi = max(10., q * 1.8), min(4.1 * q, min(rgb.shape[:2]) / 8)
    if hi <= lo:
        return None
    peaks, profiles = [], []
    step = 2 if q < 6 else 3
    for axis in (1, 0):
        energy = _edge_energy(rgb, axis, step)
        positions = np.arange(len(energy)) + (step + 1) / 2
        if abs(energy @ np.exp(2j * np.pi * positions / q)) > (.11 if step == 2 else .09):
            return None
        # 补零以提高频率分辨率，最后用实际边界位置精修。
        size = 1 << (8 * len(energy) - 1).bit_length()
        spectrum = np.abs(np.fft.rfft(energy, n=size))
        start, stop = int(np.ceil(size / hi)), int(size / lo) + 1
        if start >= stop:
            return None
        k = start + int(spectrum[start:stop].argmax())
        if spectrum[k] < .30:
            return None
        left, centre, right = spectrum[k - 1:k + 2]
        offset = .5 * (right - left) / max(2 * centre - left - right, 1e-12)
        peaks.append(size / (k + np.clip(offset, -.5, .5)))
        profiles.append((positions, energy))
    pitch = sum(peaks) / 2
    if abs(peaks[0] - peaks[1]) > pitch * .012:
        return None
    multiple = round(pitch / q)
    harmonic = abs(pitch / q - multiple) < .035
    if not harmonic and abs(16 / q - round(16 / q)) > .02:
        return None
    phases = [energy @ np.exp(2j * np.pi * x / pitch) for x, energy in profiles]
    if min(map(abs, phases)) < .28:
        return None
    ox, oy = (float(np.angle(z) * pitch / (2 * np.pi)) % pitch for z in phases)
    lab = to_lab(rgb)
    fit = _segment_refine(lab, Grid(pitch, pitch, ox, oy), shared=True)
    # 比较图心附近的相位。频谱分辨率有限，不能用去重时的千分之零点五格宽容差。
    if fit is None:
        return None
    for length, start, refined in ((rgb.shape[1], ox, fit.origin_x), (rgb.shape[0], oy, fit.origin_y)):
        line = round((length / 2 - start) / pitch)
        if abs(refined - start + line * (fit.pitch_x - pitch)) > .1 * pitch:
            return None
    alignment = _alignment(lab, fit)
    if alignment < .83:
        return None
    # 检查实际过渡宽度，避免把带有周期图案的清晰细格合并。
    for view, a, b in ((lab, fit.origin_x, fit.origin_y), (lab.transpose(1, 0, 2), fit.origin_y, fit.origin_x)):
        segments = _segments(view, fit.pitch_x, a, fit.pitch_y, b)
        if segments is None:
            return None
        _, _, contrast, good, width = segments
        widths = width[good & (contrast > 25)]
        if len(widths) < 12 or np.median(widths) < .13 * pitch:
            return None
    # JPEG 块缝和真正的细节可能同时存在，非整倍数的误判也检查所有可能的细格。
    for multiple in (2, 3, 4):
        if fit.pitch_x / multiple < MIN_PITCH * .99:
            break
        sub = Grid(fit.pitch_x / multiple, fit.pitch_y / multiple, fit.origin_x, fit.origin_y)
        n, share = _hidden_edges(lab, sub, multiple, 0, 0, blurred=True)
        if n >= HIDDEN_HINT[0] and share >= HIDDEN_HINT[1]:
            if warnings is not None:
                warnings.append(f"边缘周期约 {fit.pitch_x:.1f} 像素，但也有更细的格线，请对照其他切法")
            return None
    return replace(fit, score=float(min(map(abs, phases)) * alignment), alignment=alignment).normalized()


def detect(rgb: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> Detection:
    """检测网格。rgb 为原始分辨率 uint8 图；roi=(x0, y0, x1, y1) 只限定分析范围。"""
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, width, height)
    region = rgb[y0:y1, x0:x1]
    found, merged = _find_grids(region)

    distinct: list[Grid] = []
    for grid in found:
        if grid.score > 0 and not any(same_grid(grid, other) for other in distinct):
            distinct.append(grid)
    recovered = None
    warnings: list[str] = []
    if distinct and not merged:
        recovered = _blurred_grid(region, distinct[0], warnings)
        if recovered is not None:
            # 先保留原首选供人工核对，低置信度提示也让无损图有机会走精确路径。
            recovered = replace(recovered, score=max(recovered.score, distinct[0].score))
            distinct = [recovered] + [g for g in distinct if not same_grid(g, recovered)]
    reasons = _doubts(distinct) + warnings
    if not reasons and len(distinct) > 1:
        best, second = distinct[:2]
        # 短边样本不足时，两种倍数切法都可能局部对齐，格宽容易受像素取整影响。
        short = min(region.shape[0] / best.pitch_y, region.shape[1] / best.pitch_x)
        ratio = best.pitch_x / second.pitch_x
        if (short < 20 and second.alignment >= LOW_ALIGNMENT and second.score > .25 * best.score
                and 2 <= round(ratio) <= 4 and abs(ratio - round(ratio)) < .04):
            reasons.append("短边格数较少，另一种更细的切法也能对齐，请核对格数")
    if recovered is not None:
        reasons.append("图像模糊，已按边缘周期重新估算格宽，请核对单格细节")
    if merged:
        reasons.append("有些细节比现在的格子更小，格宽可能认大了几倍")
    if reasons:
        exact = _lossless_grid(region)
        if exact is not None:
            distinct = [exact] + [g for g in distinct if not same_grid(g, exact)]
            reasons = [f"按无损像素图推算，每格只有 {exact.pitch_x:.0f} 像素"] if exact.pitch_x < MIN_PITCH else []
    return Detection([g.shifted(x0, y0).normalized() for g in distinct[:3]], bool(reasons), reasons)


def _doubts(candidates: list[Grid]) -> list[str]:
    """列出这个结果不可信的理由；为空表示可信。"""
    if not candidates:
        return ["没有找到规则的格线"]
    best, reasons = candidates[0], []
    if best.score < LOW_SCORE:
        reasons.append(f"得分偏低（{best.score:.2f}）")
    if best.alignment < LOW_ALIGNMENT:
        reasons.append(f"颜色边界只有 {best.alignment:.0%} 落在格线上")
    if len(candidates) > 1 and candidates[1].score > best.score * CLOSE_RATIO:
        reasons.append("前两个候选得分接近")
    if best.pitch_x != best.pitch_y:
        reasons.append("图片似乎被横竖拉伸过，格子不是正方形")
    return reasons


# ---------------------------------------------------------------- 手动修正

def refine_near(rgb: np.ndarray, pitches, roi=None) -> list[Grid]:
    """只在给定的格宽附近精修，返回按得分从高到低的网格。"""
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, width, height)
    lab = to_lab(rgb[y0:y1, x0:x1])
    px, py = edge_profile(lab, 1), edge_profile(lab, 0)
    if px is None or py is None:
        return []
    limit = min(lab.shape[:2]) / 3
    found = [_polish(lab, px, py, _refine_shared(px, py, float(q)), shared=True) for q in pitches if 2 <= q < limit]
    return [g.shifted(x0, y0).normalized() for g in sorted(found, key=lambda g: -g.score)]


def likely_pitches(rgb: np.ndarray, low: float, high: float, count: int = 3, roi=None) -> list[float]:
    """在 [low, high] 范围内粗扫，返回最可能的几个格宽。"""
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, width, height)
    lab = to_lab(rgb[y0:y1, x0:x1])
    px, py = edge_profile(lab, 1), edge_profile(lab, 0)
    low = max(low, 2.)
    if px is None or py is None or high <= low:
        return []
    pitches = np.exp(np.arange(np.log(low), np.log(high) + COARSE_STEP, COARSE_STEP))
    scores = np.array([_coarse_score(px, p) + _coarse_score(py, p) for p in pitches])
    chosen: list[float] = []
    for i in scores.argsort(kind="stable")[::-1]:
        if all(abs(np.log(pitches[i] / q)) > .006 for q in chosen):
            chosen.append(float(pitches[i]))
        if len(chosen) == count:
            break
    return chosen


def grid_from_points(rgb: np.ndarray, first, second, count: int, count_other: int | None = None, snap: bool = True) -> tuple[Grid, bool]:
    """由两个格角和它们之间相隔的格数求网格。返回 (网格, 是否吸附到了图上的格线)。

    count 是两点距离较长的那个方向上的格数；count_other 是另一方向的格数，不填则按正方形格子处理。
    """
    (xa, ya), (xb, yb) = first, second
    dx, dy = abs(xb - xa), abs(yb - ya)
    if count < 1 or max(dx, dy) < 2 or (count_other is not None and count_other < 1):
        raise ValueError("两个点太近，或者格数不是正整数")
    long, short = max(dx, dy) / count, min(dx, dy)
    other = short / count_other if count_other and short >= 2 else long
    pitch_x, pitch_y = (long, other) if dx >= dy else (other, long)
    if min(pitch_x, pitch_y) < 1:
        raise ValueError("算出来每格不到 1 像素，请检查格数")
    raw = Grid(pitch_x, pitch_y, xa, ya).normalized()
    if snap and count_other is None:
        reach = min(.12, .6 / count)        # 两点相隔的格数越少，手抖造成的格宽误差越大
        for grid in refine_near(rgb, [long] + likely_pitches(rgb, long * (1 - reach), long * (1 + reach))):
            off = [((xa - grid.origin_x) / grid.pitch_x), ((ya - grid.origin_y) / grid.pitch_y)]
            if abs(np.log(grid.pitch_x / long)) < max(.03, reach) and max(abs(v - round(v)) for v in off) < .35 and grid.alignment > .5:
                return grid, True
    return raw, False
