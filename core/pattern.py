"""图纸数据：裁边、缩放、编辑，以及从图片到图纸的完整转换。

图纸是一张色号网格，值为色卡下标，-1 表示空格。四周永远留 1 格空位。
所有缩放都在色号网格上进行，不会混出新颜色。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from core.cells import (EIGHT_WAY, FOUR_WAY, BackgroundResult, Cells, delta_e, find_background, flatten_alpha, sample_cells,
                        sample_photo)
from core.grid import Grid, edge_profile, likely_pitches, refine_near, to_lab
from core.palette import Match, Palette, cluster_colours, limit_colours, match_classes

EMPTY = -1
MAX_SIDE = 1000             # 图纸边长上限，防止误操作放大到无法处理


@dataclass(frozen=True)
class Pattern:
    """一份图纸。每次编辑都返回新对象，撤销只需保留旧对象。

    to_source = (ax, bx, ay, by)：图纸第 c 列左边缘对应原图格线坐标 ax * c + bx（行同理），
    单位是原图的格子。裁边、缩放、镜像都会同步更新它，叠加原图时靠它对位。
    """
    cells: np.ndarray                   # rows × cols，色卡下标，-1 为空
    classes: np.ndarray                 # rows × cols，来自第几类颜色，-1 表示手动画的
    to_source: tuple[float, float, float, float] = (1., 0., 1., 0.)

    def __post_init__(self):
        """撤销历史要存很多份，所以用装得下的最小整数类型。"""
        for name in ("cells", "classes"):
            values = getattr(self, name)
            small = np.int16 if values.size == 0 or values.max() <= np.iinfo(np.int16).max else np.int32
            object.__setattr__(self, name, values.astype(small, copy=False))

    @property
    def shape(self):
        return self.cells.shape

    @property
    def content_size(self) -> tuple[int, int]:
        """图案本身的 (列数, 行数)，不含四周空位。"""
        filled = self.cells != EMPTY
        if not filled.any():
            return 0, 0
        rows, cols = np.nonzero(filled.any(1))[0], np.nonzero(filled.any(0))[0]
        return int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)

    def usage(self) -> list[tuple[int, int]]:
        """(色卡下标, 颗数)，按颗数从多到少。"""
        beads, counts = np.unique(self.cells[self.cells != EMPTY], return_counts=True)
        order = np.argsort(-counts, kind="stable")
        return [(int(beads[i]), int(counts[i])) for i in order]


def trim(pattern: Pattern) -> Pattern:
    """裁到有颜色格子的外接矩形，四周各加 1 格空位。全空时保持原样，好让用户继续画。"""
    filled = pattern.cells != EMPTY
    if not filled.any():
        return pattern
    rows, cols = np.nonzero(filled.any(1))[0], np.nonzero(filled.any(0))[0]
    window = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
    ax, bx, ay, by = pattern.to_source
    return Pattern(np.pad(pattern.cells[window], 1, constant_values=EMPTY),
                   np.pad(pattern.classes[window], 1, constant_values=EMPTY),
                   (ax, bx + ax * (int(cols[0]) - 1), ay, by + ay * (int(rows[0]) - 1)))


# ---------------------------------------------------------------- 编辑

def paint(pattern: Pattern, positions, bead: int) -> Pattern:
    """给一批格子上色；bead=EMPTY 即擦除。可以画在四周的空位上，图纸会自动变大。"""
    cells, classes = pattern.cells.copy(), pattern.classes.copy()
    for r, c in positions:
        if 0 <= r < cells.shape[0] and 0 <= c < cells.shape[1]:
            cells[r, c], classes[r, c] = bead, EMPTY
    return trim(replace(pattern, cells=cells, classes=classes))


def fill(pattern: Pattern, row: int, col: int, bead: int) -> Pattern:
    """连片换色：与 (row, col) 上下左右相连的同色格子一起换。"""
    old = pattern.cells[row, col]
    if old == EMPTY:
        return pattern          # 空白区没有边界意义，避免误点把整张图填满
    region, _ = ndimage.label(pattern.cells == old, FOUR_WAY)
    return _recolour(pattern, region == region[row, col], bead)


def replace_bead(pattern: Pattern, old: int, new: int) -> Pattern:
    """整色替换：全图的 old 换成 new。"""
    return _recolour(pattern, pattern.cells == old, new) if old != EMPTY else pattern


def remap_class(pattern: Pattern, class_id: int, bead: int) -> Pattern:
    """把来自同一类原色的格子整体换成另一个色号。"""
    return _recolour(pattern, (pattern.classes == class_id) & (pattern.cells != EMPTY), bead, keep_class=True)


def _recolour(pattern: Pattern, where: np.ndarray, bead: int, keep_class: bool = False) -> Pattern:
    cells = np.where(where, bead, pattern.cells)
    classes = pattern.classes if keep_class else np.where(where, EMPTY, pattern.classes)
    return trim(replace(pattern, cells=cells, classes=classes))


def mirror(pattern: Pattern) -> Pattern:
    """左右镜像（烫背面时用）。"""
    ax, bx, ay, by = pattern.to_source
    return Pattern(pattern.cells[:, ::-1].copy(), pattern.classes[:, ::-1].copy(), (-ax, bx + ax * pattern.shape[1], ay, by))


# ---------------------------------------------------------------- 缩放

def _content(pattern: Pattern) -> Pattern:
    """去掉四周空位，只留图案。"""
    if not (pattern.cells != EMPTY).any():
        raise ValueError("图纸是空的，不能缩放")
    pattern = trim(pattern)
    ax, bx, ay, by = pattern.to_source
    return Pattern(pattern.cells[1:-1, 1:-1], pattern.classes[1:-1, 1:-1], (ax, bx + ax, ay, by + ay))


def _check_size(cols: int, rows: int):
    if max(cols, rows) > MAX_SIDE:
        raise ValueError(f"放大后有 {cols}×{rows} 格，超过上限 {MAX_SIDE}")


def enlarge(pattern: Pattern, factor: int) -> Pattern:
    """整数倍放大：每格变成 factor × factor 格。"""
    if factor < 1:
        raise ValueError("放大倍数必须是正整数")
    inner = _content(pattern)
    _check_size(inner.shape[1] * factor, inner.shape[0] * factor)
    ax, bx, ay, by = inner.to_source
    block = np.ones((factor, factor), int)
    return trim(Pattern(np.kron(inner.cells, block), np.kron(inner.classes, block), (ax / factor, bx, ay / factor, by)))


def smooth_double(pattern: Pattern) -> Pattern:
    """圆滑放大 2 倍（Scale2x / EPX），只会复制已有的色号。"""
    inner = _content(pattern)
    rows, cols = inner.shape
    _check_size(cols * 2, rows * 2)
    code = np.pad(inner.cells, 1, constant_values=EMPTY)
    place = np.pad(np.arange(rows * cols).reshape(rows, cols), 1, constant_values=-1)       # 记录颜色取自哪一格
    centre = (slice(1, -1), slice(1, -1))
    around = {"up": (slice(0, -2), slice(1, -1)), "down": (slice(2, None), slice(1, -1)),
              "left": (slice(1, -1), slice(0, -2)), "right": (slice(1, -1), slice(2, None))}
    value = {k: code[w] for k, w in around.items()}
    source = {k: place[w] for k, w in around.items()}
    active = (value["up"] != value["down"]) & (value["left"] != value["right"])
    picked = np.empty((rows * 2, cols * 2), int)
    for (dr, dc), (vertical, side) in {(0, 0): ("up", "left"), (0, 1): ("up", "right"),
                                       (1, 0): ("down", "left"), (1, 1): ("down", "right")}.items():
        picked[dr::2, dc::2] = np.where(active & (value[vertical] == value[side]), source[side], place[centre])
    flat_cells, flat_classes = np.append(inner.cells.ravel(), EMPTY), np.append(inner.classes.ravel(), EMPTY)
    ax, bx, ay, by = inner.to_source
    return trim(Pattern(flat_cells[picked], flat_classes[picked], (ax / 2, bx, ay / 2, by)))


def shrink(pattern: Pattern, cols: int) -> Pattern:
    """缩小到图案宽 cols 格：每个目标格子取覆盖面积最大的色号（空格也参与投票）。"""
    inner = _content(pattern)
    old_rows, old_cols = inner.shape
    if not 1 <= cols <= old_cols:
        raise ValueError(f"缩小后的宽度要在 1 到 {old_cols} 格之间")
    rows = max(1, round(old_rows * cols / old_cols))

    def overlap(count, size):
        edges = np.arange(count + 1) * size / count
        at = np.arange(size)
        return np.maximum(np.minimum(edges[1:, None], at + 1) - np.maximum(edges[:-1, None], at), 0)

    by_row, by_col = overlap(rows, old_rows), overlap(cols, old_cols)

    def vote(values):
        names = np.unique(values)
        names = np.r_[names[names != EMPTY], names[names == EMPTY]]         # 平票时有颜色的优先于空格
        area = np.stack([by_row @ (values == n) @ by_col.T for n in names])
        return names[(area > area.max(0) - 1e-9).argmax(0)]

    cells = vote(inner.cells)
    ax, bx, ay, by = inner.to_source
    result = Pattern(cells, np.where(cells == EMPTY, EMPTY, vote(inner.classes)),
                     (ax * old_cols / cols, bx, ay * old_rows / rows, by))
    if not (cells != EMPTY).any():
        raise ValueError("缩得太小，图案消失了")
    return trim(result)


# ---------------------------------------------------------------- 尺寸

def physical_size(pattern: Pattern, bead_mm: float, board: int) -> dict:
    """成品厘米数和拼板数，只按图案算，不含四周空位。"""
    cols, rows = pattern.content_size
    across, down = -(-cols // board), -(-rows // board)
    return {"cols": cols, "rows": rows, "width_cm": round(cols * bead_mm / 10, 2), "height_cm": round(rows * bead_mm / 10, 2),
            "boards_across": across, "boards_down": down, "boards": across * down}


# ---------------------------------------------------------------- 完整转换

@dataclass
class Options:
    mode: str = "pixel"                 # pixel 像素图 / photo 照片 / chart 现成图纸（由 core.chart 读）
    chart_brand: str | None = None      # 现成图纸用的是哪家色号；None = 自动判断
    photo_cols: int = 60
    strength: float | None = None       # 去背景强度 0~1；None = 像素图 0.5，照片 0
    threshold: float = 3.               # 归类的 ΔE2000 阈值
    distinct: bool | None = None        # 不同颜色不合并；None = 像素图开，照片关
    max_colours: int | None = None      # None = 像素图不限，照片 24；0 = 不限
    enabled: list[str] | None = None    # 启用的颜色 hex；None = 色卡默认
    allow_transparent: bool = False
    force_background: list = field(default_factory=list)    # 用户画笔：格线序号 [row, col]
    force_pattern: list = field(default_factory=list)
    remove_islands: bool = False
    restore: bool = False              # 实验性低清修复，仅在像素图转换时使用

    def resolved(self) -> "Options":
        photo = self.mode == "photo"
        return replace(self, strength=(0. if photo else .5) if self.strength is None else self.strength,
                       distinct=not photo if self.distinct is None else self.distinct,
                       max_colours=(24 if photo else 0) if self.max_colours is None else self.max_colours)


@dataclass
class Conversion:
    cells: Cells
    background: BackgroundResult
    class_lab: np.ndarray
    class_counts: np.ndarray
    match: Match
    pattern: Pattern
    audit: dict
    restored: bool = False


def read_cells(image: np.ndarray, grid: Grid | None, options: Options, roi=None) -> tuple[Cells, BackgroundResult]:
    """取色并判断背景（还不配色号），界面第一步的预览用它。"""
    options = options.resolved()
    if options.mode == "photo":
        cells = sample_photo(image, options.photo_cols, roi)
    elif grid is None:
        raise ValueError("还没有网格")
    else:
        cells = sample_cells(image, grid, roi)

    def mask(points):
        result = np.zeros(cells.shape, bool)
        for r, c in points:
            r, c = r - cells.first_row, c - cells.first_col
            if 0 <= r < result.shape[0] and 0 <= c < result.shape[1]:
                result[r, c] = True
        return result

    background = find_background(cells, options.strength, mask(options.force_background), mask(options.force_pattern))
    if options.remove_islands:
        for island in background.islands:
            background.background[island.cells[:, 0], island.cells[:, 1]] = True
            island.removed = True
    return cells, background


def subject_box(cells: Cells, background: BackgroundResult) -> tuple[int, int, int, int] | None:
    """最大一块主体的外接矩形，格线序号 (左, 上, 右, 下)，右和下不含。"""
    labels, count = ndimage.label(~background.background, EIGHT_WAY)
    if not count:
        return None
    main = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    rows, cols = np.nonzero(main.any(1))[0], np.nonzero(main.any(0))[0]
    return (int(cols[0]) + cells.first_col, int(rows[0]) + cells.first_row,
            int(cols[-1]) + 1 + cells.first_col, int(rows[-1]) + 1 + cells.first_row)


def grid_from_columns(image: np.ndarray, cols: int, hints: list[Grid], options: Options | None = None, roi=None) -> tuple[Grid, bool]:
    """用户告诉主体横向有几格，据此重新找网格。返回 (网格, 主体列数是否正好等于 cols)。

    先从现有候选和突变曲线估计主体宽度，得到大致格宽，再在它附近扫描、精修，
    逐个检查去掉背景后主体是不是正好 cols 列。
    """
    if cols < 2:
        raise ValueError("格数至少是 2")
    options, flat = options or Options(), flatten_alpha(image)

    def box_of(grid):
        cells, background = read_cells(image, grid, options, roi)
        return subject_box(cells, background)

    spans = []
    for hint in hints:
        box = box_of(hint)
        if box:
            spans.append((float(hint.x_line(box[0])), float(hint.x_line(box[2])), float(hint.y_line(box[1]))))
    x0, y0, x1, y1 = roi or (0, 0, image.shape[1], image.shape[0])
    lab = to_lab(flat[y0:y1, x0:x1])
    across, down = edge_profile(lab, 1), edge_profile(lab, 0)
    if across and down:
        spans.append((x0 + across.low + .5, x0 + across.high + .5, y0 + down.low + .5))
    if not spans:
        raise ValueError("图上没有可用的颜色边界，请改用“点两个格角”")

    wanted: list[float] = []
    for left, right, _ in spans:
        guess = (right - left) / cols
        for q in [guess] + likely_pitches(flat, guess * (1 - 1.3 / cols), guess * (1 + 1.3 / cols), 4, roi):
            if all(abs(np.log(q / other)) > .002 for other in wanted):
                wanted.append(q)
    best = None
    for grid in refine_near(flat, wanted, roi):
        box = box_of(grid)
        if box and box[2] - box[0] == cols and grid.score > 0:
            return grid, True
        best = best or grid
    left, right, top = spans[0]
    return Grid((right - left) / cols, (right - left) / cols, left, top).normalized(), False


def convert(image: np.ndarray, grid: Grid | None, palette: Palette, options: Options | None = None, roi=None) -> Conversion:
    """图片 → 图纸。顺序固定：取色 → 背景 → 归类 → 配色号 → 裁边 → 回代检查。"""
    auto_distinct = options is None or options.distinct is None
    options = (options or Options()).resolved()
    cells, background = read_cells(image, grid, options, roi)
    keep = ~background.background
    if not keep.any():
        raise ValueError("所有格子都被判成了背景，请调低去背景强度")
    restored = False
    if options.restore and options.mode == "pixel" and image.shape[2] == 3:
        from core.restoration import eligible, restore_colours
        if eligible(keep, cells.spread, max(cells.grid.pitch_x, cells.grid.pitch_y)):
            restored = True
            cells = replace(cells, lab=restore_colours(cells.lab, keep))
            # 压缩噪声可能把一种颜色分成多类。允许它们共用最近色号，尊重显式指定。
            if auto_distinct:
                options = replace(options, distinct=False)
    classes = np.full(cells.shape, EMPTY)
    classes[keep], class_lab = cluster_colours(cells.lab[keep], options.threshold, cells.noise)
    counts = np.bincount(classes[keep], minlength=len(class_lab))
    match = match_classes(class_lab, palette, palette.usable(options.enabled, options.allow_transparent), options.distinct)
    if options.max_colours and len(np.unique(match.bead)) > options.max_colours:
        match.bead = limit_colours(match.bead, counts, palette, options.max_colours)
        match.delta = delta_e(class_lab, palette.lab[match.bead])
        match.shared = [np.nonzero(match.bead == b)[0].tolist() for b in np.unique(match.bead) if (match.bead == b).sum() > 1]
    codes = np.full(cells.shape, EMPTY)
    codes[keep] = match.bead[classes[keep]]
    pattern = trim(Pattern(codes, classes, (1., float(cells.first_col), 1., float(cells.first_row))))
    return Conversion(cells, background, class_lab, counts, match, pattern,
                      audit(image, cells.grid, pattern, palette), restored=restored)


# ---------------------------------------------------------------- 回代检查

def _region_colours(image: np.ndarray, grid: Grid, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """直接从原图读每格中央 50% 区域的平均色（Lab）。与取色模块各写各的，互相校验。"""
    height, width = image.shape[:2]
    steps = (.3, .4, .5, .6, .7)
    total = np.zeros((len(rows), len(cols), 3))
    for v in steps:
        ys = np.floor(grid.y_line(rows + v)).astype(int).clip(0, height - 1)
        for u in steps:
            xs = np.floor(grid.x_line(cols + u)).astype(int).clip(0, width - 1)
            total += image[ys][:, xs, :3]
    return to_lab((total / len(steps) ** 2).round().astype(np.uint8)).astype(np.float64)


def audit(image: np.ndarray, grid: Grid, pattern: Pattern, palette: Palette, top: int = 10) -> dict:
    """把图纸按网格画回原图位置，逐格与原图比较。

    worst：差异最大的格子（原图坐标，方便界面跳转）；
    shifted：把图纸整体挪动 1 格后反而更吻合，说明行列可能错位。
    """
    ax, bx, ay, by = pattern.to_source
    rows, cols = np.arange(pattern.shape[0]) * ay + by, np.arange(pattern.shape[1]) * ax + bx
    filled = pattern.cells != EMPTY
    actual = _region_colours(image, grid, rows, cols)
    drawn = palette.lab[np.where(filled, pattern.cells, 0)]
    gap = np.where(filled, delta_e(actual, drawn), 0)
    here = np.linalg.norm(actual - drawn, axis=2)[filled].mean()
    shifted = []
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        other = _region_colours(image, grid, rows + dr, cols + dc)
        if np.linalg.norm(other - drawn, axis=2)[filled].mean() < here - 1:
            shifted.append([dr, dc])
    worst = []
    for i in np.argsort(-gap, axis=None, kind="stable")[:top]:
        r, c = np.unravel_index(i, gap.shape)
        if filled[r, c]:
            worst.append({"source_row": int(round(rows[r])), "source_col": int(round(cols[c])), "delta": round(float(gap[r, c]), 2),
                          "original": _hex(actual[r, c]), "bead": int(pattern.cells[r, c])})
    values = gap[filled]
    return {"mean": round(float(values.mean()), 2), "p95": round(float(np.percentile(values, 95)), 2),
            "max": round(float(values.max()), 2), "shifted": shifted, "worst": worst}


def _hex(lab) -> str:
    from skimage.color import lab2rgb
    return "#%02X%02X%02X" % tuple((lab2rgb(np.asarray(lab, np.float64)) * 255).round().clip(0, 255).astype(int))
