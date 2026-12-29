"""色卡读取、颜色归类、匹配色号。"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from skimage.color import lab2rgb

from core.cells import TO_YCC, pairwise_delta_e
from core.grid import to_lab

BRANDS = ("MARD", "COCO", "漫漫", "盼盼", "咪小窝")
DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "palette.csv"
TRANSPARENT_MARD = {"H1"}       # 透明豆，默认不参与自动匹配
SHARE_LIMIT = 6.0               # 为了不合并而多出来的 ΔE 超过它，就允许共用色号
WARN_DELTA = 8.0


class PaletteError(ValueError):
    """色卡文件有问题，消息可以直接给用户看。"""


def display_code(code: str) -> str:
    """去掉补位的 0：A01 -> A1。"""
    return re.sub(r"^([A-Za-z]+)0+(?=\d)", r"\1", code.strip())


@dataclass(frozen=True)
class Bead:
    hex: str
    codes: dict[str, str]       # 品牌 -> 色号
    enabled: bool = True

    def code(self, brand: str = "MARD") -> str:
        return self.codes.get(brand) or next((c for c in self.codes.values() if c), self.hex)

    @property
    def transparent(self) -> bool:
        return self.codes.get("MARD") in TRANSPARENT_MARD


@dataclass
class Palette:
    beads: list[Bead]
    brands: list[str]
    lab: np.ndarray = field(init=False)

    def __post_init__(self):
        rgb = np.array([[int(b.hex[i:i + 2], 16) for i in (1, 3, 5)] for b in self.beads], np.uint8)
        self.rgb = rgb
        self.lab = to_lab(rgb[None])[0].astype(np.float64)
        self.index_of = {b.hex: i for i, b in enumerate(self.beads)}

    def __len__(self):
        return len(self.beads)

    def usable(self, enabled_hex=None, allow_transparent: bool = False) -> np.ndarray:
        """可参与自动匹配的豆子下标。enabled_hex=None 表示用色卡自带的启用状态。"""
        chosen = {h.upper() for h in enabled_hex} if enabled_hex is not None else None
        keep = [i for i, b in enumerate(self.beads)
                if (b.enabled if chosen is None else b.hex in chosen) and (allow_transparent or not b.transparent)]
        if not keep:
            raise PaletteError("没有可用的颜色，请至少启用一种豆子")
        return np.array(keep)


def parse_palette(text: str) -> Palette:
    """解析色卡 CSV。必须有 hex 列；其余列名当作品牌，enabled 列可省略。"""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    names = [n.strip() for n in reader.fieldnames or []]
    reader.fieldnames = names
    if "hex" not in names:
        raise PaletteError("色卡 CSV 缺少 hex 列")
    brands = [n for n in names if n and n not in ("hex", "enabled")]
    if not brands:
        raise PaletteError("色卡 CSV 至少要有一列色号，例如 MARD 或 code")
    beads, seen = [], set()
    for line, row in enumerate(reader, 2):
        value = (row["hex"] or "").strip().upper()
        if not value and not any((v or "").strip() for v in row.values() if isinstance(v, str)):
            continue
        if not value.startswith("#"):
            value = "#" + value
        if not re.fullmatch(r"#[0-9A-F]{6}", value):
            raise PaletteError(f"第 {line} 行的颜色 {row['hex']!r} 不是 #RRGGBB 格式")
        if value in seen:
            raise PaletteError(f"第 {line} 行的颜色 {value} 重复了")
        seen.add(value)
        codes = {b: display_code(row[b] or "") for b in brands}
        enabled = (row.get("enabled") or "1").strip().lower() not in ("0", "false", "no", "否")
        beads.append(Bead(value, codes, enabled))
    if not beads:
        raise PaletteError("色卡 CSV 里没有颜色")
    return Palette(beads, brands)


def load_palette(path=DEFAULT_CSV) -> Palette:
    return parse_palette(Path(path).read_text(encoding="utf-8-sig"))


# ---------------------------------------------------------------- 归类

def _condense(lab: np.ndarray, radius: float, limit: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """格子太多时先把几乎相同的颜色并到一起，返回 (代表色, 每格归属)。"""
    points, owner = np.unique(np.round(lab, 1), axis=0, return_inverse=True)
    owner = owner.reshape(-1)
    while len(points) > limit:
        counts = np.bincount(owner, minlength=len(points))
        target = np.full(len(points), -1)
        leaders = []
        for i in np.argsort(-counts, kind="stable"):
            if target[i] < 0:
                free = np.nonzero(target < 0)[0]
                near = free[np.linalg.norm(points[free] - points[i], axis=1) < radius]
                target[near] = len(leaders)
                target[i] = len(leaders)
                leaders.append(i)
        points, owner = points[leaders], target[owner]
        radius *= 1.5
    return points, owner


def _complete_linkage(lab: np.ndarray, threshold: float) -> np.ndarray:
    points, owner = _condense(lab, threshold / 4)
    if len(points) < 2:
        return owner
    distance = pairwise_delta_e(points, points)
    tree = linkage(squareform((distance + distance.T) / 2, checks=False), "complete")
    return (fcluster(tree, threshold, "distance") - 1)[owner]


def _density_peaks(lab: np.ndarray, noise: float) -> np.ndarray:
    """给格子很小的压缩图用：同一种颜色的格子被压缩噪声散成一团，每团只有一个密度峰。

    在亮度 / 色度空间里做 mean-shift，每个颜色都爬到自己那团的峰顶，峰顶相同的算一类；
    落单的离群格（多半是噪声特别大的格子）并入 5 倍噪声范围内最近的大类。
    """
    sigma = float(np.clip(.4 * noise, 1.5, 4.))
    ycc = lab2rgb(lab) * 255 @ TO_YCC.T
    points, owner = _condense(ycc, sigma / 3)
    counts = np.bincount(owner).astype(float)

    def squared_distance(a, b):
        return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T, 0)

    peaks = points.copy()
    for _ in range(60):
        weight = np.exp(-squared_distance(peaks, points) / (2 * sigma ** 2)) * counts
        moved = weight @ points / weight.sum(1, keepdims=True)
        shift = np.abs(moved - peaks).max()
        peaks = moved
        if shift < .02:
            break
    _, labels = connected_components(csr_matrix(squared_distance(peaks, peaks) < sigma ** 2), directed=False)

    size = np.bincount(labels, counts)
    centre = np.array([np.average(points[labels == k], axis=0, weights=counts[labels == k]) for k in range(len(size))])
    target = np.arange(len(size))
    for k in np.argsort(size, kind="stable"):
        bigger = np.nonzero(size >= max(size[k] * 12, 3))[0]
        if len(bigger):
            gap = np.linalg.norm(centre[bigger] - centre[k], axis=1)
            if gap.min() < 5 * sigma:
                target[k] = bigger[gap.argmin()]
    while (target != target[target]).any():
        target = target[target]
    return target[labels][owner]


def cluster_colours(lab: np.ndarray, threshold: float = 3., noise: float = 0.) -> tuple[np.ndarray, np.ndarray]:
    """把格子颜色归类。返回 (每格的类别, 每类的代表色 Lab)，类别按格数从多到少编号。

    1. 清晰的图：层次聚类，complete linkage，类内任意两色 ΔE2000 不超过 threshold；
       noise > 0（格子很小的压缩图）：改用密度峰，见 _density_peaks；
    2. 代表色之间仍小于 threshold 的类合并（同一种颜色被从中间劈开的情况）。
    """
    lab = np.asarray(lab, np.float64).reshape(-1, 3)
    if len(lab) == 0:
        return np.zeros(0, int), np.zeros((0, 3))
    labels = _density_peaks(lab, noise) if noise > 0 else _complete_linkage(lab, threshold)

    _, labels = np.unique(labels, return_inverse=True)
    counts = np.bincount(labels)
    centres = np.array([np.median(lab[labels == k], axis=0) for k in range(len(counts))])
    anchors: list[int] = []
    target = np.arange(len(counts))
    for k in np.argsort(-counts, kind="stable"):
        if anchors:
            gap = pairwise_delta_e(centres[k:k + 1], centres[anchors])[0]
            if gap.min() < threshold:
                target[k] = anchors[int(gap.argmin())]
                continue
        anchors.append(k)
    _, labels = np.unique(target[labels], return_inverse=True)
    order = np.argsort(-np.bincount(labels), kind="stable")
    rank = np.empty(len(order), int)
    rank[order] = np.arange(len(order))
    labels = rank[labels]
    return labels, np.array([np.median(lab[labels == k], axis=0) for k in range(len(order))])


# ---------------------------------------------------------------- 匹配

@dataclass
class Match:
    bead: np.ndarray            # 每类 -> 色卡下标
    delta: np.ndarray           # 每类与匹配色的 ΔE2000
    shared: list[list[int]]     # 共用同一色号的类


def match_classes(classes: np.ndarray, palette: Palette, usable: np.ndarray, distinct: bool = True) -> Match:
    """每类配一个色号。

    distinct=True 时尽量让不同的类用不同色号：整体求总色差最小的分配；
    给每一类加一个"共用"选项，代价是 最近色差 + SHARE_LIMIT，
    所以只有当某一类为了不重复要多付出 6 以上的 ΔE 时才会共用。
    """
    if len(classes) == 0:
        return Match(np.zeros(0, int), np.zeros(0), [])
    cost = pairwise_delta_e(classes, palette.lab[usable])
    nearest = cost.argmin(1)
    choice = nearest.copy()
    if distinct and len(np.unique(nearest)) < len(nearest):
        best = cost.min(1)
        share = np.full((len(classes), len(classes)), 1e6)
        np.fill_diagonal(share, best + SHARE_LIMIT)
        rows, cols = linear_sum_assignment(np.hstack([cost, share]))
        for r, c in zip(rows, cols):
            choice[r] = c if c < len(usable) else nearest[r]
    shared = [np.nonzero(choice == c)[0].tolist() for c in np.unique(choice) if (choice == c).sum() > 1]
    return Match(usable[choice], cost[np.arange(len(classes)), choice], shared)


def limit_colours(bead: np.ndarray, counts: np.ndarray, palette: Palette, limit: int) -> np.ndarray:
    """把用到的色号合并到 limit 种以内：每次合并"颗数 × 色差"代价最小的一对。"""
    bead = bead.copy()
    while True:
        used = np.unique(bead)
        if limit < 1 or len(used) <= limit:
            return bead
        total = np.array([counts[bead == b].sum() for b in used])
        gap = pairwise_delta_e(palette.lab[used], palette.lab[used])
        np.fill_diagonal(gap, np.inf)
        loss = np.where(total[:, None] <= total[None], total[:, None] * gap, np.inf)    # 少的并入多的
        i, j = np.unravel_index(loss.argmin(), loss.shape)
        bead[bead == used[i]] = used[j]


def nearest_beads(lab: np.ndarray, palette: Palette, usable: np.ndarray) -> list[tuple[int, float]]:
    """某个颜色的全部候选，按 ΔE 从小到大。"""
    cost = pairwise_delta_e(np.asarray(lab)[None], palette.lab[usable])[0]
    return [(int(usable[i]), float(cost[i])) for i in cost.argsort(kind="stable")]
