"""图纸规则检查：python -m tests.test_pattern"""
import numpy as np

from core.cells import Cells, find_background, resize_outline
from core.grid import Grid, detect, to_lab
from core.palette import load_palette
from core.pattern import (EMPTY, Options, Pattern, convert, enlarge, fill, mirror, paint, physical_size, replace_bead,
                          shrink, smooth_double, trim)
from tests.common import utf8_output


def make(cells):
    cells = np.array(cells)
    return trim(Pattern(cells, np.where(cells == EMPTY, EMPTY, cells)))


def check(name, condition):
    print(("通过" if condition else "失败"), "|", name)
    if not condition:
        raise SystemExit(1)


def main():
    utf8_output()
    palette = load_palette()
    rng = np.random.default_rng(0)

    # 10×10 图案的完整流程：画成 20 像素一格的图，白底留边
    beads = palette.usable()[rng.integers(0, 200, 6)]
    art = beads[rng.integers(0, 6, (10, 10))]
    image = np.full((280, 290, 3), 255, np.uint8)
    image[37:237, 43:243] = np.kron(palette.rgb[art], np.ones((20, 20, 1), np.uint8))
    result = convert(image, detect(image).best, palette)
    check(f"10×10 图案输出 {result.pattern.shape[1]}×{result.pattern.shape[0]}，应为 12×12", result.pattern.shape == (12, 12))
    check("10×10 图案逐格色号与原图完全一致", (result.pattern.cells[1:-1, 1:-1] == art).all())
    check("回代检查没有报错位", result.audit["shifted"] == [] and result.audit["max"] < 1)
    wrong = Pattern(result.pattern.cells, result.pattern.classes, tuple(np.add(result.pattern.to_source, (0, 1, 0, 0))))
    from core.pattern import audit
    check("故意错开一列时，回代检查能发现", [0, -1] in audit(image, result.cells.grid, wrong, palette)["shifted"])

    base = make([[1, 1, 2], [1, EMPTY, 2], [3, 3, 3]])
    check("四周各留 1 格空位", base.shape == (5, 5) and (base.cells[0] == EMPTY).all() and (base.cells[:, -1] == EMPTY).all())
    grown = paint(base, [(0, 0)], 5)
    check("画在空位上，图纸自动变大并重新留边", grown.shape == (6, 6) and grown.cells[1, 1] == 5)
    check("擦除整列后自动裁边", paint(base, [(1, 3), (2, 3), (3, 3)], EMPTY).content_size == (2, 3))
    check("画完再擦掉，回到原来的图纸和原图对位", np.array_equal(paint(grown, [(1, 1)], EMPTY).cells, base.cells)
          and paint(grown, [(1, 1)], EMPTY).to_source == base.to_source)
    diagonal = make([[1, 2], [2, 1]])
    check("连片换色不走斜角", (fill(diagonal, 1, 1, 9).cells == 9).sum() == 1)
    check("整色替换", (replace_bead(diagonal, 1, 9).cells == 9).sum() == 2)
    check("镜像两次还原", np.array_equal(mirror(mirror(base)).cells, base.cells) and mirror(mirror(base)).to_source == base.to_source)

    big = enlarge(base, 3)
    check("整数放大 3 倍", big.content_size == (9, 9) and set(np.unique(big.cells)) == set(np.unique(base.cells)))
    check("放大后再缩小回原尺寸，完全还原", np.array_equal(shrink(big, 3).cells, base.cells))
    round_shape = smooth_double(make([[EMPTY, 1], [1, 1]]))
    check("圆滑放大：凹角补圆、凸角削圆（按 Scale2x 定义手算）", round_shape.cells[1:-1, 1:-1].tolist() == [[-1, -1, 1, 1], [-1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, -1]])
    art_pattern = make(rng.integers(0, 6, (13, 17)))
    twice = smooth_double(smooth_double(art_pattern))
    check("连续圆滑放大，尺寸正确且不产生新色号", twice.content_size == (68, 52) and set(np.unique(twice.cells)) <= set(np.unique(art_pattern.cells)))
    small = shrink(art_pattern, 7)
    check("非整数缩小不产生新色号", small.content_size == (7, 5) and set(np.unique(small.cells)) <= set(np.unique(art_pattern.cells)))

    size = physical_size(make(np.ones((53, 104), int)), 2.6, 52)
    check("成品尺寸和板数只按图案算", (size["width_cm"], size["height_cm"], size["boards"]) == (27.04, 13.78, 4))

    photo = (np.stack([*np.meshgrid(np.linspace(0, 255, 300), np.linspace(0, 255, 200)), np.full((200, 300), 120.)], -1)).astype(np.uint8)
    result = convert(photo, None, palette, Options(mode="photo", photo_cols=50))
    check(f"照片模式 {result.pattern.content_size}，用色 {len(result.pattern.usage())} ≤ 24",
          result.pattern.content_size == (50, 33) and len(result.pattern.usage()) <= 24)

    # 第一步界面：外扩 / 缩小一圈，左右键改单格
    square = np.ones((16, 16), bool)
    square[3:13, 3:13] = False
    wide, clipped = resize_outline(square, 1)
    expected = np.ones((16, 16), bool)
    expected[2:14, 2:14] = False
    expected[[2, 2, 13, 13], [2, 13, 2, 13]] = True
    check("外扩一圈：10×10 变成 12×12 去掉四个顶点", np.array_equal(wide, expected) and not clipped)
    check("再缩小一圈：变回 10×10", np.array_equal(resize_outline(wide, -1)[0], square))
    hollow = square.copy()
    hollow[6:9, 6:9] = True
    check("外扩和缩小都不动图案内部的空洞", resize_outline(hollow, 1)[0][6:9, 6:9].all() and (~resize_outline(hollow, -1)[0]).sum() == 64 - 9)
    edge, clipped = resize_outline(square[3:, 3:], 1)
    check("图案贴着图片边缘时，只往有格子的方向外扩，并告知", clipped and (~edge).sum() == 120)

    def cells_of(rgb):
        lab = to_lab(rgb.astype(np.uint8))
        return Cells(Grid(20, 20, 0, 0), 0, 0, lab, np.zeros(lab.shape[:2]), np.ones(lab.shape[:2]))

    def extra(cells, *points):      # 手动去掉这几格后，总共少了几格
        forced = np.zeros(cells.shape, bool)
        forced[tuple(np.transpose(points))] = True
        return int((find_background(cells, .5, forced).background & ~find_background(cells).background).sum())

    face = np.full((12, 12, 3), 255)
    face[2:10, 2:10] = 20
    face[3:9, 3:9] = 255            # 白底、黑轮廓、里面也是白色
    check("去掉一格轮廓，里面的白色不受影响", extra(cells_of(face), (2, 5)) == 1)
    check("去掉一格和背景同色的格子，相连的同色格子不受影响", extra(cells_of(face), (5, 5)) == 1)
    gap = face.copy()
    gap[2, 5] = 255                 # 轮廓有缺口，自动判断会从这里漏进去
    seal = np.zeros((12, 12), bool)
    seal[2, 5] = True
    before, after = find_background(cells_of(gap)).background, find_background(cells_of(gap), .5, None, seal).background
    check("加进一格，别的格子不变", np.array_equal(np.argwhere(before != after), [[2, 5]]))
    noisy = cells_of(rng.integers(0, 255, (14, 3))[rng.integers(0, 14, (20, 20))])
    check("图案铺满整张图时，去掉一格就只去掉一格", find_background(noisy).full_bleed and extra(noisy, (10, 10)) == 1)
    print("全部通过")


if __name__ == "__main__":
    main()
