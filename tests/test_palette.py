"""归类与配色验收：python -m tests.test_palette [--seeds 1,2,3]"""
from tests.common import SEEDS, parallel, utf8_output

import argparse
import sys
import time

import numpy as np

COUNT = 180


def run_one(job):
    from core.cells import delta_e, find_background, flatten_alpha, sample_cells
    from core.grid import detect, to_lab
    from core.palette import cluster_colours, load_palette, match_classes
    from tests.generator import grid_error, make_case
    from tests.test_cells import truth_for
    case = make_case(*job)
    grid = detect(flatten_alpha(case.image)).best
    if grid_error(case, grid) >= .15:
        return None
    cells = sample_cells(case.image, grid)
    truth = truth_for(case, cells, grid)
    pattern = ~find_background(cells).background
    labels = np.full(cells.shape, -1)
    labels[pattern], classes = cluster_colours(cells.lab[pattern], noise=cells.noise)
    palette = load_palette()
    match = match_classes(classes, palette, palette.usable())
    both = pattern & (truth >= 0)
    codes = match.bead[labels[both]]
    same = sum(np.bincount(codes[truth[both] == k]).max() for k in np.unique(truth[both]))
    true_lab = to_lab(case.palette[None].astype(np.uint8))[0]
    raw = int((delta_e(cells.lab[both], true_lab[truth[both]]) >= 5).sum())
    denoised = int((delta_e(classes[labels[both]], true_lab[truth[both]]) >= 5).sum())
    return (case.label, min(case.pitch_x, case.pitch_y), int(both.sum()), int(both.sum() - same), raw, denoised,
            len(classes), len(np.unique(truth[both])), cells.noise)


def rules():
    """不依赖模拟图的规则检查。"""
    from core.palette import cluster_colours, display_code, limit_colours, load_palette, match_classes
    palette = load_palette()
    assert len(palette) == 291 and sum(b.enabled for b in palette.beads) == 221
    assert len(palette.usable()) == 220 and len(palette.usable(allow_transparent=True)) == 221
    assert (display_code("A01"), display_code("H10"), display_code("ZG1"), display_code("65")) == ("A1", "H10", "ZG1", "65")
    # 两类最接近同一个色号：分开；差太多才共用
    target = palette.lab[palette.index_of["#FFFFD5"]]
    close = np.array([target, target + [-1, 0, 2]])
    assert len(set(match_classes(close, palette, palette.usable()).bead)) == 2
    assert len(set(match_classes(close, palette, palette.usable(), distinct=False).bead)) == 1
    only_two = np.array([palette.index_of["#FFFFD5"], palette.index_of["#F4D738"]])
    assert match_classes(close, palette, only_two).shared == [[0, 1]]
    many = np.vstack([palette.lab[:30]])
    match = match_classes(many, palette, palette.usable())
    assert len(np.unique(limit_colours(match.bead, np.arange(1, 31), palette, 8))) == 8
    # 无噪声时，ΔE 超过阈值的两种近似色不能被合并，即使其中一种只有一格
    labels, classes = cluster_colours(np.vstack([np.tile([60., 20, 20], (200, 1)), [[65., 20, 20]]]))
    assert len(classes) == 2 and (labels[:200] == 0).all()
    print("规则检查通过：色卡 291 色、默认 221 色、H1 不参与、补位 0、不合并 / 共用、颜色上限、近似色保留")


def main():
    utf8_output()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    rules()
    from tests.generator import CLOSED_KINDS
    kinds = ("base",) + CLOSED_KINDS
    all_good = True
    for seed in map(int, args.seeds.split(",")):
        started = time.time()
        jobs = [(seed, 1000 + i, (6, 12) if i % 3 == 0 else (12, 40), kinds[i % len(kinds)], 1100) for i in range(COUNT)]
        rows = [r for r in parallel(run_one, jobs) if r]
        for title, chosen in (("格宽≥12", [r for r in rows if r[1] >= 12]), ("格宽6~12", [r for r in rows if r[1] < 12]), ("全部", rows)):
            total = sum(r[2] for r in chosen)
            same = 1 - sum(r[3] for r in chosen) / total
            all_good &= title != "全部" or same >= .99
            print(f"种子{seed} {title}: 同色一致 {same:.3%}（要求 ≥99%） | 归类后 ΔE<5 {1 - sum(r[5] for r in chosen) / total:.3%}，归类前 {1 - sum(r[4] for r in chosen) / total:.3%}")
        worst = sum(r[3] / r[2] > .01 for r in rows)
        extra = np.array([r[6] - r[7] for r in rows])
        print(f"    单张低于 99% 的有 {worst}/{len(rows)} 张；归出的类数比真值多：平均 {extra.mean():.1f}，最多 {extra.max()}")
        print(f"    共 {time.time() - started:.0f}s", flush=True)
        if args.detail:
            for r in sorted(rows, key=lambda r: -r[3] / r[2])[:14]:
                print(f"    {r[0]} 不一致 {r[3]}/{r[2]} 归类后超标 {r[5]} 前 {r[4]} 类数 {r[6]} 真 {r[7]} 噪声 {r[8]:.1f}")
    sys.exit(0 if all_good else 1)


if __name__ == "__main__":
    main()
