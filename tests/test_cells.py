"""取色和背景判断验收：python -m tests.test_cells [--seeds 1,2,3]"""
from tests.common import SEEDS, parallel, utf8_output

import argparse
import collections
import sys
import time

import numpy as np

COUNT = 180


def truth_for(case, cells, grid):
    """把真值对齐到检测出的格子：返回 (真值颜色序号，-1 为背景；是否对齐成功)。"""
    col0 = int(np.round((case.origin_x - grid.origin_x) / grid.pitch_x)) - cells.first_col
    row0 = int(np.round((case.origin_y - grid.origin_y) / grid.pitch_y)) - cells.first_row
    truth = np.full(cells.shape, -1)
    truth[row0:row0 + case.rows, col0:col0 + case.cols] = case.index
    return truth


def run_one(job):
    from core.cells import delta_e, find_background, flatten_alpha, sample_cells
    from core.grid import detect, to_lab
    from tests.generator import grid_error, make_case
    case = make_case(*job)
    grid = detect(flatten_alpha(case.image)).best
    if grid_error(case, grid) >= .15:
        return None
    cells = sample_cells(case.image, grid)
    truth = truth_for(case, cells, grid)
    subject = truth >= 0
    true_lab = to_lab(case.palette[truth[subject]][None].astype(np.uint8))[0]
    error = delta_e(cells.lab[subject], true_lab)
    background = find_background(cells).background
    return (case.kind, min(case.pitch_x, case.pitch_y), int(subject.sum()), int((error >= 5).sum()),
            int((background & subject).sum()), int((~subject).sum()), int((~background & ~subject).sum()), case.label)


def main():
    utf8_output()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    from tests.generator import CLOSED_KINDS
    kinds = ("base",) + CLOSED_KINDS
    all_good = True
    for seed in map(int, args.seeds.split(",")):
        started = time.time()
        jobs = [(seed, 1000 + i, (6, 12) if i % 3 == 0 else (12, 40), kinds[i % len(kinds)], 1100) for i in range(COUNT)]
        rows = [r for r in parallel(run_one, jobs) if r]
        for title, chosen in (("格宽≥12", [r for r in rows if r[1] >= 12]), ("格宽6~12", [r for r in rows if r[1] < 12]), ("全部", rows)):
            cells, wrong = sum(r[2] for r in chosen), sum(r[3] for r in chosen)
            share = 1 - wrong / cells
            all_good &= title != "全部" or share >= .995
            print(f"种子{seed} 取色 {title}: {len(chosen)} 张图 {cells} 格，ΔE2000<5 的占 {share:.3%}（要求 ≥99.5%）")
        closed = [r for r in rows if r[0] in CLOSED_KINDS]
        lost = sum(r[4] for r in closed) / sum(r[2] for r in closed)
        left = sum(r[6] for r in closed) / sum(r[5] for r in closed)
        all_good &= lost < .005 and left < .01
        print(f"种子{seed} 背景 {len(closed)} 张闭合轮廓图: 主体误删 {lost:.3%}（要求 <0.5%），背景残留 {left:.3%}（要求 <1%）  {time.time() - started:.0f}s")
        opened = [r for r in rows if r[0] == "base"]
        print(f"    参考：{len(opened)} 张没有轮廓的图（主体可能直接接触相近的背景色）误删 "
              f"{sum(r[4] for r in opened) / sum(r[2] for r in opened):.2%}，残留 {sum(r[6] for r in opened) / sum(r[5] for r in opened):.2%}")
        by_kind = collections.defaultdict(lambda: np.zeros(4))
        for r in closed:
            by_kind[r[0]] += (r[4], r[2], r[6], r[5])
        print("    分种类 误删/残留:", "  ".join(f"{k} {v[0] / v[1]:.2%}/{v[2] / v[3]:.2%}" for k, v in by_kind.items()), flush=True)
        if args.detail:
            for r in sorted(closed, key=lambda r: -(r[4] / r[2] + r[6] / r[5]))[:8]:
                print(f"    {r[7]} 误删 {r[4]}/{r[2]} 残留 {r[6]}/{r[5]}")
            for r in sorted(rows, key=lambda r: -r[3] / r[2])[:8]:
                print(f"    {r[7]} 取色超标 {r[3]}/{r[2]}")
    sys.exit(0 if all_good else 1)


if __name__ == "__main__":
    main()
