"""手动修正网格的检查：python -m tests.test_manual_grid"""
from tests.common import parallel, utf8_output

import sys

import numpy as np

COUNT = 48


def run_one(number):
    from core.cells import flatten_alpha
    from core.grid import detect, grid_from_points
    from core.pattern import grid_from_columns
    from tests.generator import CLOSED_KINDS, grid_error, make_case
    case = make_case(1, 5000 + number, (6, 12) if number % 3 == 0 else (12, 40), CLOSED_KINDS[number % 6], 1100)
    flat = flatten_alpha(case.image)
    # 故意从错误的网格出发：把正确候选换成 1.37 倍格宽
    wrong = [g.scaled(1.37) for g in detect(flat).candidates[:1]]
    by_columns, exact = grid_from_columns(case.image, case.cols, wrong)
    # 用户点的位置有最多 0.2 格的手抖
    shake = np.random.default_rng(number).uniform(-.2, .2, 4) * case.pitch_x
    count = max(4, case.cols // 2)
    first = case.origin_x + 2 * case.pitch_x + shake[0], case.origin_y + 3 * case.pitch_y + shake[1]
    second = case.origin_x + (2 + count) * case.pitch_x + shake[2], case.origin_y + 5 * case.pitch_y + shake[3]
    by_points, snapped = grid_from_points(flat, first, second, count)
    return case.label, grid_error(case, by_columns), exact, grid_error(case, by_points), snapped


def main():
    utf8_output()
    rows = parallel(run_one, range(COUNT))
    columns, points = sum(r[1] < .15 for r in rows), sum(r[3] < .15 for r in rows)
    print(f"从错误网格出发，输入主体横向格数后修正成功 {columns}/{COUNT}")
    print(f"点两个格角（带 0.2 格手抖）后吸附成功 {points}/{COUNT}")
    for r in rows:
        if r[1] >= .15 or r[3] >= .15:
            print(f"    {r[0]} 按格数 误差{r[1]:.2f} 列数相符={r[2]}；按两点 误差{r[3]:.2f} 吸附={r[4]}")
    sys.exit(0 if min(columns, points) >= .9 * COUNT else 1)


if __name__ == "__main__":
    main()
