"""网格检测验收：python -m tests.test_grid [base|extended|blocky|large|small ...] [--seeds 1,2,3]

base     附录原版生成器；extended 第 7 节补充的 7 种情况轮流出现
blocky   大色块为主、只有少量单格细节（自己加的，曾经会被认成 3 倍格宽）
large    格宽 12~40 像素；  small    格宽 6~12 像素
"""
from tests.common import SEEDS, parallel, utf8_output

import argparse
import sys
import time

import numpy as np

COUNT = 200


def run_one(job):
    from core.cells import flatten_alpha
    from core.grid import detect
    from tests.generator import grid_error, make_case
    case = make_case(*job)
    started = time.perf_counter()
    result = detect(flatten_alpha(case.image))
    return case.label, grid_error(case, result.best), result.low_confidence, time.perf_counter() - started, \
        [(round(g.pitch_x, 2), round(g.pitch_y, 2), round(g.score, 3)) for g in result.candidates]


def main():
    utf8_output()
    parser = argparse.ArgumentParser()
    parser.add_argument("only", nargs="*")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    from tests.generator import BLOCKY_KINDS, EXTENDED_KINDS
    all_good = True
    for size, limits, required in (("large", (12, 40), .99), ("small", (6, 12), .90)):
        for group, kinds in (("base", ("base",)), ("extended", EXTENDED_KINDS), ("blocky", BLOCKY_KINDS)):
            if args.only and not {size, group} & set(args.only) or {"large", "small"} & set(args.only) - {size} \
                    or {"base", "extended", "blocky"} & set(args.only) - {group}:
                continue
            for seed in map(int, args.seeds.split(",")):
                started = time.time()
                rows = parallel(run_one, [(seed, i, limits, kinds[i % len(kinds)]) for i in range(COUNT)])
                passed = [r for r in rows if r[1] < .15]
                failed = [r for r in rows if r[1] >= .15]
                silent = [r for r in failed if not r[2]]
                good = len(passed) >= required * COUNT and not silent
                all_good &= good
                print(f"{'通过' if good else '未达标'} | 格宽{limits[0]}~{limits[1]} {group:8s} 种子{seed}: "
                      f"{len(passed)}/{COUNT}（要求 ≥{required:.0%}），格线误差最大 {max(r[1] for r in passed):.3f} 格，"
                      f"失败但未标低置信度 {len(silent)}，正确却标低置信度 {sum(r[2] for r in passed)}，"
                      f"单张最慢 {max(r[3] for r in rows):.1f}s，共 {time.time() - started:.0f}s", flush=True)
                for r in failed[:12]:
                    print(f"    失败: {r[0]} 误差{r[1]:.2f} {'低置信度' if r[2] else '!!未标记!!'} 候选{r[4]}")
    sys.exit(0 if all_good else 1)


if __name__ == "__main__":
    main()
