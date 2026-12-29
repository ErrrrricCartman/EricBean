"""端到端验收：python -m tests.test_end_to_end [--seeds 1,2,3]

图片 → 图纸全流程，检查图纸尺寸是否与真值完全一致（不多一行少一列）、逐格有没有错位，以及耗时。
"""
from tests.common import SEEDS, parallel, utf8_output

import argparse
import sys
import time

import numpy as np

COUNT = 180


def run_one(job):
    from core.cells import flatten_alpha
    from core.grid import detect
    from core.palette import load_palette
    from core.pattern import convert
    from tests.generator import make_case
    case = make_case(*job)
    palette = load_palette()
    grid = detect(flatten_alpha(case.image)).best
    result = convert(case.image, grid, palette)
    truth = np.pad(case.index[np.ix_((case.index >= 0).any(1), (case.index >= 0).any(0))], 1, constant_values=-1)
    same = result.pattern.shape == truth.shape
    misplaced = int(((result.pattern.cells >= 0) != (truth >= 0)).sum()) if same else 0
    kept = sum(not island.removed for island in result.background.islands)
    return case.label, same, misplaced, truth.shape, result.pattern.shape, kept, bool(result.audit["shifted"]), int((truth >= 0).sum())


def main():
    utf8_output()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    from tests.generator import CLOSED_KINDS
    all_good = True
    for seed in map(int, args.seeds.split(",")):
        started = time.time()
        jobs = [(seed, 1000 + i, (6, 12) if i % 3 == 0 else (12, 40), CLOSED_KINDS[i % 6], 1100) for i in range(COUNT)]
        rows = parallel(run_one, jobs)
        good = [r for r in rows if r[1]]
        all_good &= len(good) >= .98 * COUNT and not any(r[6] for r in good)
        print(f"种子{seed}: 图纸尺寸与真值完全一致 {len(good)}/{COUNT}（自定要求 ≥98%）；"
              f"尺寸一致的图里多出或缺少的格子 {sum(r[2] for r in good) / sum(r[7] for r in good):.3%}；{time.time() - started:.0f}s", flush=True)
        for r in rows:
            if not r[1]:
                print(f"    {r[0]} 真值 {r[3]} 得到 {r[4]}，待用户决定的碎块 {r[5]}")
    sys.exit(0 if all_good else 1)


if __name__ == "__main__":
    main()
