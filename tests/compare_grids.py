"""改动 core/chart.py 前后，同一批模拟图逐张和真值对比。

用法：python -m tests.compare_grids 旧版chart.py的路径 [种子 ...]
先只比格线（快）；格线有一点不同的，再新旧两版都完整读一遍，列出格子、空格、色号、品牌的变化。
格线相同的图，后面的步骤代码没变，结果必然相同，不重复读。
"""
from tests.common import _initialise, utf8_output

import argparse
import importlib.util
import multiprocessing
import time
from unittest.mock import patch

import numpy as np

from tests import test_chart
from tests.test_chart import KINDS, chart, compare, draw_chart

OLD = None


def start(path):
    global OLD
    _initialise()
    spec = importlib.util.spec_from_file_location("old_chart", path)
    OLD = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["old_chart"] = OLD                              # dataclass 要能找到自己的模块
    spec.loader.exec_module(OLD)


def off(grid, place):
    """格宽是真值的几倍；差不到 2% 算对，返回 1。没找到返回 0。"""
    ratio = grid.pitch_x / place[2] if grid else 0
    return 1 if abs(ratio - 1) <= .02 else round(ratio, 2)


def one(job):
    seed, k, i = job
    image, cells, brand, place = draw_chart(np.random.default_rng([seed, k, i]), list(KINDS)[k])
    t0 = time.perf_counter()
    old = OLD.find_grid(image)
    t1 = time.perf_counter()
    new = chart.find_grid(image)
    t2 = time.perf_counter()
    same = (old and old.to_dict()) == (new and new.to_dict())
    detail = None
    if not same:
        with patch.object(test_chart, "chart", OLD):
            before = compare(image, cells, brand, place)[:5]
        detail = before, compare(image, cells, brand, place)[:5]
    return job, place[2], off(old, place), off(new, place), same, (t1 - t0, t2 - t1), detail


def main():
    utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("seeds", type=int, nargs="*", default=[401, 402, 403])
    args = parser.parse_args()
    jobs = [(s, k, i) for s in args.seeds for k, n in enumerate(KINDS.values()) for i in range(n)]
    with multiprocessing.Pool(12, start, (args.old,)) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    print(f"种子 {args.seeds}：{len(rows)} 张，其中真格宽 ≥28 像素的 {sum(r[1] >= 28 for r in rows)} 张；格线相同 {sum(r[4] for r in rows)} 张")
    for k, name in enumerate(KINDS):
        part = [r for r in rows if r[0][1] == k]
        print(f"  {name}：格宽正确 改前 {sum(r[2] == 1 for r in part)}/{len(part)}，改后 {sum(r[3] == 1 for r in part)}/{len(part)}")
    spoiled = [r for r in rows if r[2] == 1 and not r[4]]
    print(f"格宽本来对、改后格线有任何变化的 {len(spoiled)} 张")
    for r in rows:
        if not r[4]:
            print(f"  {r[0]} 真格宽 {r[1]:.1f}，格宽倍数 {r[2]} → {r[3]}")
            for label, (exact, blank, right, brand, note) in zip(("改前", "改后"), r[6]):
                print(f"      {label}：位置和空格{'全对' if exact else '有错'}，空格 {blank:.2%}，色号 {right:.2%}，品牌{'对' if brand else '错'} {note}")
    print("改后仍不对的：", [(r[0], round(r[1], 1), r[3]) for r in rows if r[3] != 1 and r[0][1] != 6], "（不含看不清字的）")
    print("找格线平均用时 改前 %.3f 秒，改后 %.3f 秒" % tuple(np.mean([r[5] for r in rows], 0)))


if __name__ == "__main__":
    main()
