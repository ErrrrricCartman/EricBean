"""同一环境下改动前 --save，改动后 --check，逐张核对识别输出。"""
from tests.common import _initialise, utf8_output

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np

from tests.test_chart import KINDS, PALETTE, chart, draw_chart


def fingerprint(job):
    seed, kind, i = job
    image, *_ = draw_chart(np.random.default_rng([seed, kind, i]), list(KINDS)[kind])
    grid = chart.find_grid(image)
    record = {"grid": grid.to_dict() if grid else None}
    if grid:
        try:
            sheet = chart.read_sheet(image, grid)
            record["origin"] = [int(sheet.cells.first_row), int(sheet.cells.first_col)]
            result = chart.identify(sheet, PALETTE)
        except ValueError as e:
            record["error"] = str(e)
        else:
            record.update(brand=result.brand, shape=list(result.beads.shape))
            for name, value in (("background", sheet.background), ("text", sheet.text), ("beads", result.beads),
                                ("classes", result.classes), ("lab", result.class_lab)):
                record[name] = hashlib.sha256(value.tobytes()).hexdigest()
            record["doubts"] = hashlib.sha256(json.dumps(result.doubts, sort_keys=True).encode()).hexdigest()
    return f"{seed}/{kind}/{i}", record


def main():
    utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", type=Path)
    group.add_argument("--check", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--quick", action="store_true", help="每组只取第 1 张")
    args = parser.parse_args()
    jobs = [(s, k, i) for s in (1, 2, 3, 301, 302, 303) for k, (name, n) in enumerate(KINDS.items())
            if s < 300 or name == "小格又有色差" for i in range(1 if args.quick else n)]
    results = {}
    with multiprocessing.Pool(args.workers, _initialise) as pool:
        for key, row in pool.imap_unordered(fingerprint, jobs):
            results[key] = row
            if len(results) % 50 == 0:
                print(f"{len(results)}/{len(jobs)}", flush=True)
    if args.save:
        args.save.write_text(json.dumps(results, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        print(f"已记录 {len(results)} 张")
    else:
        baseline = json.loads(args.check.read_text(encoding="utf-8"))
        different = [k for k in results if results[k] != baseline.get(k)]
        if not args.quick:
            different.extend(baseline.keys() - results.keys())
        print(f"核对 {len(results)} 张，差异 {len(different)} 张", different[:30])
        raise SystemExit(bool(different))


if __name__ == "__main__":
    main()
