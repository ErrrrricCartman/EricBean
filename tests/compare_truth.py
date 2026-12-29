"""tests.compare_chart 存下的两份结果逐张比，不同的再和真值对。

用法：python -m tests.compare_truth 改前.json 改后.json 旧版chart.py
"""
from tests.common import _initialise, utf8_output

import json
import sys
from pathlib import Path

from tests.compare_grids import one, start


def main(before, after, old_chart):
    _initialise()
    start(old_chart)
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (before, after))
    different = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    print(f"改前 {len(a)} 张，改后 {len(b)} 张，编号{'一致' if a.keys() == b.keys() else '不一致'}；签名相同 {len(a) - len(different)} 张，不同 {len(different)} 张")
    worse = 0
    for key in different:
        job, pitch, was, now, _, _, detail = one(tuple(map(int, key.split("/"))))
        print(f"  {key} 真格宽 {pitch:.1f}，格宽倍数 {was} → {now}")
        for label, (exact, blank, right, brand, note) in zip(("改前", "改后"), detail or ()):
            print(f"      {label}：位置和空格{'全对' if exact else '有错'}，空格 {blank:.2%}，色号 {right:.2%}，品牌{'对' if brand else '错'} {note}")
        worse += detail is None or any(x < y for x, y in zip(detail[1][:4], detail[0][:4]))
    print(f"有任何一项变差的 {worse} 张")
    return worse == 0


if __name__ == "__main__":
    utf8_output()
    sys.exit(0 if main(*sys.argv[1:4]) else 1)
