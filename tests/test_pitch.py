"""格宽有没有认成两倍、四倍，以及真正的大格子有没有被拆成一半。

用法：python -m tests.test_pitch [种子 ...]，默认用 401。约 10 秒。加 --more 每种样式画 15 张以上。
"""
from tests.common import parallel, utf8_output

import io
import sys

import numpy as np
from PIL import Image, ImageDraw

from tests.test_chart import KINDS, PALETTE, chart, compare, draw_chart, random_cells

ODD = list(KINDS).index("小格又有色差")
# 都曾经认大：前两张是验收种子里的两倍，(102, 1) 是四倍，(103, 3) 走的是看颜色交界那条路
DOUBLED = [(1, 10), (3, 28), (102, 1), (103, 3), (105, 22)]
# 真大格，但压缩噪点把字拉长了；长线的长度门槛取得太短时，正中间会冒出一组假线
TRICKY = [("不画格线", 103, 2), ("清晰", 104, 36), ("压缩", 105, 5)]
LARGE = {"大格有色差、压得很重": 6, "大格不画格线又压缩": 6, "小图放大两倍": 6, "画成圆豆": 6, "没写色号": 6, "五格十格粗线": 6}


def draw_large(rng, kind):
    """格宽 28～56 像素的图。返回 (图, 每格色号, 品牌, 位置)；没有可比的色号时品牌为 None。"""
    if kind == "小图放大两倍":                                  # 真格宽 32～44，放大前的细节全在
        image, cells, brand, (x, y, size) = draw_chart(rng, "小格")
        image = Image.fromarray(image)
        image = image.resize((image.width * 2, image.height * 2), [Image.NEAREST, Image.BICUBIC][int(rng.integers(2))])
        return squeeze(image, rng), cells, brand, (2 * x, 2 * y, 2 * size)
    if kind in ("大格有色差、压得很重", "大格不画格线又压缩"):
        while True:
            image, cells, brand, place = draw_chart(rng, "颜色有偏差" if "色差" in kind else "不画格线")
            if place[2] >= 28:
                return squeeze(Image.fromarray(image), rng, 35, 60), cells, brand, place
    cells = random_cells(rng, "MARD")
    rows, cols = cells.shape
    size = int(rng.integers(28, 57))
    x, y = int(size * rng.uniform(.3, 2)), int(size * rng.uniform(.3, 2))
    image = Image.new("RGB", (2 * x + cols * size, 2 * y + rows * size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    rgb = (PALETTE.rgb + rng.normal(0, 5, PALETTE.rgb.shape)).round().clip(0, 255).astype(int)
    for r, c in zip(*np.nonzero(cells >= 0)):
        left, top, fill = x + c * size, y + r * size, tuple(int(v) for v in rgb[cells[r, c]])
        if kind == "画成圆豆":                                  # 中间有孔，正中间有短竖边
            draw.ellipse([left + 1, top + 1, left + size - 2, top + size - 2], fill=fill)
            hole = size * .32
            draw.ellipse([left + hole, top + hole, left + size - hole, top + size - hole], fill=(255, 255, 255))
        else:
            draw.rectangle([left, top, left + size - 1, top + size - 1], fill=fill)
    for i in range(max(rows, cols) + 1):
        bold = kind == "五格十格粗线" and i % 5 == 0
        ink, width = ((90, 90, 90), 2 + (i % 10 == 0)) if bold else ((190, 190, 190), 1)
        if i <= cols:
            draw.line([x + i * size, y, x + i * size, y + rows * size], fill=ink, width=width)
        if i <= rows:
            draw.line([x, y + i * size, x + cols * size, y + i * size], fill=ink, width=width)
    return squeeze(image, rng), cells, None, (x, y, size)


def squeeze(image, rng, low=50, high=90):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=int(rng.integers(low, high)))
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))


def halving(image):
    """找到的格线，以及二次校验有没有把格宽改小。"""
    changed, check = [], chart._halved

    def watched(*args):
        result = check(*args)
        changed.append(result is not None)
        return result

    chart._halved = watched
    try:
        return chart.find_grid(image), any(changed)
    finally:
        chart._halved = check


def one(job):
    kind, seed, i = job
    if kind == "曾经认大":
        image, cells, brand, place = draw_chart(np.random.default_rng([seed, ODD, i]), "小格又有色差")
        exact, _, right, same, note, *_ = compare(image, cells, brand, place)
        return job, exact and right > .99 and same, f"真格宽 {place[2]:.0f}，空格{'全对' if exact else '有错'}，色号 {right:.2%} {note}", False
    if kind in KINDS:
        image, _, _, place = draw_chart(np.random.default_rng([seed, list(KINDS).index(kind), i]), kind)
    else:
        image, _, _, place = draw_large(np.random.default_rng([seed, 90 + list(LARGE).index(kind), i]), kind)
    grid, changed = halving(image)
    ratio = max(grid.pitch_x, grid.pitch_y) / place[2] if grid else 0
    fine = grid is not None and abs(grid.pitch_x / place[2] - 1) <= .02 and abs(grid.pitch_y / place[2] - 1) <= .02
    if kind in KINDS:                                           # 除了结果对，还要求假线本身就不成立，不是靠别的条件侥幸拦下
        fine = fine and all(middle_lines(v, place[2]) < .3 for v in (image, image.transpose(1, 0, 2)))
        return ("容易误拆", seed, i), fine, f"{kind}，真格宽 {place[2]:.0f}，认成 {ratio:.2f} 倍", changed
    return job, fine, f"真格宽 {place[2]:.0f}，认成 {ratio:.2f} 倍", changed and not fine


def middle_lines(view, pitch):
    """正中间的长线有格线处的几成。"""
    profile = chart._strokes(chart._edge_map(view), .75 * pitch, chart.PLAIN).mean(0, dtype=np.float32)
    return chart._comb(profile, pitch / 2)[2] / max(chart._comb(profile, pitch)[2], 1e-3)


def main(seeds, repeat=1):
    good = True
    jobs = [("曾经认大", *j) for j in DOUBLED] + TRICKY + [(k, s, i) for s in seeds for k, n in LARGE.items() for i in range(n * repeat)]
    rows = parallel(one, jobs)
    for kind in ("曾经认大", "容易误拆", *LARGE):
        part = [r for r in rows if r[0][0] == kind]
        halved, right = sum(r[3] for r in part), sum(r[1] for r in part)
        ok = right == len(part) and not halved
        good &= ok
        print(f"{'通过' if ok else '未达标'} | {kind}：格宽正确 {right}/{len(part)}" + ("" if kind == "曾经认大" else f"；真大格被二次校验拆坏 {halved} 张"))
        for r in part:
            if not r[1]:
                print("     ", r[0], r[2])
    return good


if __name__ == "__main__":
    utf8_output()
    numbers = [int(a) for a in sys.argv[1:] if a.isdigit()] or [401]
    sys.exit(0 if main(numbers, 5 if "--more" in sys.argv else 1) else 1)
