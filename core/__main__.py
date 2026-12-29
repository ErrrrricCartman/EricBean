"""命令行：python -m core input.png -o out/"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from core.cells import flatten_alpha
from core.export import read_image, save_all
from core.grid import detect
from core.palette import WARN_DELTA, PaletteError, load_palette
from core.pattern import Options, convert, enlarge, physical_size, shrink, smooth_double


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m core", description="把像素图 / 照片转换成拼豆图纸")
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("out"), help="输出文件夹，默认 out/")
    parser.add_argument("--candidate", type=int, default=1, choices=(1, 2, 3), help="使用第几个网格候选")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="只分析这个区域（像素）")
    parser.add_argument("--photo", type=int, metavar="格数", help="照片模式：横向多少格")
    parser.add_argument("--strength", type=float, help="去背景强度 0~1，0 为不去背景")
    parser.add_argument("--threshold", type=float, default=3., help="颜色归类的 ΔE2000 阈值")
    parser.add_argument("--max-colours", type=int, help="颜色总数上限，0 为不限")
    parser.add_argument("--allow-merge", action="store_true", help="允许不同原色匹配到同一个色号")
    parser.add_argument("--restore", action="store_true", help="实验性低清像素图修复，启用时允许近色共用色号")
    parser.add_argument("--palette", type=Path, help="自己的色卡 CSV")
    parser.add_argument("--brand", help="用哪个品牌的色号")
    parser.add_argument("--scale", help="缩放：2x / 3x… 整数放大，smooth 圆滑放大 2 倍，或目标列数（缩小）")
    parser.add_argument("--bead", type=float, default=2.6, choices=(2.6, 5.0), help="豆子直径 mm")
    parser.add_argument("--board", type=int, default=52, choices=(52, 29), help="拼板边长")
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        raw = args.input.read_bytes()
        image = read_image(raw)
        palette = load_palette(args.palette) if args.palette else load_palette()
        brand = args.brand or palette.brands[0]
        if brand not in palette.brands:
            raise PaletteError(f"色卡里没有品牌 {brand}，可选：{'、'.join(palette.brands)}")
        print(f"读图 {image.shape[1]}×{image.shape[0]}")
        roi = None
        if args.roi:
            x0, y0, x1, y1 = args.roi
            roi = max(0, x0), max(0, y0), min(image.shape[1], x1), min(image.shape[0], y1)
            if roi[2] - roi[0] < 8 or roi[3] - roi[1] < 8:
                raise ValueError("--roi 的区域太小或在图片外面")
        grid = None
        if not args.photo:
            detection = detect(flatten_alpha(image), roi)
            for i, g in enumerate(detection.candidates, 1):
                print(f"候选 {i}: 格宽 {g.pitch_x:.3f} × {g.pitch_y:.3f}  起点 ({g.origin_x:.2f}, {g.origin_y:.2f})  得分 {g.score:.3f}  吻合度 {g.alignment:.0%}")
            if detection.low_confidence:
                print("⚠ 低置信度：" + "；".join(detection.reasons) + "。请核对结果，或换 --candidate，照片请用 --photo 格数")
            if len(detection.candidates) < args.candidate:
                print("没有可用的网格。如果这是照片，请用 --photo 指定横向格数", file=sys.stderr)
                return 2
            grid = detection.candidates[args.candidate - 1]
        options = Options(mode="photo" if args.photo else "pixel", photo_cols=args.photo or 60, strength=args.strength,
                          threshold=args.threshold, max_colours=args.max_colours, distinct=False if args.allow_merge else None,
                          restore=args.restore)
        result = convert(image, grid, palette, options, roi)
        if args.restore:
            print("已启用低清修复和近色共用色号" if result.restored else "未满足低清修复条件，沿用常规转换")
        pattern = result.pattern
        if args.scale == "smooth":
            pattern = smooth_double(pattern)
        elif args.scale and args.scale.lower().endswith("x"):
            pattern = enlarge(pattern, int(args.scale[:-1]))
        elif args.scale:
            pattern = shrink(pattern, int(args.scale))

        size = physical_size(pattern, args.bead, args.board)
        print(f"图纸 {pattern.shape[1]}×{pattern.shape[0]}（图案 {size['cols']}×{size['rows']}），成品 {size['width_cm']}×{size['height_cm']} cm，"
              f"拼板 {size['boards']} 块，共 {sum(n for _, n in pattern.usage())} 颗、{len(pattern.usage())} 色")
        for k, (bead, delta) in enumerate(zip(result.match.bead, result.match.delta)):
            if delta > WARN_DELTA:
                print(f"⚠ 第 {k + 1} 类颜色配到 {palette.beads[bead].code(brand)}，ΔE {delta:.1f}，色差偏大")
        for group in result.match.shared if options.resolved().distinct and not result.restored else []:
            print(f"⚠ {len(group)} 类不同的原色共用了色号 {palette.beads[result.match.bead[group[0]]].code(brand)}")
        kept = sum(not island.removed for island in result.background.islands)
        removed = len(result.background.islands) - kept
        if kept or removed:
            print(f"提示：与主体不相连的小碎块，保留了 {kept} 块，因颜色接近背景去掉了 {removed} 块；可在界面里逐块决定去留")
        audit = result.audit
        print(f"回代检查：平均 ΔE {audit['mean']}，95% 分位 {audit['p95']}，最大 {audit['max']}"
              + ("；⚠ 行列可能错位，请核对网格" if audit["shifted"] else "；没有错位"))
        for path in save_all(args.output, args.input.stem, pattern, palette, result.cells.grid, raw, brand, args.bead, args.board):
            print("已写出", path)
        print(f"用时 {time.perf_counter() - started:.1f} 秒")
        return 0
    except (OSError, ValueError) as error:
        print(f"出错：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
