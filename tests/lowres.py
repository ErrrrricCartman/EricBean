"""生成固定退化样本，评估像素图入口的网格与去背景。用法见 docs/低清识别.md。"""
from tests.common import _initialise, utf8_output
from tests.generator import grid_error

import argparse
import csv
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from core.cells import delta_e
from core.grid import detect, to_lab
from core.pattern import Options, read_cells

# 格宽、模糊标准差（按格）、JPEG 质量、涂抹区域数。全部图案使用同一套条件。
CASES = {
    "清晰": (12., 0., 0, 0),
    "细格": (4.73, .10, 80, 0),
    "细格涂抹": (6.25, .16, 62, 2),
    "压缩": (8., .12, 32, 0),
    "轻糊": (10.45, .17, 70, 0),
    "中糊": (14.13, .20, 65, 0),
    "局部涂抹": (14.13, .20, 65, 3),
    "二次缩放": (16., .22, 54, 2),
    "强模糊": (18.35, .26, 58, 0),
    "大格涂抹": (21.25, .22, 52, 4),
    "重压缩": (24., .24, 35, 2),
    "极限": (12.7, .31, 40, 4),
}


def degrade(rgba, kind, seed):
    """按实际像素中心渲染，记录亚像素起点及涂抹范围。"""
    pitch, blur, quality, strokes = CASES[kind]
    rng = np.random.default_rng(seed)
    rows, cols = rgba.shape[:2]
    left, top = rng.uniform(3, 5, 2) * pitch
    if quality == 0:
        left, top = round(left), round(top)
    w, h = round(cols * pitch + 2 * left), round(rows * pitch + 2 * top)
    y, x = np.ogrid[:h, :w]
    rr = np.floor((y + .5 - top) / pitch).astype(int)
    cc = np.floor((x + .5 - left) / pitch).astype(int)
    pixels = rgba[rr.clip(0, rows - 1), cc.clip(0, cols - 1)]
    keep = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols) & (pixels[:, :, 3] >= 128)
    rgb = pixels[:, :, :3].copy()
    rgb[~keep] = (207, 157, 184)
    if blur:
        rgb = cv2.GaussianBlur(rgb, (0, 0), blur * pitch)
    smear = np.zeros((h, w), np.uint8)
    if strokes:
        centres = np.argwhere(rgba[:, :, 3] >= 128)
        for r, c in centres[rng.integers(len(centres), size=strokes)]:
            centre = (round(left + (c + .5) * pitch), round(top + (r + .5) * pitch))
            cv2.ellipse(smear, centre, (round(3.5 * pitch), round(2 * pitch)),
                        int(rng.integers(180)), 0, 360, 255, -1)
        smear = cv2.GaussianBlur(smear, (0, 0), pitch * .45)
        mix = smear[:, :, None].astype(np.float32) / 255
        dragged = cv2.blur(rgb, (round(3.8 * pitch), round(pitch)))
        rgb = np.rint(rgb * (1 - mix) + dragged * mix).astype(np.uint8)
    if kind == "二次缩放":
        rgb = cv2.resize(cv2.resize(rgb, (w // 3, h // 3), interpolation=cv2.INTER_AREA), (w, h))
    info = dict(seed=seed, origin_x=float(left), origin_y=float(top), pitch_x=pitch,
                pitch_y=pitch, rows=rows, cols=cols, sigma=pitch * blur, quality=quality, strokes=strokes)
    return rgb, smear, info


def generate(folder, seed):
    rgba = np.array(Image.open(folder / "像素底图.png").convert("RGBA"))
    directory = folder / "退化"
    directory.mkdir(exist_ok=True)
    manifest = {}
    for j, kind in enumerate(CASES):
        image, smear, info = degrade(rgba, kind, seed + j)
        file = kind + (".jpg" if info["quality"] else ".png")
        Image.fromarray(image).save(directory / file, quality=info["quality"])
        if info["strokes"]:
            Image.fromarray(smear).save(directory / (kind + "_涂抹区域.png"))
        manifest[file] = info
    (directory / "参数.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8")


def measure(job):
    directory, file, info = job
    image = np.array(Image.open(directory / file).convert("RGB"))
    expected = SimpleNamespace(**info)
    result = detect(image)
    best = result.best
    error = grid_error(expected, best)
    iou = colour = damaged = clean = None
    if error < .15:
        cells, bg = read_cells(image, best, Options())
        row = round((expected.origin_y - best.origin_y) / best.pitch_y) - cells.first_row
        col = round((expected.origin_x - best.origin_x) / best.pitch_x) - cells.first_col
        truth = np.zeros(cells.shape, bool)
        reference = np.array(Image.open(directory.parent / "像素底图.png").convert("RGBA"))
        region = np.s_[row:row + expected.rows, col:col + expected.cols]
        mask = reference[:, :, 3] >= 128
        truth[region] = mask
        accurate = delta_e(cells.lab[region], to_lab(reference[:, :, :3])) < 5
        colour = float(accurate[mask].mean())
        smeared = np.zeros_like(mask)
        if info["strokes"]:
            y = (expected.origin_y + (np.arange(expected.rows) + .5) * expected.pitch_y).astype(int)
            x = (expected.origin_x + (np.arange(expected.cols) + .5) * expected.pitch_x).astype(int)
            weight = np.array(Image.open(directory / (Path(file).stem + "_涂抹区域.png")))
            smeared = weight[np.ix_(y, x)] >= 128
            if (mask & smeared).any():
                damaged = float(accurate[mask & smeared].mean())
        if (mask & ~smeared).any():
            clean = float(accurate[mask & ~smeared].mean())
        iou = float((truth & ~bg.background).sum() / (truth | ~bg.background).sum())
    return dict(source=directory.parent.name, case=Path(file).stem, pitch=info["pitch_x"],
                detected=round(best.pitch_x, 4) if best else None, error=error, ok=int(error < .15),
                warning=int(result.low_confidence), iou=iou, colour=colour, clean=clean, smeared=damaged,
                recovered=int(any("已按边缘周期" in reason for reason in result.reasons)),
                candidates=" ".join(f"{g.pitch_x:.3f}/{g.alignment:.2f}" for g in result.candidates))


def main():
    utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--baseline", type=Path, help="对比相同样本的旧版报告")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    _initialise()
    jobs = []
    for folder in sorted(p.parent for p in args.folder.glob("*/像素底图.png")):
        if args.generate:
            import zlib
            generate(folder, zlib.crc32(folder.name.encode()))
        directory = folder / "退化"
        manifest = json.loads((directory / "参数.json").read_text(encoding="utf8"))
        jobs.extend((directory, file, info) for file, info in manifest.items())
    if not jobs:
        parser.error("找不到子目录中的像素底图.png")
    with multiprocessing.Pool(args.workers, _initialise) as pool:
        results = pool.map(measure, jobs)
    if args.baseline:
        with args.baseline.open(encoding="utf-8-sig") as stream:
            old = {(r["source"], r["case"]): int(r["ok"]) for r in csv.DictReader(stream)}
        changes = [r["ok"] - old[r["source"], r["case"]] for r in results]
        print("新增通过", changes.count(1), "原本正确改错", changes.count(-1))
    with args.report.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print("格线通过", sum(r["ok"] for r in results), "/", len(results),
          "错误但未提示", sum(not r["ok"] and not r["warning"] for r in results))


if __name__ == "__main__":
    main()
