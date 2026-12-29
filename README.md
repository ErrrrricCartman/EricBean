# EricBean · 拼豆图纸算法

把像素画、马赛克图或照片转换成带色号的拼豆图纸，导出 PNG、用量清单和可重新打开的工程。已有标好色号的图纸时，也能用 Python 读回每一格。处理过程在本机完成，无需联网或下载模型。

| 像素画 | 低清截图 | 带色号的图纸 |
| :---: | :---: | :---: |
| <img src="examples/sample.png" width="220" alt="像素小鸭"> | <img src="examples/sample-lowres.jpg" width="168" alt="压缩后的小鸭"> | <a href="examples/sample-chart.png"><img src="examples/sample-chart.png" width="265" alt="小鸭拼豆图纸，点击查看色号"></a> |

示例小鸭的图案是 **16 × 19 格，196 颗，6 色**。图纸四边各留一格，连同空位共 18 × 21 格。用 2.6 mm 的豆子，成品约 4.16 × 4.94 cm。

## 快速开始

在仓库根目录运行。推荐 Python 3.12，下面是 Windows PowerShell 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m core examples/sample.png -o out
```

在 macOS 或 Linux 上可用 `python3 -m venv .venv` 创建环境，后续把解释器路径换成 `.venv/bin/python`。Linux 导出中文图纸建议安装 Noto Sans CJK 字体。

输出都在 `out/`。打开 `sample_图纸.png` 对照拼豆，用 `sample_用量.csv` 备料。**工程文件 `sample_工程.json` 内含原图**，分享前请确认内容。默认忽略输出目录和工程文件。

## 选择输入方式

以下命令假设已激活虚拟环境。在 PowerShell 中可执行 `.\.venv\Scripts\Activate.ps1`。

| 想做什么 | 命令 |
| --- | --- |
| 修复模糊或压缩过的像素画 | `python -m core examples/sample-lowres.jpg --restore -o out` |
| 把照片缩成 60 格宽，最多用 20 色 | `python -m core photo.jpg --photo 60 --max-colours 20` |
| 只取部分画面，改用第二个网格候选 | `python -m core input.png --roi 20 30 640 600 --candidate 2` |
| 用 COCO 色号、5 mm 豆和 29 格拼板 | `python -m core input.png --brand COCO --bead 5 --board 29` |
| 使用自己的色卡 | `python -m core input.png --palette my.csv` |

运行 `python -m core -h` 查看所有选项。低清小鸭开启修复后实测为 196 颗、7 色，和清晰图相差一色。请核对高光、细线和零星色块。带豆孔的实物照片、斜拍或有折痕的图纸不适合按规则网格识别。

## 读取标好色号的图纸

命令行用于像素画和照片。对带文字的图纸，用下面的 Python 接口读取品牌、用量和待复核项。

```python
from collections import Counter
from pathlib import Path

from core import chart
from core.cells import flatten_alpha
from core.export import read_image
from core.palette import load_palette

rgb = flatten_alpha(read_image(Path("examples/sample-chart.png").read_bytes()))
grid = chart.find_grid(rgb)
if grid is None:
    raise ValueError("未找到图纸格线，请检查原图清晰度和裁切范围")
palette = load_palette()
result = chart.identify(chart.read_sheet(rgb, grid), palette)
brand = result.brand or palette.brands[0]
usage = Counter(palette.beads[i].code(brand) for i in result.beads.flat if i >= 0)
print(result.brand, usage, result.doubts)
```

示例应读出 MARD 的 A8 × 104、M12 × 61、G5 × 16、A10 × 11、F14 × 3、H2 × 1。若 `result.brand` 为 `None`，上例会用色卡第一列展示配色，品牌仍需人工确认。

## 算法与验证

- [算法说明](docs/算法说明.md) 按处理顺序介绍网格检测、取色、背景分离、色号匹配、图纸识别和误差检查。
- [低清识别与复测](docs/低清识别.md) 介绍格距复核、串色校正和实验性修复。
- [核心代码](core/) 可以单独导入。运行时需同时保留 [色卡和字形模板](data/)。

```powershell
python -m unittest tests.test_examples tests.test_lowres tests.test_restoration
python -m tests.test_pattern
python -m tests.test_end_to_end --seeds 1
```

完整算法验收用 `python -m tests.run_all`。其中图纸和格距模拟用例会从 `C:/Windows/Fonts` 加载多种字体，建议在 Windows 运行。识别已有图纸使用内置字形模板。

## 色卡来源与许可

[data/palette.csv](data/palette.csv) 由 [Zippland/perler-beads](https://github.com/Zippland/perler-beads) 的 `src/app/colorSystemMapping.json` 转换而来，沿用 [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) 许可。共 291 色，含 MARD、COCO、漫漫、盼盼和咪小窝。默认启用 221 色，排除透明豆 H1 后有 220 色参与自动匹配。上游的漫漫 S4 同时对应 MARD R18 和 R24，配料时请对照实物。

自定义 CSV 使用 UTF-8，包含 `hex` 和至少一列品牌色号，另可用 `enabled` 列的 1 或 0 控制是否启用。
