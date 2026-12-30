<div align="center">

# 🔍 FigSleuth

**本地隐私优先的开源生物医学 PDF 图像复用与科研诚信取证初筛工具**

*100% 离线多核 CPU 运行：自动识别论文中跨图、跨论文的裁剪、旋转、镜像、缩放与亮度拉伸图像复用，输出自带「Auto-Blink 闪视对比 + 左右拉帘对比（Curtain Wipe）」的单文件交互式 HTML 取证报告，并支持可选 VLM 精排与 MCP 协议。*

[![Version](https://img.shields.io/badge/version-0.2.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-27%20tests%20%2B%20ruff-38bdf8.svg)](.github/workflows/ci.yml)
[![MCP Ready](https://img.shields.io/badge/MCP-Stdio%20Server-a855f7.svg)](#3-mcp-server-接入antigravity--claude-code--cursor)

[English](README.md) | **简体中文**

<br />

<img src="assets/figsleuth_blink_demo.gif" width="88%" alt="FigSleuth 在真实 CC-BY 撤稿论文 PMC4019472 上的左右拉帘与闪视对齐动态演示" />

*真实 CC-BY 开放获取已撤稿论文 `PMC4019472`（撤稿公告 `PMC10990211`）实测演示：FigSleuth 纯离线 CPU 耗时 **3.4 秒**，自动拆分 72 个子图、过滤 29 张统计图表，精准揪出 180° 旋转 + 75% 裁剪的 IHC 显微图复用（`321` 个几何内点，`Warped ZNCC = 0.932`）。*

</div>

---

## 核心特性（v0.2.0）

- **多核并行 PDF & 文件夹批扫**：支持单篇 PDF、独立图片及整个课题组文件夹跨论文查重；多线程引擎在 285 子图超大顶刊（`PMC12674569`）上实现 **1.79× 提速（`12.3s → 6.8s`）** 且输出 **100% 比特级一致**。
- **T 字/风车形复合版式拆子图（`segment.py`）**：白底/黑底极性自适应递归切分 + **形态学连通域兜底 + 嵌套重叠框去重**，成功攻克 *PLoS* / *Nature* / *Cell* 中常见的复杂跨栏 T 字型复合大图（实测直接破案 `PMC4583418` Fig. 2B，`ZNCC = 0.995`）。
- **生医专属 6 重防误报护栏（20 篇真实论文消融使干净顶刊总误报骤降 `-85.1%`）**：
  - 自动剔除跨 `>= 3` 页重复出现的期刊页眉/Logo；
  - 过滤柱状图/折线图、旋转纯黑白 Y 轴文字块与平涂矢量插画（`modality.py`）；
  - 特征提取前同时屏蔽**白底黑字蛋白标签**（`c-Myc`、`Tubulin`）与**黑底纯白荧光水印**（`Phase`、`Merge`、`IMC6`）（`features.py`）；
  - 通过对齐 ROI 逐通道 RGB 能量突变自动抑制合法的**同图多通道荧光拆合**（`DAPI/GFP/Merged`）以及**同图放大 Zoom Inset 框**（均支持 CLI 参数按需显式打开）。
- **完备 2D 相似/仿射 + 镜像几何验证**：CLAHE + RootSIFT（含低对比度与 ORB 兜底）双分支匹配，覆盖裁剪、缩放、任意角度旋转及水平/垂直镜像，并经 RANSAC 仿射病态剔除、空间分布熵、对齐 ROI 的 **ZNCC / Sobel 梯度 NCC / SSIM** 核验。
- **离线单文件交互式 HTML 取证报告（`report.py`）**：零 CDN 依赖，内置**绿红发光边框 + 实时图层铭牌 Auto-Blink 闪视对比（三档速度）**、**Curtain Split Wipe 左右拉帘对比**、**50/50 叠图滑块**、**未对齐原图 B 缩略对照**、**结构差异热力图**、**特征连线**及 **JSON/CSV 导出**。
- **可选手术刀式 VLM 精排（`--vlm`）& 零额外依赖 MCP Server（`figsleuth mcp`）**：支持 Gemini / OpenAI 兼容 / Anthropic / 本地 Ollama 仅审高风险三联图，并一键挂入 Antigravity、Claude Code、Cursor。

---

## 30 秒快速上手

### 1. 安装（纯 CPU，`< 120 MB`，无需 PyTorch）

```bash
git clone https://github.com/sumarilkkxx/FigSleuth.git
cd FigSleuth
uv sync
```

### 2. 命令行扫描

```bash
# 单篇 PDF 离线扫描（生成单文件交互式 HTML 取证报告）
uv run figsleuth scan manuscript.pdf -o report.html --json report.json --csv report.csv

# 扫描整个实验室文件夹（同篇跨图 + 跨论文套图）
uv run figsleuth scan ./lab_manuscripts/ -o lab_audit.html

# 开启实验性高纹理图内 Copy-Move 克隆检测
uv run figsleuth scan manuscript.pdf --copy-move -o report.html

# 投稿前 CI 门禁（出现 HIGH 级重叠返回退出码 2）
uv run figsleuth scan manuscript.pdf --fail-on-high -o none

# 可选：仅对检出候选三联图调用 VLM 精排（支持本地 Ollama / Gemini / OpenAI / Anthropic）
uv run figsleuth scan manuscript.pdf --vlm ollama --vlm-model qwen2.5vl:7b -o report.html
```

### 3. MCP Server 接入（Antigravity / Claude Code / Cursor）

```json
{
  "mcpServers": {
    "figsleuth": {
      "command": "uv",
      "args": ["--directory", "/path/to/FigSleuth", "run", "figsleuth", "mcp"]
    }
  }
}
```

---

## 双层可复现评测与消融实验

### 第一层：22 篇可控合成扰动压力基准（`benchmarks/run_benchmark.py`）

<p align="center">
  <img src="assets/benchmark_sensitivity.png" width="95%" alt="FigSleuth 合成扰动基准图" />
</p>

- **Precision 100.0% · Recall 100.0% · F1 100.0%**（12/12 攻击全中，含 55% 裁剪、90°/180°/270°/17° 旋转、水平/垂直镜像、强伽马拉伸、0.75× 缩放 + JPEG Q45、跨论文套图、高纹理图内 Copy-Move）
- **干净硬负样本篇级 FPR：0.0%（0/10）** · **平均耗时：446 ms/篇**

### 第二层：20 篇真实 CC-BY 论文评测与三阶段消融（共 `2,397` 个子图）

在 10 篇公开撤稿公告记载图像重叠的 *PLoS ONE* 撤稿论文 + 10 篇 2024–2025 *PLoS Biology* 干净顶刊（共 1,664 个干净子图）上实测：

```bash
uv run python benchmarks/fetch_pmc_benchmark.py --save-html
uv run python benchmarks/run_ablation.py
```

<p align="center">
  <img src="assets/ablation_real_pmc.png" width="95%" alt="FigSleuth 20 篇真实 CC-BY 论文三阶段防误报消融图" />
</p>

| 消融阶段（20 篇真实 CC-BY 论文 · 2,397 个子图） | 撤稿论文召回率 | 干净顶刊总告警数 | 干净顶刊 HIGH 告警 | 平均耗时/篇 |
| :--- | :---: | :---: | :---: | :---: |
| **1. Raw CV 基线**（无生医过滤） | 9 / 10 (90.0%) | 651 | 322 | 6,550 ms |
| **2. + 图表 & 黑白双极性文字屏蔽** | 9 / 10 (90.0%) | 200 *(-69.3%)* | 121 *(-62.4%)* | 4,228 ms |
| **3. + 同图荧光分通道 & Zoom Inset 过滤（`v0.2 默认`）** | **8 / 10 (80.0%)** | **97 *(-85.1%)*** | **63 *(-80.4%)*** | **4,236 ms** |

- **典型科学边界案例说明**：剩余 97 组干净顶刊告警中，将近一半（48 组总告警 / 41 组 HIGH）集中在 **1 篇骨架蛋白共定位方法学论文（`PMC10957077`）**——该论文展示 40+ 组同一颗细胞在双灰阶共定位通道（Phalloidin vs IntAct-Actin）下的像素级对照图（`ZNCC = 0.954`），这类合法灰阶共定位或空间转录组同切片多基因染色图本质上几何完全一致，需结合图注、`--vlm` 精排或交互式闪视人工复核。剔除该共定位方法学论文后，其余 9 篇巨型 *PLoS Biology* 顶刊（1,487 子图）平均仅 2.4 组 HIGH 告警/篇，`PMC12416842`（145 子图）和 `PMC11530026`（97 子图）纯离线实现 **0 误报**！

---

## 学术诚信声明

> **FigSleuth 仅作为辅助人工复核的自动化异常初筛工具，绝不构成对学术不端的自动定性结论。**
> 检出的视觉重叠可能源于合法共定位对照、多通道荧光拆合、空间转录组同切片多基因图、延时摄影帧、局部放大框或无意排版失误，请务必结合交互报告中的闪视对比与原始实验数据进行人工核实。

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
