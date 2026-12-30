<div align="center">

# 🔍 FigSleuth

**本地隐私优先的开源生物医学 PDF 图像复用与科研诚信取证初筛工具**

*100% 离线多核 CPU 运行：自动识别论文中跨图、跨论文的裁剪、旋转、镜像、缩放、亮度拉伸及低纹理 Western Blot 图像复用，支持双层取证分级（Two-Tier Triage）、PDF 图注/子图标签自动提取、自带「Auto-Blink 闪视 + Curtain Wipe 左右拉帘」的单文件交互式 HTML 报告、可选上下文增强 VLM 精排与 MCP 协议。*

[![Version](https://img.shields.io/badge/version-0.3.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-59%20tests%20%2B%20ruff-38bdf8.svg)](.github/workflows/ci.yml)
[![MCP Ready](https://img.shields.io/badge/MCP-Stdio%20Server-a855f7.svg)](#3-mcp-server-接入antigravity--claude-code--cursor)

[English](README.md) | **简体中文**

<br />

<img src="assets/figsleuth_blink_demo.gif" width="88%" alt="FigSleuth 在真实 CC-BY 撤稿论文 PMC4019472 上的左右拉帘与闪视对齐动态演示" />

*真实 CC-BY 开放获取已撤稿论文 `PMC4019472`（撤稿公告 `PMC10990211`）实测演示：FigSleuth 纯离线 CPU 耗时 **5.3 秒**，自动拆分 76 个子图、过滤 29 张统计图表，精准揪出 180° 旋转 + 裁剪的 IHC 显微图复用（`317` 个几何内点，`Warped ZNCC = 0.932`）及其他 3 组 Tier-1 异常重叠。*

</div>

---

## v0.3.0 核心升级特性

- **灰底/黑框/无间隙 T 字复合版式智能拆子图（`segment.py`）**：新增外框剥离、`uniform_gray` 灰底极性自适应、1–3 px 细分割线与无间隙拼接边界检测，成功将灰底套框论文 `PMC4896442` 从 `7 → 30` 精细拆出全部子图，同时严格保护单一 Western Blot 条带与高亮度荧光显微图不被过切。
- **无关键点密集 Western Blot 专用比对引擎（`wb_matcher.py`）**：针对屏蔽蛋白文字标签后缺乏 SIFT 角点的平滑低纹理条带，基于多尺度 × 4 方向（`0° / 180° / 水平镜像 / 垂直镜像`）滑窗 `TM_CCOEFF_NORMED` 结合去趋势残差、Sobel 梯度与膜底纹联合门控——实测一举攻克 v0.2 漏检的 **`PMC3595257`**（同时揪出 Fig. 9B 水平镜像 `ZNCC=0.999` 与 Fig. 9A 精确复用 `ZNCC=0.996` 两组 Tier-1 HIGH），且在 **10 篇干净顶刊（1,794 子图）上实现 `0` 误报**！
- **PDF 图注与邻近子图标签自动提取（`context.py`）**：基于 PyMuPDF 几何投影（`blocks` + 精细 `spans`）为每个子图无串扰挂接所属图注与周边标签（如 `Phalloidin`、`IntAct-Actin`、`0 min`、`GFAP`），零 LLM 确定性识别 `colocalization / timelapse / spatial_multigene / multichannel / zoom_inset` 线索（严格不给旋转、镜像、跨图、局部裁剪或 WB 异常挂接良性提示！）。
- **双层取证分级（Two-Tier Forensic Triage）**：
  - **Tier 1（`tier1_anomaly` · 高可疑异常）**：跨论文、跨图、旋转（`> 5°`）、镜像、局部平移裁剪（`overlap < 78%`）、缩放跳变或 WB 密集匹配；
  - **Tier 2（`tier2_same_field_review` · 同图原位复核）**：同图、未旋转、未镜像的 1:1 全框重合（如灰阶共定位通道对照、延时帧），自动附带图注上下文提示；
  - 投稿前 CI 门禁 `--fail-on-high` 仅对 **Tier-1 HIGH** 触发退出码 2，10 篇巨型 *PLoS Biology* 干净顶刊 **9/10 直接零拦截通过**！
- **升级交互式离线 HTML 报告 & 原文 PDF 高亮定位（`report.py` / `vlm_critic.py`）**：新增 **Original PDF Page 原文页定位视图**（每页仅嵌入一次去重高清 PDF 原页 + 矢量 SVG 红绿子图框与精确重合多边形标注 + 点击全屏放大 Lightbox + 一键直达本地 PDF 对应页码 `Open PDF p.X ↗` 链接），外加 **中/英一键双语切换（自动记忆偏好）**、顶部可折叠「30 秒看图指南」、指标与分级徽章鼠标悬停即时大白话卡片提示、Tier 1 / Tier 2 分级看板、`RootSIFT Affine / WB Dense NCC` 徽章、子图标签筹码、图注摘要与上下文增强 `--vlm` 精排。
- **多核并行确定性提速**：在 `PMC12674569`（313 子图）上单线程 `27.3s → 12.6s`（**`2.16×` 提速**，输出 100% 比特级一致）。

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
# 单篇 PDF 离线扫描（生成双层分级交互式 HTML 取证报告）
uv run figsleuth scan manuscript.pdf -o report.html --json report.json --csv report.csv

# 扫描整个实验室文件夹（同篇跨图 + 跨论文套图）
uv run figsleuth scan ./lab_manuscripts/ -o lab_audit.html

# 仅输出 Tier-1 高可疑异常（隐藏 Tier-2 同图 1:1 原位重叠）
uv run figsleuth scan manuscript.pdf --tier1-only -o report.html

# 关闭 WB 密集匹配，或显式开启同图多通道/Zoom Inset 输出
uv run figsleuth scan manuscript.pdf --no-wb-dense --include-multichannel --include-zoom-insets

# 开启实验性高纹理图内 Copy-Move 克隆检测
uv run figsleuth scan manuscript.pdf --copy-move -o report.html

# 投稿前 CI 门禁（仅在检出 Tier-1 HIGH 级异常时返回退出码 2）
uv run figsleuth scan manuscript.pdf --fail-on-high -o none

# 可选：上下文增强 VLM 精排（仅审候选三联图 + 图注/标签，支持本地 Ollama / Gemini / OpenAI / Anthropic）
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

## 双层可复现评测与四阶段消融实验

### 第一层：22 篇可控合成扰动压力基准（`benchmarks/run_benchmark.py`）

<p align="center">
  <img src="assets/benchmark_sensitivity.png" width="95%" alt="FigSleuth 合成扰动基准图" />
</p>

- **Precision 100.0% · Recall 100.0% · F1 100.0%**（12/12 攻击全中，含 55% 裁剪、90°/180°/270°/17° 旋转、水平/垂直镜像、强伽马拉伸、0.75× 缩放 + JPEG Q45、跨论文套图、高纹理图内 Copy-Move）
- **干净硬负样本篇级 FPR：0.0%（0/10）** · **平均耗时：557 ms/篇**

### 第二层：20 篇真实 CC-BY 论文评测与四阶段消融（共 `2,588` 个子图）

在 10 篇公开撤稿公告记载图像重叠的 *PLoS ONE* 撤稿论文 + 10 篇 2024–2025 *PLoS Biology* 干净顶刊（共 `1,794` 个干净子图）上实测：

```bash
uv run python benchmarks/fetch_pmc_benchmark.py --save-html
uv run python benchmarks/run_ablation.py --export-assets
```

<p align="center">
  <img src="assets/ablation_real_pmc.png" width="95%" alt="FigSleuth v0.3 20 篇真实 CC-BY 论文四阶段消融图" />
</p>

| 消融阶段（20 篇真实 CC-BY 论文 · 2,588 子图） | 撤稿召回率（全部 / 篇内） | 干净总告警（HIGH） | 干净 Tier-1 告警（T1-HIGH） | 干净 Tier-1 篇级 FPR（T1-HIGH FPR） | 平均耗时/篇 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Raw CV 基线**（无生医过滤） | 10/10\* (9/9) | 684 (355) | 351 (137) | 100.0% (90.0%) | 8,427 ms |
| **2. + 图表 & 黑白双极性文字屏蔽** | 9/10 (9/9) | 233 (131) | 39 (6) | 70.0% (30.0%) | 6,296 ms |
| **3. + 同图荧光分通道 & Zoom 过滤（`v0.2 等效`）** | 8/10 (8/9) | 115 (67) | 28 (4) | 30.0% (10.0%) | 6,313 ms |
| **4. `v0.3 默认`（+ WB 密集 + 图注上下文 + 双层分级）** | **9/10 (9/9 = 100%)** | **115** *(87 T2 · 71 含提示)* | **28 *(-95.9%)* (4 *(-98.9%)*)** | **30.0% (10.0%)** | **7,602 ms** |

- **篇内撤稿召回率达 100%（`9/9`）**：v0.3 一举捕获全部 9 篇存在篇内图像复用的撤稿论文（其中 **`PMC3595257`** 由无关键点 WB 密集匹配在 Fig. 9A & 9B 双双命中，且 10 篇干净顶刊 WB 误报为 **0**）。第 10 篇 **`PMC4896442`** 经核查官方撤稿公告 `PMC10637638`，其 Fig. 4c 与另一篇 *Scientific Reports*（2016，`PMC4962080`）Fig. 11c 跨论文重叠，并不存在篇内复用（Raw CV 基线 10/10 系文字/图表偶发误报）；v0.3 灰底切图已将其精准拆分为 **30** 个独立子图以支持跨论文批扫。
- **双层分级 + 上下文显著清零噪声**：
  - 骨架蛋白共定位方法学顶刊 **`PMC10957077`** 从 v0.2 的 **41 条 HIGH 告警骤降至 `0` 条 Tier-1 异常**，52 组同细胞灰阶共定位对 **100%（52/52）** 归入 Tier-2 并自动标注 `colocalization / timelapse` 线索；
  - 10 篇干净顶刊中 **7/10 篇达到 `0` 条 Tier-1 异常**、**9/10 篇达到 `0` 条 Tier-1 HIGH 异常**；
  - 剩余 28 条干净 Tier-1 告警中 24 条（含全部 4 条 Tier-1 HIGH）集中于 1 篇空间转录组论文（`PMC12539703`，在 Figs. 3–6 四张不同大图中展示同一张 Visium 脑切片的不同基因表达热图）。剔除该跨图空间切片论文后，其余 **9 篇巨型 *PLoS Biology* 顶刊（1,656 子图）平均仅 `0.44` 条 Tier-1 / `0.00` 条 Tier-1 HIGH 告警/篇**！

---

## 学术诚信声明

> **FigSleuth 仅作为辅助人工复核的自动化异常初筛工具，绝不构成对学术不端的自动定性结论。**
> 检出的视觉重叠可能源于合法共定位对照、多通道荧光拆合、空间转录组同切片多基因图、延时摄影帧、局部放大框或无意排版失误，请务必结合交互报告中的闪视对比与原始实验数据进行人工核实。

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
