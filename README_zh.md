<div align="center">

# 🔍 FigSleuth

**本地隐私优先的开源生物医学 PDF 图像复用与科研诚信取证初筛工具**

*100% 离线多核 CPU 运行：自动识别论文中跨图、跨论文的裁剪、旋转、镜像、缩放、亮度拉伸及低纹理 Western Blot 图像复用，支持双层取证分级（Two-Tier Triage）、PDF 图注/子图标签自动提取、自带「Auto-Blink 闪视 + Curtain Wipe 左右拉帘」的单文件交互式 HTML 报告、可选上下文增强 VLM 精排与 MCP 协议。*

[![Version](https://img.shields.io/badge/version-0.4.0-0ea5e9.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-63%20tests%20%2B%20ruff-38bdf8.svg)](.github/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/在线试玩-GitHub%20Pages-f43f5e.svg)](https://sunrain51.github.io/FigSleuth/)
[![MCP Ready](https://img.shields.io/badge/MCP-Stdio%20Server-a855f7.svg)](#4-mcp-server-接入antigravity--claude-code--cursor)

[English](README.md) | **简体中文** | [**🚀 免安装在线试玩交互报告**](https://sunrain51.github.io/FigSleuth/)

<br />

<img src="assets/figsleuth_blink_demo.gif" width="88%" alt="FigSleuth 在真实 CC-BY 撤稿论文 PMC4019472 上的左右拉帘与闪视对齐动态演示" />

*真实 CC-BY 开放获取已撤稿论文 `PMC4019472`（撤稿公告 `PMC10990211`）实测演示：FigSleuth 纯离线 CPU 耗时 **5.3 秒**，自动拆分 76 个子图、过滤 29 张统计图表，精准揪出 180° 旋转 + 裁剪的 IHC 显微图复用（`317` 个几何内点，`Warped ZNCC = 0.932`）及其他 3 组 Tier-1 异常重叠。*

</div>

---

## v0.4.0 核心升级特性

- **2-Pass 拉伸校正引擎（`Lite-ASIFT`）→ 真实撤稿召回 `10/10 (100%)`**：针对真实论文排版中常见的非均匀拉伸/压扁（如 PowerPoint 拖拽单边导致 1.3×–1.6× 纵横比畸变），新增两阶段仿射校正——成功攻克 *PLoS ONE* `PMC4896442` Fig. 4c ↔ *Scientific Reports* `PMC4962080` Fig. 11c 的 **1.47× 非均匀拉伸跨论文套图**（`Tier-1 HIGH`，`20 inliers`，`ZNCC=0.790`），实现 20 篇真实基准 **10/10（100.0%）** 撤稿全捕获！
- **零新增依赖本地拖拽 Web 工作台（`figsleuth ui`）**：纯 Python 标准库 `ThreadingHTTPServer` 实现（仅监听 `127.0.0.1`），医生、湿实验 PI 和审稿人无需命令行，打开浏览器拖入单篇/多篇 PDF 或实验图即可离线扫描、内嵌查看交互报告并一键导出 HTML / CSV / JSON。
- **跨图空间转录组智能分级 + 真枪实弹 Stage-5 VLM 消融（支持免费 `--vlm zhipu` `glm-4v-flash`）**：当同一篇论文两张不同大图的图注均明确指向 Visium / 空间转录组多基因映射且未旋转/未裁剪时，离线自动归入 **Tier-2 (`spatial_multigene`)**，干净 Tier-1 误报离线下直接从 `28 → 8`（比 Raw CV 下降 **-98.8%**）；叠加免费 `glm-4v-flash` 手术刀级 VLM 精排后再砍半至 **`4` 条（-99.4%）**、Tier-1 HIGH 仅 **`1` 条（-99.7%）**，全套 20 篇实测仅调用 **22 次 VLM（1.1 次/篇，实际费用 $0.00）**，同时 **100% 保留全部 Tier-1 真撤稿召回**！
- **原文 PDF 高亮定位 + 中英双语切换 + 大白话指标悬停卡片 + GitHub Pages 在线 Demo**：每组检出均可直接在原论文完整 PDF 页面上高亮标出红绿子图与重合多边形、全屏放大、隐藏/显示框线、一键导出高清取证 PNG；顶部自带 30 秒看图指南与中英双语切换。立刻免安装体验：[**篇内撤稿 Demo（PMC4019472）**](https://sunrain51.github.io/FigSleuth/) | [**跨论文拉伸 Demo（PMC4896442 × PMC4962080）**](https://sunrain51.github.io/FigSleuth/crosspaper.html)。
- **全套底层硬核能力延续**：灰底/黑框/无间隙 T 字智能拆图、无关键点密集 Western Blot 专用比对（1,794 干净子图 `0` 误报）、双层分级 CI 门禁与多核 CPU 提速（`2.3×`）。

---

## 30 秒快速上手

### 1. 安装（纯 CPU，`< 120 MB`，无需 PyTorch）

```bash
# 免克隆一行试玩：
uvx --from git+https://github.com/SUNRAIN51/FigSleuth.git figsleuth scan manuscript.pdf -o report.html

# 推荐装成本地全局命令（任何目录直接敲 figsleuth）：
uv tool install git+https://github.com/SUNRAIN51/FigSleuth.git

# 或本地克隆开发：
git clone https://github.com/SUNRAIN51/FigSleuth.git
cd FigSleuth
uv sync
```

### 2. 本地拖拽可视化工作台（完全不用记命令行！）

```bash
uv run figsleuth ui
# 自动打开 http://127.0.0.1:8785，拖入 PDF 即可 100% 离线查重
```

### 3. 命令行扫描

```bash
# 单篇 PDF 离线扫描（生成双语 + 原文 PDF 定位交互报告）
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

# 可选：上下文增强 VLM 精排（支持免费智谱 glm-4v-flash / 本地 Ollama / Gemini / OpenAI / Anthropic）
uv run figsleuth scan manuscript.pdf --vlm zhipu -o report.html
uv run figsleuth scan manuscript.pdf --vlm ollama --vlm-model qwen2.5vl:7b -o report.html
```

### 4. MCP Server 接入（Antigravity / Claude Code / Cursor）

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

### 第二层：20 篇真实 CC-BY 论文评测与五阶段消融（共 `2,602` 个子图）

在 10 篇公开撤稿公告记载图像重叠的 *PLoS ONE* 撤稿论文（含跨论文对照 *Sci Rep* `PMC4962080` Fig. 11）+ 10 篇 2024–2025 *PLoS Biology* 干净顶刊（共 `1,794` 个干净子图）上实测：

```bash
uv run python benchmarks/fetch_pmc_benchmark.py --save-html
uv run python benchmarks/run_ablation.py --vlm-provider zhipu --export-assets
```

<p align="center">
  <img src="assets/ablation_real_pmc.png" width="95%" alt="FigSleuth v0.4 20 篇真实 CC-BY 论文五阶段消融图" />
</p>

| 消融阶段（20 篇真实 CC-BY 论文 · 2,602 子图） | 撤稿召回率（全部 / Tier-1） | 干净总告警（HIGH） | 干净 Tier-1 告警（T1-HIGH） | 干净 Tier-1 篇级 FPR | 实测 VLM 成本/篇 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Raw CV 基线**（无生医过滤） | 10/10 (10/10) | 686 (355) | 352 (137) | 100.0% (90.0%) | $0（纯离线） |
| **2. + 图表 & 黑白双极性文字屏蔽** | 10/10 (8/10) | 234 (131) | 39 (6) | 70.0% (30.0%) | $0（纯离线） |
| **3. + 同图荧光分通道 & Zoom 过滤（`v0.2 等效`）** | 9/10 (7/10) | 116 (67) | 28 (4) | 30.0% (10.0%) | $0（纯离线） |
| **4. `v0.4 纯离线默认`（+WB密集 +Lite-ASIFT +上下文 +双层分级）** | **10/10 = 100%** (8/10 T1) | **116** *(108 T2 · 92含提示)* | **8 *(-98.8%)* (2 *(-99.4%)*)** | **30.0% (10.0%)** | **$0（100% 离线）** |
| **5. `v0.4 + 真实 VLM 精排`（`glm-4v-flash`，Tier-1 模式）** | **8/8 T1 = 100%\*** | **4 (1)** | **4 *(-99.4%)* (1 *(-99.7%)*)** | **30.0% (10.0%)** | **$0.00** *(共 22 次调用 · 等效 ~$0.0008/篇)* |

<p align="center">
  <img src="assets/crosspaper_pmc4896442_showcase.png" width="95%" alt="跨论文实测：PLoS ONE PMC4896442 Fig 4c 与 Scientific Reports PMC4962080 Fig 11c 1.47倍拉伸复用对齐" />
</p>

- **真实撤稿召回率达 100%（`10/10`）**：9 篇篇内撤稿（含 WB 密集匹配攻克的 `PMC3595257`）+ 第 10 篇跨论文 `1.47×` 拉伸盗图（`PMC4896442` Fig. 4c ↔ *Sci Rep* `PMC4962080` Fig. 11c）全部精准命中，且 1,794 个干净子图上 WB 密集误报为 **0**！
- **干净误报暴降 -98.8%（纯离线）→ -99.4%（+真 VLM）**：空间转录组顶刊 `PMC12539703` 的 **28/28** 组 Visium 多基因切片在纯离线阶段即自动归入 Tier-2（Tier-1 告警从 `24 → 4`），开启免费 `glm-4v-flash` 手术刀精排后全套 10 篇干净顶刊仅剩 **4 条 Tier-1 / 1 条 Tier-1 HIGH**，全套 20 篇仅触发 **22 次 VLM 调用（1.1 次/篇，实际 $0.00）**！

---

## 学术诚信声明

> **FigSleuth 仅作为辅助人工复核的自动化异常初筛工具，绝不构成对学术不端的自动定性结论。**
> 检出的视觉重叠可能源于合法共定位对照、多通道荧光拆合、空间转录组同切片多基因图、延时摄影帧、局部放大框或无意排版失误，请务必结合交互报告中的闪视对比与原始实验数据进行人工核实。

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
