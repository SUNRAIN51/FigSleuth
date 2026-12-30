<div align="center">

# 🔍 FigSleuth

**本地隐私优先的开源生物医学 PDF 图像复用与科研诚信取证初筛工具**

*100% 离线 CPU 可跑：自动识别论文中跨图、跨论文的裁剪、旋转、镜像、缩放与亮度拉伸图像复用，输出自带「闪视对比（Blink Comparator）+ 叠图滑块」的单文件交互式 HTML 取证报告，并支持可选 VLM 精排与 MCP 协议。*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-pytest%20%2B%20ruff-38bdf8.svg)](.github/workflows/ci.yml)
[![MCP Ready](https://img.shields.io/badge/MCP-Stdio%20Server-a855f7.svg)](#mcp-server-接入antigravity--claude-code--cursor)

[English](README.md) | **简体中文**

<br />

<img src="assets/real_ccby_pmc4019472_showcase.png" width="96%" alt="FigSleuth 在真实 CC-BY 已撤稿论文 PMC4019472 中检出 180 度旋转局部重叠 IHC 图像" />

*真实 CC-BY 开放获取已撤稿论文（`PMC4019472`，撤稿公告 `PMC10990211`）：FigSleuth 在普通笔记本 CPU 上**纯离线耗时 4.4 秒**，自动拆分 69 个子图、过滤 27 张统计图表，直接精准抓出 180° 旋转 + 75% 裁剪的 IHC 显微图复用（`321` 个几何内点，`Warped ZNCC = 0.932`）。*

</div>

---

## 为什么做 FigSleuth？

现有的商业查重软件（如 ImageTwin、Proofig）不仅价格高昂，还必须把未发表的涉密手稿上传至第三方云端；而 GitHub 上大多数开源脚本要么只能对比已经手动裁好的单张小图，要么在真实生物医学 PDF 里被柱状图坐标轴、Western Blot 蛋白名文字标签（`c-Myc`、`Tubulin`）以及合法荧光分通道图（`GFP` vs `Merged`）触发海量误报。

**FigSleuth** 面向**实验室 PI、科研工作者、期刊审稿人与 AI4Science 开发者**，主打**本地零上传 + 高精低误报 + 可视化铁证**：

| 核心能力 | 商业闭源 SaaS | 传统哈希小脚本 | **FigSleuth** |
| :--- | :---: | :---: | :---: |
| **100% 本地断网离线运行（未发表手稿不上云）** | ❌ | ✅ | ✅ |
| **端到端整篇 PDF → 自动拆复合子图 Panel** | ✅ | ❌ | ✅ |
| **裁剪 + 任意角度旋转 + 水平/垂直镜像 + 伽马拉伸不变** | ✅ | ❌ | ✅ |
| **统计图表 / 矢量插画 / 白底文字标签误报抑制** | ✅ | ❌ | ✅ |
| **同图合法荧光分通道（DAPI/GFP/Merged）自动过滤** | ✅ | ❌ | ✅ |
| **离线单文件交互式「闪视对比 + 叠图滑块」报告** | 闭源网页 | ❌ | ✅（单 HTML 文件） |
| **可选手术刀式 VLM 精排（`--vlm`）& MCP 工具接入** | ❌ | ❌ | ✅ |
| **安装体积（免 PyTorch / 免 GPU）** | 云端 | 轻 | **纯 CPU 轻装（`< 120 MB`）** |

---

## 核心特性

- **单篇自查 + 多篇论文文件夹跨文查重**：支持直接扫描单个 PDF、独立图片或整个课题组论文文件夹，一键揪出同文跨图与跨论文套图。
- **专为生物医学打磨的 6 道确定性防误报护栏**：
  - 自动跳过在 `>= 3` 页重复出现的期刊页眉、Logo 与水印；
  - 极性自适应复合图递归拆子图（同时兼容白底亮场/IHC 与黑底荧光拼图）并裁剪外围文字边带；
  - 确定性模态分类器默认过滤柱状图/折线图/平涂矢量图（`modality.py`），特征提取前自动屏蔽白底黑字蛋白标签（`features.py`），并通过几何对齐 ROI 内的 RGB 逐通道能量突变自动过滤合法的同图荧光单通道/Merged 拆分（`matcher.py`）。
- **完备 2D 相似/仿射 + 镜像几何核验**：CLAHE 亮度归一化 + RootSIFT（含低对比度与 ORB 兜底），同时匹配原图与水平翻转分支，数学上覆盖裁剪、缩放、任意角度旋转及水平/垂直镜像，并经 RANSAC 仿射病态剔除、空间分布熵、对齐 ROI 的 **ZNCC / Sobel 梯度 NCC / SSIM** 多重校验。
- **实验性高纹理图内 Copy-Move（`--copy-move`）**：严格限定在高纹理生物显微照片（`bio_photo`）上开启，防止平滑 Western Blot 条带引发误报。
- **离线单文件交互式 HTML 取证报告**：零外部 CDN 依赖，直接发给导师或合作者双击打开——内置**几何对齐 50/50 叠图滑块**、**自动闪视切换（Blink Comparator）**、**对齐结构差异热力图**、**双侧 ROI 红绿框**、**内点特征连线**及一键 **JSON / CSV 导出**。
- **可选手术刀式 VLM 精排（`--vlm`）**：只把离线几何引擎筛出的极少数高风险候选三联图发给 VLM（支持 `gemini`、`openai` 兼容接口、`anthropic` 及 100% 本地 `ollama`），花极低成本进一步清掉 BioRender 示意图等残余误报。
- **零额外依赖 MCP Server（`figsleuth mcp`）**：原生遵循 stdio JSON-RPC 2.0，可直接接入 Antigravity、Claude Code、Cursor 等智能体。

---

## 30 秒快速上手

### 1. 安装（纯 CPU，用 `uv` 约 2 秒装完）

```bash
git clone https://github.com/sumarilkkxx/FigSleuth.git
cd FigSleuth
uv sync
```

### 2. 扫描单篇论文或整个实验室文件夹

```bash
# 扫描单篇 PDF（100% 离线，生成带闪视对比的交互式 HTML 报告）
uv run figsleuth scan manuscript.pdf -o report.html --json report.json --csv report.csv

# 扫描整个文件夹（同时检出单篇内复图 + 跨论文套图）
uv run figsleuth scan ./lab_manuscripts/ -o lab_audit.html

# 开启实验性高纹理图内 Copy-Move 检测
uv run figsleuth scan manuscript.pdf --copy-move -o report.html

# 投稿前 CI 门禁（如存在 HIGH 级重叠返回退出码 2）
uv run figsleuth scan manuscript.pdf --fail-on-high -o none

# 可选：仅对检出候选对启用 VLM 复核（支持本地 Ollama / Gemini / OpenAI 兼容 / Anthropic）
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

## 双层可复现评测基准

仓库绝不夹带任何受版权保护的闭源 PDF，所有基准均可一行命令复现。

### 第一层：可控合成扰动压力测试（`benchmarks/run_benchmark.py`）

覆盖 **22 篇合成多子图生物医学 PDF**（10 种单篇变换 + 1 组跨论文旋转裁剪 + 1 篇高纹理图内 Copy-Move + 10 篇含同风格显微图、柱状图与 3 页重复期刊 Logo 的干净硬负样本）：

<p align="center">
  <img src="assets/benchmark_sensitivity.png" width="95%" alt="FigSleuth 可控扰动召回率与 ZNCC 基准图" />
</p>

- **精确率（Precision）**：**100.0%**（12/12）
- **召回率（Recall）**：**100.0%**（12/12）
- **F1 分数**：**100.0%**
- **干净硬负样本篇级误报率（FPR）**：**0.0%**（0/10）
- **平均单篇耗时**：**443 ms**（纯 CPU）

### 第二层：10 篇真实 CC-BY 开放获取 PMC 论文实弹评测（`benchmarks/fetch_pmc_benchmark.py`）

直接在 5 篇撤稿公告明确记载图像重叠的 *PLoS ONE* 真实撤稿论文 + 5 篇 2025 年 *PLoS Biology* 干净顶刊论文（共 **696 个子图**）上实测：

```bash
uv run python benchmarks/fetch_pmc_benchmark.py --save-html
```

- **真实撤稿组**：纯离线模式检出 **4 / 5**（`PMC4019472`、`PMC4023980`、`PMC3595257`、`PMC3585338`，单篇 1.6–5.0 秒），其中精准命中 180° 旋转 IHC 重叠（`ZNCC=0.932`）、39% 局部平移重叠（`ZNCC=0.990`）以及垂直镜像 Transwell 侵袭图复用（`ZNCC=0.870`）；
- **真实干净顶刊防误报消融**：加入「白底文字屏蔽 + 重叠 ROI 荧光逐通道突变过滤 + 矢量平涂插画过滤」后，5 篇 2025 年 *PLoS Biology* 干净顶刊的总告警从 **31 → 12（下降 61%）**，**HIGH 级告警从 14 → 2（下降 86%）**，其中 2 篇顶刊（222 个子图）直接实现 **0 误报**！

---

## 诚实的已知局限

1. **无白边紧贴低清小图拼盘**（如 `PMC4583418` Fig. 2B）：当子图之间只有 `<= 1px` 细缝且分辨率极低时，纯白边投影难以切分导致漏检（计划 v0.2 引入可选轻量 ONNX 子图检测器）。
2. **合法同图局部放大框（Zoom Inset）与彩色 BioRender 矢量插画**：在纯离线模式下仍可能产生少量 `MEDIUM` 告警，配合 `--vlm` 可高效过滤。
3. **平滑低纹理 Western Blot 单条带拼接**：v0.1 刻意将图内 Copy-Move 严格限定在高纹理显微图，避免平滑灰条带产生大量误报。

详细算法与防误报数学原理请见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

---

## 学术诚信声明

> **FigSleuth 是辅助人工复核的自动化异常初筛工具，绝不构成对学术不端的自动定性结论。**
> 检出的视觉重叠可能源于合法实验对照、多通道荧光拆合、局部放大框、无意排版放错图或软件压缩伪影。请务必通过交互报告中的「闪视对比」进行人工视觉确认并核查原始实验数据。

---

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
