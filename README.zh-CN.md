<div align="center">

# CADENCE

### 面向计算机使用智能体（Computer-Use Agents）校准评估的认知-动作去混淆演化网络

[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-1d4ed8.svg)](pyproject.toml)
[![Typechecked: mypy --strict](https://img.shields.io/badge/mypy-strict%20100%25-2563eb.svg)](pyproject.toml)
[![Coverage: 83.5% Branch](https://img.shields.io/badge/Coverage-83.5%25%20Branch-059669.svg)](pyproject.toml)
[![Chrome MV3 Recorder](https://img.shields.io/badge/Chrome%20MV3-v1.0.0-d97706.svg)](extension/app/manifest.json)
[![Episodes Evaluated: 32,655](https://img.shields.io/badge/Benchmarks-32%2C655%20Real%20Episodes-7c3aed.svg)](benchmarks/results/fp_agent_7728.json)

**[English](README.md) · [简体中文](README.zh-CN.md) · [文档中心](docs/index.md) · [交互式工作台](demo/index.html) · [顶会论文集 (`NeurIPS` / `ACL` / `CVPR`)](papers/neurips2027/neurips2027_cadence.pdf)**

</div>

---

**CADENCE**（*Cognitive-Action Deconfounded Evolution Network for Calibrated Evaluation of Computer-Use Agents*）是一套融合**连续随机过程桥**、**递归认知-交互超图模体**与**对比子空间任务去混淆**的统一行为评估与取证框架，支持**零隐私泄露的自主智能体（CUA）检测**、**14 类前沿大模型底座归因**、**分裂保形开放集拒识（Open-Set Abstention）**以及**亚会话级人机接管边界定位（Sub-Episode Takeover Localization）**。

CADENCE 仅依赖严格脱敏的时空结构遥测（**零原始文本、零 URL、零屏幕截图采集**），即可击穿 `GhostCursor` 三次 B 样条伪装与 `DarkAgent`/`Behavium` 协同运动-节律拟态，并在跨任务、跨网站与未见智能体家族上实现高校准零样本泛化。

<p align="center">
  <img src="assets/cadence_framework.png" alt="CADENCE 系统架构图" width="98%">
</p>

---

## 核心方法与理论创新

| 模块 | 代码实现 | 数学建模与核心机制 | 实验与工程收益 |
| :--- | :--- | :--- | :--- |
| **1. 相位耦合多尺度布朗桥** | [`PC-MBB`](src/cadence/bridge/wiener.py) | 证明非均匀时间各向异性固定端点 Wiener 过程的三对角时间精度分解与收缩协方差估计（**Theorem 1**），复杂度由 $\mathcal{O}(T^3 + T^2 d)$ 降至精确 $\mathcal{O}(Td^2)$（固定通道维数 $d=8$ 时关于序列长度 $T$ 严格线性 $\mathcal{O}(T)$） | $T=1024$ 时实现 **$323.99\times$ 加速**（`0.55 ms` vs. `177.48 ms`，数值误差 $< 10^{-14}$），通过微窗口与全会话多尺度桥残差差值 $\Delta_{\text{ms}}$ 精准暴露局部样条伪装 |
| **2. 递归认知-交互模体超图** | [`RC-IMH`](src/cadence/motif/hypergraph.py) | 将级联去重后的 12 类基本交互单元（`EIU`）解析为三层递归交互超图并提升至有向 Levi 图，提取 18 类时序不变三元/子句模体（`MF-ITF`、`WHD` 与角色三元组熵 $H_{\text{role}}$） | 对注入延迟具备结构不变性（`Jitter-500ms` 扰动下领先最强基线 **+17.00 Macro-F1**），并揭示 14 个前沿大模型相对真实人类存在 **34.94% 认知模体多样性坍缩** |
| **3. 正交对比任务去混淆** | [`OCTD`](src/cadence/deconfound/hsic.py) | 在对比散度算子 $C_\gamma = S_{E\mid A} - \gamma S_{A\mid E}$ 上构造对称收缩映射 $P_{\text{orth}}$（**Theorem 2**），结合**双几何融合**（子空间收缩双塔 GRL-SupCon 网络 + 坐标掩码梯度提升树） | 将特征与任务间的核 `RBF-HSIC` 统计依赖降低 **92.13%**（`0.0176 -> 0.0014`），跨任务校准误差 `ECE` 降低 **71.43%** |
| **4. 选择性测试时校准与接管解码** | [`STTC-CPA`](src/cadence/calibration/takeover.py) | 融合低熵锚点漂移校准、**Gödel $t$-模分裂保形人类流形门控**（**Proposition 1**）、Mahalanobis-Helmholtz 自由能新颖度与 $\mathcal{O}(M)$ 事件质量加权 Viterbi 解码 | 在 `DarkAgent` 协同拟态下保持 **96.45% BA**，未见智能体家族开放集 `AUROC-OS` 达 **97.93%**，人机协同接管定位 `IoU` 达 **85.31%** |

---

## 交互式可视化工作台（`CADENCE Studio`）

项目内置纯白底高分辨率交互式分析工作台 **CADENCE Studio**（支持本地服务 [`src/cadence/studio/server.py`](src/cadence/studio/server.py) 与零依赖单页版 [`demo/index.html`](demo/index.html)）：

1. **实时行为沙盒（Live Behavioral Sandbox）** — 实时采集并计算 Fitts 定律拟合度 $R^2$、按键重叠率（Rollover）、非均匀布朗桥残差包络与实时 EIU 模体流。
2. **人类 vs. 智能体 vs. DarkAgent 轨迹回放** — 并排对比多尺度布朗桥对数似然间隙 $\Delta_{\text{ms}}$ 如何识破局部 B 样条轨迹合成器。
3. **递归模体超图浏览器（`RC-IMH`）** — 直观对比人类“探索-悬停验证-提交/纠错”丰富语法与大模型智能体 `Plan -> Commit -> Plan` 模体单一化现象。
4. **人机协同接管时间轴（`CADENCE-CPA`）** — 逐步展示混合会话中局部双桥后验概率 $P(\text{Agent})$ 与惩罚 Viterbi 切换边界定位。

<p align="center">
  <img src="assets/cadence_studio_demo.png" alt="CADENCE Studio 交互式工作台" width="96%">
</p>

---

## 四大真实基准实验结果（共 32,655 条真实交互轨迹）

所有定量指标均由 [`benchmarks/results/`](benchmarks/results/fp_agent_7728.json) 下的完整实验证据文件支撑，并通过 `python tools/ci/verify_evidence.py` 自动校验：

- **`CADENCE-Arena-2027`（$N=624$，8 个 2026 前沿模型 × 4 种隐蔽对抗策略 + 人类基线）**：在 `GhostCursor` B 样条伪装下取得 **97.92% BA**（相对提升 **+9.15%**），在 `DarkAgent` 协同拟态下取得 **96.45% BA**（相对最强基线 `ToS-HyperGAT` 提升 **+56.17%** / +34.69 个百分点，领先静态特征检测器 `FP-Agent` / `AgentShield-Kin` **+46.45 个百分点**）。
- **`FP-Agent-7.7K`（$N=7,728$，7 类主流 CUA 框架 × 3 类真实网页任务）**：在最严苛的 **21 格未见家族 × 未见任务（`LOAFO × LOTO`）零样本网格**上包揽第一（**BA 99.03%**、**AUROC 100.00%**、**ECE 0.63%**，ECE 相对提升 **+41.67%**）；7 折未见家族开放集检测平均 **AUROC-OS 达 97.93%**。
- **`KnownActions-14LLM`（$N=23,103$，14 类大模型底座 × 5 个网页基准）**：`WebShop` 域内 14 分类取得 **80.47% Macro-F1 / 2.61% ECE**；`2Wiki -> FRAMES`（10,963 条轨迹）零样本跨任务迁移达 **53.95% Macro-F1**（相对提升 **+26.35%**，超越 `FP-Agent` **+11.25**、超越 `KnownActions-XGB` **+12.70**）；`Jitter-500ms` 随机延迟扰动下保持 **62.37% F1**（超越 `KnownActions-XGB` **+17.00**）。
- **`CADENCE-CoExec`（$N=1,200$，人机双向与多轮协同接管基准）**：`CADENCE-CPA` 取得 **85.31% Temporal IoU**、**91.55% 帧准确率**与 **78.91% Switch F1@5**（较最强外部滑窗基线相对提升 **+40.96% IoU** 与 **+93.41% F1@5**）。

---

## 快速上手

### 1. 安装依赖与命令行工具

```bash
python3 -m pip install -e ".[dev]"
```

### 2. 运行命令行验证、特征提取与接管定位

```bash
cadence doctor
cadence validate examples/traces/human_session.json
cadence extract examples/traces/human_session.json -o human_features.json
cadence takeover examples/traces/coexec_handoff.json
```

### 3. 启动 `CADENCE Studio` 交互工作台

```bash
cadence studio --host 127.0.0.1 --port 8765
```

亦可直接在浏览器中打开零服务端依赖版本 [`demo/index.html`](demo/index.html)。

### 4. 构建与测试 Chrome Manifest V3 隐私安全采集扩展

```bash
npm --prefix extension ci
npm --prefix extension run lint
npm --prefix extension run test
npm --prefix extension run package
```

---

## 配套顶会论文（`papers/`）

1. **NeurIPS 2027** — [*CADENCE: Cognitive-Action Deconfounded Evolution Network for Calibrated Evaluation of Computer-Use Agents*](papers/neurips2027/neurips2027_cadence.pdf)（[LaTeX 源码](papers/neurips2027/main.tex)）
2. **ACL 2027** — [*CADENCE: Deconfounded Discourse Motifs and Behavioral Homogenization in Language-Driven Computer-Use Agents*](papers/acl2027/acl2027_cadence.pdf)（[LaTeX 源码](papers/acl2027/main.tex)）
3. **CVPR 2027** — [*CADENCE: Phase-Coupled Neuromotor Bridges and Causal Deconfounding for Visual Computer-Use Agent Forensics*](papers/cvpr2027/cvpr2027_cadence.pdf)（[补充材料](papers/cvpr2027/cvpr2027_cadence_supplement.pdf)，[LaTeX 源码](papers/cvpr2027/main.tex)）

---

## 质量保障与安全门禁

使用 `nox`（[`noxfile.py`](noxfile.py)）一键运行代码规范、严格类型检查、单元测试覆盖率、前端扩展检查、实验证据核验与文档链接检查：

```bash
nox -s lint
nox -s typecheck
nox -s tests
nox -s node
nox -s evidence
nox -s docs
```

本项目遵循 [MIT 开源协议](LICENSE)，详见 [`SECURITY.md`](SECURITY.md) 与 [`CONTRIBUTING.md`](CONTRIBUTING.md)。
