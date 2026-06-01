# 视频-音频联合生成（Joint Audio-Video Generation）现阶段工作综述

> 这个 blog 整理了最近的一些音视频联合的工作，通过 Claude Opus 4.7 整理和人类复查，仅供参考。

---

<!-- ## 目录

1. [背景与问题定义](#1-背景与问题定义)
2. [研究脉络与分类法](#2-研究脉络与分类法)
3. [逐项工作深度解析](#3-逐项工作深度解析)
   - 3.1 JavisDiT（ZJU/NUS, 2025-03 / ICLR 2026）
   - 3.2 UniVerse-1（StepFun, 2025-09）
   - 3.3 Ovi（Character.AI, 2025-09）
   - 3.4 LTX-2（Lightricks, 2026-01）
   - 3.5 daVinci-MagiHuman（SII-GAIR & Sand.ai, 2026-03）
   - 3.6 Seedance 2.0（ByteDance Seed, 2026-04）
4. [架构维度的横向对比](#4-架构维度的横向对比)
5. [训练范式与数据处理对比](#5-训练范式与数据处理对比)
6. [推理与效率技术对比](#6-推理与效率技术对比)
7. [评测协议与基准](#7-评测协议与基准)
8. [Insight 汇总](#8-insight-汇总)
9. [开放问题与未来方向](#9-开放问题与未来方向)
10. [附录 A：相关闭源/并发工作速览（外部资料）](#附录-a相关闭源并发工作速览外部资料)
11. [附录 B：报告自查与可信度声明](#附录-b报告自查与可信度声明)

--- -->

## 1. 背景与问题定义

视频生成模型在最近两年迅速从「无声短片」迈向「同步音视频」。关键时间节点：

- **2024 末**：DiT 成为统一骨架（Peebles & Xie, 2023），Flow Matching（Lipman et al., 2022）取代经典 score matching；MMAudio（Cheng et al., CVPR 2025，arXiv:2412.15322）提出 V2A 三模态（video+text+audio）联合训练，并定义 **1D 时序 mel-VAE @ 16 kHz + BigVGAN vocoder** 的音频侧基线，后被 Ovi 直接复用。
- **2025-03**：浙大 / NUS **JavisDiT**（arXiv:2503.23377）首发——开源 JAVG 浪潮中**最早的 STDiT 双流 + 细粒度 ST-Prior** 工作（v2 于 2026-02 发布并被 ICLR 2026 接收）。
- **2025-05**：Google **Veo 3** 发布（[Veo-3 Tech Report](https://storage.googleapis.com/deepmind-media/veo/Veo-3-Tech-Report.pdf)，闭源）。
- **2025-09**：OpenAI **Sora 2** 发布（闭源）；同月开源 **UniVerse-1**（StepFun, arXiv:2509.06155）与 **Ovi**（Character.AI, arXiv:2510.01284）。
- **2026-01**：Lightricks **LTX-2** 开源（arXiv:2601.03233）；OpenMOSS **MoVA**（arXiv:2602.08794）。
- **2026-02**：JavisDiT v2 修订版上 arXiv（ICLR 2026 camera-ready）。
- **2026-03**：SII-GAIR × Sand.ai **daVinci-MagiHuman** 开源（arXiv:2603.21986）。
- **2026-04**：ByteDance **Seedance 2.0** 上线（arXiv:2604.14148），闭源商业模型。

**JAVG / T2AV 任务的核心难点** 与传统 T2V / V2A / A2V 不同：

| 任务 | 输入 | 输出 | 难点 |
|---|---|---|---|
| T2V | text (+image) | 静音视频 | 视觉保真、运动连贯 |
| V2A | video (+text) | audio | 视音对齐、声场合理 |
| A2V (talking head) | audio (+image) | video | 唇同步、表情自然 |
| **JAVG / T2AV** | text (+image) | **同步视频+音频** | **联合分布建模**；既要 lip-sync 又要 foley + 环境声学 |

LTX-2 论文（p.2）给出经典动机表述：「lip synchronization 主要由音频驱动，而声学环境（混响、foley）由视觉驱动；只有联合模型才能捕捉这种**双向依赖**。」

---

## 2. 研究脉络与分类法

按**模态融合架构**这一关键维度分类：

```
        视频 + 音频共享主干              视频 / 音频独立主干 + 跨模态融合
        ────────────────              ────────────────────────────
        (Single-Stream)               (Multi-Stream)
                                       │
                                       ├── 对称双流（Twin Backbone）
                                       │     • JavisDiT (2025-03) — STDiT + ST-Prior + BiCA
                                       │     • Ovi (2025-09)       — Wan2.2 5B+5B + bidir cross-attn
                                       │     • UniVerse-1 (2025-09) — SoE 缝合 Wan2.1 + Ace-step
                                       │
                                       └── 非对称双流（Asymmetric Dual-Stream）
                                             • LTX-2 (2026-01)     — 14B 视频 + 5B 音频
                                             • Seedance 2.0 (2026-04, 产品声明"统一")
        ────────────────
        • daVinci-MagiHuman (2026-03)
```

**时间趋势观察**（在 §3 各小节会逐一验证）：

1. **多流 → 单流的回归**：早期工作（JavisDiT、UniVerse-1、Ovi、LTX-2）一致采用「独立主干 + cross-attention 融合」，而最新 daVinci 明确转向"single-stream self-attention only"，强调工程可优化性。
2. **对称 → 非对称**：JavisDiT、Ovi 完全对称（两分支同结构），LTX-2 非对称（14B 视频 + 5B 音频），认为视频信息密度更高应分配更多参数。
3. **冷启动 → expert stitching → 再回到大模型联合训练**：JavisDiT 用 OpenSora-1.2 共享权重初始化双分支并三阶段训练；UniVerse-1 提出 SoE 缝合现成专家；Ovi 折中（视频用 Wan2.2 初始化，音频从零）；LTX-2 / daVinci 倾向大规模联合预训练。
4. **「音频附加」→「真正联合分布」**：早期 V2A/A2V 决耦 pipeline 被普遍认为"sub-optimal"（LTX-2、Ovi 均明确批评），最新 Seedance 2.0 把 JAVG 作为"native multi-modal"一等公民设计。
5. **从粗对齐到细粒度时空对齐**：JavisDiT 是第一个明确把"细粒度 spatial × temporal alignment"作为主要 contribution 的工作，提出 HiST-Sypo 估计器（spatial prior 控 *where*, temporal prior 控 *when*）；之后的 Ovi (Scaled RoPE)、LTX-2 (Cross-modality AdaLN) 是不同形态的延续。

---

## 3. 逐项工作深度解析

### 3.1 JavisDiT（ZJU/NUS, 2025-03 / ICLR 2026）— STDiT 双流 + 细粒度时空 Prior

**论文**：Liu et al., "JavisDiT: Joint Audio-Video Diffusion Transformer with Hierarchical Spatio-Temporal Prior Synchronization", arXiv:2503.23377（v1, 2025-03; **v2, 2026-02 ICLR camera-ready**；本目录 `jarvisdit.pdf`，注：`jarvisdit` 是用户文件名笔误，论文正名为 **JavisDiT**）。
**项目页 / 代码 / 数据集**：https://javisverse.github.io/JavisDiT-page/ ；GitHub: `JavisVerse/JavisDiT`（外部仓库，本目录未包含代码）。

#### 3.1.1 核心 Insight

JavisDiT 是开源 JAVG 浪潮中**最早把"细粒度 spatial-temporal alignment"作为主要 contribution 的工作**。论文论证：

> 「现有工作要么走粗粒度时序对齐（参数共享 / 时序调制），要么走粗粒度语义对齐（embedding alignment、latent alignment），都没考虑**细粒度的空间 × 时间对齐**。」（§1）

JavisDiT 形式化定义两类对齐（§2 Preliminaries）：

- **Spatial Alignment**：视频中某区域（H×W 维度）内某事件的发生，应对应音频中相应频率成分（M 维度）的出现。
- **Temporal Alignment**：视频中某事件的起止时刻（T_v 维度），必须与音频中对应响应的起止（T_a 维度）一致。

为此提出 **HiST-Sypo (Hierarchical Spatial-Temporal Synchronized Prior) Estimator**，从文本中估计两类 prior：
- **Coarse-Grained Spatio-Temporal Prior**：复用 T5 embedding，描述整体事件语义（"what"）。
- **Fine-Grained Spatio-Temporal Prior**：用 ImageBind text encoder 输出 + 32 个可学习 spatial query token + 32 个 temporal query token + 4 层 transformer encoder-decoder，输出 **Gaussian 分布的 mean & variance**（同一文本可对应不同 prior 采样，capture "where/when 不固定" 的变异性）。这两路 prior 通过 **ST-CrossAttn** 注入两个分支，分别在 spatial / temporal 维度做 cross-attention 引导。

#### 3.1.2 架构详解（论文 §3.1, Fig. 2）

JavisDiT 是**对称双流 STDiT** 架构，视频/音频两分支结构相同（音频分支用视频分支权重初始化），共 28 层，**总参数 3.14B**（§C.1, Tab. A2 之外的论述）。每一层 block 内部组成：

1. **Spatio-Temporal Self-Attention (ST-SelfAttn)**：级联式 spatial MHSA 与 temporal MHSA，分别在 `(B*T, S, C)` 和 `(B*S, T, C)` 上计算。视频的 S=H×W，音频的 S=M（mel 频率维度）。
2. **Coarse-Grained Cross-Attention**：T5 文本嵌入作为 K/V 注入，提供粗粒度语义。
3. **Fine-Grained ST-CrossAttn**：HiST-Sypo 输出的 32 个 spatial prior token 与 32 个 temporal prior token，分别沿 S 维与 T 维做 cross-attention，提供细粒度时空条件。
4. **Multi-Modality Bidirectional Cross-Attention (MM-BiCrossAttn)**：直接的双向跨模态交互。计算 `A = softmax(q_v · k_a)`，`A · v_a` 得 audio-to-video，`A^T · v_v` 得 video-to-audio。**复用同一个 attention matrix** 双向传播。
5. **FFN**。

每个 block 顺序：`ST-SelfAttn → CrossAttn(text) → ST-CrossAttn(ST-prior) → MM-BiCrossAttn → FFN`，连续堆叠 28 次（论文 Sec. C.1: "Bi-CorssAttn–FFN–Temporal-SelfAttn–CrossAttn–Temporal-CrossAttn–Bi-CorssAttn–FFN for N=28 times"）。

**ST-Prior Estimator 训练**（论文 §3.2 + Fig. 3）：

- 输入：ImageBind text encoder 的 77 个 hidden states + 32 个 learnable spatial query + 32 个 learnable temporal query；
- 主干：4 层 transformer encoder-decoder；
- 输出：spatial prior `p_s` 与 temporal prior `p_t` 的 Gaussian 分布参数（均值/方差），采样得到 `(p_s, p_t) ← P_φ(s; ε)`；
- **对比学习训练**（§C.2）：构造 3 类负样本 ——
  - 视频 + **异步音频**（async-audio）：时序错配；
  - 视频 + **增强音频**（aug-audio，时间反转/打乱）：spatial 内容相同但 temporal 错；
  - **增强视频** + 音频：temporal 相同但 spatial 错。

  这种系统化的负样本设计让 ST-Prior 既学到 spatial discrimination 又学到 temporal discrimination。

#### 3.1.3 三阶段训练（§3.3 + Tab. A2）

| Stage | 内容 | trainable params | LR |
|---|---|---|---|
| **Stage 1: Audio Pretraining** | 用视频分支权重初始化音频分支，在 0.8M（780K）audio-text 对上训 55 epochs | **1.11B** | 1e-4 |
| **Stage 2: ST-Prior Training** | 在 0.6M（610K）video-audio-text 三元组上训 1 epoch，对比学习 | **29.3M**（仅 ST-Prior estimator） | 1e-5 |
| **Stage 3: JAVG Training** | 冻结两分支 self-attn 与 ST-Prior estimator，仅训 ST-CrossAttn 与 BiCA，2 epochs | **923.8M** | 1e-4 |

#### 3.1.4 视频/音频 VAE

- **视频 encoder/decoder**：直接复用 **OpenSora-1.2**（Zheng et al., 2024）的 STDiT3 + 3D VAE，**保持冻结**。
- **音频 encoder/decoder**：直接复用 **AudioLDM2**（Liu et al., 2024b）的 mel-spectrogram VAE，**保持冻结**。
- 因此 JavisDiT 真正"训练"的只是中间的 DiT backbone + ST-Prior estimator + cross-attn 模块。

#### 3.1.5 JavisBench：新基准（§4）

JavisDiT 论文同时提出 **JavisBench**——开源 JAVG 浪潮中**第一个面向真实场景多事件复杂度的 benchmark**，被后续工作（如 UniVerse-1 的 Verse-Bench、daVinci 的评测）作为参考起点。

- **规模**：10,140 个高质量 text-captioned sounding video（mini 版 1,000 个）；
- **数据来源**：(1) 现有数据集（Landscape、AIST++、FAVDBench）测试集；(2) 2024-06 ~ 2024-12 上传到 YouTube 的视频（防止数据泄漏）；
- **5 维分类法**（§4.1）：
  - **Event Scenario**（事件场景）：自然 28% / 工业 13% / 居家 35% / 城市 20% / 虚拟 4%；
  - **Visual Style**：Camera 75% / 2D 11% / 3D 14%；
  - **Sound Type**：Ambient 32% / Biological 31% / Speech 14% / Musical 13% / Mechanical 10%；
  - **Spatial Composition**：Single 75% / Multiple 10% / Off-screen 15%；
  - **Temporal Composition**：Single 28% / Sequential 15% / **Simultaneous 57%**（强调多事件并发的真实复杂度）。
- **关键点**：**75% 样本含多事件**（multiple sounding events），57% 含同时发生事件——比 AIST++（仅舞蹈）/ Landscape（仅自然）/ TAVGBench（test 未释出）的 1-3 个 scenario 类丰富得多。

#### 3.1.6 JavisScore：新评测度量（§4.2）

JavisDiT 还提出了一个新的 spatio-temporal 同步度量：

- **现有指标 AV-Align（Yariv et al., 2024）的局限**：依赖视频光流估计 + 音频 onset 检测，复杂多事件场景下失效。
- **JavisScore 实现**：
  - 用 2 秒滑窗 + 1.5 秒 overlap 把 video-audio pair 切成多个 clip；
  - 用 **ImageBind** 计算每个 clip 的 audio-visual sync score；
  - 每个窗口内计算所有帧 vs 该段 audio 的 ImageBind 相似度，取**最低的 40% 帧**平均（最差帧反映同步缺陷）；
  - 最终 score 为所有窗口的平均。
- **验证**：作者构造一个含 3,000 样本的人工标注 sync 数据集，JavisScore 准确率最差也有 ~74%，**显著超过 AV-Align 的 52.5%**（§D.4）。

#### 3.1.7 主要实验结果（§5.2）

JavisBench 主表（4 秒 240P/24fps，audio 16 kHz，Tab. 1，对比对象包括 T2A+A2V / T2V+V2A / T2AV 三类）：

| Method | FVD↓ | FAD↓ | CLIP↑ | CLAP↑ | AV-IB↑ | AVHScore↑ | **JavisScore↑** |
|---|---|---|---|---|---|---|---|
| MM-Diffusion (CVPR'23, T2AV) | 2311.9 | 27.5 | 0.181 | 0.079 | 0.119 | 0.109 | 0.070 |
| **UniVerse-1** (2025-09, T2AV) | **194.2** | 8.7 | **0.309** | 0.245 | 0.104 | 0.098 | 0.077 |
| FoleyCrafter (T2V+V2A 级联) | – | 9.1 | – | 0.383 | 0.193 | 0.186 | 0.151 |
| **JavisDiT (Ours)** | 204.1 | **7.2** | 0.302 | **0.391** | **0.197** | 0.179 | **0.154** |

- **音频质量 (FAD 7.2) 与同步 (JavisScore 0.154) 第一**；
- **视频质量 (FVD 204.1)** 略输 UniVerse-1 (194.2)，论文坦诚归因于**骨干差距**：JavisDiT 用 OpenSora-1.2，而 UniVerse-1 用更强的 Wan2.1（§5.2、§5.4）；
- 在传统 closed-set benchmark Landscape / AIST++ 上也都达到 SOTA（FVD 94.2 / FAD 9.6，Tab. 2）。

**人评结果**（§5.4，3 名评估者 × 100 prompt vs UniVerse-1，Fig. 8）：

| 维度 | JavisDiT Win | Tie | Lose |
|---|---|---|---|
| Video Quality | 24.7% | 20.0% | **55.3%** |
| Audio Quality | **55.3%** | 26.7% | 18.0% |
| **A-V Alignment** | **38.6%** | **56.0%** | 5.4% |

视频质量输于 UniVerse-1（骨干差距），但**音频质量与对齐大幅领先**，Tie+Win 在 A-V Alignment 上达 94.6%。

#### 3.1.8 推理性能（Tab. A1）

240P / 4 秒视频 / 30 sampling steps / 单 H100：

| 阶段 | Video Branch | Audio Branch | ST-Prior | Modulation | AV-Interaction | **Overall** |
|---|---|---|---|---|---|---|
| 时间 | 13 s | 2 s | 13 s | – | 2 s | **30 s** |

- ST-Prior estimator 占用了相当比例（13s ≈ 视频分支同等开销）的推理时间——这是 JavisDiT 引入显式 prior 估计的代价；
- 论文承认（§A.5 Limitation）：**生成 720P / 2 秒 sounding video 需 6 分钟**，效率仍是后续大幅落后于 LTX-2 / daVinci 的关键短板。

#### 3.1.9 局限（论文 §A.5）

1. **训练数据规模有限**：0.6M 三元组 + 0.8M 音频文本对，远小于 OpenSora 的 60M；
2. **效率瓶颈**：240P / 4s 需 30 s，720P / 2s 需 6 分钟，未做蒸馏与高效推理优化；
3. **分辨率 / 时长有限**：主要在 240P / 4s 上评测，10s 也支持但更高分辨率没系统验证；
4. **视频骨干弱于 Wan2.1 / Wan2.2**：论文明确说 OpenSora-1.2 是当前生成质量天花板的来源（§5.2 末）。

#### 3.1.10 与本目录其它工作的关系

- **被 Ovi / UniVerse-1 引用为 JAVG baseline**：Ovi pairwise win rate（§5.4 Figure 4）相对 JavisDiT 大幅领先（基于 Verse-Bench）。
- **JavisDiT 反过来在 JavisBench 上对比 UniVerse-1**：上表显示音频质量与同步上 JavisDiT 反胜——两个工作的相对排序在不同 benchmark 上**反过来**，这本身就说明 JAVG 评测的脆弱性。
- **影响后续工作**：
  - "spatial query / temporal query" + 对比学习的 prior estimator 思路启发了 LTX-2 的 thinking tokens（虽然实现很不同）；
  - JavisBench 的多事件 / Spatial Composition / Temporal Composition 分类法被后续 Verse-Bench、SeedVideoBench 借鉴；
  - JavisScore（基于 ImageBind 滑窗）成为 sync 评测的备选方案之一。

---

### 3.2 UniVerse-1（StepFun, 2025-09）— Stitching of Experts

**论文**：Wang et al., "UniVerse-1: Unified Audio-Video Generation via Stitching of Experts", arXiv:2509.06155（`UniVerse-1.pdf`）。
**代码**：`UniVerse-1-code-main/`（**仅推理代码，无训练循环**）。
**项目页**：https://dorniwang.github.io/UniVerse-1/

#### 核心 Insight

> 「Instead of the costly process of training a new model from scratch, we propose a novel and efficient **stitching of experts (SoE)** paradigm.」（§1, p.2）

JAVG 训练成本太高，与其从零训，不如把已有的**视频专家 (Wan2.1)** 与**音乐专家 (Ace-step)** 在 block 级深度融合，用轻量 connector 桥接。

#### 架构详解（基于 `fastvideo/models/wan/modeling_universe.py`）

- **两路骨干**：
  - 视频专家：**Wan2.1-1.3B** —— 3D VAE (t=4, h=w=8) + umT5 + DiT，30 层。
  - 音频专家：**Ace-step-3.5B** —— Music-DCAE (mel-spec → latent, t=f=8) + umT5 + lyric encoder + DiT，24 层。
- **层插值（Layer Interpolation）**：两专家深度不同，论文称在浅模型中按等间距插入新 block，权重用相邻层线性插值初始化。**代码中只暴露 `num_layers=40` 这一最终深度**（`modeling_universe.py:1575`），实际插值脚本未开源。
- **融合 block `UniVerseTransformerBlock`**（`modeling_universe.py:1259-1518`）：
  - 视频侧：Wan 风格 self-attn → text+mel cross-attn → FFN。
  - 音频侧：线性注意力 (`CustomLiteLAProcessor2_0`) → cross-attn (`CustomerAttnProcessor2_0`) → `GLUMBConv` FFN。
  - 跨模态注入：
    - **mel → video**：`mel_to_vid` MLP（`mel_dim → mel_dim+dim → dim`，`L1373-1377`），输入侧 `.detach()`（`L1443`，单向截断梯度避免视频损失污染音频专家）。
    - **video → mel**：`vid_to_mel` MLP（`L1378-1382`）+ `nn.AdaptiveAvgPool1d(1)` 帧级时空池化（`L1478-1481`），把每帧视频 token 压成单 token 后映射到 mel 维度。
  - **共享 LayerNorm**（`L1446`）：拼接后过同一个 `self.norm1` 联合归一化。
  - **逐帧 cross-attention**：把 video query 和 mel KV 都按 `num_frames` reshape，使每帧 video patch 只与对应时间窗内 mel tokens 交互（`WanAttnProcessor2_0_self`, `L313-349`）—— 这是确保 lip-sync 的关键设计。
- **参考首帧条件**（`modeling_universe.py:1774-1783`）：noisy video latents 的第一帧替换为 reference image 的 VAE latents，剩余帧保留原始噪声。

#### 训练侧贡献

- **Online Annotation Pipeline**（§3.3）：独立 server 进程并发训练，动态从原视频抽片段 → Whisper ASR → Qwen2.5-Omni 生成三段对齐文本（视频字幕 / 环境音字幕 / 语音内容）→ 即时 encode latents 喂入训练 loop。**仓库未提供此 pipeline**（grep 全仓库无 `whisper / qwen2 / annotat / caption`）。
- **Independent Noise Sampling Strategy (INSS)**：PyTorch 默认 PRNG (LCG) 顺序采样 `ε_v` 和 `ε_a` 会产生确定性结构关联 `ε_a = f(ε_v)`，模型把它学成 shortcut；推理时改变分辨率/时长会破坏关联导致音频崩塌。解决：每个模态独立 seed 的 `torch.Generator`。**仅训练侧修复，开源推理代码仍共用一个 generator**（`pipeline_universe.py:192, 216`）。
- **语义相似度损失 SSL**：第 12 层取音频隐状态，分别用 MLP 对齐 MERT（音乐表示）与 mHuBERT（语音表示）的特征（负余弦相似度）。**Projector 结构存在**（`modeling_universe.py:1700-1716`）**但 forward 中未调用**。
- **LQLS (Low Quality data Loss Strategy)**：VGGSound/AudioSet 视觉质量差，仅在 `t > 800` 高噪声步训练视频 FM loss，防止过拟合低频伪影。**代码未开源**。

#### 数据与评测

- **7,685 小时**自建数据：1,187 h 语音 + 3,074 h 通用音视频 + 3,422 h VGGSound/AudioSet。
- 提出 **Verse-Bench**：600 image-text prompt 对，分 Set1 (205) / Set2 (295) / Set3-Ted (100)。指标涵盖 MS (RAFT 光流)、AS (MANIQA+aesthetic-predictor-v2-5+MUSIQ)、ID (DINOV3)、FD/KL (PANNs/PaSST)、LAION-CLAP、IS、AudioBox-Aesthetics、WER、SyncNet LSE-C、Synchformer AV-A。

#### 论文 vs 仓库实现对照

| 论文机制 | 仓库是否实现 |
|---|---|
| SoE 融合 block | ✅ |
| mel_to_vid / vid_to_mel MLP | ✅ |
| 逐帧 cross-attention | ✅ |
| 共享 LayerNorm | ✅ |
| 首帧参考替换 | ✅ |
| 25 fps / 25.6 kHz / HiFi-GAN / Music-DCAE | ✅ |
| 移除 speaker encoder | ✅（结构在但 forward 未调用） |
| 层插值初始化 | ❌（仅暴露超参） |
| Online 标注流水线 | ❌ |
| INSS | ❌（推理共用 generator） |
| MERT/mHuBERT SSL 损失 | ⚠️ 仅 projector 结构 |
| LQLS (t>800 mask) | ❌ |
| 完整 Verse-Bench | ⚠️ 仓库仅含 2 个示例 prompt |

> **结论**：本仓库等同于 SoE 模型的 inference-only release，训练循环、动态数据流、INSS、LQLS、层插值初始化均未随此发布。

#### Ovi 对 UniVerse-1 的批评（来自 OVI.pdf §2.4）

> "UniVerse-1 is constrained by its reliance on a pretrained **music-generation** model instead of training a foundational audio model, as well as the misalignment between architectures and the consequent need for block insertion, projections, and an auxiliary semantic-alignment loss to prevent degradation when fusing with video."

切中要害：SoE 代价是引入对齐模块、辅助损失和大量工程黏合，且音频专家是音乐模型，限制了 SFX/foley/speech 多样性。

---

### 3.3 Ovi（Character.AI, 2025-09）— Twin Backbone + Blockwise 双向 Cross-Attention

**论文**：Low, Wang, Katyal, "OVI: Twin Backbone Cross-Modal Fusion for Audio-Video Generation", arXiv:2510.01284（`OVI.pdf`）。
**代码**：`Ovi-main/`，**仅推理 + Gradio demo**（无训练脚本）。
**项目页**：https://aaxwaz.github.io/Ovi

#### 核心 Insight

针对 UniVerse-1 的两大痛点（音频专家是音乐模型；架构不对称需 block 插入 + 辅助损失）：

> 「We initialize an audio tower with **an architecture identical to that of a strong pretrained video model**. Trained from scratch on hundreds of thousands of hours of raw audio, the audio tower learns to generate realistic sound effects, as well as speech.」（Abstract）

**让音频塔与视频塔结构完全对称，从零训练**，通过 blockwise bidirectional cross-attention 融合。消除架构不匹配，让音频塔成为同时支持 TTS + foley + SFX 的通用基础模型。

#### 架构详解（代码 `Ovi-main/ovi/`）

- **对称 5B+5B Twin DiT**，每个塔基于 **Wan2.2 5B**（视频塔从 Wan2.2 初始化，音频塔架构相同但从零训）。`FusionModel.__init__` 显式断言层数一致（`fusion.py:29`）。
- **超参（`ovi/configs/model/dit/{video,audio}.json`，与论文 Table 1 一致）**：

  | 参数 | 值 |
  |---|---|
  | hidden dim | 3072 |
  | FFN dim | 14336 |
  | num heads / head dim | 24 / 128 |
  | num layers | 30 |
  | text_len | 512 |
  | Video patch_size | (1, 2, 2) |
  | Audio patch_size | (1,) |
  | Audio RoPE 缩放 | **0.19676 ≈ 31/157** |

- **Audio VAE = MMAudio 1D-VAE (16 kHz) + BigVGAN**（`model_loading_utils.py:20-33`）：
  - `VAE_16k`: data_dim=80（mel bins）、embed_dim=20、hidden_dim=384（`mmaudio/ext/autoencoder/vae.py:348`）；
  - 流程：waveform → STFT/Mel (16 kHz, n_fft=1024) → 1D-VAE encode → FM denoise → 1D-VAE decode → BigVGAN → waveform。
- **Blockwise 双向 Cross-Modal Attention**（`fusion.py:40-240`）
  - 每个 block 在原 `cross_attn`（text→modality）基础上注入 4 个新模块：`k_fusion`、`v_fusion`、`pre_attn_norm_fusion (LN)`、`norm_k_fusion (RMSNorm)`。
  - 关键：**Q 不重新投影**，复用原 cross-attn Query（来自本模态文本 cross-attn）；K/V 通过新投影从另一模态序列得到。
  - 单层流程（`single_fusion_cross_attention_forward`, `fusion.py:72-130`）：先做正常 text-to-本模态 cross-attn → 对方模态过 LN+RoPE → 第二次 `flash_attention(q, k_target, v_target)` → 两次结果相加。
  - 双向调度（`single_fusion_block_forward`, `fusion.py:161-240`）：audio self-attn → video self-attn → audio cross-attn (target=视频中间态) → video cross-attn (target=`og_audio`，视频更新前的音频状态)，保证对称性。
  - **软初始化**：`FusionModel.init_weights` 中 `mod.weight.div_(10.0)`（`fusion.py:316-319`）—— 跨模态 KV 投影权重缩小 10×，让 Stage 2 微调从近似"不融合"平滑启动。
- **Scaled RoPE 对齐时间轴**：视频 latent 长度 31，音频 latent 长度 157 (5 s × 16 kHz / 512 ≈ 157)。`freq_scale = 31/157 ≈ 0.197`（代码精确值 **0.19676**，`audio.json:16`、`model.py:679`），应用于音频分支 RoPE 频率，使音频时序"压缩"到与视频对齐。论文 Figure 2 给出缩放前后 RoPE affinity 矩阵对比。
- **统一 T5 提示**：单一 prompt 同时给两个分支（`ovi/ovi_fusion_engine.py:199-248`）：
  ```text
  视频描述... <S>spoken content<E> ... <AUDCAP>audio description<ENDAUDCAP>
  ```
  - 共享 T5 编码：`text_embeddings = self.text_model([prompt, neg_v, neg_a])`，正向 prompt 同一份；`text_embeddings_audio_pos = text_embeddings_video_pos = text_embeddings[0]`。
  - 论文 Table 3 消融：相比"CLAP+T5 分开编码"，统一 T5 prompt 显著改进 FD/IS/CLAP（FD_PANNs 20.78→18.03, IS 8.34→11.20, CLAP 0.190→0.224）。

#### 训练策略（论文 §4.2）

1. **音频塔预训练 50k 步**，batch 2880，LR 1e-4，变长 12 s 音频纯 audio FM 训练。
2. **音频塔微调 5.04 s** + **联合融合 40k 步**，batch 768，LR 5e-5；**冻结所有 FFN**，仅训练 self-attn / cross-attn / 新加入融合 KV 投影。可训练 5.7B / 11B。
3. **Loss**：`L_total = 0.85·L_FM^v + 0.15·L_FM^a`，配对采样、共享时间步 t。

#### 推理

- UniPC sampler，50 步，shift=5.0；
- 视频/音频独立 CFG：`audio_guidance_scale=3.0, video_guidance_scale=4.0`；
- **SLG (Skip-Layer Guidance)**：负向前向跳过第 11 层（`fusion.py:290-291`），Wan2.2 风格稳定性技巧。

#### 局限（论文 §6 自陈）

- 输出限定 5 s @ 720×720 @ 24 fps；
- 5B+5B 密集 blockwise fusion + CFG 双倍前向，**单步代价大**（LTX-2 论文 p.10 明确吐槽）；
- 1D-VAE @ 16 kHz 单通道限制带宽，高保真音乐 / 空间声场 / 微妙音色被压扁。

---

### 3.4 LTX-2（Lightricks, 2026-01）— 非对称双流 + Cross-modality AdaLN + Modality-CFG

**论文**：HaCohen et al., "LTX-2: Efficient Joint Audio-Visual Foundation Model", arXiv:2601.03233（`LTX2.pdf`）。
**代码**：`LTX-2-main/`，**完整 monorepo**（`ltx-core/`、`ltx-pipelines/`、`ltx-trainer/`），**含完整训练 + LoRA 微调代码**（与前两个工作显著不同）。
**仓库**：https://github.com/Lightricks/LTX-2

#### 核心 Insight：四条设计原则

1. **Decoupled Latent Representations**：视频/音频用各自专属 VAE（视频 3D 时空 causal VAE，音频 1D 时序 causal VAE），不统一 latent space。
2. **Asymmetric Dual Stream**：**14B 视频 + 5B 音频**，按"信息密度"分配参数。
3. **Cross-modal Attention with 1D Temporal RoPE**：跨模态 attention 只对齐时间轴。
4. **Deep Multilingual Grounding**：用 **Gemma3-12B** + multi-layer feature extractor + thinking tokens（论文最独特的贡献）。

#### 架构详解（代码 `LTX-2-main/`）

- **`LTXModel`**（`ltx-core/src/ltx_core/model/transformer/model.py:31`）：
  - `LTXModelType` 枚举（`model.py:19-28`）支持 `AudioVideo / VideoOnly / AudioOnly`；
  - 视频/音频流参数完全独立配置（每个超参都有 `audio_*` 副本，`model.py:41-66`）；
  - 视频 `_init_video`（`L126-148`）：PixArt-α 风格 AdaLN-Single (`adaln_single`、`scale_shift_table`、`patchify_proj`、`proj_out`)；音频对称地有 `audio_*` 版本（`L150-176`）；
  - 共用 **48 层** `BasicAVTransformerBlock`，每层并行处理两路 hidden states。
- **`BasicAVTransformerBlock`**（`transformer.py:24-356`）每层 4 个操作（视频/音频各一套）：
  1. Self-Attention（同模态内）
  2. Text Cross-Attention（文本→本模态）
  3. **Audio-Visual Cross-Attention**（双向）
  4. FFN
- **跨模态 attention 细节**：
  - `audio_to_video_attn`（Q=video, KV=audio）与 `video_to_audio_attn`（Q=audio, KV=video）独立构造（`transformer.py:89-110`）；
  - 每个方向有两个 5 维 scale-shift-gate 表（`scale_shift_table_a2v_ca_audio`, `scale_shift_table_a2v_ca_video`，`L112-113`）；
  - **1D 时间 RoPE**：跨模态时仅用 `positions[:, 0:1, :]`（即时间轴），不传空间分量（`transformer_args.py:251-258`）；
  - **Cross-modality AdaLN**（论文关键贡献）：每条 cross-attention 的 scale/shift 参数来自**对方模态的 diffusion timestep**，使两流即使在不同时间步/分辨率下也能相互调制（`model.py:178-201` 构造 `av_ca_video_scale_shift_adaln_single` 等）。
- **Audio VAE**（`ltx-core/src/ltx_core/model/audio_vae/audio_vae.py`）：
  - 输入是 **mel-spectrogram**（不是 raw waveform），`AudioProcessor` 通过 `torchaudio.transforms.MelSpectrogram` 计算（`sample_rate=16000, n_fft=1024, hop=160, n_mels=64`，`ops.py:8-55`）；
  - **causal 卷积**：所有 conv 通过 `make_conv2d` 构造，时间轴单向 padding（`audio_vae.py:121, 299`）；
  - **stereo 双通道**：encoder `in_channels=2`、decoder `out_ch=2`（`model_configurator.py:144-182`）；
  - 每个 latent token ≈ 1/25 秒 × 128 维。
- **Vocoder**：基于 HiFi-GAN V1 修改，输入 16 kHz 两通道 mel-spec，输出 **24 kHz stereo waveform**（§3.3.1）；为容纳 stereo 把 channel 翻倍。
- **文本处理 Pipeline** —— Gemma3-12B（冻结）+ Multi-Layer Feature Extractor + Text Connector：
  - **多层特征提取**：从所有 decoder 层各取一份隐状态 `[B, T, D, L]`，做 mean-centered scaling → flatten `[B, T, D×L]` → 投影到 D（§3.2.1）；
  - **Thinking Tokens**：在 padded 位置插入可学习 token，让 connector 做 bidirectional self-attention 重新混合上下文（§3.2.2）；
  - 视频/音频各一份独立 text connector。

#### Modality-Aware CFG (Bimodal CFG)（论文 §4.1）

```
M̂(x, t, m) = M(x, t, m)
            + s_t · (M(x, t, m) - M(x, ∅, m))     # text guidance
            + s_m · (M(x, t, m) - M(x, t, ∅))     # cross-modal guidance
```

- 视频流：`s_t = 3, s_m = 3`
- 音频流：`s_t = 7, s_m = 3`

实测：**增大 s_m 显著改善 temporal sync 与跨模态语义一致性**（论文 Figure 5）。

#### Multi-scale Multi-tile Inference（高效 1080p，§4.2）

1. **Base Generation @ 0.5 MP**：先在低分辨率生成主结构 + 全局 sync；
2. **Latent Upscaler**：把视频 latent 空间上采样；
3. **Tiled Refinement**：upscaled latent 按时空 tile 切块，逐 tile 用同一基础模型 refine 到 1080p；最后 latent 空间 blend tiles。

#### 性能声明

- **内部对比**：人评显著超 Ovi，**接近 Veo 3 / Sora 2**（§6.1）。
- **视频纯任务**：Artificial Analysis（2025-11-06）T2V 第 4、I2V 第 3，超 Sora 2 Pro 与 Wan 2.2-14B。
- **效率惊人**：LTX-2 (19B Audio+Video) **单 step 1.22 s @ H100**，Wan 2.2-14B (Video only) **22.30 s** —— **18× 加速**（Table 1，121 帧 720p，Euler 1 step，CFG=1）。
- 最长支持 **20 s** stereo 同步生成，长于 Veo 3 (12s)、Sora 2 (16s)、Ovi (10s)、Wan 2.5 (10s)（§6.3）。

#### LTX-2 对前作的批评

- 对 V2A/A2V：「sequential pipelines suffer from an inherent 'modality-first' bottleneck.」（§2.1）
- 对 Ovi：「duplicate and combine existing T2V and T2A backbones... high computational overhead and limited cross-modal synergy.」（§2.1）
- 对 LLM-only decoder text encoder：「causal attention limits global contextual awareness」（§2.2、§3.2），LTX-2 用 thinking tokens + bidirectional connector 补救。

#### 局限（§7）

多语言不均；多人对话可能错配说话人；>20 s 会出现 temporal drift；无显式 reasoning，narrative 需依赖外部 LLM。

---

### 3.5 daVinci-MagiHuman（SII-GAIR & Sand.ai, 2026-03）— 单流 Transformer + Latent SR

**论文**：Chern et al.（项目领导 Yue Cao, Pengfei Liu），"Speed by Simplicity: A Single-Stream Architecture for Fast Audio-Video Generative Foundation Model", arXiv:2603.21986（`daVinci-MagiHuman.pdf`）。
**代码**：`daVinci-MagiHuman-main/`，含**完整 inference pipeline**（`inference/model/dit/dit_module.py` 等），无训练代码。

#### 核心 Insight（反潮流）

> 「Recent open-source video generation models commonly adopt **dual-stream** architectures... In audio-video generation, this trend becomes even stronger... Many models adopt separate pathways for video and audio, dedicated fusion blocks, or modality-specific alignment modules. While such designs can be useful, they also make the overall architecture substantially more complex. ...we adopt a **single-stream Transformer architecture**.」（§2）

放弃所有人都在做的 multi-stream，回到**单流 self-attention**：视频/音频/文本 tokens 拼成同一条序列，整个 backbone 只有自注意力。理由：multi-stream 引入不规则计算图，难以与训练/推理基础设施一起优化。

#### 架构详解（代码 `dit_module.py`）

- **15B 参数、40 层 Single-Stream DiT**，所有 token 在一条序列里被同一 self-attention 处理。
- **Sandwich Layout**（论文 §2 + `config.py:70`）：
  ```python
  mm_layers: list[int] = [0, 1, 2, 3, 36, 37, 38, 39]
  ```
  前 4 层 + 后 4 层为 **modality-specific**，中间 32 层为 **shared**。实现：
  - 当 `layer_idx in mm_layers`，`num_modality=3`，使用 `NativeMoELinear`（3 套独立权重，按模态切分）+ `MultiModalityRMSNorm`（3 套独立 weight）；
  - 否则 `num_modality=1`，全模态共享参数。
- **Modality-Specific Projections**（`Adapter`, `dit_module.py:714-738`）：输入三路独立线性投影（`video_embedder` 192→5120, `text_embedder` 3584→5120, `audio_embedder` 64→5120），按 mask 投到统一 hidden_size；输出只对 video/audio 还原（`final_norm_video / linear_video / norm_audio / linear_audio`）。
- **Token 序列拼接**（`data_proxy.py:162-168`）：**video → audio → text** 顺序，沿 token 维 concat，三路 channel padding 到同一宽度。
- **Per-Head Gating**（`dit_module.py:580-648`）：每个 attention head 一个可学习标量 gate，attention 输出 × `sigmoid(g)`。沿用 Qwen3-style gated attention（Qiu et al., 2025）：
  ```python
  q, k, v, g = torch.split(qkv, [q_size, kv_size, kv_size, gating_size], dim=1)
  self_attn_out = self_attn_out * torch.sigmoid(g)
  ```
- **Timestep-Free Denoising**：`DiTModel.forward` 签名**不接受 t**！模型从 noisy latent 自身推断"噪声水平"（引 Sun et al., 2025; Tang et al., 2025）。
- **Unified Conditioning Without Extra Modules**：所有信号（reference image, text, denoising tokens）都在同一序列被 self-attention 处理。

#### 高效推理技术（§2 Efficient Inference）

- **Latent-Space Super-Resolution**：
  - 两阶段：base 模型生成低分辨率（256p）video+audio latent；SR 模型同架构 + 仅 5 步去噪 refine 到高分辨率；
  - SR 在 latent 空间做（不需要 VAE decode-encode 往返），通过 trilinear interpolation 上采样视频 latent + 注入额外噪声后 refine；
  - **音频 latent 在 SR 阶段不被更新但仍作为条件输入**，保持 lip-sync；
  - 1080p SR 启用 **local attention**（通过 `MagiAttention.flex_flash_attn`）控制成本。
- **Turbo VAE Decoder**：Wan2.2 VAE encoder 编码 + 蒸馏轻量化 Turbo VAE decoder（Zou et al., 2026, AAAI）。
- **MagiCompiler 全图编译**：自研 PyTorch full-graph compiler，跨层融合算子 + 合并分布式通信，约 **1.2× H100 加速**。代码：`TransformerBlock` 上的 `@magi_compile` 装饰器（`dit_module.py:827-857`）。
- **Distillation**：**DMD-2**（Yin et al., 2024），**distilled 模型只需 8 步且无需 CFG**。

#### 性能（§3）

- **Latency**（H100, 5 s 视频）：

  | 分辨率 | Base | SR | Decode | **Total** |
  |---|---|---|---|---|
  | 256P | 1.6 s | — | 0.4 s | **2.0 s** |
  | 540P | 1.6 s | 5.1 s | 1.3 s | **8.0 s** |
  | 1080P | 1.6 s | 31.0 s | 5.8 s | **38.4 s** |

- **VerseBench / TalkVid-Bench**（vs Ovi 1.1, LTX 2.3）：

  | Model | Visual Quality↑ | Text Alignment↑ | Physical Consistency↑ | WER↓ |
  |---|---|---|---|---|
  | OVI 1.1 | 4.73 | 4.10 | 4.41 | **40.45%** |
  | LTX 2.3 | 4.76 | 4.12 | **4.56** | 19.23% |
  | **daVinci** | **4.80** | **4.18** | 4.52 | **14.60%** |

- **Pairwise human evaluation**（10 评分者 × 2000 对）：
  - vs Ovi 1.1：**80.0% win, 11.8% lose, 8.2% tie**
  - vs LTX 2.3：**60.9% win, 21.9% lose, 17.2% tie**

- **多语言**：中（普粤）、英、日、韩、德、法。

#### 备注与可信度

daVinci 与 LTX-2 的人评对比"不完全 apple-to-apple"：daVinci 强项是 **human-centric**（lip-sync、面部表演），LTX-2 强项更全面（foley、ambient、stereo）。论文的人评维度"overall A-V quality, sync, naturalness"对 human-centric 友好。daVinci 论文未单独评测 foley/SFX/stereo 这些 LTX-2 的强项。

#### 局限

仅 5 s；foley/SFX/spatial audio 缺乏 LTX-2 详细指标对照；单流 token 序列变长，attention 复杂度增加（被 256p + sandwich 部分缓解）。

---

### 3.6 Seedance 2.0（ByteDance Seed, 2026-04）— 产品级多模态多任务模型

**论文**：ByteDance Seed Team, "Seedance 2.0: Advancing Video Generation for World Complexity", arXiv:2604.14148（`seedance2.pdf`）。
**模型 ID**：`doubao-seedance-2-0-260128`，已上线豆包/即梦/火山引擎。**闭源**。
**前作**：Seedance 1.0（arXiv:2506.09113）/ Seedance 1.5 Pro（arXiv:2512.13507）。

#### 性质差异

Seedance 2.0 在本报告中扮演不同角色：

- **前 4 个**：学术论文，含 architecture / training / loss / ablation；至少部分开源。
- **Seedance 2.0**：产品技术报告，**几乎不披露架构细节**（"unified multimodal audio-video joint generation framework" 这种描述以外无 layer 数、cross-attn 公式、loss 细节），重点在**评测与产品能力**。

#### 论文中能确认的事实

- **统一多模态**：4 种输入模态（text / image / video / audio），4 种任务组合（reference / editing / continuation / extension）。
- **输入规模**：最多 3 video clip + 9 image + 3 audio clip 同时参考。
- **输出**：4–15 s、480p / 720p；**dual-channel binaural audio**。
- **能力声明**：
  - SeedVideoBench 2.0 全维度第一；
  - **Arena (LMArena) T2V Elo 1450, I2V Elo 1449，均第一**（截至 2026-04-08）；
  - 720p 输出击败 1080p 竞品，作者认为「motion dynamics / coherence 比分辨率更重要」。
- **多模态任务覆盖广度**（Table 25）：**支持 22 个多模态任务中的 20 个**（其他模型 9-13 个），独占创意特效参考与视频续写/延伸两大类共 7 个任务。
- **多方言能力**：四川话、东北话、粤语；中国传统戏曲；歌唱 / 说唱 / 乐器；多种小语种。

#### 与其他工作能比对的有限信息

- 自称统一架构（"unified, highly efficient, and large-scale architecture for multi-modal audio-video joint generation"，§1），从 Seedance 1.5 → 2.0 一直保持"统一架构"路线。
- baseline 列表给出 2026 Q1-Q2 商业模型快照：Kling 2.6 / 3.0 / O1 / 3 Omni、Sora 2 Pro、Veo 3.1、Wan 2.6、Vidu Q2 Pro。
- 评测指标（5 分制）：Motion Quality / Video Prompt Following / Aesthetics / Audio Quality / Audio-Visual Sync / Audio Prompt Following。
- **重要警告**：Seedance 用 SeedVideoBench 2.0，与前 4 项工作用的 VerseBench / TalkVid-Bench 是不同评测集，**不应直接对比绝对分数**。但能定性看出 Seedance 把"中文方言、戏曲、歌唱"等长尾审听维度纳入主线评测，这是其他工作未做的产品级关注点。

#### 局限（§2 末）

多人对话唇同步错位；复杂物理 deformation；高频视觉噪声；音频偶有失真；多 subject 一致性、文本还原、复杂编辑仍待优化。

---

---

## 4. 架构维度的横向对比

### 4.1 总览表

| 维度 | JavisDiT | UniVerse-1 | Ovi | LTX-2 | daVinci-MagiHuman | Seedance 2.0 |
|---|---|---|---|---|---|---|
| 发表时间 | 2025-03 / 2026-02 (ICLR'26) | 2025-09 | 2025-09 | 2026-01 | 2026-03 | 2026-04 |
| 主架构范式 | **对称 STDiT 双流 + ST-Prior** | **SoE 双专家缝合** | **对称 Twin DiT** | **非对称双流 DiT** | **单流 DiT** | 未公开（"统一架构"） |
| 视频骨干 | **OpenSora-1.2 STDiT3** 初始化 | Wan2.1-1.3B（外源专家） | Wan2.2 5B 初始化 | LTX-Video 14B 架构延伸 | 15B（self-built） | 未公开 |
| 音频骨干 | 视频骨干**权重复制**初始化（同结构） | Ace-step 3.5B（音乐专家） | 镜像 Wan2.2 5B（从零训） | 5B 1D-stream（从零训） | 与视频共享主干 | 未公开 |
| 总参数 | **3.14B**（28 层 STDiT3 双分支 + ST-Prior） | ~4.8B (1.3+3.5, SoE) | ~11B (5+5+1B fusion) | **19B (14+5)** | **15B**（单一） | 未公开 |
| 跨模态融合 | **HiST-Sypo Estimator** + **ST-CrossAttn**（spatial/temporal prior 分别注入 H×W 与 T 维）+ **MM-BiCrossAttn**（共享 attention matrix 双向） | block 内 mel↔vid MLP + frame-wise cross-attn + shared LN | blockwise **bidirectional** cross-attn（KV 投影注入） | blockwise **bidirectional** cross-attn + **cross-modality AdaLN** + 1D temporal RoPE | **无显式 cross-attn**，全走 self-attn（前后 4 层 modality-specific MoE，中间 32 层共享） | 未公开 |
| Diffusion 训练目标 | DDPM / Flow Matching | Flow Matching | Flow Matching | Rectified Flow / FM | (推测) FM | 未公开 |
| Timestep 注入 | STDiT3 风格 AdaLN | 标准 AdaLN（两流各自） | 标准 AdaLN（Wan-style） | PixArt-α 风格 AdaLN-Single + **跨模态 AdaLN**（来自对方 sigma） | **无显式 timestep embedding**，从 noisy latent 推断 | 未公开 |
| 视频 VAE | **OpenSora-1.2 3D VAE**（冻结） | 3D causal VAE (Wan2.1) | 3D VAE (Wan2.2-TI2V) | 3D spatiotemporal causal VAE（LTX-Video 延续） | Wan2.2 VAE encoder + **Turbo VAE decoder**（蒸馏） | 未公开 |
| 音频 VAE | **AudioLDM2 mel-VAE**（冻结，16 kHz mono） | Music-DCAE（mel-spec, t=f=8）| MMAudio 1D-VAE @ 16 kHz（mel-spec, embed_dim=20） | **自训** causal mel-VAE（16 kHz 输入, **stereo**, ~1/25 s/token, 128 dim） | 论文未细述（音频维度 64 dim） | 未公开 |
| Vocoder | AudioLDM2 自带（HiFi-GAN） | ADaMoSHiFiGANV1（HiFi-GAN 变体） | BigVGAN（mono 16 kHz） | **自训** HiFi-GAN（**24 kHz stereo**） | 未单独提及 | 未公开 |
| 文本编码 | **T5（粗语义）+ ImageBind text encoder（细 ST-prior）双路** | umT5 + 独立 lyric encoder | umt5-xxl 单 T5 | **Gemma3-12B** + 多层特征提取 + thinking tokens | 未明示（dim=3584） | 未公开 |
| 跨模态 RoPE / 时序对齐 | 无显式跨模态 RoPE，但 **Spatial Prior × H×W 维**、**Temporal Prior × T 维**做 cross-attn | （隐式于 frame-wise cross-attn） | **Scaled 1D temporal RoPE**（音频频率 × 31/157 ≈ 0.197） | **1D temporal RoPE only** for cross-modal Q/K | 标准 RoPE（self-attn 内部） | 未公开 |
| CFG | 标准 CFG | text + cross-modal | 双流独立 scale + SLG layer 11 | **Bimodal CFG**（独立 s_t, s_m） | distilled 后**不需要 CFG** | 未公开 |
| 高效推理 | 30 步 sampling（**240P/4s ≈ 30 s @ H100**, 720P/2s ≈ 6 min） | UniPC 35 步 | UniPC 50 步 + SLG | Multi-scale Multi-tile；19B 单 step **1.22 s** | **DMD-2 蒸馏 8 步** + Latent SR + Turbo VAE + MagiCompiler 全图编译 | "Seedance 2.0 Fast" |
| Reference Image | 通过 dynamic temporal masking 支持 i2v/v2a/a2v | 首帧替换 + VAE | 主线 T2AV | 支持 | 通过统一 token 序列接受 | 支持 |
| 最大输出长度 | 4 s（10 s 也验证） @ 24 fps | 5 s @ 25 fps | 5 s @ 24 fps | **20 s** @ 24 fps + stereo | 5 s | **4–15 s** |
| 最大分辨率 | **240P**（720P 验证可用但慢） | 480p | 720×720 | **1080p**（tiled） | **1080p**（38.4 s/clip） | 720p（默认） |
| 多语言 | （未强调，主要英文） | 中英 | 主要英文 | "multilingual" | 中（普粤）/英/日/韩/德/法 | 中（含方言/戏曲）+英 |

### 4.2 关键设计选择的根本分歧

#### 分歧 1：双流 vs 单流

**双流派（JavisDiT、UniVerse-1、Ovi、LTX-2）**：
- 视频与音频信息密度差异极大，分流可独立优化各自骨干；
- 利用现成强 T2V 模型作视频塔，避免从零训；
- cross-attention 提供清晰的"对齐控制点"，便于可视化（A↔V cross-attn maps，JavisDiT Fig. 7 给出了典型例子）。

**单流派（daVinci）**：
- 多流增加引擎复杂度（不规则计算图、定制 kernel）；
- 单流 self-attn 与现有 LLM/DiT 基础设施天然兼容（MagiCompiler 全图编译）；
- Sandwich Layout 保留模态边界处的特定处理，中间层共享；
- per-head gating + timestep-free 是 LLM 风格的简化，工程上更稳定。

> 这场争论目前没有定论。daVinci vs LTX-2 的 60.9% win 数据显示单流在 human-centric 上确实有效；但 LTX-2 在 foley/ambient/stereo 上有专门设计（双通道 mel-VAE + 24 kHz vocoder），daVinci 未给出对应指标。

#### 分歧 2：从零训 vs 缝合专家

| 流派 | 代表 | 优点 | 代价 |
|---|---|---|---|
| **Shared-Init**（视频权重复制到音频后联合训） | JavisDiT | 双分支结构完全一致；以小数据（0.6M 三元组）实现端到端训练 | 视频骨干天花板（OpenSora-1.2）较弱；多阶段训练复杂 |
| **SoE（Stitching of Experts）** | UniVerse-1 | 成本低、收敛快 | 音频专家是音乐模型，限制 SFX/foley 覆盖；架构不匹配引入大量胶水（layer 插值、connector、SSL 损失） |
| **Mixed**（视频 pretrain + 音频从零） | Ovi | 保留视频强先验，音频成为统一基础 | 5B+5B 单步成本仍大 |
| **Built-from-Scratch** | LTX-2、daVinci | 完全可控架构（非对称分配、单流） | 高训练成本 |

#### 分歧 3：跨模态对齐机制

| 工作 | 时序对齐机制 | 空间对齐机制 |
|---|---|---|
| **JavisDiT** | **Temporal Prior**（32 个 learnable token）通过 ST-CrossAttn 沿 T 维 cross-attention | **Spatial Prior**（32 个 learnable token）沿 H×W (视频) / M (音频频率) 维 cross-attention；外加 **MM-BiCrossAttn** 共享 attention matrix 双向传播 |
| UniVerse-1 | **逐帧 cross-attention**（按 num_frames reshape，每帧 video patch 只看对应音频段） | （隐式于逐帧 cross-attn；frame avg-pool） |
| Ovi | **Scaled RoPE**：audio RoPE freq × (31/157) 把 5× 长的 audio 时序压到 video 一致 | （无显式 spatial 对齐；依赖 cross-attn 学习） |
| LTX-2 | **1D temporal RoPE** + **cross-modality AdaLN**（用对方模态 timestep 调制当前模态 scale/shift） | （无显式 spatial 对齐；3D RoPE 仅在视频 self-attn 内） |
| daVinci | **隐式**：所有 tokens 同一 self-attn 序列，无显式时序对齐 | 隐式 |

**Insight**：JavisDiT 是唯一**显式建模"spatial × temporal 双轴对齐"**的工作——其它工作都假设时序对齐（lip sync、动作-声音同步）足够，但 JavisDiT 论证空间对齐（声源定位、音频频率与视觉对象的对应）同样重要。从 Fig. 7 可视化看，spatial prior 确实学到了"会发声的对象"（如气泡，而非旁边的潜水员）。

LTX-2 的 cross-modality AdaLN 相当独特：让每个流的归一化层根据**对方**的扩散时间步来调节，这意味着即使两个流在不同去噪步态（甚至不同分辨率/sampling shift），调制也能保持耦合。

#### 分歧 4：文本编码 —— T5 / LLM / 多层提取

| 工作 | 文本编码器 |
|---|---|
| **JavisDiT** | T5（粗粒度语义）+ **ImageBind text encoder**（细粒度 ST-Prior 估计）双路 |
| UniVerse-1 | umT5 + 独立 lyric encoder |
| Ovi | umt5-xxl 单编码器（统一 prompt） |
| LTX-2 | **Gemma3-12B**（decoder-only LLM）+ 多层特征 + thinking tokens + bidirectional connector |
| daVinci | 未明示（embedder dim=3584，疑为某 LLM hidden） |

**JavisDiT 的双路文本编码**值得单独注意：T5 提供 coarse semantic prior（"什么事件"），ImageBind 因其本身是 audio-video-text 联合训练的 multimodal encoder，自然能把文本"投射"到视听共享空间，作为 ST-Prior estimator 的输入更合适——这是利用 ImageBind 类 multimodal encoder 做条件生成的典型用法。

LTX-2 论点：复杂条件生成需超越 T5 等 encoder-only 模型，但 decoder-only LLM 的 causal mask 限制全局上下文，因此需 multi-layer feature 提取 + bidirectional refinement + thinking tokens 补救。这是该论文最显著的"text understanding"贡献。

#### 分歧 5：Audio 侧 stereo & 高采样率

- **LTX-2**：明确 **stereo** 双通道 mel-spec + **24 kHz** 输出。
- **Seedance 2.0**：**binaural / dual-channel** 输出。
- **JavisDiT**：单通道 16 kHz（继承 AudioLDM2 mel-VAE）。
- **UniVerse-1**：单通道 16 kHz。
- **Ovi**：单通道 16 kHz（MMAudio VAE 限制）。
- **daVinci**：未明示，音频 channel=64 < LTX-2 的 128，疑为单通道。

> 这是 Ovi §6 自陈的明确局限。LTX-2 与 Seedance 都在主动解决。

---

## 5. 训练范式与数据处理对比

| 维度 | JavisDiT | UniVerse-1 | Ovi | LTX-2 | daVinci | Seedance 2.0 |
|---|---|---|---|---|---|---|
| 训练数据量 | **0.78M** audio-text + **0.61M** v-a-text triplet（1.39M 条目级别） | **7,685 h** (1187 语音 + 3074 通用 + 3422 VGGSound/AS) | "millions of videos"，数百万小时音频 | "LTX-Video 子集"（小时数未给）+ 自训 video captioner | 未给具体小时数 | 未公开 |
| 数据过滤 | YouTube 时间窗（2024-06~12）防泄漏 + Qwen2-Audio/VL 标签 | DOVER aesthetic > 0.6, 1080p+, bitrate/res > 600, 5s+, Whisper 语音, RetinaFace + SyncNet > 2.0 | RAFT 光流, aesthetic predictor, 多/无人脸均衡, SyncNet (\|offset\|≤3, conf>1.5, vol>-60 dB) | LTX 数据 pipeline + 自训 captioner（同时描述视音轨）| 未细述 | 未公开 |
| Caption 生成 | Qwen2-Audio + Qwen2-VL（offline） | **Online**（Qwen2.5-Omni + Whisper，训练时实时） | Offline + MLLM，含 `<S><E><AUDCAP>` tag | 自训 captioning system（全 soundscape + 多语言 dialogue + accent ID） | 未细述 | 未公开 |
| 训练阶段 | **3 stage**：(1) Audio Pretraining 1.11B params @ 55 epochs → (2) ST-Prior Training 29.3M params @ 1 epoch (对比学习) → (3) JAVG 923.8M params @ 2 epochs | 单阶段微调（基于已 pretrain 的两个专家） | **2 stage**：(1) audio tower from scratch (12s 长音频, 50k 步) → (2) audio fine-tune (5s 短) → (3) joint fusion (freeze FFN, 40k 步) | progressive joint training | 未细述 | 未公开 |
| Loss 设计 | DDPM/FM + **对比学习损失**（ST-Prior 训练用 3 类负样本） | FM (video+audio) + **SSL** (MERT + mHuBERT cosine) + **LQLS** (低质量数据 t>800 屏蔽 video FM) | weighted FM: 0.85·L_FM^v + 0.15·L_FM^a | 标准 FM（双流） | FM | 未公开 |
| 噪声策略 | 独立采样 | **INSS**（独立 PRNG） | shared timestep, independent noise | 双流共享 timestep schedule（单 ODE solver） | 未明示 | 未公开 |
| 训练参数量 | Stage 1: 1.11B, Stage 2: 29.3M, Stage 3: 923.8M | 全量 ~4.8B | 5.7B / 11B（冻结 FFN） | 全 19B 联合训练 | 全 15B | 未公开 |
| 训练代码开源 | ✅ GitHub `JavisVerse/JavisDiT`（外部仓库） | ❌ 仅推理 | ❌ 仅推理 | ✅ 完整 trainer（`ltx-trainer/`，含 LoRA/IC-LoRA/全参） | ❌ 仅推理 | ❌ 闭源 |

#### 关键 Insight：数据 alignment 的三种思路

- **离线 + strict filter（Ovi、LTX-2）**：数据准备时严格过滤未对齐样本（SyncNet 阈值），caption 离线高质量生成。优点：训练 loop 简单；缺点：丢弃大量数据，caption 可能描述整段视频导致片段错位。
- **动态 in-the-loop（UniVerse-1）**：训练时实时切片 + 实时 caption。优点：彻底解决错位；缺点：需要 captioner 推理算力，工程复杂。
- **对比学习构造负样本（JavisDiT）**：**主动**构造 3 类异步样本（async-audio / aug-audio / aug-video），让模型从对比中学习"什么是同步"。这是唯一不依赖数据本身严格对齐、而是依赖**算法显式建模"非对齐"** 的工作。

> 三个流派其实互补：先离线过滤获得高质量 anchor，再用对比学习增强对异步的判别力，最后用在线 caption refresh 维持时序一致性，是潜在的最优组合。

---

## 6. 推理与效率技术对比

### 6.1 推理时间（单 H100）

| 工作 | 配置 | 输出 | 时间 |
|---|---|---|---|
| **daVinci**（distilled, 8 步） | 256P, 5 s | 视频+音频 | **2.0 s** |
| daVinci | 540P, 5 s | 视频+音频 | 8.0 s |
| daVinci | 1080P, 5 s | 视频+音频 | 38.4 s |
| **LTX-2** | 720p, 121 帧, Euler 1 step, CFG=1 | per-step | **1.22 s** |
| Wan 2.2-14B (baseline, video only) | 同上 | per-step | 22.30 s |
| Ovi | 720x720, 5 s, UniPC 50 步 + CFG | full | （论文未给单 H100 数据） |
| UniVerse-1 | 480p, 5 s, 35 步 + CFG | full | （论文未给） |
| **JavisDiT** | 240P, 4 s, 30 步 | full（含 ST-Prior） | **30 s**（13s video + 2s audio + 13s ST-Prior + 2s AV-Interaction） |
| JavisDiT | 720P, 2 s | full | **~6 min** |

**最快是 daVinci 256p（2 s）和 LTX-2（per-step 1.22 s）**。实现路径不同：
- daVinci：架构简化（单流）+ 模型蒸馏（DMD-2 8 步无 CFG）+ Latent SR + Turbo VAE decoder + 全图编译；
- LTX-2：高效 LTX-Video latent space（spatially down-compressed）+ 非对称参数分配 + 优化 attention kernel。
- **JavisDiT 慢的主因**：(a) 没有蒸馏与 CFG 优化；(b) ST-Prior estimator 本身就要 ~13 s（与视频分支同等开销）——显式 prior 估计有诊断/可解释性优势，但代价是推理路径长；(c) 视频骨干 OpenSora-1.2 本身较慢。

### 6.2 推理优化技术清单

| 技术 | JavisDiT | UniVerse-1 | Ovi | LTX-2 | daVinci |
|---|---|---|---|---|---|
| Flow Matching solver | DDPM/IDDPM | (Wan/Ace 默认) | UniPC, DPM++, Euler | Euler | (DMD-2 后无需) |
| Step count | 30 | 35 | 50 | (per-step 报告) | **8（蒸馏）** |
| CFG | 标准 CFG | vid 1.2, aud 5.0 | vid 4.0, aud 3.0 | **Bimodal CFG**（独立 s_t s_m） | **无（distilled）** |
| Skip-Layer Guidance | — | — | layer 11 | — | — |
| 蒸馏 | — | — | (论文提及未来) | — | **DMD-2** |
| Latent SR | — | — | — | **Multi-scale multi-tile** | **trilinear + 5-step refine + local attn** |
| VAE decoder 蒸馏 | — | — | — | — | **Turbo VAE** |
| 编译 | — | (FastVideo) | — | — | **MagiCompiler 全图编译** |
| Tile inference | — | — | — | **Yes**（高分辨率） | (SR 阶段 local attn) |
| Sequence Parallel | (未明示) | yes (FSDP) | yes (gradient ckpt) | (未明示) | yes |
| 多任务支持 | **dynamic temporal masking** 支持 v2a / a2v / image animation / video-audio extension | T2AV (主) | T2AV | AudioVideo / VideoOnly / AudioOnly 三模式 | T2AV | 4 任务（reference/editing/continuation/extension） |

---

## 7. 评测协议与基准

### 7.1 公开基准对照

| 基准 | 提出者 | 维度 | 评估方法 |
|---|---|---|---|
| **JavisBench** | JavisDiT (ICLR 2026) | **10,140 个**多事件 sounding video，5 维分类（event scenario / visual style / sound type / spatial composition / temporal composition），其中 75% 含多事件、57% 同时发生 | FVD/KVD/FAD/TV-IB/TA-IB/CLIP/CLAP/AV-IB/CAVP/AVHScore/**JavisScore** |
| **JavisScore** | JavisDiT | 用 ImageBind 在 2 秒滑窗（1.5 秒 overlap）内取最差 40% 帧的 a-v 相似度并平均 | 准确率 ~74-90%，显著高于 AV-Align 的 52.5% |
| **Verse-Bench** | UniVerse-1 | 600 image-text prompts; Set1 + Set2 + Set3-Ted | MS / AS / ID / FD / KL / CLAP-CS / IS / PQ-PC-CE-CU / WER / LSE-C / AV-A |
| **TalkVid-Bench** | Chen et al., 2025 | 多语言 talking-head 视频 | WER（GLM-ASR 转录） |
| **VerseBench** (daVinci 用法) | 引用 UniVerse-1 + VideoScore2 | 同 Verse-Bench prompts | VideoScore2: visual quality / text alignment / physical consistency (1-5 分) |
| **SeedVideoBench 2.0** | Seedance 2.0 | 多模态任务覆盖 + 叙事评测 | objective + subjective expert review (1-5 分) |
| **Arena.AI (LMArena)** | UC Berkeley | 真人盲选 ELO 排序 | 用户配对偏好 |
| **Artificial Analysis** | 第三方 | 视频生成排行榜 | 综合 |
| **Landscape / AIST++** | Lee et al., 2022 / Li et al., 2021 | 自然风景 / 舞蹈 closed-set | FVD / KVD / FAD（早期 JAVG 标准） |

### 7.2 互相引用的实测结果汇总

由于每个工作选择的基准不同，下面整理**论文中明确出现的相对排序**：

#### JavisDiT 论文（2025-03 v1 / 2026-02 v2，JavisBench）
- 综合 FVD 204.1 / FAD 7.2 / **JavisScore 0.154**（首位）；
- 视频质量略输 UniVerse-1（FVD 204.1 vs 194.2），论文坦诚归因于骨干差距（OpenSora-1.2 vs Wan2.1）；
- **音频质量、A-V 同步全面领先 UniVerse-1**（FAD 7.2 vs 8.7, JavisScore 0.154 vs 0.077）；
- 人评 vs UniVerse-1：A-V Alignment Win 38.6% / Tie 56.0% / Lose 仅 5.4%。

#### Ovi 论文（2025-09，VerseBench）
- A2V/V2A/JAVG 三维度均显著超过 **JavisDiT** 与 **UniVerse-1**（Figure 4）；
- 未与 LTX-2 / daVinci 对比（时间晚于 Ovi）。

#### LTX-2 论文（2026-01）
- 人评显著超 **Ovi**，**comparable to Veo 3 / Sora 2**（§6.1）；
- 视频纯任务超 **Sora 2 Pro / Wan 2.2-14B**（§6.2）。

#### daVinci-MagiHuman 论文（2026-03，VerseBench + TalkVid）
- VideoScore2 全维度领先 **Ovi 1.1 / LTX 2.3**（除 physical consistency）；
- WER 14.60% 显著优于 Ovi 1.1 (40.45%) 与 LTX 2.3 (19.23%)；
- 人评 vs Ovi 1.1：80.0%；vs LTX 2.3：60.9%。

#### Seedance 2.0 论文（2026-04，SeedVideoBench 2.0）
- T2V/I2V/R2V 三任务、6 维度全部第一，超过 Kling 3.0 / Sora 2 Pro / Veo 3.1 / Wan 2.6 / Vidu Q2 Pro / Kling O1 / Kling 3 Omni 等；
- Arena ELO 1450（T2V）/ 1449（I2V）。

#### 最值得注意的"互打"现象 ⚠️

**JavisDiT vs UniVerse-1 排序在两个 benchmark 上反过来**：
- 在 **Verse-Bench**（UniVerse-1 自家 benchmark + Ovi 复现）中：UniVerse-1 > JavisDiT；
- 在 **JavisBench**（JavisDiT 自家 benchmark）中：JavisDiT > UniVerse-1（音频与同步维度）。

这并非作弊，而是反映了 benchmark 的**测试分布偏置**：JavisBench 强调多事件复杂场景（75% 多事件、57% 同时发生），ST-Prior 估计器对此尤为有效；Verse-Bench 更偏向单一事件 + lip-sync。**这给社区一个明确警告**：单一 benchmark 不足以评估 JAVG 系统，应当跨 benchmark 报告。

### 7.3 重要警告

1. **不同基准的分数不能直接比较**：daVinci 4.80（VideoScore2 visual quality）与 Seedance 2.0 的 3.43（SeedVideoBench 2.0 motion quality）使用不同评测协议、不同 prompts、不同评分者，不可直接比较。
2. **人评胜率受 prompt 集和评分者偏好影响**：daVinci 与 LTX-2 的 60.9% win 在 human-centric 维度上偏向 daVinci；如果换 foley/ambient/stereo prompt 集结果可能不同。
3. **闭源模型自比时偏好自家维度**：Seedance 2.0 把"中文方言、戏曲、歌唱"列为主要评测维度，对竞品不利。同理 daVinci 强调 lip-sync 与 expressive human-centric。
4. **每个论文都引用前作"qualitatively"而非"directly"**：UniVerse-1 在 §4.1 末明确写 "qualitative reference"。

---

## 8. Insight 汇总

### 8.1 架构层面

1. **跨模态对齐 = 时序对齐 + 空间对齐**：除 JavisDiT 外，其余 5 个工作都把 audio-video sync 主要归结为**时序维度对齐**，空间维度（mel-spec frequency 轴 vs video spatial 轴）通常被忽略。**JavisDiT 是唯一把 spatial × temporal 双轴显式建模的工作**，通过 spatial prior + temporal prior 的双 cross-attn 实现，并在 Fig. 7 可视化中证明 spatial prior 确实定位到了真正的发声对象（气泡而非旁边的潜水员）。
2. **RoPE 缩放是廉价但有效的时序对齐工具**：Ovi 的 audio RoPE 频率 × (31/157) 比 UniVerse-1 的逐帧 cross-attention 更轻量，比 LTX-2 的 cross-modality AdaLN 更简洁。
3. **AdaLN-based timestep 注入仍是主流**：除 daVinci 外，所有工作都用 AdaLN 风格的 timestep conditioning；LTX-2 进一步把 **对方模态的 timestep** 也作为调制信号（Cross-modality AdaLN）。
4. **Sandwich Layout 是"显式分流"与"隐式融合"的折中**：daVinci 的设计提示——纯单流可能丢失模态专属信息，纯多流过于复杂；前后边界层 modality-specific + 中间层共享是有趣的中间形态。
5. **Per-head gating 与 timestep-free 是从 LLM 设计借鉴的趋势**：daVinci 把 LLM 工程实践（gated attention, noise self-aware）引入 DiT，验证了"diffusion 与 LLM 工程基础设施统一"的可行性。
6. **可学习 query token 作为条件载体**：JavisDiT 的 32+32 个 spatial/temporal query token 与 LTX-2 的 thinking tokens 是**形似而神不同**的方法——JavisDiT 用对比学习训练这些 token 表征"事件 where/when"，LTX-2 用 bidirectional self-attn 让 token 聚合 LLM 文本上下文。两者都说明 **"在文本到模态间引入可学习的中间 token"** 是 JAVG 时代的一个 emerging design pattern。

### 8.2 数据与训练层面

1. **音频专家的"语义身份"决定了 JAVG 的天花板**：UniVerse-1 用音乐模型 → SFX/foley 弱；Ovi 从零训通用音频塔 → 同时支持 speech + SFX。这是开源 JAVG 工作能否突破的核心瓶颈。
2. **统一 prompt > 分模态 prompt**：Ovi Table 3 消融明确显示，**单一 T5 prompt 同时给视频和音频分支，比"CLAP 给音频 + T5 给视频"显著更好**。理由：视频细节会启发更具体的音频，反之亦然——这是 cross-modal coherence 在文本层面的早期注入。
3. **caption 时序错位是被忽视的大问题**：UniVerse-1 的 Online Annotation 揭示了一个被许多工作忽视的隐藏缺陷——离线 caption 通常描述整段视频，但训练时随机抽 5s 片段，会产生 caption 与片段的语义错位，对 JAVG 尤其致命。
4. **训练-推理一致性是关键细节**：UniVerse-1 的 INSS 发现指出，PRNG 的伪关联会被模型学成 shortcut，推理时分辨率/时长变化会破坏关联，导致输出崩塌。这是一个**实现层面（而非算法层面）的失败模式**，需要系统性测试才能发现。
5. **多阶段训练（专家先训 → 联合融合）是稳健路径**：Ovi 的 50k 步音频预训练 + 40k 步 freeze-FFN fusion / JavisDiT 的 3-stage（audio pretrain → ST-Prior with contrastive → AV joint with frozen self-attn）是当前最完整的开源训练范式。**冻结部分参数**（Ovi 冻结 FFN、JavisDiT 第三阶段冻结 self-attn 与 ST-Prior）既减少显存又保留预训练知识。
6. **对比学习适合训练"对齐感知"模块**：JavisDiT 的 ST-Prior estimator 用 3 类负样本（async-audio / aug-audio / aug-video）做对比学习。这种**用合成失配样本训练对齐能力**的思路在 JAVG 中尚未被广泛采用，但很有潜力——尤其是对于 spatial alignment 这种缺乏直接监督信号的任务。

### 8.3 推理与效率层面

1. **蒸馏在 JAVG 中尤其有价值**：CFG 倍增了推理成本（双倍前向），蒸馏后无需 CFG 直接节省 50%。daVinci 的 DMD-2 8 步是这一思路的极致。JavisDiT 完全没做蒸馏，是其 30 s/4-second-clip 性能远落后 daVinci 2 s/5-second-clip 的关键原因之一。
2. **Latent-space SR 优于 pixel-space SR**：daVinci 在 latent 空间做 SR，避免 VAE decode-encode 往返；LTX-2 的 multi-tile 也在 latent 做。这是 video 高分辨率推理的关键技术。
3. **VAE decoder 蒸馏的杠杆**：daVinci 的 Turbo VAE decoder 表明——video VAE decode 本身就是推理瓶颈之一，**单独蒸馏 decoder** 能显著降低 critical path 时间。
4. **非对称参数分配**：LTX-2 把 74% 参数（14B / 19B）分给视频，5B 给音频，并实现 18× 加速。这与 Ovi 的对称 5B+5B 形成鲜明对比，说明"按信息密度分配"是正确的，也是 daVinci 单流的潜在劣势（所有 token 共享同一容量）。
5. **显式 Prior 模块的双刃剑**：JavisDiT 的 ST-Prior estimator 提供了可视化与可解释性（Fig. 7），但代价是 ~13 s 的额外推理时间，与视频分支同等开销。这提示我们：**好的可解释性常有成本**，未来可能需要在 prior 估计上做轻量化（缓存、并行、或 amortize 到多次生成）。

### 8.4 评测层面

1. **WER 是音频质量的硬指标**：对比 daVinci 14.60% vs Ovi 1.1 40.45% vs LTX 2.3 19.23%——WER 的绝对差距远大于 VideoScore2 视觉指标差距（4.73→4.80），说明 **音频质量是当前 JAVG 系统的最大短板**。
2. **物理一致性是难题**：daVinci physical consistency 4.52 < LTX-2 4.56，且与 Seedance 2.0 的 motion quality 评测中"物理反馈"、"物理现象"是难点高度一致。
3. **JavisBench 与 Verse-Bench 互补，单 benchmark 不够**：JavisDiT 在 JavisBench 上胜 UniVerse-1，但在 Verse-Bench 上反过来——这告诉我们 **benchmark 选择本身就是评测偏差的来源**。负责任的 JAVG 论文应跨多个 benchmark 报告。
4. **多事件场景仍是普遍痛点**：JavisDiT Fig. 5 揭示——即便是 SOTA 模型，在"多 sound source"或"sequential / simultaneous events"场景下 JavisScore 都明显下降。这与 Seedance 2.0、LTX-2 自陈的多说话人 / 多 subject 一致性问题呼应。
5. **AV-Align 已被证明不可靠，需要更鲁棒度量**：JavisScore 的 ImageBind 滑窗思路是一个方向，但本质仍依赖预训练 multimodal encoder 的对齐能力。Synchformer (LTX-2 / UniVerse-1 都用) 是另一条路。**没有任何单一指标能完整刻画 sync**。
6. **闭源商业模型仍占据 quality ceiling**：Veo 3.1 / Sora 2 / Kling 3 Omni 即便被 Seedance 2.0 超越，但仍是开源工作的对标参考；LTX-2 论文明确说"comparable to Veo 3 / Sora 2"是当前开源能达到的天花板。

---

## 9. 开放问题与未来方向

基于以上 6 篇工作的局限性总结：

### 9.1 时长（Temporal Scope）

- 当前主流：5–20 秒。
- 局限：所有工作（除 Seedance 4-15 s）都明确把"长视频生成"列为未来工作。
- 解决路径：
  - **chunk-wise autoregressive**（Ovi §6 提出 stitching multiple 5s chunks + 上一 chunk 末帧条件）；
  - **causal audio model + last-frame conditioned video backbone**（同上）；
  - **frame interpolation + 长 context attention**（参考 LTX-2 multi-tile 思路）。

### 9.2 多说话人 / 多角色一致性

- LTX-2 §7 与 Seedance 2.0 §2 都明确把"multi-speaker lip-sync attribution"列为局限。
- 解决路径：显式的 character grounding（如把角色 caption 与音频片段对齐）+ 跨 chunk 的身份保持。

### 9.3 音频带宽与空间感

- Ovi §6 明确说 16 kHz mono 限制了高保真音乐 / spatial cues / 微妙音色；
- LTX-2 / Seedance 已在 stereo 24 kHz / binaural 上探索；
- 未来：48 kHz stereo + ambisonics（HRTF）+ 空间音频与视觉视角的联动建模。

### 9.4 真正的"世界模拟器"physical 一致性

- daVinci / Seedance 都把 physical consistency 列为短板；
- Sora 2 的核心 selling point 是"world simulation"，但目前所有开源工作的物理建模仍依赖隐式学习；
- 未来：显式物理约束（如刚体动力学 prior）+ 数据规模化。

### 9.5 训练数据的"时序-语义"精细对齐

- UniVerse-1 的 Online Annotation 是初步答案；
- 但 Qwen2.5-Omni 等 MLLM 本身的 caption 时序粒度仍较粗（数秒级），亚秒级动作-声音对齐（如鼓点击打）需要更精细的标注；
- 未来：自动化的事件级时间戳标注（如 audio onset detection + visual event boundary detection 联合）。

### 9.6 统一 vs 专家

- daVinci 单流 vs LTX-2 双流：哪个真的更可扩展？
- 一个有趣的观察：daVinci 的 sandwich 设计（前后边界层 modality-specific + 中间共享）其实是**单流与双流的连续插值**——若 `mm_layers = [0,...,39]` 就是双流；若 `mm_layers = []` 就是纯单流。未来工作可以系统化研究这个 trade-off。

### 9.7 评测协议的进一步统一

- 当前 5 个工作用了 3 套不同评测（VerseBench、TalkVid、SeedVideoBench、Arena），不易横向比较；
- 需要社区共同维护一个标准 JAVG benchmark，覆盖 lip-sync / foley / ambient / multi-speaker / multilingual / multi-task 等维度。

---

## 附录 A：相关闭源/并发工作速览（外部资料）

本节内容来自网络搜索补充，仅作上下文参考，不作为本报告的核心论据：

### A.1 Veo 3 / Veo 3.1（Google DeepMind, 2025）

- 闭源，[官方技术报告 PDF](https://storage.googleapis.com/deepmind-media/veo/Veo-3-Tech-Report.pdf)；
- 关键描述："Veo 3 uses latent diffusion, in which the diffusion process is applied **jointly** to the audio and video modalities"（技术报告，外部来源）；
- 8 秒 1080p；产业内最早大规模演示 T2AV 单 pass 生成；
- 开源 1:1 复刻尝试：[FareedKhan-dev/google-veo3-from-scratch](https://github.com/FareedKhan-dev/google-veo3-from-scratch)（外部，非官方）。
- Veo 3.1 (2025-10)：支持 native audio + extended videos，并增强对图像参考的控制（[deepmind.google/models/veo](https://deepmind.google/models/veo/)）。

### A.2 Sora 2（OpenAI, 2025-09-30）

- 闭源；DiT 架构 + latent diffusion；强调"world simulator"物理一致性；
- 16 秒，支持 native audio；
- 民间复现：[MCG-NJU/Sora2-mini (UniAVGen)](https://github.com/MCG-NJU/Sora2-mini)（开源高保真 JAVG 框架，外部来源，非 OpenAI 官方）。

### A.3 MMAudio（Cheng et al., CVPR 2025）

- arXiv:2412.15322；
- V2A 任务，joint multimodal training；
- **关键作用**：提供了 1D mel-VAE @ 16 kHz + BigVGAN 的音频侧 baseline，被 Ovi 直接复用为 audio VAE 模块；
- 主页：https://hkchengrex.com/MMAudio/

### A.4 JavisDiT（ICLR 2026）

> **已升级为正文 §3.1**——本目录下提供了完整论文 `jarvisdit.pdf`，详见正文 [§3.1 JavisDiT](#31-javisditzjunus-2025-03--iclr-2026-stdit-双流--细粒度时空-prior)。此处仅保留外部链接：arXiv:2503.23377；项目页 https://javisverse.github.io/JavisDiT-page/ ；GitHub `JavisVerse/JavisDiT`。

### A.5 BridgeDiT（2025-10）

- arXiv:2510.03117（外部来源，LTX-2 §2.1 引用）；
- "Taming text-to-sounding video generation via advanced modality condition and interaction"；
- 与 Ovi 类似的 twin backbone + cross-attention 路线。

### A.6 MoVA / MOSS-Video-and-Audio（OpenMOSS, 2026-01）

- arXiv:2602.08794（外部来源，daVinci 引用为 baseline）；
- 上海创智学院 OpenMOSS × 模思智能，端到端音视频同步生成；
- 32B 参数规模；强调精确 lip-sync + 电影级质量；
- GitHub: https://github.com/OpenMOSS/MOVA

### A.7 HunyuanVideo-Foley（2025-08）

- arXiv:2508.16930（外部来源，UniVerse-1 §4.1 引用为 V2A baseline）；
- Tencent；
- Multimodal diffusion + representation alignment for high-fidelity foley audio generation。

### A.8 Kling / Kling 3 Omni（Kuaishou, 2026）

- 闭源商业模型；Seedance 2.0 评测的主要竞品；
- Kling 3 Omni 支持多模态参考（subject / motion / first frame / image+audio）但不支持 style / visual effects / continuation reference。

### A.9 Wan 2.6 / Wan-S2V（Alibaba, 2025）

- Wan 2.6：Alibaba 闭源音视频模型；
- Wan-S2V (arXiv:2508.18621)：开源 audio-driven cinematic video generation（A2V）；
- 都被 LTX-2 / daVinci / Seedance 引用为 baseline。

### A.10 HuMo (ByteDance, 2025-09)

- arXiv:2509.08519（OVI 论文引用）；
- "Human-centric video generation via collaborative multi-modal conditioning"；
- 两阶段 fine-tune Wan 2.1：先冻结大部分权重 + 加图像 latent → 再加 Whisper audio cross-attention + mask predictor。

### A.11 MagicInfinite (Yi et al., 2025)

- arXiv:2503.05978（OVI 论文引用）；
- 长 form talking heads，Wav2Vec audio features + 3D full-attention over video, text, ref image。

### A.12 DeepAudio-V1 (2025)

- arXiv:2503.22265（OVI 论文引用）；
- Video-to-Speech (V2S) + ambient audio 联合生成。

### A.13 Open-Sora 2.0

- arXiv:2503.09642（外部来源）；
- HuggingFace 开源；商业级视频生成训练成本仅 $200k；
- 但**未涉及 audio**——属于 T2V foundation model 而非 JAVG。

---

## 附录 B：报告自查与可信度声明

**自查方法**：每写完一节后，对照原始 PDF / 代码文件再次校对关键数据。具体校对项目：

| 校对项 | 状态 | 备注 |
|---|---|---|
| Ovi 超参（dim 3072, layers 30, RoPE 缩放 0.19676） | ✅ | `ovi/configs/model/dit/audio.json:4,8,16` 已逐项核对 |
| Ovi RoPE 缩放数学含义（31/157 ≈ 0.197） | ✅ | `ovi_fusion_engine.py:29-30` 中 `video_latent_length=31, audio_latent_length=157` 已核对 |
| Ovi Stage 1 训练步数 50k / batch 2880 / LR 1e-4 | ✅ | OVI.pdf §4.3 第 6 页 |
| Ovi Stage 2 训练步数 40k / batch 768 / LR 5e-5 | ✅ | 同上 |
| Ovi loss 权重 0.85 / 0.15 | ✅ | OVI.pdf §4.2.2 |
| UniVerse-1 数据集 7,685 h（1187+3074+3422） | ✅ | UniVerse-1.pdf §3.2 |
| UniVerse-1 LQLS τ=800 | ✅ | UniVerse-1.pdf §3.4.3 |
| UniVerse-1 SSL 在第 12 层 | ✅ | UniVerse-1.pdf §3.4.3，`L=12 in our configuration` |
| UniVerse-1 仓库 vs 论文实现差距 | ✅ | code-explorer 任务的 grep 结果已明确各项缺失 |
| LTX-2 14B 视频 + 5B 音频，48 层 | ✅ | LTX2.pdf §3.1 + `model.py:31`, `transformer.py:24` |
| LTX-2 audio VAE 16 kHz / 1 token ≈ 1/25 s / 128 dim / stereo | ✅ | LTX2.pdf §3.3，`ops.py:8-55`, `model_configurator.py:144-182` |
| LTX-2 Vocoder 24 kHz stereo HiFi-GAN | ✅ | LTX2.pdf §3.3.1 |
| LTX-2 Bimodal CFG s_t/s_m（视频 3/3, 音频 7/3） | ✅ | LTX2.pdf §4.1 |
| LTX-2 vs Wan 2.2-14B 单 step 1.22 s vs 22.30 s | ✅ | LTX2.pdf Table 1 |
| LTX-2 最长 20 s（Veo 3 12s, Sora 2 16s, Ovi 10s, Wan 2.5 10s） | ✅ | LTX2.pdf §6.3 |
| daVinci 单流 15B / 40 层 | ✅ | daVinci-MagiHuman.pdf §2 + `config.py:70` |
| daVinci sandwich `mm_layers = [0..3, 36..39]` | ✅ | `config.py:70`（code-explorer 已核对） |
| daVinci 5s 256p 2.0 s / 1080p 38.4 s | ✅ | daVinci-MagiHuman.pdf Table 2 |
| daVinci vs Ovi 1.1 win rate 80.0% | ✅ | daVinci-MagiHuman.pdf §3 Figure 3 |
| daVinci vs LTX 2.3 win rate 60.9% | ✅ | 同上 |
| daVinci WER 14.60% vs Ovi 40.45% vs LTX 19.23% | ✅ | daVinci-MagiHuman.pdf Table 1 |
| daVinci 蒸馏 8 步无 CFG | ✅ | daVinci-MagiHuman.pdf §2 |
| Seedance 2.0 Arena ELO 1450/1449 | ✅ | seedance2.pdf §2.2.2 Figure 2 |
| Seedance 2.0 22 任务支持 20 个 | ✅ | seedance2.pdf Table 25 |
| Seedance 2.0 dual-channel binaural | ✅ | seedance2.pdf §1 |
| **JavisDiT 总参数 3.14B / 28 层** | ✅ | jarvisdit.pdf §C.1（"resulting in our JavisDiT with 3.14B parameters in total"） |
| **JavisDiT 三阶段 trainable params: 1.11B / 29.3M / 923.8M** | ✅ | jarvisdit.pdf Tab. A2 |
| **JavisDiT ST-Prior: 32 spatial + 32 temporal queries** | ✅ | jarvisdit.pdf §3.2（"Ns = 32 spatial tokens / Nt = 32 temporal tokens"） |
| **JavisDiT 用 ImageBind text encoder + 4-layer transformer encoder-decoder** | ✅ | jarvisdit.pdf §3.2 + Fig. 3 |
| **JavisDiT 主结果 FVD 204.1 / FAD 7.2 / JavisScore 0.154** | ✅ | jarvisdit.pdf Table 1 |
| **JavisDiT vs UniVerse-1 在 JavisBench 上音频/同步领先，视频质量略输（FVD 204.1 vs 194.2）** | ✅ | jarvisdit.pdf Table 1 + §5.2 末段 |
| **JavisDiT 人评 vs UniVerse-1：A-V Alignment Win 38.6% / Tie 56.0% / Lose 5.4%** | ✅ | jarvisdit.pdf §5.4 Fig. 8 |
| **JavisDiT 训练数据 0.78M audio-text + 0.61M v-a-text triplet** | ✅ | jarvisdit.pdf §5.1（"780K audio-text pairs ... 610K video-audio-text triplets"） |
| **JavisDiT 推理 240P/4s/30 步 ≈ 30 s @ H100；720P/2s ≈ 6 min** | ✅ | jarvisdit.pdf Table A1 + §A.5 |
| **JavisBench: 10,140 样本；75% 多事件；57% 同时发生** | ✅ | jarvisdit.pdf §4.1 + Fig. 4 |
| **JavisScore 用 ImageBind 2s 滑窗 + 1.5s overlap + 最差 40% 帧** | ✅ | jarvisdit.pdf §4.2 |
| **JavisDiT 用 OpenSora-1.2 + AudioLDM2 作冻结 VAE** | ✅ | jarvisdit.pdf §5.1 + §3.3 |

**已主动避免的潜在幻觉**：

1. **未声称 daVinci 真的"全面超过" LTX-2**：人评胜率 60.9% 受 prompt 选择影响，且 daVinci 论文未在 foley/ambient/stereo 上单独评测，本报告 §3.4.6 与 §7.3 均明确给出此 caveat。
2. **未声称 SoE > 从零训 或反之**：本报告 §4.2 列出双方优缺点，不下结论。
3. **未直接对比 Seedance 2.0 分数与开源工作分数**：明确说明评测协议不同（§7.3 第 1 条）。
4. **未编造 daVinci 的具体 vocoder / text encoder**：论文未明示，报告标注"未明示"。
5. **未编造代码不存在的功能**：UniVerse-1 仓库与论文的差距通过 code-explorer 实际 grep 验证，§3.1.5 明确列表。
6. **外部资料严格标注"外部来源"**：附录 A 所有内容都来自网络搜索，与本目录 PDF/代码无关。

**仍存在的不确定性**：

1. **daVinci 文本编码器具体是哪个 LLM**：论文未明示，仅从 `text_embedder` 输入 dim=3584 推测可能是 Qwen2.5/Gemma 系列的隐藏维度，但无法确认。
2. **Seedance 2.0 的架构细节**：完全未公开，本报告只能描述其评测结果与功能声明。
3. **LTX-2 的具体训练损失公式**：论文未给出明确公式（只说 "flow-matching loss"），未做臆测。
4. **daVinci 的训练数据量 / loss / 蒸馏数据等具体细节**：论文未给。

---

## 一句话总结

> 在 2025-2026 这一年半里，开源 JAVG 工作经历了 **STDiT 双流 + ST-Prior (JavisDiT, 2025-03) → SoE 缝合 (UniVerse-1, 2025-09) → 对称双流 (Ovi, 2025-09) → 非对称双流 (LTX-2, 2026-01) → 单流回归 (daVinci, 2026-03)** 的快速迭代；同期闭源产品（Veo 3.1 / Sora 2 / Kling 3 Omni / Seedance 2.0）已经把 JAVG 推向 native multi-modal、多任务、多模态参考的产品形态。**当前最大的开源短板是音频质量（WER 仍普遍偏高）与时长（5-20 s）**，而真正决定 JAVG 系统天花板的关键并不是 transformer 架构本身，而是 **(1)** 音频侧基础模型的能力广度（speech + SFX + music + spatial）、**(2)** 训练数据的精确时序对齐（在线动态标注 / 严格 SyncNet 过滤 / 对比学习负样本三种思路并存）、**(3)** 跨模态条件信号的合理注入位置（block-level cross-attn / scaled RoPE / cross-modality AdaLN / ST-Prior cross-attn 都被验证有效）、以及 **(4)** 评测协议的多 benchmark 互相验证（JavisDiT 与 UniVerse-1 在 JavisBench / Verse-Bench 上互打的现象，警示我们任何单一 benchmark 都不足以下结论）。

