# 视频/图像生成基础模型 Pre-train 调研报告

> 这个 blog 整理了最近的一些视频生成的预训练工作，通过 Claude Opus 4.7 整理和人类复查，仅供参考。

## 0. 全景速览

> **关于 token 压缩列**：很多工作的 VAE 只做一次空间-时间 compression，DiT 前会再 patchify 一次。最终送入 transformer 的 token 数取决于 **VAE 压缩 × DiT patch**。以下表格"DiT 总压缩 (T×H×W)" 是把两者乘起来（也就是从原始像素到一个 transformer token 的实际压缩比）。例如 Wan2.2-TI2V-5B 最终是 `4×16×16 × 1×2×2 = 4×32×32`。

| 工作 | 任务 | 参数量 | VAE 压缩 (T×H×W) | DiT patch (T×H×W) | **DiT 总压缩 (T×H×W)** | DiT 主架构 | 文本编码器 |
|---|---|---|---|---|---|---|---|
| **MovieGen Video** | T2V/T2I (+Personal/Edit) | 30B (V) / 13B (Audio) | 8×8×8 (TAE) | 1×2×2 | **8×16×16** | LLaMa3-style 单流 + cross-attn | UL2 + Long-prompt MetaCLIP + ByT5 |
| **Open-Sora 1.2** | T2V/I2V/T2I | 1.1B | 4×8×8（2D VAE 串联 Magvit-v2 时间 VAE） | 1×2×2 (PixArt-Σ 继承) | **4×16×16** | STDiT (空间-时间分离 attn) | T5-XXL |
| **Open-Sora 2.0** | T2V/I2V (T2I→I2V pipeline) | **11B** (init from FLUX) | 主：4×8×8 (HunyuanVideo VAE)；实验：**Video DC-AE 4×32×32 c=128** | 主：1×2×2；DC-AE：**1×1×1** | 主：**4×16×16**；DC-AE：**4×32×32** | FLUX 风格 dual+single MMDiT (19+38=57 层 / 3072 / 24h) | T5-XXL + CLIP-Large |
| **Open-Sora-Plan v1.2/1.3** | T2V/I2V/V2V (+ControlNet) | ~3B 量级 (PixArt 风格) | 4×8×8 (WF-VAE) | 1×2×2 | **4×16×16** | Joint Image-Video, 3D Full + Skiparse Attn | mT5-XXL |
| **HunyuanVideo** | T2V/I2V/V2A/Avatar | 13B | 4×8×8 (3D Causal) | 1×2×2 | **4×16×16** | Dual+Single Stream MMDiT, Full Attn | MLLM(Decoder-only) + CLIP |
| **HunyuanVideo 1.5** | T2V/I2V (+VSR) | 8.3B + VSR | 4×16×16 (C=32) | 1×2×2 (基于报告/常识推断) | **4×32×32** | Dual-stream + SSTA 稀疏注意力 | Qwen2.5-VL + Glyph-ByT5 |
| **Wan2.1** | T2V/I2V/FLF2V/VACE/T2I | 1.3B / 14B | 4×8×8 (Wan-VAE) | 1×2×2 | **4×16×16** | Single-stream DiT, Full Attn | umT5 (cross-attn) |
| **Wan2.2-A14B** | T2V/I2V/S2V/Animate | 27B 总/14B 激活 (MoE) | 4×8×8 (Wan2.1-VAE) | 1×2×2 | **4×16×16** | MoE 双专家 (high/low-noise) | umT5 |
| **Wan2.2-TI2V-5B** | TI2V (高效) | 5B (dense) | 4×16×16 (Wan2.2-VAE) | 1×2×2 | **4×32×32** | dense | umT5 |
| **LongCat-Video** | T2V/I2V/Video-Continuation | 13.6B | 4×8×8 (复用 Wan2.1-VAE) | 1×2×2 | **4×16×16** | Single-stream DiT + 3D RoPE | umT5 |
| **LTX-2** | T2A2V/I2V/V2V/KFI/Lipdub/Retake/HDR | 22B (LTX-2.3) | 8×32×32 (VAE 内置 patch_size=4) | **1×1×1**（不再额外 patchify） | **8×32×32** | 跨模态 (audio↔video) AV-Block + AdaLN-Single | Gemma-3-12B |
| **Qwen-Image** | T2I + 编辑 (TI2I) | 20B MMDiT | f8c16 (Wan-2.1-VAE 改双解码器) | 2×2 (image-only) | **f16 等效** (1×16×16 px→token) | dual-stream MMDiT + MSRoPE | Qwen2.5-VL + VAE latent |
| **Qwen-Image-2.0** | T2I + TI2I 统一 | 主体 MMDiT | f16c64 (残差 AE + 语义对齐) | 2×2 | **f32 等效** | unified-stream MMDiT + MSRoPE，无 bias 乘性 modulation + SwiGLU | Qwen3-VL |
| **Qwen-Image-VAE-2.0** | 图像 VAE 套件 | 76M Enc / 248M Dec | f16/f32, c64/c128/c192 | — (套件本体不含 DiT) | f16/f32 | Conv 无注意力 + GSC + 非对称 Enc/Dec | — |

**几个直观对比（按 768×768 单帧或 121 帧 720P 视频估算）：**
- **HunyuanVideo / Wan2.1 / LongCat / Open-Sora 1.2 / Open-Sora-Plan** 统一是 4×16×16 → 1 帧 720P ≈ 720·1280/16² = 3,600 tokens；121 帧 ≈ (121-1)/4·3600 ≈ **~108K tokens**（与 Open-Sora 2.0 论文给出 5s/24fps/768px ≈ 76K tokens 一致）。
- **MovieGen 30B** 8×16×16 → 256 帧 768×768 ≈ **73K tokens**（论文原文）。
- **HunyuanVideo 1.5 / Wan2.2-TI2V-5B** 4×32×32 → 121 帧 720P ≈ **~27K tokens**（4× 减少）。
- **Open-Sora 2.0 + Video DC-AE** 4×32×32 → 5s/24fps/768px **19K tokens**（论文原文，比 HunyuanVideo VAE 4× 少）。
- **LTX-2** 8×32×32 → 单 token 覆盖最大像素 → 22B 大模型在长视频时 token 数仍然可控。
- **Qwen-Image-2.0** f32 → 1024×1024 图像只产生 32×32=1024 个 token。

总体趋势：**总压缩比从 4×16×16 (8K token/秒) 向 4×32×32 / 8×32×32 (2K token/秒) 演进，每翻一倍能让 transformer 的二次计算量降到 1/4**——这是 2025–2026 年视频/图像生成模型的核心工程红利。Open-Sora 2.0 的 \$200K 训练成本部分就是这条红利的兑现（虽然它最终主报告用的是 4×8×8 的 HunyuanVideo VAE，但同时把 Video DC-AE 4×32×32 的可行性公开了）。


## 1. 通用范式

所有论文都使用的"共同范式"，下文不再重复：

1. **Latent Diffusion** – 都先用 VAE/3D-VAE 压像素，再在 latent 上训 DiT。
2. **Flow Matching / Rectified Flow** – `x_t=(1-t)x_0+tε`，速度场 `v_t=x_0-ε`，MSE。Logit-normal 时间步采样、shift 调度（LongCat 还按 token 长度自适应）已是标配。
3. **DiT** – Transformer block + AdaLN(-Zero/-Single)，多数用 RMSNorm 做 QK-Norm。
4. **3D RoPE** – 视频模型把 RoPE 扩展到 (T,H,W)；Qwen-Image 用 MSRoPE 解决图文位置编码混淆。
5. **Text Encoder 趋势** – T5-XXL → umT5（Wan/LongCat） → MLLM/VLM（HunyuanVideo MLLM Decoder-only / HV1.5/Qwen-Image 用 Qwen2.5-VL / Qwen-Image-2.0 用 Qwen3-VL / LTX-2 用 Gemma-3）。
6. **Progressive Curriculum** – 低分辨率/短时长 → 高分辨率/长时长；图像与视频联合训练（图像作 1 帧视频）几乎必备。
7. **Post-training** – Pretrain → CT → SFT → RLHF (DPO / GRPO / Flow-GRPO / MixGRPO / 多 reward)。
8. **推理加速** – CFG 蒸馏、CM/LCM、稀疏注意力（SSTA / Block Sparse / VSA / STA / Skiparse）、coarse-to-fine、FP8、Sage/Flash-Attention v3、Tiled VAE。

## 1.5 关于 patchify 的细节（user double-check）

视频/图像生成里，从原始像素到 transformer token 经过两次压缩：

```
RGB pixels  ──(VAE encoder)──▶  latent  ──(DiT patch embed / patchify)──▶  transformer tokens
   ↑   原始 T×H×W                  ↑ T/cT × H/cS × W/cS              ↑ 再 ÷ kt × kh × kw
```

- **VAE 一侧**：通常是 3D Causal VAE 做 (4×8×8 / 4×16×16 / 1×8×8 等) 压缩（大部分视频 VAE 用 cT=4，图像 VAE 用 cT=1）。
- **DiT 一侧**：用一个 3D / 2D conv（kernel=stride=patch_size）把若干个 latent 单元打成一个 token。视频领域**绝大多数**工作都用 `(1, 2, 2)`（时间不打 patch，空间 2×2 打成 1 token）。两个特殊例外：
  - **LTX-2**：VAE 内部已经做了 spatial 4× 的 patchify（`patch_size=4`）+ 后续 stride 总共 32×8 压缩，DiT 前的 patchifier 直接 `patch_size=1`（不再 patchify）。
  - **Open-Sora 2.0**：当用 HunyuanVideo VAE 时 patch=`(1,2,2)`；当用自家 **Video DC-AE (4×32×32)** 时 patch=`(1,1,1)`（论文明确："VAE 已是高压缩，patch=1 训练更稳定且细节更好"，与 Sana 的发现一致）。
- **总压缩 = VAE × patch**：例如 Wan2.2-TI2V-5B 是 `4×16×16 × 1×2×2 = 4×32×32`，意思是每个 transformer token 来自原始视频的 4 帧 × 32×32 像素。
- **D_token 概念（Open-Sora 2.0 论文定义）**：`D_token = D_T·D_H·D_W·P_T·P_H·P_W`，例如 HunyuanVideo VAE 4×8×8 + patch (1,2,2) = 1024，Open-Sora 2.0 Video DC-AE 4×32×32 + patch (1,1,1) = **4096**（4× 大于前者）。

**这个总压缩比直接决定了序列长度（→ 训练显存、attention FLOPs）**：

| 总压缩 (T×H×W) | 代表工作 | 1 帧 720P (1280×720 px) → tokens | 5 秒 24fps (121 帧) 720P → tokens |
|---|---|---:|---:|
| 4×16×16 | HV1.0 / Wan2.1 / LongCat / Open-Sora 1.2 / Open-Sora 2.0 默认配置 | 1280·720 / 256 = 3,600 / "帧组" (4 帧合成 1 latent 帧) | 31·3600 = ~111K |
| 4×32×32 | HV1.5 / Wan2.2-5B / **Open-Sora 2.0 Video DC-AE** | 1280·720 / 1024 = 900 / "帧组" | 31·900 = ~28K |
| 8×32×32 | LTX-2 | 1280·720 / 1024 = 900 / "8 帧组" | 16·900 = ~14K |
| 8×16×16 | MovieGen | 1280·720 / 256 = 3600 / "8 帧组" | 16·3600 = ~58K（论文 768×768 / 256 帧 ≈ 73K） |

**结论：4×16×16 → 4×32×32 / 8×32×32 是 2025–2026 年的主线工程红利**，HV1.5、Wan2.2-TI2V-5B、LTX-2、Qwen-Image-2.0 都走这条路。

## 2. MovieGen（Meta，30B，2024.10）

<!-- ![](figures/video_models/moviegen1.png) -->

### 2.1 定位与卖点
- **Meta 出品的 30B 闭源 video foundation 模型** + 13B audio 模型 + Personalization + Video Edit + V2A，在 2024 年开源工作出现之前是闭源 SOTA 之一。
- 强调"**简洁优于巧妙**"：直接复用 LLaMa3 transformer block + Flow Matching，证明大规模 transformer + 大量数据能训出强视频生成模型。
- 这篇论文是后续 HunyuanVideo / Wan / LongCat 的精神先驱（架构、scaling 思路、训练 stage 设计）。

### 2.2 模型架构（Table 1）

| 项 | 配置 |
|---|---|
| Layers | **48** |
| Model Dimension | **6144** |
| FFN Dimension | **16384** |
| Attention Heads | **48** |
| Activation | **SwiGLU** |
| Norm | **RMSNorm** |
| Block 类型 | **LLaMa3 风格 Transformer + cross-attn (text)**：self-attn → cross-attn → FFN；AdaLN 注入 timestep |
| Attention | **Full bi-directional** |
| Position | **Factorized learnable positional embedding** (T/H/W 三轴可学习 absolute embedding，相加；每层都加而非只第一层) |
| 总参数 | 30B（仅 transformer 本体） |

### 2.3 Temporal Autoencoder (TAE)
- **8×8×8 压缩**（T'/T = H'/H = W'/W = 8）。
- 从一个预训练 image VAE "inflate"：每个 2D spatial conv 后加 1D temporal conv，每个 spatial attn 后加 1D temporal attn。temporal conv 用对称 replicate padding；temporal downsample 用 stride=2 卷积。
- **Outlier Penalty Loss (OPL)** 解决 latent 出现 dot artifacts 的问题：`L_OPL(X, r) = mean(max(||X_ij − Mean(X)|| − r·||Std(X)||, 0))`，r=3、loss weight=1e5；视频时把 T 卷到 batch 维。
- 推理时**沿时间维 tiling** 解决高分辨率长视频 OOM。

### 2.4 Patchify 与序列长度
- DiT 前用 3D conv 做 patchify：**kt=1, kh=kw=2**（即 `2×2 spatial patches`）。
- token 数 = `T·H·W / (kt·kh·kw)`。
- 768×768 px × 256 帧训练时，TAE 8×8×8 + patch 2×2×1 → 总压缩 8×16×16，得到 **~73K tokens**（论文 §3.1.6 明确给出）。

### 2.5 Text Encoder（三合一）
- **UL2**：text-only 海量数据预训，提供强语言推理能力。
- **Long-prompt MetaCLIP**（基于 MetaCLIP 微调，把 input token 从 77 扩到 256）：提供与视觉对齐的表征。
- **ByT5**：character-level，**仅用于编码 visual text**（即 prompt 中要求生成的文字字符串）——**这是后来 HunyuanVideo 1.5 的 Glyph-ByT5 思路源头**。
- 三个 encoder 各自经 Linear+LayerNorm 投影到 6144 维，**concat** 成单一 prompt 序列。

### 2.6 训练阶段
| 阶段 | 数据 | resolution / 帧数 | iter | 参数量 |
|---|---|---|---|---:|
| 256px T2I | O(1)B images | 256² | 210K | 1.94B (small) |
| 256px T2I/V | O(100)M clips + 图像 | 256² | 123K | small |
| Joint T2I/V | … | 256² → 768² | 72K | 30B（最终配置） |
| FT (T2I) | high quality | 768² | 18K | 30B |
| FT (T2V) | high quality | 768² | 18K | 30B |
| Total | | | ~185K | |

- **训练目标**：Flow Matching；t 从 logit-normal 采样。
- **推理**：ODE solver。
- **FPS conditioning**：把 FPS prepend 到 timestep。

### 2.7 Spatial Upsampler
- 7B 参数变体，第一阶段输出 768px；后续 Spatial Upsampler 把 768 → 1080P。
- 用 **frame-wise 2D VAE**（不是 TAE）做 spatial upsampler 的 latent，这样像素更锐利。
- 输入 latent 与生成 latent **channel-wise concat** 输入 spatial upsampler。

### 2.8 Personalization & Edit（post-training）
- **Personalized MovieGen Video**：以一张人脸图为条件做 post-train，生成包含同一人物的视频。自动构造 (image, text)→video 数据对。
- **MovieGen Edit**：novel post-training，**没有大规模监督的视频编辑数据**——通过组合 T2I edit + T2V 联合后训得到。
- **MovieGen Audio (13B)**：V2A + T2A + audio extension，48kHz，长视频可分段生成。

### 2.9 训练并行
- **TP + SP + CP**（context parallel）+ FSDP；单层多种并行混搭。768px 训练 context length ~73K tokens × 6144 hidden × 48 layers/heads，需要细致的并行规划。
- 训练时不用 GQA（autoregressive 才能享受 GQA inference benefit），论文留作 future work。

### 2.10 Insight
- **"用 LLM 的 backbone 直接做 video generation"** 是 MovieGen 的核心论断；后续的 HunyuanVideo（用 MLLM）/ LongCat（同 LLaMa3 风格）/ Wan 都受此启发。
- **Factorized learnable positional embedding 加到每一层**显著降低长视频时序 morphing；这是 3D RoPE 之外的另一条 PE 路线。
- **三合一 text encoder（UL2+MetaCLIP+ByT5）**先于 HV1.5 的 Qwen2.5-VL+Glyph-ByT5 提出"通用文本 + 字符级"组合的思路。
- **TAE outlier penalty loss** 是处理 VAE latent dot artifacts 的简洁方法，适合复用。

## 3. Open-Sora（HPC-AI Tech，1.1B，2024.12 论文版/v1.2）

> 论文：*Open-Sora: Democratizing Efficient Video Production for All*，arXiv:2412.20404。

### 3.1 定位
- 最早一批"复刻 Sora"的开源项目之一（2024.03 v1.0，2024.06 v1.2）。强调**完整开源**：训练/推理/数据处理代码 + 模型权重全部公开。
- 1.1B 参数（PixArt-α 580M + 加上时间 attn 翻倍到 1.1B），16 秒 / 720P / 任意 aspect ratio。

### 3.2 3D Autoencoder（v1.2 关键升级）
- **v1.0/1.1**：纯 2D VAE（Stability-AI 84M）+ 每 3 帧抽 1 帧（FPS 折半）。
- **v1.2**：受 Sora 启发，把 2D VAE 与 3D VAE 串联：
  - **第一段 2D Spatial VAE**（SDXL 预训）：每帧空间 8×8 压缩。
  - **第二段 3D Temporal VAE**（Magvit-v2 架构，300M）：时间 4×1×1 压缩，使用 causal conv。
- 总压缩 **4×8×8**，参数总量 384M。
- 训练 3 stage：
  1. (0–380k 步) 冻 2D VAE，3D VAE 重构 2D 特征 + identity loss 加速对齐；
  2. (380k–640k) 去 identity loss，refine 时间理解；
  3. (640k–1.2M) 改为重构原视频（不再重构 2D 特征），24 GPU + 混合长度（最多 34 帧）。

### 3.3 STDiT 架构
- 基于 **PixArt-α**（580M T5-conditioned 图像 DiT）扩展。
- **Spatial-Temporal Diffusion Transformer (STDiT)**（受 Latte 启发）：用**空间-时间分离 attention** 替代 full attention：
  - Spatial self-attn：每帧内部 token 互注意。
  - Temporal attn：跨帧、同空间位置 token 互注意。
- 新增 temporal attention 把参数从 580M 翻倍到 **1.1B**；temporal attn 的 projection 层零初始化，保留预训练图像生成能力。
- **改进**：
  - 用 **3D RoPE** 替换 sinusoidal PE（用于 temporal attn）。
  - 借鉴 SD3 加 **QK-Norm**（epsilon 1e-15）防 half-precision 训练 spike。
  - **DDPM → Rectified Flow** 切换（10k 步过渡）+ logit-norm 采样 + resolution-aware timestep sampling + 较小 AdamW eps (1e-15)。

### 3.4 Patchify
- **沿用 PixArt-α 的 2D patchify**：DiT 前 patch_size = (1, 2, 2)（temporal attn 不再 patchify 时间维，因为 STDiT 把时间维独立处理）。
- 总压缩比 = VAE 4×8×8 × patch 1×2×2 = **4×16×16**。

### 3.5 Conditioning（Mask 策略）
- 受 UL2 启发，统一 image-to-video / video-to-video / first-last-frame / random-frame / 视频连接 / 视频编辑等任务为"frame masking"：
  - 被指定为条件的帧 timestep=0，其它帧正常 diffusion timestep。
  - 训练时 50% 样本随机 mask 各种 pattern。
- 在 caption 末尾追加 **aesthetic / motion / camera motion 三类得分** 作为额外控制信号；camera motion 用 13K 高置信片段手工标注。

### 3.6 训练
- **多分辨率 / 多 aspect ratio**：用 **Bucket** 方法（SDXL/PixArt 思路）；在 aspect_ratio × resolution × frame_length 三元组上分桶。
- **3 阶段训练**（全部 Flow Matching）：
  1. **WebVid-10M** 240/360p，30K 步。
  2. **Panda-70M 的官方 30M 子集（aesthetic>4.5 过滤）** 480p，23K 步。
  3. **Curated 2M clips** 720/1080p，15K 步，25% mask ratio。
- 总 ~70k 步，**12×8 GPU × 2 周**，约 35K H100 小时。

### 3.7 评测（VBench）
- Open-Sora 1.2 = **79.76 / 81.35 / 73.39**（Total / Quality / Semantic），**击败 OpenSora-Plan 1.2 / Latte / Show-1 / LaVie / CogVideo** 等开源对手。

### 3.8 Insight
- **2D 空间 VAE × 1D 时间 VAE 串联** 是个工程上很省事的高压缩 VAE 实现方式；可以最大化复用预训练 2D VAE 知识。
- **空间-时间分离 attention (STDiT)** 在 1.1B 这个尺度上有效；但后续工作（HunyuanVideo / Open-Sora-Plan 1.2 / Wan）都验证 **Full 3D Attention 在更大模型上更优**——见 §11.2 对比。
- **PixArt-α / Σ → 视频** 通过 finetune 路线（"先图后视频"）成为很多小开源项目的 default 起点。
- 用 caption 末尾 append score（aesthetic / motion / camera）做条件控制，是廉价但有效的方法。

## 4. Open-Sora 2.0（HPC-AI Tech，11B，2025.03 论文 v1 / 2026.03 v3）

> 论文：*Open-Sora 2.0: Training a Commercial-Level Video Generation Model in $200k*，arXiv:2503.09642v3。

### 4.1 定位与最大卖点
- **\"$200K 训出 commercial-level 视频生成模型\"** —— 这是 Open-Sora 2.0 的核心论断与卖点。比 MovieGen / Step-Video-T2V **训练成本低 5–10×**。
- 11B 参数（initialize from FLUX.1）；T2V + I2V，最高 768×768 / 24 fps / 5 秒（128 帧）。
- **人评 win rate 在三个维度（视觉质量 / prompt 跟随 / 运动质量）至少 2 项胜过 HunyuanVideo / Step-Video-T2V / Hailuo / Vidu / Luma Ray2 / Runway Gen-3 Alpha 中的多数对手**。VBench 总分 84.34 仅落后 OpenAI Sora 0.69%（v1.2 时差距 4.52%）。
- **架构上不算激进创新**——主体借鉴 FLUX MMDiT；它的真正贡献是\"如何把训练成本压到极限\"的系统工程方法论。

### 4.2 模型规格（论文 Appendix C.1 Table 3，权威）

| 项 | 配置 |
|---|---|
| 总参数 | **11B**（继承 FLUX 的 11B 起点） |
| Dual-stream 层 | **19** |
| Single-stream 层 | **38** |
| Total layers | **57** |
| Model dim | **3072** |
| FFN dim | **12288** |
| Attention heads | **24**（head_dim=128） |
| **Patch size** | **2×2 (HunyuanVideo VAE 阶段) / 1×1×1 (Video DC-AE 阶段)** |
| Position | **3D RoPE** |
| Text encoder | **T5-XXL + CLIP-Large**（双 encoder，与 FLUX 一致） |
| 训练目标 | **Flow Matching**（SD3-style 速度预测）+ logit-normal `t` + resolution-aware shift |

### 4.3 Video DC-AE（关键创新）
> Open-Sora 2.0 提出了**视频领域第一个 4×32×32 / channel=128 的高压缩 VAE**——这是 LTX-2 之外少数几条把视频 VAE 做到 f32 的工作。

- **基础**：从 image DC-AE（Chen et al., 2024）扩展到视频。
- **结构（论文 Fig.3）**：encoder 5 个下采样块 + 3 个 EfficientViT block；decoder 对称。
  - 每个 encoder block 做 spatial 下采样；**block 4、5 加 temporal 下采样**（4× 时间压缩）。
  - **Pixel-shuffle 残差连接**（Space&Time→Channel pixel unshuffle + 通道平均）解决高压缩 VAE 的梯度传播问题（沿用 DC-AE 的核心机制）。
- **总压缩 4×32×32**，channel 选项：
  - **128 通道（最终采用）**：LPIPS 0.051 / PSNR 30.54 / SSIM 0.863。
  - 256 通道（重构更好但 channel 太高，DiT 适配慢）：LPIPS 0.049 / PSNR 30.78 / SSIM 0.872。
- **训练 loss（无 KL！沿用 DC-AE）**：
  1. 250k steps：`L = L1 + 0.5·LPIPS`
  2. +200k steps：`L = L1 + 0.5·LPIPS + 0.05·L_adv`
- 8 GPU × bs=1，256px × 32 帧 × 1:1 ratio 训练。
- **重要观察（论文 §4.3）**：作者提出 **information downsampling ratio** `D_info = D_T·D_H·D_W·C_in/C_out`，认为相似 D_info 的 VAE 重构性能相近（"信息压缩下界"）；**HW 压缩翻倍需要 channel ×4，但加 4× temporal 压缩 channel 不需增**（时间冗余度高）。

### 4.4 Token 数对比（论文核心数据，Appendix F.1）
> 同样是 5 秒 / 24fps / 768px 视频：

| 配置 | 总压缩 D_token | Token 数 |
|---|---:|---:|
| HunyuanVideo VAE 4×8×8 + patch 1×2×2 | 1024 | **76K** |
| Video DC-AE 4×32×32 + patch 1×1×1 | **4096** | **19K** |

→ **token 数 4× 减少**，inference 提速 10×，训练 forward+backward 提速 5.2×（768px / 128 帧 / bs 配置下）。

### 4.5 训练流程（极致工程化）

| 阶段 | 数据 | 分辨率 / 帧数 | iters | GPUs | GPU·day | 成本 |
|---|---:|---|---:|---:|---:|---:|
| Stage 1 (256px T2V) | 70M | 256² × 短 | 85K | 224 | 2240 | $107.5K |
| Stage 2 (256px T/I2V) | 10M | 256² × 短 | 13K | 192 | 384 | $18.4K |
| Stage 3 (768px T/I2V) | 5M | 768² × 128 帧 (CP=4) | 13K | 192 | 1536 | $73.7K |
| **Total** | | | | | **4160** | **$199.6K** |

按 H200 \$2/GPU/h 估算。

### 4.6 四条\"省钱\"原则（论文 §4.1 浓缩）
1. **Leverage open-source image model**：从 **FLUX.1（11B distilled）** 初始化 T2V，而非从 0 训。即使是 distilled 模型，也能作为有效起点。
2. **High-quality data**：高分辨段用更严格筛选；**256px 用 LLaVA-Video 标注，768px 用 Qwen 2.5 Max（更准、更少幻觉）**。
3. **Learn motion in low-res**：768px 训练比 256px 慢 40×（attention 二次复杂度），所以**绝大多数算力放在低分辨率学运动**，高分辨率只做 minimal finetune。
4. **I2V facilitates resolution adaptation**：观察到 \"**256→768 用 I2V 做 adaptation 比 T2V 高效得多**\"，因为 image 条件让模型只需专注 motion；所以**主推 I2V**，T2V 通过 \"**T2I (FLUX) → I2V**\" 的两段 pipeline 实现。

### 4.7 训练目标 / 调度
- Flow Matching（SD3 风格）：插值 `Xt = (1-t)X₀ + t X₁`，预测速度 `X₀ - X₁`。
- **Resolution-aware timestep shift**：`t ← α·t / (1+(α-1)·t)`，`α ∝ T·H·W`（高分辨率/长视频更受噪声干扰，要把 t 推到更小噪声端）。
- AdamW (β=0.9/0.999, ε=1e-15, no wd)；lr 5e-5 → 3e-5（前两阶段后期）→ 1e-5（Stage 3）；grad clip 1.0。
- **Multi-Bucket Training**（沿用 OpenSora 1.2）。

### 4.8 Conditioning（I2V/V2V 统一框架）
> 改进自 Open-Sora 1.2 的 mask-based conditioning。

- **新方法**：把条件 latent 沿 channel 维 concat（而不是替换），channel 数从 `k` 变到 `2k+1`（最后一通道是 task indicator mask）。
- 这样**所有时间步都有完整 noise 输入**，velocity prediction 一致。
- 支持的任务：image-to-video / video extension / image connection（通过 mask pattern 区分）。
- **Image condition dropout 12.5%** 兼容 T2V（dropout 时 condition 置零）。

### 4.9 Decoupled Guidance（推理）
单 CFG 的局限：image guidance 大了视频静态、text guidance 小了不跟 prompt。Open-Sora 2.0 把两者解耦：
```
v = v(∅,∅) + g_img·(v(∅,img) - v(∅,∅)) + g_txt·(v(txt,img) - v(∅,img))
```
默认 `g_img=3, g_txt=7.5`。

加上两条工程 trick：
- **Guidance oscillation**：前 10 步用 `g_img`，之后奇数步用 `g_img`、偶数步用 1（防 flicker）。
- **Dynamic image guidance scaling**：image guidance 在\"后面帧 + 早期 denoising step\"加强，linear scaling 实测最佳（Fig.8 热力图）。

### 4.10 Motion Score 控制
- 数据预处理时算每个 clip 的 motion score；训练时 append 到 caption 末尾，推理时可调（图 9 给出 score=1/4/7 的对比效果）。
- 与 OpenSora 1.x 一脉相承（caption append score）。

### 4.11 高压缩 AE Adaptation（实验性，未完全收敛）
作者尝试把训好的 11B 模型适配到 Video DC-AE（4×32×32），结论：
- **挑战 1**：高 channel latent 对扩散收敛不利（Theorem A.7：channel ×k 需 k⁵ 数据）。
- **挑战 2**：现有 VAE 训练框架很难为 video gen 优化 latent space 结构。
- **采取的策略**：
  1. **Latent Space Distillation**：训完 VAE 后，把第 3 层 latent 蒸馏对齐到 **DINOv2**（与 Qwen-Image-VAE-2.0 的语义对齐异曲同工，**比 Qwen-Image-VAE-2.0 早 ~2 个月**）。
  2. **重初化 input/output 层**做适配（PixArt 风格）。
  3. **优先训练 I2V**（同 §4.6 第 4 条）。
  4. **VAE 推理 tiling 复用 HunyuanVideo VAE 代码**。
- 训了 33 帧 17K iter + 128 帧 8K iter，loss 从 untrained 0.1 → 0.5（注：这里 loss 数字方向论文写得反了，意思是 fast model 还未达到原模型质量）。**模型已开源供社区研究**。

### 4.12 系统优化
- **ColossalAI** + H200（141GB） + PyTorch compile + Triton kernels。
- **VAE**：TP（按通道维切 conv 权重）。
- **MMDiT**：ZeRO-2 + Context Parallelism（CP）。
- 实测 Stage1/2 用 ZeRO-2 only → MFU **38.19%**；Stage 3 用 ZeRO-2 + CP=4 → MFU **35.75%**（与 LongCat 33–38% 同档）。

### 4.13 评测
- **VBench 84.34（Open-Sora 2.0）vs OpenAI Sora 85.03 vs HunyuanVideo 83.6 vs CogVideo 82.2 vs Open-Sora 1.2 79.8**。
- 100 prompts × 10 评估员盲测三维度，胜率多数维度 ≥ 50%，部分维度甚至胜过 Runway Gen-3 Alpha。

### 4.14 Insight（写给做 cost-effective video pretrain 的人）
1. **\"FLUX → 11B T2V\"**：从 image foundation model（即使 distilled）initialize 视频生成模型是被验证的高效启动方式（成本几乎减半）。
2. **\"先 256px 学运动，再 768px 用 I2V 简单 adapt\"** 是省钱的核心：低分辨率训练吞吐高 40×，I2V 把高分辨率适配难度也降下来。
3. **T2I → I2V 的两阶段 inference pipeline** 让 T2V 不需要单独训 T2V 模型——这是 \"主训 I2V\" 思路的自然结果（Wan / LTX 等也开始往这个方向）。
4. **Decoupled CFG (g_img + g_txt) + guidance oscillation + dynamic spatial-temporal scaling** 是 I2V 推理的工程性补丁，**任何 I2V 模型都可借鉴**。
5. **Video DC-AE (4×32×32, c=128, 无 KL, L1+LPIPS+adv)** 是开源里第一个验证可行的 f32 视频 VAE（虽然 LTX-2 用更激进的同压缩比，但 Video DC-AE 重构 PSNR 30.54 远胜 LTX-2 的 26.06）。
6. **D_info 守恒律**：HW 压缩翻倍 channel ×4，时间压缩 ×4 不增 channel——是 VAE 设计的简洁经验法则。
7. **Latent space DINOv2 蒸馏**（比 Qwen-Image-VAE-2.0 公布的语义对齐方案早 2 个月）佐证了\"语义对齐\"是高 channel VAE 的关键 trick。
8. **\$200K 极限训练**揭示了 \"data > compute\" 的实质：Stage 1 (256px) 占 54% 总成本拿到 70M 数据上的运动学习，Stage 3 高分辨率 finetune 只用 5M 数据 13K iter——**不要把高分辨率训练当成主战场**。

## 5. Open-Sora-Plan（北大袁粒组，2024.11 论文版 / v1.3）

> 论文：*Open-Sora Plan: Open-Source Large Video Generation Model*，arXiv:2412.00131。

### 5.1 定位
- 与 Open-Sora 同期但独立的另一个开源 Sora 复刻项目，强调**长视频 + 高分辨率 + 控制能力**。提出 3 个特色组件：WF-VAE、Skiparse Attention、双 Condition Controller（image / structure）。

### 5.2 Wavelet-Flow VAE (WF-VAE)
- **核心思想**：用多级 Haar 小波分解把视频 / 图像分到频域多尺度子带，**低频能量直接走"主能量通路"**注入到 conv backbone 的多个深度，作为残差信息流。
- 数学上：3 层 Haar wavelet（2 个 3D + 1 个 2D）即可得到 **4×8×8 压缩**。
- 训练 loss = `L_recon + λ_adv L_adv + λ_KL L_KL + λ_WL L_WL`；其中 **L_WL** 是约束 encoder/decoder 在第 2、3 层小波系数对称的"Wavelet Loss"，保结构一致。
- **Causal Cache**：把 conv 改成 causal 3D conv（kt-1 时间 padding 在头），分 chunk 推理时缓存尾部 `T_cache(m) = kt + m·T_chunk − st·⌊m·T_chunk/st + 1⌋` 帧——解决 tiling 推理 latent 不连续问题。这一思路与 HunyuanVideo VAE tiling、Wan-VAE causal 设计同时出现。
- 训练 3 stage：256² × 25 帧 → 256² × 49 帧（FPS 减半，更新 discriminator）→ 调小 λ_lpips=0.1。共 1.2M 步，8 NPU/GPU。

### 5.3 Joint Image-Video Skiparse Denoiser
- **2D 卷积 patchify**：`kt=1, kh=2, kw=2`（与 stride 一致），latent C → DiT 隐藏维度 D。
- **总压缩 = 4×8×8 × 1×2×2 = 4×16×16**。例如 93×512×512 输入 → 93→24（VAE 4×）→ 24×64×64 → patch 后 24×32×32 → 24576 tokens（论文原文）。
- Block 设计（典型 PixArt 风格）：pre-norm + Self-Attn (3D RoPE) + Cross-Attn (mT5-XXL) + FFN；AdaLN-Zero 把 timestep 映射成两组 (scale, shift, gate)。
- v1.2 起，**把 2+1D 替换为 Full 3D Attention**（论文反复强调"显著提升运动平滑度与视觉质量"），**第 1 层 + 最后 2 层（共 3 层）保留 Full 3D**，中间用 Skiparse（论文原文 "every layer except the first and last two layers"）。

### 5.4 Skiparse Attention（核心创新）
- 给定 sparse ratio k，sequence 长度变 1/k、batch ×k，**自注意力复杂度降到 1/k**，cross-attn 不变。
- 由 **Single Skip + Group Skip** 两个交替操作组成（详见论文图 5）：
  - **Single Skip**：把位置 [0, k, 2k, …]、[1, k+1, 2k+1, …]…分别打包成新序列做 attn。
  - **Group Skip**：先把相邻 k 个 token 分组，每组与"距离 k−1 组"的组连成新序列做 attn。
- **Average Attention Distance (AD_avg)** 量化"两个 token 至少要几次 attn 能互相影响"。论文理论：
  - Full 3D：1.000
  - 2+1D：~1.957
  - Skip+Window (k=4)：1.750
  - **Skiparse (k=4)：1.563**（更接近 Full 3D）
- 在 latent shape 24×32×32 实测 k=4 是计算-表达 trade-off 的甜蜜点，这是 v1.3 默认配置。

### 5.5 训练数据 / 流程
- **T2I pretrain**：先用 **Full 3D Attention** 在 256² 图上训 ~150k 步，然后**把 Full 3D 替换为 Skiparse**，tune ~100k 步（这种"先 dense 后 sparse"的训练顺序是该论文一个值得借鉴的工程 trick）。数据 = SAM + Anytext + Human-images。
- **T2I+T2V 联合 pretrain**：93×640×640，~200k 步，bs=1024，lr=2e-5。Image=SAM（1.2.0 起几乎都用 SAM），Video=Panda70M 原始版。
- **T2V finetune**：清洗 + recaption 后的 Panda70M + 高质量数据，93×352×640，30k 步，lr=1e-5，256 NPU/GPU bs=1024。
- 优化：v-prediction loss + zero terminal SNR + min-SNR weighting (γ=5)。

### 5.6 Condition Controller
- **Image Condition Controller**（统一 I2V / Transition / Continuation / Random）：
  - 输入额外 **mask** 与 **masked video**（与 latent noise concat 喂入 denoiser）。
  - mask 不走 VAE 编码，而用 **reshape**（避免 VAE 时间下采破坏 mask 精度）；masked video 走 VAE。
  - 抛弃了 SVD 等工作的"CLIP 语义 token cross-attn"做法——发现"语义注入"反而限制运动幅度。
- **Structure Condition Controller**（canny / depth / sketch）：
  - 用一个轻量 encoder + projector 把 control signal 编码成与 base model 每层 token 形状相同的 F_j，**直接 element-wise 加到 X_j**。
  - 比 ControlNet 复制半个模型（增加 ~50% 显存）便宜得多。

### 5.7 训练助手策略
- **Min-Max Token strategy**：不固定分辨率，而是固定 **每 global batch token 数**，按 `n = r_h·r_w·k²·s²` 的形式枚举 aspect ratio×scale。配合 Bucket Sampler 让 NPU/GPU 计算时长一致。
- **Adaptive Gradient Clipping**：用 EMA 算 grad norm 的动态阈值（3-sigma），异常 batch 直接丢弃。比固定阈值健壮。
- **Prompt Refiner**：训练一个 prompt 扩写模型，缓解训练/推理 prompt 长度与详尽度不一致问题。

### 5.8 Insight
- **"先训 Full 3D Attention，再蒸馏到 Skiparse"** 的训练顺序是高效利用稀疏注意力的工程范式，能避免直接训稀疏带来的难收敛。
- **Skiparse 的 Group Skip + Single Skip 交替**比传统 Skip+Window 在 AD_avg 上更接近 Full 3D，**架构层面比 SSTA / BSA 更"理论化"**（虽然实测 SSTA / BSA 的工程友好度更高）。
- **WF-VAE 的低频主能量通路 + Causal Cache** 是 VAE 设计的另一条路线，与 Wan-VAE / HunyuanVideo VAE 各有千秋。
- **抛弃语义注入，仅靠输入通道改动 + mask 来支持 I2V 等任务**，结论与 Wan2.1 后续的简洁路线一致。
- **Adaptive Gradient Clipping + Min-Max Token + Prompt Refiner** 都是 video 大模型训练的具体可复用工程方案。

## 6. HunyuanVideo（腾讯，13B，2024.12）

> 论文：*HunyuanVideo: A Systematic Framework For Large Video Generative Models*，arXiv:2412.03603。

### 6.1 核心 Insight
- **第一份"系统化"开源 video 基础模型报告**：覆盖数据→架构→scaling law→训练 infra→V2A/I2V/Avatar 应用。13B 是当时最大的开源视频模型。
- **scaling law 同时给出 T2I 与 T2V 两组系数**，强调"video model 必须先吃 image scaling law 的红利"。这一方法论被后续 Wan/LongCat/Qwen-Image 继承。

### 6.2 数据
- 五个分级视频训练集（256p→360p→540p→720p→SFT~1M），通过逐级抬高 PySceneDetect/TransNetV2、Laplacian、Dover 美学、光流、OCR、YOLOX-watermark 等过滤器阈值得到。
- **Structured Caption (JSON 格式)**：自研 VLM 给每个 image/video 输出 7 个维度（Short / Dense / Background / Style / Shot Type / Lighting / Atmosphere）+ 14 类相机运动 tag。训练时按 dropout/排列组合拼成不同 caption，提升泛化、防过拟合。

### 6.3 模型架构

#### 6.3.1 3D Causal VAE
- **从零训练**（不复用 image VAE），CausalConv3D。压缩 `T/4+1, H/8, W/8`，C=16。
- Loss = `L1 + 0.1·LPIPS + 0.05·GAN + 1e-6·KL`。
- Curriculum：低分辨率/短视频→高分辨率/长视频；随机 1~8 帧采样间隔提升高动态视频还原。
- 推理时空间-时间 tiling + 重叠区域线性融合，并通过随机开/关 tiling 的 finetune 解决"训练-推理不一致"伪影。
- 对比：HunyuanVideo VAE 在 256×256 ImageNet 上 PSNR=33.14（HunyuanVideo 1.0 论文 Table 1 自测；Qwen-Image-VAE-2.0 论文 Table 2 重测为 33.21，口径略不同），在 33×360×640 MCL-JCV 上 PSNR=35.39，**超过 FLUX-VAE / OpenSora 1.2 / CogvideoX-1.5 / Cosmos-VAE**。

#### 6.3.2 Diffusion Backbone（Hybrid Dual→Single Stream）
- 13B：20 dual-stream + 40 single-stream block。`dim=3072, ffn=12288, heads=24, head_dim=128`，3D RoPE 切 `(dt,dh,dw)=(16,56,56)`。
- "Dual→Single" 源自 FLUX：先让文/视频 token 各自走 modulation，再 concat 进 single-stream 做深度融合，作者强调"经实验在同等参数下显著优于 spatio-temporal 分离 attention"。
- **Full Attention**（不是 spatial+temporal 分离），统一 image/video，复用 LLM kernel。

#### 6.3.3 Text Encoder
- 用 **MLLM(Decoder-only) 替换 T5/CLIP**。原因：MLLM 视觉指令微调过的 feature 与图文对齐更好；具备零样本指令跟随；可借 system prompt 引导文本 attention。
- MLLM 是 causal attention，专门加 **bidirectional Token Refiner** 缓解单向 attention 信息不足。
- 仍保留 CLIP-Large 的最后非 padding token 作为全局摘要，加到 timestep embedding 上送入 dual/single block（global guidance）。

### 6.4 Scaling Law
- 自造 92M~6.6B 的 DiT-T2X 族。先在 image 上拟合 `N_opt = a1·C^b1, D_opt = a2·C^b2`：
  - Image: `a1=5.48e-4, b1=0.5634, a2=0.324, b2=0.4325`
  - Video: `a1=0.0189, b1=0.3618, a2=0.0108, b2=0.6289`
- 据此选 13B、约 5.8e7 PFLOPs（image 阶段）& 7.0e7 PFLOPs（video 阶段）；指出该方法可减少最高 5× 资源。

### 6.5 训练 / 推理加速
- Flow Matching + Logit-normal；**5D 并行**：TP + SP + CP(Ring Attention) + DP + ZeroCache，跑在腾讯 Angel 平台，自动容错率 99.5%；**多桶 (BT × BAR)** 时长 × aspect-ratio 建桶。
- **Time-step Shifting**：`t' = s·t / (1+(s-1)t)`。10 步 s=17、50 步 s=7。比 MovieGen linear-quadratic 调度更好。
- **Text-guidance Distillation**（CFG 蒸馏）≈ 1.9× 加速。

### 6.6 应用
- **V2A**：mel-spectrogram VAE + Triple-stream → Single-stream DiT，CLIP+T5 双 encoder，HifiGAN 解码。
- **I2V (token replace)**：参考图 latent 直接当第一帧 latent，timestep 设 0；额外把图过 MLLM 注入语义。
- **Avatar Animation**：reference latent 在通道维与噪声 latent concat；Audio (Whisper) 走 cross-attn，受 face-mask 约束；姿态以 3D-VAE 编码后 element-wise 加；表情用 VASA 隐式表征 + cross-attn（避免 ID leak）。

## 7. HunyuanVideo 1.5（腾讯，8.3B + VSR，2025.11）

> 论文：*HunyuanVideo 1.5 Technical Report*，arXiv:2511.18870。

### 7.1 与 1.0 的对比/升级点

| 维度 | HunyuanVideo (1.0) | HunyuanVideo 1.5 |
|---|---|---|
| 参数 | 13B（单阶段） | **8.3B DiT + VSR** 两阶段 |
| VAE | 4×8×8, C=16 | **4×16×16, C=32**（更激进的空间压缩） |
| 文本编码器 | MLLM + CLIP global token | **Qwen2.5-VL + Glyph-ByT5**（双语+字形） |
| 注意力 | Full Attention | **SSTA**（Selective + Sliding Tile Attention） |
| 优化器 | AdamW | **Muon**（Kimi K2 同款，半步数收敛到更低 loss） |
| 后训练 | CFG distillation | CT → SFT → **RLHF（I2V: online RL + MixGRPO；T2V: 先 DPO 再 online RL）** |
| 输出分辨率 | 720p 端到端 | 480p/720p DiT → **VSR 上采到 1080p** |

### 7.2 架构关键点
- **Unified DiT**：54 dual-stream block，dim=2048，ffn=8192，16 heads，head_dim=128。
- **I2V 双路条件**：(1) VAE latent 与 noisy latent **通道维 concat**（保细节）；(2) SigLip 语义 embedding 在序列维 concat（保语义）。引入 learnable type embedding 区分类型。
- **SSTA 稀疏注意力**（论文 Algorithm 1）：
  1. Q/K 切 3D block (`tile_t × tile_h × tile_w`)。
  2. **Selective mask**：`adaptive_pool` 拿 block 平均 → Q-K 相似度 score_s，K-K 冗余 score_r，`score = λ·s − β·r`，top-k 选块。
  3. **Sliding Tile mask**：以 `(w_t, w_h, w_w)` 为窗口的局部块。
  4. 两 mask 相与 → `flex_block_attention`。
  - 720p × 241 帧上**端到端较 FlashAttention-3 快 1.87×**；蒸馏阶段引入稀疏训练，质量损失最小。
- **Glyph-ByT5**：专门用于多语言文字渲染，是它能做精准字幕/字符的关键。(Glyph-ByT5 更像中间阶段的工程增强；当 text encoder 足够强、训练数据足够 text-rich、curriculum 做得足够好时，模型可以不需要显式 glyph encoder，参考 z-image、qwen-image 等图像生成模型)

### 7.3 训练流水线
- **8 个 Pretrain stage**（论文 Table 2，数据量数字"M=million、B=billion"，每阶段 task 见表中 Task 列）：
  - I 256p T2I 5B 张 → II 512p T2I 1B 张 → III 256p×16fps×2~10s 800M 视频，T2V/I2V/T2I 联合 → IV 480p×16fps 200M → V 720p×16fps 100M → VI 720p×24fps 100M → VII 480p/720p×24fps 1M（T2V CT）→ VIII 480p/720p×24fps 1M（I2V CT）。
- T2V 与 I2V 用同一最优 pretrain checkpoint 起步，分别做 CT (1M) + SFT。
- **RLHF**
  - I2V：100+ 类高美学图 + VLM 候选 prompt + 人工校验；reward 模型基于 VLM 覆盖 text/image/visual/motion 4 维；MixGRPO（混合 ODE-SDE 解算器）+ 多 seed/多 CFG 探索。
  - T2V：先 DPO（GSB 标注 N pair / prompt）建立基线，再做与 I2V 同款 online RL，因为现有 reward 难以分辨细粒度运动质量。

### 7.4 推理性能（H800×8，CFG distilled）
- 720p×121 帧：sparse attn 0.55 → **0.53 s/step**（含工程加速 26.4 s 全 50 步）。
- 720p×241 帧：sparse attn 1.94 → **1.17 s/step**，全 50 步 58.4 s。
- 13.6 GB 峰值显存即可跑 720p×121 帧端到端（pipeline + group offload + VAE tiling）。

### 7.5 Insight
- 8.3B 结合高压缩 VAE + sparse attn 即可与 27B MoE Wan2.2 相当甚至更优。**"小模型 + 强 backbone + 强后训练"** 是另一条与 MoE 路线并行的开源捷径。
- Glyph-ByT5 把"视频里写文字"这类硬任务的能力显著拉高。
- Muon 在视频生成首次大规模验证（半步数即可收敛）。

## 8. Wan2.1（阿里 Wan-AI，2025.03 论文 / 2025.02 开源）

> 论文：*Wan: Open and Advanced Large-Scale Video Generative Models*，arXiv:2503.20314。

### 8.1 模型规格

| 模型 | dim | ffn_dim | heads | layers | head_dim | input_dim | 任务 |
|---|---:|---:|---:|---:|---:|---:|---|
| 1.3B | 1536 | 8960 | 12 | 30 | 128 | 16 | T2V (480P) |
| 14B | 5120 | 13824 | 40 | 40 | 128 | 16 | T2V/I2V (480P+720P) |

代码（`Wan2.1-main/wan/modules/model.py`）确认：

- **Single-stream** 架构（cross-attention 注入文本，**不像 HunyuanVideo 走 dual→single hybrid**）。
- 每 block：Self-Attn (3D RoPE) + Cross-Attn (text) + FFN(2 层 Linear，**激活为 GELU(approximate='tanh')**，非 SwiGLU——见 `Wan2.1-main/wan/modules/model.py:271-273` 与 `Wan2.2-main/wan/modules/model.py:213`)；AdaLN modulation。
- **共享 MLP，每 block 独立 bias**（论文重点）：所有 block 共用一个 `MLP(SiLU+Linear)` 把 timestep embedding 映射到 6 个 modulation 参数；同时每个 block 学一组 distinct bias。论文称在同等规模下显著提升。
- **QK-Norm** RMSNorm；**3D RoPE** head 通道按 `c-2(c//3), c//3, c//3` 分给 T/H/W 三段。

### 8.2 Wan-VAE
- 3D Causal VAE，`vae_stride=(4,8,8)`，C=16。
- 论文宣称可"无限长 1080P 视频"端到端 enc/dec 不丢历史时间信息（causal + tiling 设计）。
- 在 SD3-VAE / FLUX-VAE / 同期开源 video VAE 中取得 SOTA 效率-质量平衡。

### 8.3 文本编码与多任务
- Text encoder = **umt5-xxl**（多语言 T5），`text_len=512`。代码中通过 `cross-attn` 注入。
- 可用 Dashscope (Qwen) / 本地 Qwen2.5(-VL) 做 prompt extension。
- 任务：T2V、I2V、FLF2V（首尾帧→视频）、T2I、VACE（统一编辑）。
- **首个开源生成可读中英文字幕的视频模型**（README "Visual Text Generation"）。

### 8.4 训练 / 数据
- 数据 4 步 hierarchical pipeline：基本/视觉质量/动作质量 → 256p/360p/540p/720p 4 个 dataset + SFT。
- 1.3B 版只需 8.19 GB 显存即可在 RTX 4090 上 4 分钟出 5 秒 480P。
- 推理：FSDP + xDiT (Ulysses + Ring) USP 并行；num_heads=12 不能整除 8，因此 1.3B 推荐 Ring，14B 推荐 Ulysses。

### 8.5 衍生工作
README 列出社区工作（Helios、VACE、FLF2V、Video-As-Prompt、LightX2V、HuMo、ATI、Phantom、UniAnimate-DiT、Wan-Move…）共同构成"以 Wan2.1 为底座"的庞大生态——开源 + Apache 2.0 + 1.3B 易上手共同的结果。

## 9. Wan2.2（阿里 Wan-AI，2025.07~2025.11）

继续引用 *Wan* 同一篇论文（演进版本），README 详细写出 2.2 的关键升级。

### 9.1 模型矩阵（来自 `wan/configs/*.py`）

| 模型 | 参数 | VAE | DiT 配置 | 任务 |
|---|---|---|---|---|
| **T2V-A14B** | 27B 总 / 14B 激活 (MoE 双专家) | Wan2.1-VAE (4,8,8) | dim=5120, ffn=13824, 40 heads, 40 layers, sample_shift=12, sample_steps=40, **boundary=0.875**, guide=(3.0,4.0) | T2V 480P+720P |
| **I2V-A14B** | 同上 | 同上 | sample_shift=5.0, boundary=0.900, guide=(3.5, 3.5) | I2V |
| **TI2V-5B** | 5B (dense) | **Wan2.2-VAE (4,16,16)** | dim=3072, ffn=14336, 24 heads, **30 layers**, fps=24, frame_num=121 | 文/图→视频 720P (1280×704) |
| **S2V-14B** | 14B + wav2vec2 + framepack | Wan2.1-VAE | adain=attn_norm；`audio_inject_layers=[0,4,8,...,39]` 共 12 层 cross-attn；`motion_frames=73` | Audio + 图 + (可选 pose) → 视频 |
| **Animate-14B** | 14B + face_encoder + relighting LoRA | Wan2.1-VAE | use_face_encoder=True, motion_encoder_dim=512, 20 步, guide=1.0 (CFG-distilled), 30 fps, 77 帧/段 | Animate / Replace mode |

### 9.2 三大核心创新

#### 9.2.1 MoE 双专家（A14B 灵魂）
- 把扩散过程按 **SNR (signal-to-noise ratio)** 切两段：
  - **High-noise expert**：t 大、SNR 低；负责整体布局与构图。
  - **Low-noise expert**：t 小、SNR 高；负责细节精修。
- 切换阈值 `t_moe` 定义在 SNR=SNR_min/2 处（代码上即 `boundary` 参数：T2V=0.875，I2V=0.900）。
- 总参 27B、单步激活 14B → 计算成本和 14B dense 几乎相同，但容量翻倍。
- **消融**（README "Introduction of Wan2.2"）：
  - Wan2.1（无 MoE）
  - Wan2.1 + High-noise expert（low 用 2.1）
  - Wan2.1 + Low-noise expert（high 用 2.1）
  - **Wan2.2 (full MoE)** ← 验证 loss 最低，分布最接近 GT。
- 这是迄今最有效的 **"把 LLM 的 MoE 思路套到 diffusion 时间步分工"** 实践之一。

#### 9.2.2 Wan2.2-VAE（高压缩 TI2V-5B 专用）
- 压缩比 `T×H×W = 4×16×16 = 64×`；DiT 再 patchify `1×2×2`，**总压缩 4×32×32**。
- 5B dense 即可在 4090（24G）上单卡 9 分钟生成 5 秒 720P@24fps，是当时最快的 720P@24fps 开源模型之一。
- 代码 `wan/modules/vae2_2.py` 仍是 CausalConv3D + RMS_norm + Resample 模式（与 Wan2.1 同族结构，但 stride 提到 (4, 16, 16)）。

#### 9.2.3 数据 / 美学双升级
- 较 Wan2.1：**+65.6% 图、+83.2% 视频**。
- 引入精细化美学标签（lighting / composition / contrast / color tone…），实现"电影级美学"可控生成。

### 9.3 拓展任务
- **S2V-14B**（音频驱动数字人/电影）：12 层 audio cross-attn 注入、`enable_framepack=True`（FramePack 长视频压缩）、`enable_adain=True` 走 attn_norm 注入身份；可接 pose video 做 pose+audio 双驱动。
- **Animate-14B**（角色动画与替换）：自带 face_encoder + motion_encoder_dim=512；replace 模式可加 `relighting_lora` 做光照重建。20 步 + CFG=1（蒸馏后）即可推理。

### 9.4 与 1.0 / 1.5 / 其它工作的差异
- HunyuanVideo 1.5 走"小 dense (8.3B) + 高压缩 VAE + 稀疏注意力"路线；Wan2.2 走"双专家 MoE 提容量"路线 + 同时也释放高压缩 5B。
- 二者论文互引（HV1.5 直接对比 Wan2.2 并指出 MoE 27B 总参带来的部署负担）。

## 10. LongCat-Video（美团 LongCat，13.6B，2025.10）

> 论文：*LongCat-Video Technical Report*，arXiv:2510.22200。

### 10.1 核心 Insight
1. **"用 Video-Continuation 任务做预训练，从而原生地把 T2V/I2V/Long-Video 统一为同一种问题"** —— 区分三种任务只是"条件帧数量"的不同：0 / 1 / 多。
2. **Block-Causal Attention + KV Cache**：让 condition 帧只与自身做 attention，不被噪声帧影响；condition 的 K/V 可缓存复用，**长视频生成里这是可工业化的关键 trick**。
3. **Coarse-to-Fine 时空两阶段（480p/15fps → 720p/30fps）+ Block Sparse Attention**，10× 端到端加速；同时质量比"原生 720p"还更好。
4. **Multi-Reward GRPO**（VQ / MQ / TA）配合 *max group std*、*Truncated noise schedule*、*Single-step SDE injection*、*Policy / KL reweighting* 四件套，把 GRPO 在 video 上跑稳。

### 10.2 模型架构（Table 1）
| 项 | 配置 |
|---|---|
| Layers | 48 |
| Hidden | 4096 |
| FFN | 16384 |
| Heads | 32 |
| AdaLN Embedding | 512 |
| Block 类型 | **Single-stream**：3D Self-Attn + Cross-Attn (text) + SwiGLU FFN，AdaLN-Zero |
| QK-Norm | RMSNorm |
| Position | 3D RoPE |
| VAE | **复用 Wan2.1-VAE**（4×8×8） |
| Patchify | 1×2×2 → 总 latent 压缩 4×16×16 |
| Text Encoder | umT5（中英多语言） |

> 这个结构非常贴近 Wan 系列；说明开源路线已收敛。

### 10.3 数据
- TransNetV2 + PySceneDetect 切片，FFMPEG 黑边裁剪。
- 多模型协同标注：**LLaVA-Video（基础时序-语义 caption）+ Tarsier2（细粒度时间事件）+ Qwen2.5-VL（cinematography / 风格）+ 自训相机分类器**。Caption 中英互译、长短摘要、风格随机拼接以增强多样性。
- 通过文本 embedding 聚类做无监督分类，平衡数据。

### 10.4 统一任务关键公式（论文 §3.2）

```
X_cond ∈ R^[B, N_cond, H, W, C]   ← clean 条件帧
X_noisy ∈ R^[B, N_noisy, H, W, C] ← 待去噪
X = [X_cond, X_noisy]            ← 沿时间拼接
t = [0_cond, t_noisy]            ← 条件帧时间步全设 0

X_cond  = Attention(Q_c, K_c, V_c)               # 不被 noisy 影响
X_noisy = Attention(Q_n, [K_c, K_n], [V_c, V_n]) # noisy 看得到 cond
```

→ N_cond=0/1/multi 即三任务自然切换；long video 通过滑窗追加新 cond 实现"无限长"。论文展示 1~4 分钟视频不掉色不退化的样例。

### 10.5 多奖励 GRPO（Algorithm 1）
- **GRPO 即"随机噪声搜索"** 的视角：在 flow-matching 中 `dR/dv ≈ -3/2·A_t·ε`（论文 Eq.3, 5）。
- 关键工程化：
  - **固定单步 stochastic timestep**：每个 prompt 共享初始噪声，仅在随机选定的一个 critical step 注入 SDE 噪声，其余步用 ODE。**精确归因奖励**。
  - **截断噪声 schedule**：`σ_t·sqrt(Δt)` 在阈值 τ=0.45 处截断，避免高噪段不稳定。
  - **Policy / KL re-weighting**：用 `λ_policy = sqrt(t / [Δt(1-t)])` 抵消大 shift / 小 Δt 导致的梯度消失。
  - **Max group std**：用所有 group 最大 std 做归一化，避免低 std group 给出不可靠 advantage。
- 三个奖励：
  - **HPSv3**：通用图文质量；分 HPSv3-general 与 HPSv3-percentile（顶 30% 帧避免时间不一致）。
  - **VideoAlign-MQ**：基于灰度视频微调，避免颜色偏好。
  - **VideoAlign-TA**：保留彩色，评估文本-视频对齐。
- 多 reward 不仅相互正则、防 reward hacking，且互补（论文图 9 显示单 HPSv3 会让模型变静止；motion reward 平衡之）。

### 10.6 Coarse-to-Fine + Block Sparse Attention
- **第一阶段** 480p×15fps；**第二阶段** trilinear 上采到 720p×30fps，再加 noise t_thresh=0.5 → 用 LoRA-finetuned refinement expert 5 步去噪。
- 同时支持 T2V/I2V/VC 的 refinement（条件帧高分辨率版直接 concat）。
- **Block Sparse Attention (BSA)**（论文图 12）：3D block 切分 → query block 与每个 key block 用 average 算相似度 → top-r → 仅这些 block 内做 dense attn。**保留 < 10% 计算几乎无损**。
- BSA + C2F：**480p×93f → 720p×93f 端到端 12.3×、480p×93f → 720p×189f 端到端 10.1×** 加速（论文 Table 2，相对于 native 720p×93f 50 步推理为基线，含两阶段 C2F + BSA + CFG-distill）。论文还实现了 ring-block-sparse 支持 context parallelism，BSA 已开源。

### 10.7 训练 infra
- DeepSpeed Zero2 + Context Parallel + Ring Attention + Activation Checkpointing；按 resolution 分桶；VAE feature cache 解决多 rank 计算泡沫。MFU 33–38%。
- Pretrain：5 阶段（256p T2I → 256p T2I+T2V → 256p+T2I+T2V+I2V+VC → 480p → 480p+720p）。
- VC 任务对条件帧加 per-frame 独立噪声以增强抗 color drift（borrow from Diffusion Forcing）。

### 10.8 评测亮点
- 内部 benchmark T2V Visual Quality 几乎与 Wan2.2 持平；Overall 高于 PixVerse-V5 / Wan2.2，但低于 Veo3。
- VBench 2.0 总分 62.11%，仅次 Vidu-Q1 与 Veo3。**Commonsense 维度 70.94% 领先所有方法**——这是其 long video pretrain + 大量物理/常识数据的红利。

## 11. LTX-2（Lightricks，2026.01）

> 论文：*LTX-2: Efficient joint audio-visual foundation model*，arXiv:2601.03233。仓库：`LTX-2-main`。

### 11.1 定位
- **首个 DiT-based 同时生成同步音频 + 视频** 的开源 audio-video foundation model。
- 以"production-ready"为目标，提供：text/image-to-video、video-to-video、audio-to-video、关键帧插值、retake（局部重生成）、HDR、Lipdub 等 10+ pipeline。

### 11.2 主模型规格（基于代码 `ltx_core/model/transformer/model.py` 与 README）
- LTX-2.3 主 checkpoint：**22B 参数**（dev 与 distilled-1.1）。
- 默认 transformer 配置：
  - Video：48 layers，32 heads × head_dim 128 = inner dim 4096，cross-attn dim 4096，positional max_pos=[20, 2048, 2048]（T,H,W）。
  - Audio：head_dim 64 × 32 heads = 2048 inner dim，audio_cross_attention_dim=2048。
- VAE：**LTX-Video / LTX-2 都用 f32c128**（HW 上 32× 压缩，比所有视频对手都激进），但代价是 reconstruction 弱（OmniDoc-TokenBench NED 0.36 vs Qwen-Image-VAE-2.0-f32c192 的 0.86）。仓库帧数限制 `8k+1`（即 9, 17, 25, … 97, 193），分辨率必须 32 的倍数 → 直接体现 f32 压缩。
- 文本编码器：**Gemma-3-12B-it (Q4 量化)**。

### 11.3 跨模态架构（`BasicAVTransformerBlock`，源码确认）
每个 block 同时含：
- `attn1` (video self-attn) / `audio_attn1` (audio self-attn)
- `attn2` (video cross-attn 文本) / `audio_attn2` (audio cross-attn 文本)
- **跨模态 cross-attn**（这是 LTX-2 与其它"音频做单向条件"的所有工作的根本差异）：
  - `audio_to_video_attn`（Q=video, K/V=audio）
  - `video_to_audio_attn`（Q=audio, K/V=video）
  - 各自 5×dim 的 `scale_shift_table_a2v_ca_audio / _video`（AdaLN-Single 4 + cross-modal 5）
- FeedForward / `audio_ff`，以及 `prompt_scale_shift_table` 在 `cross_attention_adaln=True` 时启用。

### 11.4 多模态指引（Multimodal Guidance）
README 中 `MultiModalGuiderParams`：
- **CFG**（cfg_scale 2~5）。
- **STG (Spatio-Temporal Guidance)**：扰动指定 transformer block（默认 `[29]` 第 29 块），引导生成更稳定时序。
- **Modality CFG**：把模型推离 unsynced 的视频-音频组合，对齐 AV。
- **Rescale**：把 guided 预测方差对齐到 conditional 预测，避免过饱和。
- **skip_step**：每 N 步跳过 guidance 加速。

video / audio 各有独立 guider 参数（音频默认 cfg 7.0、video 3.0；同时 `modality_scale=3.0`）。

### 11.5 推理 Pipeline 体系
README 列出 10 条 pipeline：
- **TI2VidTwoStages / -HQ**：默认两阶段（生成 → 空间×2 上采样），HQ 版用 res_2s 二阶 sampler 减步数。
- **DistilledPipeline**：8+4 步全程蒸馏 sigma，最快。
- **ICLora / KeyframeInterpolation / A2Vid / Retake / HDRICLora / LipDub**。
- 所有 two-stage pipeline 均依赖 spatial upsampler + Distilled LoRA + 主 22B checkpoint + Gemma-3。
- Retake 支持单独 regenerate video / audio 中的子时段，体现"audio-video 协同"。

### 11.6 优化
- FP8 量化两种策略（fp8-cast 通用、fp8-scaled-mm Hopper TensorRT-LLM）。
- xFormers / Flash-Attention 3 attention backend。
- `gradient_estimating_euler_denoising_loop`：从 40 步降到 20–30 步（gamma=2.0）。
- LoRA 体系：camera control（dolly-in/out/left/right、jib-up/down、static）、union-control、motion-track、pose、detailer、HDR、LipDub 等。

### 11.7 Insight
- **LTX-2 把音频提升为一等公民**，AV-Block 中 audio↔video 双向 cross-attn 是与 HunyuanVideo V2A、Wan2.2-S2V "音频是单向条件" 的根本差异。
- 极致空间压缩 (f32) 让 22B 模型可以在两阶段 + LoRA 控制下做近实时推理；代价是 VAE reconstruction 较弱，需要靠 spatial upsampler/refinement 弥补。

## 12. Qwen-Image（阿里 Qwen，20B MMDiT，2025.08）

> 论文：*Qwen-Image Technical Report*，arXiv:2508.02324。

### 12.1 定位与卖点
- **图像基础模型**，强调 **复杂文字渲染**（多行、长段落、中英文/小语种）和 **指令编辑（TI2I）的语义+视觉一致性**。
- AI Arena 实测排进 closed-source API top tier；GenEval / DPG / OneIG 等多榜领先。

### 12.2 架构（Table 1）

| 模块 | 配置 |
|------|------|
| **MLLM (Qwen2.5-VL)** | ViT 32 层（head_size 80, heads 16），LLM 28 层（heads 28, KV 4），inter 18944 — **冻结**作为条件编码器。最后一层 hidden state 作为 user input 表征。 |
| **VAE** | Wan-2.1-VAE 架构改：**single-encoder + dual-decoder**。Encoder 共享（image+video 通用），冻结；只 finetune image decoder（在 PDF/PPT/海报+合成段落上），仅用 recon + LPIPS（无 GAN）。f8c16，8×8 patch。 |
| **MMDiT** | 60 层 dual-stream MMDiT，hidden=**3072** (24 heads × 128 head_size) / FFN inter=**12288** / patch=2。**~20B 参数**（论文 Table 1）。 |
| **Norm** | QK-Norm 用 RMSNorm，其它用 LayerNorm。 |
| **Position** | **MSRoPE (Multimodal Scalable RoPE)**：把 text token 视作 2D 张量，沿图像对角线"插入"，相比 Seedream-3 的 Scaling-RoPE 不会让某行 text 与 image 同构造成混淆，又能享受图像分辨率 scaling 的优势。 |

### 12.3 数据
- 4 类：Nature 55%、Design 27%、People 13%、合成 5%。
- 7 阶段过滤管线：S1 基础（broken/size/dedup/NSFW）→ S2 质量（rotation/clarity/luma/saturation/entropy/texture）→ S3 图文对齐（Raw/Recap/Fused 三种 caption + Chinese-CLIP & SigLIP-2 过滤）→ S4 文字渲染（中/英/其他/无文 4 拆分 + 合成数据）→ S5 高分辨率（640p quality+aesthetic+abnormal）→ S6 类别平衡 + 人像增强（recategorize 为 General/Portrait/Text Rendering）→ S7 多尺度 (640p+1328p) 平衡训练。
- **数据合成 3 策略**（专攻文字渲染）：
  1. Pure rendering：在干净背景上印文字，整段不能渲染则丢弃，保证 char-level 保真。
  2. Compositional rendering：把文字"印"到纸/木板等物体并合成到场景，VL Captioner 自动写 caption。
  3. Complex rendering：基于 PPT/UI 模板程序化替换占位文字，覆盖多行、布局、字体、颜色。

### 12.4 训练（多阶段策略）
- Resolution 256² → 640² → 1328²；Text rendering Non-text → Text；Data quality Massive → Refined；Distribution Unbalanced → Balanced；Real-only → Real+Synthetic。

### 12.5 Producer-Consumer 训练框架
- **Producer**：CPU 端做 VAE 编码 + I/O，按分辨率分桶进 location-aware store。
- **Consumer**：GPU 端，TP=4 + DP，HTTP RPC 异步零拷贝拉数据。
- 用 **Megatron-LM**；混合并行（DP + 4-way TP；多头自注意做 head-wise 并行）。
- 经验：Activation Checkpointing 省 11.3% 显存却让 iter time × 3.75，最终关闭只用分布式优化器；all-gather 用 bf16，reduce-scatter 用 fp32。

### 12.6 后训练
- **SFT**：层次化语义类目人工精选数据，强调清晰、细节、明亮、写实。
- **RL**：
  - **DPO（大规模）**：在 flow-matching loss 基础上构造 preference pair（Eq.3 给出 Diff_policy / Diff_ref / sigmoid-log），DPO 可直接利用 multi-seed 生成 + 标注。
  - **GRPO（小规模 Flow-GRPO 风格 fine-grained）**：把 ODE 采样改 SDE（Eq.7），KL 闭式解（Eq.8），用 reward model 评分。
- **TI2I 多任务**：把 input image 通过 ViT 抽 visual patch token 与 text token 拼接进 text stream；同时把 VAE latent 拼到 image stream（沿 sequence dim concat）；扩展 MSRoPE 增加 frame 维区分多图。**dual conditioning（语义 + 像素）** 是其 editing 一致性的关键。

### 12.7 Insight
- **MSRoPE 是 MMDiT + 高分辨率 scaling 的优雅解** —— 解决了 Seedream-3 Scaling-RoPE 中文字与图像某行 RoPE 同构的问题。
- "**冻 encoder + 只 finetune decoder**" 配 LPIPS-only 的 VAE 训练，让小段中文文字 reconstruction 大幅改善。
- "VAE latent 进 image stream + VLM patch token 进 text stream" 是后续 Qwen-Image-2.0 与 LTX-2 IC-LoRA 系列的"统一 conditioning" 思路源头。

## 13. Qwen-Image-2.0（阿里 Qwen，2026.05）

> 论文：*Qwen-Image-2.0 Technical Report*，arXiv:2605.10730。

### 13.1 与 1.0 的核心差异

| 维度 | Qwen-Image (1.0) | Qwen-Image-2.0 |
|------|------------------|----------------|
| 文本/条件编码 | Qwen2.5-VL | **Qwen3-VL** |
| 主架构 | dual-stream MMDiT | **Unified-stream MMDiT**（图文同序列） |
| Modulation | AdaLN（含 bias） | **去 bias 的纯乘性 modulation `h' = αh`** |
| MLP | 标准 MLP | **SwiGLU**（缓解 massive activation） |
| 位置编码 | MSRoPE | MSRoPE（保留） |
| VAE | f8c16（双解码器） | **f16c64**（残差 AE + 64 通道 + 语义对齐损失） |
| 数据 | 7 阶段 | **6 阶段**（256p → 256p+TI2I → 512p+TI2I+合成 → 512/1024p+TI2I → 多尺度 2048p → SFT） |
| 训练 | 多阶段 | Pretrain (700K, lr 1e-4) → CPT (250K, lr 2e-5, T2I/TI2I = 7:3) → SFT (10K, lr 1e-5) |
| 蒸馏 | — | **DMD（Distribution Matching Distillation）→ 4-NFE 学生**，与 40 步教师肉眼难分 |
| RL | DPO + GRPO | **Hybrid CFG-RLHF**：rollout 阶段用 CFG 拿好样本，policy 优化只对 conditional 分支求 grad（避免对 uncond 浪费算力） |
| Reward 维度 | aesthetic / alignment | **5 类**：T2I 美学 / 图文对齐 / 人像；TI2I 指令遵循 / 视觉一致性 |
| Prompt Enhancer | 无 | **PE 模块**（基于 Qwen3.5-9B），用"逆向工程"构造 short→fine 数据，SFT + GRPO；CoT 化恢复 |
| 数据飞轮 | — | **Closed-loop Data Flywheel**：评估 → 错误归因（RL/Pretrain/PE 三轨）→ 自动数据增强 + 人工核验 → 下一轮 |

### 13.2 高压缩 VAE 设计要点
- **f16c64**：把 8× 压缩翻倍到 16×，但用更大 latent 通道维 64 弥补信息瓶颈（保持 `C·H·W/f²` 与 baseline 同量级）。
- 引入**残差自动编码器**（DC-AE 思路）保留细粒度。
- 借鉴 **VA-VAE**：在常规 recon+LPIPS 上加**语义对齐 loss**（latent 对齐到一个 semantic encoder 的特征），并采用 **dynamic alignment**（早期严约束、后期放松）。
- **去 GAN**（discriminator 信号已无效）。
- VAE PSNR/SSIM 与 f8c16 SOTA 持平甚至略好（论文 Table 1）。

### 13.3 LMArena 测评
- T2I 排名 #9 / 中文 #1，ELO 1168，超过 Nano Banana。
- 在 *photorealism / portraits / text rendering / 商业设计* 上较 1.0 全面提升 60+ ELO。

### 13.4 Insight
- "**统一 stream + MSRoPE + 去 bias modulation**" 让模型同时支持任意张多图输入，是统一 T2I 与编辑、多图编辑的关键架构动作。
- **Hybrid CFG-RLHF**：CFG 只在 rollout 用、policy 不优化 uncond，给出"既要质量又要算力"的折衷，是 GRPO 在大模型扩散上的实用工程。
- **DMD 4-NFE** 在 T2I + 编辑统一模型上验证可行，为高质量低延迟生成铺路。

## 14. Qwen-Image-VAE-2.0（阿里 Qwen，2026.05）

> 论文：*Qwen-Image-VAE-2.0 Technical Report*，arXiv:2605.13565。

### 14.1 解决的根问题
**高压缩比 / 高重构 / 高 diffusability** 的"三难"——传统 f8 不再够（DiT 复杂度 O(L²)，f8 在高分辨下吃不消），单纯加大 channel 又让 latent 难以扩散。

### 14.2 套件配置（Table 1）

| 模型 | f | C | 残差 | enc/dec 隐藏 | 层数 | Enc/Dec 参数 |
|------|---|---|------|-------------|-----|-------------|
| f16c64 | 16 | 64 | GSC | 96/144 | 5 | 76M / 248M |
| f16c128 | 16 | 128 | GSC | 96/144 | 5 | 76M / 248M |
| f32c128 | 32 | 128 | GSC | 96/144 | 6 | 77M / 250M |
| f32c192 | 32 | 192 | GSC | 96/144 | 6 | 78M / 250M |

### 14.3 关键 insight
1. **Global Skip Connection (GSC)**：对比 NSC / LSC，GSC 直接从输入像素经 *Space-to-Channel* 折叠到深层 latent，"绕过"早期下采样，给网络一个高频残差通道。f16c64 对比实验显示 GSC 显著加速收敛、PSNR 上抬数 dB。
2. **Attention-Free Backbone**：自注意力 O(N²) 在高分辨完全是瓶颈；移除后无明显性能损失。
3. **非对称 Encoder/Decoder**：Encoder 轻量（76M）→ DiT 训练时 latent 抽取代价低；Decoder 重（248M）→ 保真。
4. **去 KL + 去 GAN**：KL 与"语义对齐"竞争（语义特征不一定 Gaussian），删除让 latent 更可生成；训练 budget 足够时 L1 + LPIPS 已能产生锐利结果，删 GAN 提稳定性。
5. **语义对齐**：
   - 选 **DINOv2-L** 作为对齐目标（实测优于 DINOv3 / MAE / PE-Spatial）。
   - 对齐 **中间层** 而不是末层（中间层空间图更平滑、更易对齐）。
   - 双 loss：**Marginal Cosine Similarity** + **Marginal Distance Matrix Similarity**（保持相对空间关系），分别带 margin。
   - 训练阶段："严对齐 → 渐进放松"。
6. **训练数据**：billion-scale + 高 OCR 密度文档（PDF/PPT/海报/网页 + 自合成不同字号 5–20 px 的渲染图，文字叠在自然背景上）。

### 14.4 下游评测
- **OmniDoc-TokenBench**（自创），用 PP-OCRv5 跑全页 OCR + NED 直接量"可读性"。**核心创新点**：用 reconstructed vs original 都过 OCR 后的 NED，自然抵消 OCR 自身偏置。
- **结果**（Table 3）：
  - Qwen-Image-VAE-2.0-**f16c128** NED **0.9617**，**首个 f16 VAE 超过所有 f8 VAE 的文字保真**（FLUX.1-dev 0.9546）。
  - **f32c192** NED **0.8555**，超过多个 f16 baseline；同压缩比下大幅领先 LTX-2 (0.3569) / HunyuanImage-2.1 (0.4895) / LTX-Video (0.5651)。
- **Diffusability**（Table 2，SiT-XL ImageNet 80 epoch w/o CFG）：
  - f16c64 IS=102.76 / gFID=9.52；f16c128 IS=92.42 / gFID=10.29；远胜 Cosmos-CI16x16 / VAVAE / Stepvideo / FLUX.2-dev 等同压缩比同行。

### 14.5 启示
- 验证了 "f16/f32 是可行的" 且**通过架构 (GSC + 高 channel) + 语义对齐**就能解三难问题，**不需要 KL / GAN**。
- 成功被装进 Qwen-Image-2.0（其 VAE 即本套件中间变体），**端到端佐证**了 latent space 在大模型生成里的关键作用。

---

## 15. 横向对比与系列演进

### 15.1 VAE 与 Patchify 联合压缩对比（重点）

<!-- > 用户特别要求 double-check 的部分：transformer 实际看到的 token 数量取决于 **VAE 压缩 × DiT patchify**。下表对所有 13 个工作做完整列示，两个数都给。 -->

| 工作 | VAE 压缩 (T·H·W) | VAE 通道 C | DiT patch (T·H·W) | **总压缩 (T·H·W)** | 720P×121 帧 token 数 ≈ |
|------|-----------------|----:|------------------|------------------|---------------------:|
| MovieGen Video (30B) | **8×8×8** | 16 | 1×2×2 | **8×16×16** | 768²×256 帧 ≈ 73K（论文原文）|
| Open-Sora 1.2 (1.1B) | 4×8×8（2D+3D 串联） | 4 | 1×2×2 | **4×16×16** | ~108K |
| **Open-Sora 2.0 (11B)** 默认 | **4×8×8（HunyuanVideo VAE）** | 16 | **1×2×2** | **4×16×16** | 5s/24fps/768px ≈ **76K**（论文原文）|
| **Open-Sora 2.0 (11B)** 实验 | **4×32×32（自训 Video DC-AE）** | **128** | **1×1×1** | **4×32×32** | 5s/24fps/768px ≈ **19K**（论文原文，4× 减少）|
| Open-Sora-Plan v1.3 | 4×8×8（WF-VAE） | 16 | 1×2×2 | **4×16×16** | ~108K（论文 93×512×512 → 24576 tokens）|
| HunyuanVideo (13B) | 4×8×8 | 16 | 1×2×2 | **4×16×16** | ~108K |
| HunyuanVideo 1.5 (8.3B) | 4×16×16 | 32 | 1×2×2（推断；论文未明示）| **4×32×32** | ~27K |
| Wan2.1 / Wan2.2-A14B | 4×8×8（Wan-VAE） | 16 | **1×2×2**（代码 patch_size=(1,2,2)）| **4×16×16** | ~108K |
| Wan2.2-TI2V-5B | 4×16×16（Wan2.2-VAE） | 48 | 1×2×2 | **4×32×32** | ~27K |
| LongCat-Video (13.6B) | 4×8×8（复用 Wan2.1-VAE） | 16 | 1×2×2 | **4×16×16** | ~108K |
| LTX-2 (22B) | **8×32×32**（VAE 内置 patch_size=4 + stride 8×4×4 = 8×32×32）| 128 | **1×1×1**（patchifier patch_size=1）| **8×32×32** | ~14K |
| Qwen-Image (20B) | 1×8×8（image f8） | 16 | 2×2 | **1×16×16 等效** | 1024² 图 → 4096 tokens |
| Qwen-Image-2.0 | **1×16×16**（image f16） | 64 | 2×2 | **1×32×32 等效** | 1024² 图 → 1024 tokens；2K 图 → 4096 tokens |
| Qwen-Image-VAE-2.0 套件 | 1×16×16 / 1×32×32 | 64/128/192 | — | — | — |

**关键观察：**
1. **2024–2025 年开源主流的"4×16×16"几乎成了标配**（HunyuanVideo / Wan2.1 / LongCat / Open-Sora 1.2 / Open-Sora 2.0 默认 / Open-Sora-Plan v1.2/1.3 全部命中）。
2. **2025–2026 年的"高压缩浪潮"是 4×32×32**（HunyuanVideo 1.5 / Wan2.2-TI2V-5B / **Open-Sora 2.0 Video DC-AE 实验版**），相当于**每 transformer token 从覆盖 4 帧 × 256 像素扩到 4 帧 × 1024 像素**，token 数 ÷4。
3. **MovieGen 走另一条路：VAE 直接压 8×8×8**（temporal 一步压到 8×），DiT patch 再 2×2，等效 8×16×16；这是闭源大模型敢用的路线（30B 算力支撑长 token 序列）。
4. **LTX-2 极致：8×32×32**——但代价是 VAE 重构质量（OmniDoc NED 仅 0.36），需要靠 spatial upsampler 弥补。
5. **Open-Sora 2.0 同时验证两条路**：默认 HunyuanVideo VAE 4×8×8（已收敛、质量好）+ Video DC-AE 4×32×32（可行性 demo，未完全收敛）——这是首次开源工作系统对比 token 数 4× 差异下的训练/推理速度（5.2× 训练加速、10× 推理加速）。
6. **图像 VAE 主流从 f8c16 → f16c64 → f32c128/192**，channel 翻倍以补偿空间压缩。
7. **几乎所有视频 DiT 都用 (1,2,2) patch**——即时间不再 patch（VAE 已经压过），空间再 2×2 折一次。**两个例外是 LTX-2 与 Open-Sora 2.0 (Video DC-AE)**：当 VAE 已是高压缩时，patch=1 训练反而更稳定（Sana 的发现）。

### 15.2 DiT 架构主参数横向对比

| 工作 | Layers | Hidden dim | FFN dim | Heads | Head dim | 特殊设计 |
|---|---:|---:|---:|---:|---:|---|
| MovieGen Video 30B | **48** | **6144** | **16384** | **48** | 128 | LLaMa3-style，bi-dir attn，factorized learnable PE |
| Open-Sora 1.2 (1.1B) | (PixArt-α 28 层 + 时间 attn) | 1152 | 4608 | 16 | 72 | STDiT (空间-时间分离 attn)，3D RoPE for temporal，QK-Norm |
| **Open-Sora 2.0 (11B)** | **19 dual + 38 single = 57** | **3072** | **12288** | **24** | **128** | FLUX-style hybrid MMDiT，3D RoPE，从 FLUX.1 init |
| Open-Sora-Plan v1.3 | (~32 层级别) | — | — | — | — | Cross-DiT + **Skiparse Attn k=4**，3D RoPE，AdaLN-Zero，第 1 层 + 最后 2 层 Full 3D |
| HunyuanVideo 13B | 20 dual + 40 single = **60** | 3072 | 12288 | 24 | 128 | Hybrid Dual→Single, Full attn, MLLM+CLIP |
| HunyuanVideo 1.5 8.3B | **54** dual-stream | 2048 | 8192 | 16 | 128 | SSTA 稀疏注意力，Muon |
| Wan2.1 1.3B | 30 | 1536 | 8960 | 12 | 128 | shared MLP + per-block bias |
| Wan2.1 14B / Wan2.2-A14B | 40 | 5120 | 13824 | 40 | 128 | 同上；Wan2.2 加 MoE 双专家 |
| Wan2.2-TI2V-5B | **30** | 3072 | 14336 | 24 | 128 | dense，更高 FFN-to-hidden 比 |
| LongCat-Video 13.6B | **48** | 4096 | 16384 | 32 | 128 | Single-stream + cross-attn + Block-Causal Attention（条件帧不被 noisy 影响）+ KV Cache |
| LTX-2 (Video 22B) | **48** | 4096 (32 heads × 128) | — | 32 | 128 | AV-Block (audio↔video 双向 cross-attn) |
| Qwen-Image 20B | 60 dual-stream MMDiT | 3072 | 12288 | 24 | 128 | MSRoPE，dual stream（hidden=24×128，FFN=12288，论文 Table 1）|
| Qwen-Image-2.0 | (主体 MMDiT) | — | — | — | — | unified stream + 去 bias modulation + SwiGLU |

**观察：**
- **head_dim=128** 几乎是行业默认（GPU 优化友好）。
- 30B+ 大模型都倾向 **48 层**（MovieGen / LongCat / LTX-2）；13B 级走 40 层（Wan / HunyuanVideo single 段）。
- **Open-Sora 2.0 与 HunyuanVideo 13B 的架构高度相似**（Open-Sora 2.0 是 19+38=57 层、HunyuanVideo 是 20+40=60 层；都是 3072 dim / 24 heads / 128 head_dim / FFN 12288），核心差异是：(1) Open-Sora 2.0 init from FLUX 11B 而 HunyuanVideo 从头训；(2) Open-Sora 2.0 用 T5+CLIP（沿用 FLUX）而 HunyuanVideo 用 MLLM+CLIP。
- **FFN/hidden 比例**：传统 4× → MovieGen 2.67× → Wan2.2-TI2V 4.67×（更接近 LLaMa SwiGLU 配比）。

### 15.3 VAE 重构质量对比矩阵

> **重要口径说明**：下面分两张子表。Qwen-Image-VAE-2.0 论文 Table 2/3 把所有 VAE（包括视频 VAE）当**图像 VAE 单帧重构**评测，因此其压缩比只看 H/W 维（"f8/f16/f32"），所有视频 VAE 的时间维压缩在该评测里被忽略；Open-Sora 2.0 论文 Table 1 则用**视频片段**评测，时间维压缩参与计算。两套数据**不可直接换算**，因此分开列。

#### 15.3.1 图像 VAE 单帧重构（Qwen-Image-VAE-2.0 论文 Table 2/3 口径，仅 H/W 压缩）

> 此表中的"压缩"列只反映 H/W 维（论文记号 f8 = 1×8×8 单帧；f16 = 1×16×16；f32 = 1×32×32）。视频 VAE 的实际压缩比含时间维下采样（见 15.3.2）。

| VAE | 单帧压缩 (1·H·W) | 通道 | PSNR ImageNet | OmniDoc NED |
|----|--------------|----:|--------------:|------------:|
| FLUX.1-dev | 1×8×8 (f8) | 16 | 32.84 | 0.9546 |
| HunyuanVideo-VAE（按图像评测）| 1×8×8 (f8) | 16 | 33.21 | 0.9266 |
| Wan2.1-VAE（按图像评测）| 1×8×8 (f8) | 16 | 31.29 | 0.8021 |
| Qwen-Image (1.0) VAE | 1×8×8 (f8) | 16 | 33.42 | 0.9073 |
| HunyuanVideo-1.5 VAE（按图像评测）| 1×16×16 (f16) | 32 | 31.18 | 0.6938 |
| HunyuanImage-3.0 VAE | 1×16×16 (f16) | 32 | 31.08 | 0.7753 |
| Wan2.2-VAE（按图像评测）| 1×16×16 (f16) | 48 | 31.30 | 0.8310 |
| Stepvideo-T2V VAE（按图像评测）| 1×16×16 (f16) | 64 | 31.54 | 0.8838 |
| FLUX.2-dev VAE | 1×16×16 (f16) | 128 | 34.34 | 0.9535 |
| **Qwen-Image-VAE-2.0-f16c128** | 1×16×16 (f16) | 128 | **35.90** | **0.9617** |
| HunyuanImage-2.1 VAE | 1×32×32 (f32) | 64 | 28.67 | 0.4895 |
| LTX-Video VAE（按图像评测）| 1×32×32 (f32) | 128 | 29.57 | 0.5651 |
| LTX-2 VAE（按图像评测）| 1×32×32 (f32) | 128 | 26.06 | 0.3569 |
| **Qwen-Image-VAE-2.0-f32c192** | 1×32×32 (f32) | 192 | 31.13 | **0.8555** |

#### 15.3.2 视频 VAE 视频片段重构（Open-Sora 2.0 论文 Table 1 口径，时间维参与压缩）

| VAE | 视频压缩 (T·H·W) | 通道 | LPIPS↓ | PSNR↑ | SSIM↑ |
|----|--------------|----:|-------:|------:|------:|
| Open-Sora 1.2 VAE | 4×8×8 | 4 | 0.161 | 27.50 | 0.756 |
| Stepvideo-T2V VAE | 8×16×16 | 64 | 0.082 | 28.72 | 0.818 |
| HunyuanVideo VAE | 4×8×8 | 16 | 0.046 | 30.24 | 0.856 |
| **Open-Sora 2.0 Video DC-AE** | **4×32×32** | **128** | 0.051 | **30.54** | 0.863 |
| **Open-Sora 2.0 Video DC-AE** | **4×32×32** | **256** | 0.049 | **30.78** | 0.872 |

> **视频 VAE 的真实压缩比**：HunyuanVideo VAE 是 4×8×8（不是 1×8×8）；Wan2.1-VAE / LongCat 复用版同样是 4×8×8；HunyuanVideo-1.5 VAE 是 4×16×16；Wan2.2-VAE 是 4×16×16；LTX-Video / LTX-2 VAE 是 **8×32×32**（含 VAE 内置 patch=4 与后续 stride，见代码 `LTX-2-main/.../video_vae.py` 注释 "F'=1+(F-1)/8, H'=H/32, W'=W/32"）。15.3.1 子表里写它们的"1×H×W"只是因为 Qwen-Image-VAE-2.0 论文用单帧评测口径。

**结论：**
- f8 → f16 → f32 是行业明确的方向，但**单纯提压缩比、不加 channel/不用语义对齐 → 文字直接崩**（LTX-2 0.36，HunyuanImage-2.1 0.49）。
- 最优配方：**高 channel (≥64) + GSC 残差 + DINOv2 中间层语义对齐 + 删 KL/GAN**。
- **Open-Sora 2.0 Video DC-AE 在 4×32×32 这个高压缩档表现亮眼**（PSNR 30.54-30.78，远胜 LTX-2 的 26.06，与 Qwen-Image-VAE-2.0-f32c192 的 31.13 持平），证明\"DC-AE 残差 + EfficientViT + 无 KL\"在视频 VAE 上同样有效；但作者自承尚未在 video diffusion 训练上完全收敛。
- 视频 VAE 在文字保真上**普遍弱于图像 VAE**——视频 VAE 要兼顾时间一致性。
- Wan2.1-VAE 是当下最被复用的视频 VAE（Wan2.2-A14B、LongCat-Video、Wan2.2-S2V/Animate 都用它）。

### 15.4 视频模型架构选择对比

| 工作 | dual/single stream | text 注入 | 注意力 | VAE 起源 | 文本编码器 |
|-----|-------------------|----------|-------|---------|-----------|
| **MovieGen Video 30B** | **single (LLaMa3-style)** | **cross-attn**（concat 三 encoder 输出） | Full **bi-dir** | 自训 TAE 8×8×8 | UL2 + Long-MetaCLIP + ByT5 |
| **Open-Sora 1.2** | single (PixArt-α + 时间 attn) | cross-attn | **Spatial / Temporal 分离** | 2D VAE × 3D 时间 VAE 串联 4×8×8 | T5-XXL |
| **Open-Sora 2.0 (11B)** | **dual+single hybrid (FLUX 风格)** | dual-stream + cross-attn | Full | HunyuanVideo VAE / 自训 Video DC-AE | T5-XXL + CLIP-Large |
| **Open-Sora-Plan v1.3** | single (Cross-DiT) | cross-attn | **Skiparse k=4 + 首尾 Full 3D** | WF-VAE 4×8×8 | mT5-XXL |
| HunyuanVideo (1.0) | dual→single hybrid | dual stream + global CLIP | Full | 自训 4×8×8 | MLLM (decoder-only) + CLIP |
| HunyuanVideo 1.5 | dual stream | dual stream + ByT5 字形 | **SSTA 稀疏** | 自训 4×16×16 | Qwen2.5-VL + Glyph-ByT5 |
| Wan2.1 / Wan2.2-A14B | single stream + cross-attn | cross-attn | Full | Wan-VAE 4×8×8 | umT5 |
| Wan2.2-TI2V-5B | single stream | cross-attn | Full | **Wan2.2-VAE 4×16×16** | umT5 |
| LongCat-Video | single stream + cross-attn | cross-attn | Full + **Block-Causal + Block Sparse**（refinement） | 复用 Wan2.1-VAE | umT5 |
| LTX-2 | **dual modal block (AV)** | text cross-attn / a↔v cross-attn | Full + STG perturb | f32c128（VAE 内带 patch=4）| Gemma-3-12B |
| Qwen-Image | dual stream MMDiT | 文本 stream + image VAE stream | Full | f8c16 (Wan-2.1 改) | Qwen2.5-VL |
| Qwen-Image-2.0 | unified stream MMDiT | 同序列 | Full | **f16c64** | Qwen3-VL |

**架构演进的几条主线：**
1. **Single-stream + cross-attn**：MovieGen / Open-Sora 1.2 / Open-Sora-Plan / Wan / LongCat 都走这条；工程简洁、易扩任务。
2. **Hybrid Dual→Single (FLUX 引入)**：HunyuanVideo 系列、**Open-Sora 2.0**（直接 init from FLUX）、Qwen-Image 1.0 follow，大参数下多模态融合更深。
3. **Qwen-Image-2.0 走"unified stream"** 是更激进的简化，依赖 MSRoPE 解决位置混淆。
4. **Audio 一等公民**只有 LTX-2 做到（双向 cross-attn）；其它 V2A/S2V 都把音频当条件单向注入。
5. **稀疏注意力**：Open-Sora 用空间-时间分离（最早一代）→ Open-Sora-Plan 用 Skiparse → HV1.5 用 SSTA → LongCat 用 Block Sparse。**理论上 Skiparse 的 AD_avg 最接近 Full 3D**，工程上 SSTA / BSA 更容易硬件优化。
6. **Open-Sora 1.2 → 2.0 是架构上的彻底切换**：从自家 STDiT (空间-时间分离 + PixArt 28 层 1.1B) 直接切到 FLUX 风格 hybrid MMDiT (57 层 11B + Full Attn)。这是**\"放弃自家小架构、改用业界证明可行的大架构 + 从开源 image 模型 init 省钱\"** 的代表案例。

### 15.5 后训练对齐方法对比

| 工作 | DPO | GRPO 类 | 多 Reward | 关键工程 trick |
|-----|----|--------|----------|---------------|
| MovieGen | — | — | — | 仅 SFT；Personalization 与 Edit 走 post-training；Edit 无监督 |
| Open-Sora 1.2 | — | — | — | 仅 SFT |
| **Open-Sora 2.0** | — | — | — | **仅 SFT**；后训练靠 Decoupled CFG (g_img+g_txt) + Guidance Oscillation + Dynamic Spatial-Temporal Scaling 推理时补偿 |
| Open-Sora-Plan | — | — | — | 仅 SFT；Adaptive Gradient Clipping 处理训练 spike |
| HunyuanVideo | — | — | — | 仅 SFT；4 个高质量子集 |
| HunyuanVideo 1.5 | T2V 用 DPO | I2V 后段用 **MixGRPO**；T2V 后段也用 online RL（论文未明示是否同款 MixGRPO 解算器） | 4 维 VLM-based reward | 混合 ODE-SDE 解算器；多 seed/多 CFG |
| Wan2.1 | — | — | — | 仅 SFT |
| Wan2.2 | — | — | — | 报告中未明述 RLHF 流程，主要靠 MoE + 数据扩张 |
| LongCat-Video | — | **多奖励 GRPO** | HPSv3-general / HPSv3-percentile / VideoAlign-MQ / VideoAlign-TA | 单 step SDE injection + 截断 σ + Policy/KL re-weight + Max group std；MQ 用灰度避色彩偏好 |
| Qwen-Image | DPO（大规模） | Flow-GRPO（细粒度） | aesthetic / alignment | DPO 在 flow-matching loss 上构造 |
| Qwen-Image-2.0 | — | **Hybrid CFG-RLHF**（GRPO 变种） | 5 类（aesthetic / 对齐 / 人像 / 指令 / 视觉一致性） | 动态调权；rollout 用 CFG，policy 不优化 uncond |
| LTX-2 | — | — | — | 主要靠 STG + Modality CFG + LoRA |

**结论：**
- **2024 年的 video 工作（MovieGen / Open-Sora / Open-Sora-Plan / HunyuanVideo 1.0）几乎都没有 RLHF**，只靠 SFT；
- **Open-Sora 2.0 也没有用 RLHF**——这与其\"成本控制\"目标一致，把宝压在数据 + 训练 stage 设计上；
- **从 2025 起 RLHF 成为标配**（HV1.5 / LongCat / Qwen-Image 系列）；
- **DPO 起步、GRPO 收尾**已成最普及范式（HV1.5、Qwen-Image 1.0）；
- **GRPO 在视频上的稳定化**几乎都集中在 LongCat 论文的四件套（采样归因 + 噪声截断 + 梯度归一化 + 多 reward），是当下最值得复用的实践；
- **多 reward** 是防 reward hacking 的标准答案；视频领域的 motion vs. visual quality 的天然冲突要求至少 2-3 种 reward。

### 15.6 推理加速方法对比

| 加速手段 | MovieGen | OpenSora 1.2 | **OpenSora 2.0** | OpenSora-Plan | HV1.0 | HV1.5 | Wan | LongCat | LTX-2 | Qwen-Image-2.0 |
|---------|----|----|----|----|------|------|----|--------|------|---------------|
| CFG 蒸馏 | — | — | — | — | ✅ (1.9×) | ✅ | — | ✅ (CFG-Zero) | ✅（Distilled）| — |
| Step shifting | — | — | ✅（resolution-aware shift `α∝T·H·W`）| — | ✅（s=17 / 10 步） | shift 调度 | sample_shift | shift 自适应 token 长度 | — | — |
| Consistency / 蒸馏 | — | — | — | — | — | sparse 训练 | — | LCM | Distilled (8+4 步) | **DMD 4-NFE** |
| 稀疏注意力 | — | **STDiT 空间-时间分离** | — | **Skiparse k=4** | — | **SSTA** (1.87×) | — | **Block Sparse** (10×) | STG 也算扰动 | — |
| Coarse-to-Fine 两阶段 | **Spatial Upsampler 768→1080P** | — | **T2I (FLUX) → I2V**（256→768 用 I2V 适配）| — | — | VSR (480p/720p→1080p) | — | **480p×15fps→720p×30fps** | TI2VidTwoStages（×2 空间）| — |
| Decoupled Guidance | — | — | **g_img + g_txt 解耦**；oscillation；动态空-时-步 scaling | — | — | — | — | — | — | — |
| 高压缩 VAE → token ↓ | — | — | **Video DC-AE 4×32×32 → 19K vs 76K，10× 推理加速** | — | — | 4×16×16 | Wan2.2-VAE 4×16×16 (5B) | — | f32c128 (8×32×32) | f16c64 |
| FP8 量化 | — | — | — | — | — | — | — | — | ✅（Cast / Scaled-MM）| — |
| Tiled VAE | ✅（temporal tiling）| — | ✅（复用 HunyuanVideo VAE tiling）| ✅（Causal Cache）| ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Group/Pipeline offload | ✅（TP+SP+CP）| — | ✅（ZeRO-2 + CP=4） | — | ✅ | ✅ | ✅ | — | ✅ | — |

**几个有意思的现象：**
- **稀疏注意力的演化路径**：Open-Sora 1.2 STDiT（最早，把 spatial/temporal 分开做 attn）→ Open-Sora-Plan Skiparse（理论 AD_avg 最接近 Full 3D）→ HV1.5 SSTA（selective + sliding tile）→ LongCat BSA（top-r block，已开源 ring 版）。**Open-Sora 2.0 反而放弃稀疏改用 Full Attention**——大模型 + 高压缩 VAE 之后，token 数 19K 已经可控，Full Attn 质量更好。
- **2024 年开源工作普遍只靠"分离 attn"加速**；2025 起开始用真正的稀疏（top-k 选择）。
- **Open-Sora 2.0 的省钱路线与 HunyuanVideo 1.5 截然不同**：HV1.5 走"小模型 + 稀疏注意力 + Muon + 蒸馏"；Open-Sora 2.0 走"大模型（11B init from FLUX）+ Full Attn + 低分辨率优先 + I2V 适配"。两条路都能达到"省一个数量级"的效果。
- LTX-2 把"两阶段"做得最彻底：第一阶段做较低分辨率 + CFG/STG/Modality-CFG，第二阶段用 Distilled-LoRA 做空间 ×2 上采样。
- 图像领域的极致蒸馏走到 **DMD 4-NFE**（Qwen-Image-2.0），视频还在 8~16 步阶段。

### 15.7 文本编码器趋势对比

| 工作 | 文本编码器 | 关键设计 |
|-----|-----------|---------|
| **MovieGen** | **UL2 + Long-MetaCLIP + ByT5**（concat） | 三 encoder 各自 Linear+LayerNorm 投到 6144；ByT5 仅用于 visual text |
| **Open-Sora 1.2** | T5-XXL（PixArt 继承） | 256 token 上限 |
| **Open-Sora 2.0** | **T5-XXL + CLIP-Large**（FLUX 沿用） | 双 encoder：T5 出语义、CLIP 对齐视觉；与 FLUX 一致以便迁移权重 |
| **Open-Sora-Plan** | mT5-XXL | 多语言；512 token 上限 |
| HunyuanVideo (1.0) | **MLLM (Decoder-only) + CLIP** | bidirectional Token Refiner 缓解 causal-attn |
| HunyuanVideo 1.5 | **Qwen2.5-VL + Glyph-ByT5** | 双语 + 字形通道（继承 MovieGen 的 ByT5 思路） |
| Wan2.1 / 2.2 | **umT5-xxl** | 多语言 T5；prompt extension 用外置 Qwen |
| LongCat-Video | **umT5** | 标注流水线大量用 LLaVA-Video / Tarsier2 / Qwen2.5-VL |
| LTX-2 | **Gemma-3-12B-it (Q4)** | 语言能力丰富、Q4 量化省显存 |
| Qwen-Image | **Qwen2.5-VL** | 双系统 prompt：T2I / TI2I 两套；ViT visual patch + LLM hidden state |
| Qwen-Image-2.0 | **Qwen3-VL** | 同上但用更新版 |

**主线：T5/CLIP → MLLM/VLM**。
- **早期开源 (T5-XXL / mT5-XXL)**：Open-Sora 1.2、Open-Sora-Plan 用，简单稳定，prompt 跟随能力一般。
- **三合一 (UL2 + MetaCLIP + ByT5)**：MovieGen 提出，把"通用 + 视觉对齐 + 字符级"三种文本表征合并，是后续 HV1.5 Glyph-ByT5 设计的原型。
- **Open-Sora 2.0 用 T5-XXL + CLIP-Large 而不是 MLLM**：这是"复用 FLUX 权重"的代价——为了 FLUX init 的可行性，必须保持文本编码器一致。说明**"从 image foundation init 视频模型"** 强约束了文本编码器选型。
- **MLLM/VLM 时代 (HunyuanVideo / HV1.5 / Qwen-Image / LTX-2)**：MLLM 的优势是更强的指令跟随、世界知识、零样本能力，缺点是 causal attention，需要 token refiner / system prompt 设计来弥补。Wan 系列保留 T5（umT5）是出于推理稳定性和成本的权衡。

### 15.8 任务/能力扩展对比

| 任务 | MovieGen | OpenSora 1.2 | **OpenSora 2.0** | OpenSora-Plan v1.3 | HV1.0 | HV1.5 | Wan2.1 | Wan2.2 | LongCat | LTX-2 | Qwen-Image | Qwen-Image-2.0 |
|------|---|---|---|---|-----|-----|------|------|--------|-----|---------|----------------|
| T2V | ✅ | ✅ | ✅（**T2I→I2V** pipeline）| ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — | — |
| I2V | — | ✅（mask 条件） | ✅（**主推**，2k+1 通道 concat + mask）| ✅（image controller） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — | — |
| FLF2V (首尾帧) | — | ✅（mask） | — | ✅ Transition | — | — | ✅ | — | — | KFI | — | — |
| Long Video / VC | — | ✅ Continuation | ✅ video extension（同框架） | ✅ Continuation | — | — | — | — | ✅（原生预训练） | Retake | — | — |
| 视频编辑 (V2V) | ✅ Edit | — | ✅ image connection（同框架） | — | — | — | VACE | — | — | ICLora | — | — |
| Audio→Video | V2A 13B | — | — | — | — | — | — | S2V-14B | — | A2V | — | — |
| Avatar / Personal | ✅ Personalization | — | — | — | ✅（V2A、Whisper、VASA） | — | — | Animate-14B | — | LipDub | — | — |
| Structure ctrl (canny/depth) | — | — | — | ✅（canny/depth/sketch controller） | — | — | — | — | — | LoRA | — | — |
| Motion 控制 | — | ✅ score in caption | ✅ **motion score (1/4/7) 显式控制** | — | — | — | — | — | — | — | — | — |
| HDR | — | — | — | — | — | — | — | — | — | HDR-ICLora | — | — |
| T2I | ✅（联合训练） | ✅ | （T2V 通过 FLUX→I2V，T2I 由 FLUX 完成）| ✅ T2I+T2V joint | (4.4 image stage 内置) | T2I 内置 | T2I-14B | — | T2I 联合 pretrain | — | ✅ | ✅ |
| 图像编辑 (TI2I) | — | — | — | — | — | — | — | — | — | — | ✅ | ✅ |

**观察：**
- MovieGen 是能力覆盖最完整的闭源模型（T2I + T2V + Personal + Edit + V2A）。
- Wan2.1/2.2 是开源里任务覆盖最广的"全能型选手"，特别是 Wan2.2 把 S2V、Animate 都涵盖。
- LTX-2 在"产品 pipeline"上最完善（10+ pipeline，支持 HDR、Lipdub 这种创作型任务）。
- LongCat 是唯一原生"长视频"训练的开源模型。
- **Open-Sora 2.0 用"FLUX→I2V"替代直接 T2V**：这是 \$200K 预算下的折衷选择——把 T2I 完全外包给 FLUX，自己只训 I2V。可能成为后续"低成本视频模型"的 default 范式。
- Open-Sora-Plan 在**结构条件控制**上做得最完整（canny/depth/sketch 同框架）。
- 图像类（Qwen-Image 系列）走的是另一条线：T2I + 编辑统一。

### 15.9 同系列升级要点速查

#### Open-Sora 1.2 → 2.0（最激进的版本切换）
- **参数量**：1.1B → **11B**（10× 扩张，但成本反而下降到 \$200K）。
- **架构**：自家 STDiT (空间-时间分离 attn) → **FLUX 风格 hybrid Dual+Single MMDiT**（57 层 / 3072 / 24 heads）。
- **初始化**：从零训 → **从 FLUX.1 init**（即使是 distilled）。
- **VAE**：自家 2D+3D 串联 VAE → 主要用 **HunyuanVideo VAE 4×8×8**；同时自训 **Video DC-AE 4×32×32 c=128**（实验性）。
- **Patch**：1×2×2 → 1×2×2（HV-VAE）/ **1×1×1**（Video DC-AE）。
- **文本编码器**：T5-XXL → **T5-XXL + CLIP-Large**（沿用 FLUX）。
- **训练顺序**：单一阶段 → **3 阶段（256px T2V → 256px T/I2V → 768px T/I2V），主要算力放低分辨率**。
- **任务**：T2V 原生 → **T2V 通过 FLUX → I2V 实现**（主推 I2V）。
- **推理**：单 CFG → **Decoupled CFG (g_img+g_txt) + Guidance Oscillation + Dynamic Spatial-Temporal Scaling**。
- **核心思想转变**：从"造一个完整视频生成栈"到"**最大化复用开源资源，把训练成本压到极限**"。

#### HunyuanVideo 1.0 → 1.5
- **参数**：13B → **8.3B + VSR**（更轻量）。
- **VAE**：4×8×8 C=16 → **4×16×16 C=32**。
- **文本**：MLLM+CLIP → **Qwen2.5-VL + Glyph-ByT5**。
- **注意力**：Full → **SSTA（稀疏）**。
- **优化器**：AdamW → **Muon**（半步数更低 loss）。
- **后训练**：CFG-distill → CT + SFT + **DPO + MixGRPO**。
- **输出**：720p → DiT 480p/720p + **VSR 1080p**。
- **核心思想转变**：从"做最大开源"到"做最有效率开源"。

#### Wan2.1 → 2.2
- **架构**：Single-stream dense → 同结构但加入 **MoE 双专家**（27B/14B 激活）。
- **VAE**：4×8×8 C=16 → 同时保留 + 新增 **Wan2.2-VAE 4×16×16 C=48**（5B 模型用）。
- **数据**：+65.6% 图、+83.2% 视频，**美学标签新增 lighting/composition/contrast/color tone**。
- **任务**：从 T2V/I2V/FLF2V/VACE/T2I 扩展到 **+TI2V-5B、+S2V-14B、+Animate-14B**。
- **核心思想转变**：MoE-by-timestep 是与 HV1.5 完全平行的另一条路线。

#### Qwen-Image 1.0 → 2.0
- **MLLM**：Qwen2.5-VL → **Qwen3-VL**。
- **架构**：dual-stream MMDiT → **unified-stream**（图文同序列）。
- **Modulation**：AdaLN with bias → **去 bias 纯乘性**。
- **MLP**：标准 → **SwiGLU**。
- **VAE**：f8c16 → **f16c64**（64 通道 + 残差 AE + 语义对齐）。
- **训练**：7 阶段 → 6 阶段（含 2048p 高分辨率）+ DMD 4-NFE 蒸馏 + Hybrid CFG-RLHF。
- **新增**：PE 模块（Qwen3.5-9B 写 prompt）+ Closed-loop Data Flywheel。
- **核心思想转变**：架构上继续简化、压缩比再翻倍、把 RL 与 PE 放在飞轮里持续闭环。

#### LTX-Video → LTX-2
- 同样的 f32c128 VAE 路线（重构差不多，NED 0.57→0.36 实际有所下降，但论文称速度/可控性更强）。
- 主模型从单 video 扩展到 **audio-video 双向 attention**。
- 新增 10+ pipeline（A2V、Lipdub、HDR、Retake…）。

### 15.10 数据策略归纳

所有论文用的过滤管线高度同质：
1. 切片（PySceneDetect / TransNetV2）+ 黑边裁剪。
2. 去重（hash / 视频 embedding cosine）。
3. 质量过滤（Laplacian 清晰度、Dover 美学、光流运动、压缩 artifact、低 entropy）。
4. 文本-内容对齐（Chinese-CLIP / SigLIP / VideoCLIP cosine 阈值）。
5. **结构化 caption**（HunyuanVideo / Wan / LongCat / Qwen-Image 都做）：用 VLM 输出 JSON 多维 caption（短/长/背景/风格/镜头/光照/氛围/相机运动），训练时按权重/dropout 拼接。
6. **合成数据**专攻"长尾文字渲染"（Qwen-Image 三策略 / HunyuanVideo 1.5 ByT5 字形 / Qwen-Image-VAE-2.0 自带 5–20px 字号渲染）。
7. **闭环飞轮**（Qwen-Image-2.0）：把"哪个 case 失败"自动归因到 RL/Pretrain/PE 三个轨道做针对性增强。

### 15.11 评测体系对比

| 工作 | 主评测 |
|-----|-------|
| MovieGen | 自建 **Movie Gen Video Bench** + Movie Gen Audio Bench；与 Sora / Gen3 / LumaLabs 对比 |
| Open-Sora 1.2 | **VBench**（Total 79.76 / Quality 81.35 / Semantic 73.39）vs CogVideo / Latte / LaVie / Show-1 / OpenSoraPlan |
| **Open-Sora 2.0** | **VBench Total 84.34**（vs Sora 85.03 / HunyuanVideo 83.6 / OpenSora 1.2 79.8）；100 prompts × 10 评估员 win rate vs Runway Gen-3 / Luma Ray2 / Hailuo / Vidu / Step-Video / HunyuanVideo |
| Open-Sora-Plan | VBench + 大量定性 demo |
| HunyuanVideo | 1,533 prompts × 60 人工评测 + 5 商业模型对比 |
| HunyuanVideo 1.5 | 5 维 Rating（指令/美学/视觉/结构/动作）+ GSB（Wan2.2/Kling2.1/Seedance/Veo3）；100+ 评估员 |
| Wan2.1 | VBench + 1,035 prompts × 14 维度 |
| Wan2.2 | Wan-Bench 2.0（与闭源对比） |
| LongCat | 1,628 内部 + VBench 2.0；500 prompts × 48 类语义；MOS + GSB（人 + auto judge model 2:1 加权） |
| LTX-2 | 主要 demo + 量化 perf（论文较短） |
| Qwen-Image | GenEval / DPG / OneIG / GEdit / ImgEdit / GSO / LongText-Bench / ChineseWord / CVTG-2K + AI Arena ELO |
| Qwen-Image-2.0 | LMArena ELO + 大量 qualitative |
| Qwen-Image-VAE-2.0 | ImageNet Recon + FFHQ Recon + **OmniDoc-TokenBench (NED)** + SiT-XL 下游 |

**结论：**视频领域 VBench/VBench 2.0 已经开始普及，但人工 GSB + 内部 prompt set 仍是 SOTA 通用做法；图像领域已积累一整套自动 benchmark；VAE 评测开始**走向"OCR-NED"等 task-specific 指标**（OmniDoc-TokenBench 是开创性工作）。

---

## 16. 关键洞见汇总（写给做 video pretrain 的人）

下面把全部论文里**对实战最有价值的洞见**做一次集中总结：

### 16.1 关于 VAE 与 Patchify
1. **总压缩 = VAE × patch**：transformer 实际看到的 token 数取决于两者乘积。99% 视频 DiT 用 patch=(1,2,2)，所以 VAE 设 4×8×8 → 4×16×16 → 4×32×32 是直接决定 token 数的核心决策。
2. **f8 → f16 → f32 是趋势**，但要伴随 channel 翻倍 (16→64→128→192) 才能保住信息瓶颈。
3. **去 KL + 去 GAN** 在大数据下完全可行（Qwen-Image-VAE-2.0），KL 反而与语义对齐冲突。
4. **GSC（Global Skip Connection）** 是高压缩 VAE 的关键，效果远胜 LSC/NSC。
5. **WF-VAE 的 wavelet 主能量通路 + Causal Cache**（Open-Sora-Plan）是另一条高压缩 VAE 路线，与 Wan-VAE / HunyuanVideo VAE 各有千秋。
6. **2D VAE × 3D 时间 VAE 串联**（Open-Sora 1.2）是低成本复用预训练 image VAE 的工程路线。
7. **TAE outlier penalty loss**（MovieGen）解决 VAE latent dot artifacts，简单且可复用。
8. **VAE 文字保真**与 OCR-NED 指标比 PSNR/SSIM 更敏感；视频 VAE 在文字上普遍弱于图像 VAE。
9. **encoder 冻结 / 只 finetune decoder**（Qwen-Image 1.0）是低成本提升文字能力的捷径。
10. **encoder 轻 / decoder 重的非对称设计**对 DiT 训练更友好（latent 抽取代价低）。
11. **语义对齐 (DINOv2 中间层)** 是把高 channel latent 变成"diffusable" 的关键 trick。
12. **VAE tiling + 训推一致 finetune**（HunyuanVideo VAE）解决高分辨率 OOM 与边界伪影。

### 16.2 关于 DiT 主架构
1. **Full Attention 优于 spatial+temporal 分离 attention**（HunyuanVideo / Open-Sora-Plan v1.2 均明确验证；STDiT 这条 2024 年初的路线被普遍放弃）。
2. **MMDiT/Dual+Single Hybrid** 在大参数下更易做多模态深度融合；single-stream + cross-attn 工程更简洁。
3. **LLM-style backbone 直接做 video generation**（MovieGen 提出，Wan / LongCat / HunyuanVideo 跟随）—— bi-dir attn + RMSNorm + SwiGLU + cross-attn for text 是当下事实标准。
4. **3D RoPE**（按 dt/dh/dw 分通道）是视频生成的标配。
5. **MSRoPE** 是图文联合编码的新答案，避免 Scaling-RoPE 的同构问题。
6. **Factorized learnable PE**（MovieGen）+ 加到每一层是 3D RoPE 之外的另一条 PE 路线，能减少长视频 morphing。
7. **QK-Norm (RMSNorm)** 显著提升训练稳定性，所有近期工作都用。
8. **共享 modulation MLP + per-block bias**（Wan2.1）能在不增参数下提升性能。
9. **去 bias 纯乘性 modulation**（Qwen-Image-2.0）+ SwiGLU 缓解 massive activation。
10. **MoE-by-timestep（按 SNR 切高/低噪专家）** 是迄今最有效的"提容量不提推理 cost"方案（Wan2.2）。

### 16.3 关于条件注入
1. **MLLM/VLM 替换 T5/CLIP** 已成主流；但因 causal attention 需要 Token Refiner 等设计弥补。
2. **三合一 text encoder（语义 + 视觉对齐 + 字符级）**（MovieGen UL2+MetaCLIP+ByT5；HV1.5 Qwen2.5-VL+Glyph-ByT5）是文字渲染的关键。
3. **VAE latent + VLM patch token 双路条件**（HV1.5、Qwen-Image）是当下"既要细节又要语义"的最佳实践。
4. **I2V 的 token replace** + timestep=0 是简洁有效的图像保真注入手段（HunyuanVideo）。
5. **Frame-level mask 统一 I2V/V2V/Continuation**（Open-Sora / Open-Sora-Plan）是任务统一的最常见方法。
6. **Block-Causal Attention + KV Cache**（LongCat）让"同一模型支持 0/1/多帧条件"成为现实，特别适合 long video。
7. **Audio 双向 cross-attn**（LTX-2 AV-Block）让音视频真正同步，远胜单向音频条件。
8. **抛弃语义注入，仅靠通道改动 + mask 来支持 I2V**（Open-Sora-Plan 实验结论）能避免限制运动幅度。
9. **轻量 ControlNet（encoder + projector + element-wise add）**（Open-Sora-Plan structure controller）比复制半个模型便宜得多。

### 16.4 关于训练 / Scaling
1. **scaling law 必须先在 image 上拟合**，再扩展到 video（HunyuanVideo 论证可减 5× 资源）。
2. **MovieGen 验证了"scale data + compute + params + simple Transformer + Flow Matching"足够**——简洁是 scale 的朋友。
3. **从 image foundation init 视频生成模型**（Open-Sora 2.0 的 FLUX→11B T2V）是当前最快的省钱起点；即使是 distilled 模型，inflation 后仍能继续训练。
4. **图像与视频联合训练**（图像作 1 帧）是必备 trick，避免视频只学到狭窄分布。
5. **Progressive curriculum (低→高分辨率/短→长时长)** 是事实标准。
6. **绝大多数算力放在低分辨率学运动**（Open-Sora 2.0：Stage1 256px 占 2240 GPU·day，Stage3 768px 仅 1536 GPU·day）；高分辨率不是主战场。
7. **I2V 比 T2V 更易做 resolution adaptation**（Open-Sora 2.0 关键发现）：image 条件让模型只需关注 motion，是从低到高分辨率的高效跳板。
8. **Bucket-based 训练**（按 aspect ratio × duration 分桶）几乎所有工作都用。
9. **Min-Max Token strategy**（Open-Sora-Plan）保证每 global batch token 数一致，让多分辨率训练 GPU 算力利用率最大化。
10. **Adaptive Gradient Clipping (3-sigma EMA)**（Open-Sora-Plan）是处理大模型训练 loss spike 的具体方案。
11. **VAE feature cache** 解决多 rank VAE 计算 bubble（LongCat MFU 提到 33-38%；Open-Sora 2.0 的 ZeRO-2+CP=4 也在 35-38%）。
12. **Producer-Consumer 异步框架**（Qwen-Image）解耦数据预处理与训练，可显著提吞吐。
13. **Megatron + 4-way TP 的 head-wise parallelism** 比传统 head-dim TP 通信开销更小。
14. **Muon 优化器**（HV1.5）在视频生成上半步数即可收敛——值得迁移尝试。
15. **结构化 JSON caption + dropout/排列组合**显著提升泛化与多 caption 适应性。
16. **训练顺序 Full 3D → Skiparse 蒸馏**（Open-Sora-Plan v1.3）是高效利用稀疏注意力的工程范式。
17. **Resolution-aware timestep shift `t ← α·t/(1+(α-1)·t)`，`α∝T·H·W`**（Open-Sora 2.0 / SD3）：高分辨率/长视频对噪声更敏感，要把 t 推到更小噪声端。

### 16.5 关于训练成本与系统效率（Open-Sora 2.0 提出的方法论）
> 这是 Open-Sora 2.0 \$200K 训练的核心经验集合，对其它低成本视频项目极具参考价值。

1. **\"5–10× 成本可控\"是真实可达的**：Open-Sora 2.0 \$200K（4160 H200 GPU·day）相比 MovieGen / Step-Video-T2V 的 100K-1.25M GPU·hour 减少了一个数量级。
2. **数据 > 算力**：高质量数据子集 + 严格筛选比堆 GPU 更划算（PixArt 思路在视频上同样成立）。
3. **256px → 768px 训练时间差 40×**：所以高分辨率必须只做 minimal finetune（低分辨率学运动 → 高分辨率精修）。
4. **\"FLUX (T2I) → 自家 I2V\"** 是把 T2V 拆成两段的有效方式：T2I 完全外包，I2V 自己训。这种\"分层外包\"范式可推广到任何受预算约束的项目。
5. **MFU 35-38% 是大型 video DiT 训练的可达上限**（CP=4 / ZeRO-2 / TP / SP 综合后），LongCat 与 Open-Sora 2.0 双重佐证。
6. **H200 (141GB) 的大显存红利**：Open-Sora 2.0 在 Stage1/2 完全不用 CP，只靠 ZeRO-2 即达到 38.19% MFU；CP 只在 768px 高分辨率才需要。
7. **\$D_{token}\$ 概念**（Open-Sora 2.0 提出）：把 VAE 与 patch 的总压缩用一个数描述，便于跨模型对比训练成本。
8. **D_info 守恒律**（Open-Sora 2.0 总结）：HW 压缩翻倍 channel ×4；时间压缩 ×4 不需增 channel。是 VAE 设计的经验法则。
9. **Latent Space Distillation 到 DINOv2**（Open-Sora 2.0 早 Qwen-Image-VAE-2.0 ~2 个月）：高 channel VAE 的"diffusable" 关键 trick。

### 16.6 关于后训练 / RLHF
1. **2024 年开源工作几乎都没有 RLHF**（MovieGen / Open-Sora / Open-Sora-Plan / HunyuanVideo），仅 SFT；2025 起 RLHF 成标配。
2. **DPO（offline）→ GRPO（online）** 是大模型扩散对齐的标准两段流程。
3. **GRPO 在视频上稳化**需要 LongCat 的四件套：单步 SDE 注入 + 噪声截断 + Policy/KL re-weight + Max group std。
4. **多 reward 互相正则**（visual + motion + alignment）防 reward hacking 的最有效手段；motion reward 用灰度防色彩偏好。
5. **MixGRPO（混合 ODE-SDE）** 是 HV1.5 的关键，比纯 SDE GRPO 更稳。
6. **Hybrid CFG-RLHF**（Qwen-Image-2.0）：rollout 用 CFG、policy 不优化 uncond，是大模型扩散 RL 的工程性折衷。
7. **VLM-based reward model** 多维度评估（text/image/visual/motion）已成为视频 RL 标配。
8. **数据飞轮 + 错误归因**（Qwen-Image-2.0）把 RL/PE/Pretrain 三轨闭环，是后训练规模化的方法论升级。
9. **MovieGen 的 Edit 后训练**：无监督视频编辑数据，靠 T2I edit + T2V 联合后训得到——为后续工作展示了 post-training 可以做哪些事。

### 16.7 关于推理加速
1. **CFG 蒸馏 ≈ 1.9×** 是最便宜的加速。
2. **Decoupled CFG (g_img + g_txt)**（Open-Sora 2.0）是 I2V 推理的关键 trick——image 与 text 用不同 guidance scale。
3. **Guidance Oscillation + 动态空-时-步 scaling**（Open-Sora 2.0）：image guidance 在后面帧 + 早期 denoising step 加强，linear scaling 实测最佳。
4. **稀疏注意力的演化**：STDiT 空间-时间分离（最早，2024 上半年）→ Skiparse（理论 AD_avg 最优）→ SSTA（工程优化）→ Block Sparse（context parallel ready）。**对长序列收益最大**（HV1.5 SSTA 1.87×、LongCat BSA 10×）。
5. **Coarse-to-Fine 两阶段**（LongCat 480p×15→720p×30、LTX-2 ×2 spatial、HV1.5 720p→1080p VSR、MovieGen Spatial Upsampler）已是高分辨率视频的事实标准。
6. **DMD 4-NFE**（Qwen-Image-2.0）是当前最激进的 step 蒸馏。
7. **FP8 量化**（cast / scaled-mm）开始普及（LTX-2、HV1.5 SageAttention）。
8. **Tiled VAE / pipeline / group offload** 让 13.6 GB 显存能跑 720p 视频（HV1.5）。
9. **Time-step shifting** 比 linear-quadratic 调度更适合极少步数推理。
10. **Causal Cache (WF-VAE)** 让 tiling inference 不再有 latent 边界跳跃问题，与 HunyuanVideo VAE 的"训推一致 finetune" 是两条解决同问题的路线。

### 16.8 关于评测
1. 视频生成评测**还没有成熟的全自动 benchmark**；VBench 2.0 + 内部 prompt + 人工 GSB 是当下组合拳。
2. **VLM judge model**（LongCat 与人评相关性 >0.92）开始可用，可大幅减人工成本。
3. **VAE 评测应包含 task-specific 指标**（OmniDoc NED 等），而非仅 PSNR/SSIM。
4. **Commonsense / Physical**（VBench 2.0）维度真实反映"世界模型"能力——LongCat 在这维度 70.94% 领先。

---

## 17. 一句话总结每个工作

| 工作 | 一句话总结 |
|-----|----------|
| **MovieGen** | Meta 的 30B 闭源音视频联合 foundation 模型，验证了"LLaMa3-style backbone + Flow Matching + 大数据"的极简路线，**TAE 8×8×8 + 2×2 patch + 三合一 text encoder (UL2/MetaCLIP/ByT5)** 是其代表性工程选择，影响了后续几乎所有大型视频生成模型。 |
| **Open-Sora** | HPC-AI Tech 最早一批"全开源复刻 Sora"项目，用 PixArt-α + 时间 attn 起步（**STDiT 空间-时间分离**），1.1B 参数 + 35K H100 hours 实现 720p×16 秒，**2D VAE × 3D 时间 VAE 串联**是其 VAE 工程亮点。 |
| **Open-Sora 2.0** | HPC-AI Tech 用 **\$200K 训出 commercial-level 视频模型**的极致工程示范：**11B 参数从 FLUX init**、**FLUX 风格 hybrid MMDiT**、**HunyuanVideo VAE 4×8×8 默认 + 自训 Video DC-AE 4×32×32 c=128 实验版**、**T2I (FLUX) → I2V** 两段 pipeline、**Decoupled CFG + Guidance Oscillation + Motion Score 控制**——成本比 MovieGen / Step-Video-T2V 低 5–10×，VBench 84.34 仅落后 Sora 0.69%。 |
| **Open-Sora-Plan** | 北大袁粒组的并行开源项目，提出 **WF-VAE（小波主能量通路 + Causal Cache）** 与 **Skiparse Attention（Single Skip + Group Skip 交替，AD_avg 接近 Full 3D）**；I2V/Transition/Continuation 用统一 mask、structure ctrl 用轻量 ControlNet。 |
| **HunyuanVideo** | 第一份系统化、scaling-law 驱动的开源 13B 视频基础模型，奠定了"image scaling law → video scaling law"的方法论与"MLLM 替 T5"、"Hybrid Dual→Single MMDiT"的两条架构主线。 |
| **HunyuanVideo 1.5** | 用 8.3B + 4×16×16 高压缩 VAE + SSTA 稀疏注意力 + Muon 优化器 + Glyph-ByT5 字形渲染 + DPO/MixGRPO 后训练，证明**小模型也能赶上 27B MoE**。 |
| **Wan2.1** | 工程上最简洁优雅的 single-stream + cross-attn DiT，1.3B 可在消费卡跑 480P，**孵化最大开源生态**。 |
| **Wan2.2** | 把 LLM 的 MoE 思想搬到 diffusion 时间步分工（按 SNR 切高/低噪 expert），**容量翻倍而推理成本不变**；同时释放 Wan2.2-VAE (4×16×16) 的 5B 高效 dense 模型与 S2V/Animate。 |
| **LongCat-Video** | 用 **Video-Continuation 原生预训**统一 T2V/I2V/Long-Video 三任务（Block-Causal Attention + KV Cache），多奖励 GRPO + Coarse-to-Fine + Block Sparse 实现 10× 加速；VBench 2.0 Commonsense 第一。 |
| **LTX-2** | 首个 DiT-based 同时生成同步音频+视频的开源模型（AV-Block 双向 cross-attn），22B + f32c128 + Gemma-3 + 10+ 产品级 pipeline。 |
| **Qwen-Image** | 强调**复杂中英文文字渲染**与编辑一致性的 20B MMDiT，引入 **MSRoPE** 解决图文位置编码，提出 dual conditioning（VLM 语义 + VAE 像素）做 TI2I。 |
| **Qwen-Image-2.0** | 进一步**架构简化**（unified stream + 去 bias modulation + SwiGLU）、**VAE 翻倍压缩**（f16c64）、**DMD 蒸馏到 4 NFE**、**RLHF + Prompt Enhancer + Data Flywheel** 构成自闭环。 |
| **Qwen-Image-VAE-2.0** | 用 **GSC + 高 channel + 语义对齐 + 去 KL/GAN** 解决"高压缩/高重构/高 diffusability"三难，f16/f32 全面超过同档对手；提出 OmniDoc-TokenBench 让 VAE 评测有了 OCR-based 客观指标。 |



