# Audio 模态入门与生成网络中的应用（面向 Video 研究者）

> 这个 blog 系统梳理 **音频如何被表示、如何被压缩成 latent、如何送入扩散网络、如何与视频对齐、如何评估**，通过 Claude Opus 4.7 整理和人类复查，仅供参考。

---

<!-- ## 目录

1. [背景：Audio 模态的特殊性](#1-背景audio-模态的特殊性)
2. [Audio 的物理与数字表示三层](#2-audio-的物理与数字表示三层)
3. [Audio 编码器：从波形到 Latent 的几条主流路径](#3-audio-编码器从波形到-latent-的几条主流路径)
4. [Audio Vocoder：从频谱回到波形](#4-audio-vocoder从频谱回到波形)
5. [Audio 条件信号与文本编码器（CLAP / T5 / Synchformer）](#5-audio-条件信号与文本编码器clap--t5--synchformer)
6. [V2A 代表工作深度解析](#6-v2a-代表工作深度解析)
7. [音频如何"加进"DiT 网络：注入位置与机制图谱](#7-音频如何加进-dit-网络注入位置与机制图谱)
8. [音视频对齐机制：spatial / temporal / semantic 三轴](#8-音视频对齐机制spatial--temporal--semantic-三轴)
9. [评测指标：从 video 视角理解音频与跨模态指标](#9-评测指标从-video-视角理解音频与跨模态指标)
10. [训练范式与数据](#10-训练范式与数据)
11. [Insight 与开放问题](#11-insight-与开放问题)
12. [附录 A：术语速查表](#附录-a术语速查表)

--- -->

## 1. 背景：Audio 模态的特殊性

视频研究者熟悉的世界是 **空间 (H, W) + 时间 (T) 三维张量**。音频与视频在结构上有几个根本差异：

| 维度 | Video | Audio (waveform) | Audio (mel-spec) |
|---|---|---|---|
| 物理本质 | 二维空间像素的时间序列 | 一维空气压强的时间序列 | "时间×频率" 二维伪图像 |
| 张量形状 | `[B, 3, T, H, W]` | `[B, C=1or2, N]` | `[B, C, F, T_a]` |
| 采样率 | 24~30 fps | 16k / 24k / 44.1k / 48k Hz | mel 帧率 ~25-100 Hz |
| 信号密度 | H×W 空间冗余 | **极高时序密度**，**极窄通道** | F (64-128) × T_a |
| 1 秒数据量 | 720P/24fps ≈ 33M 像素 | 48 kHz stereo ≈ 96k 样本 | 64 mel × 50 Hz ≈ 3.2k 标量 |

**4 条 mental model**：

1. **音频天然是高时间密度、低空间维度的序列**。5 秒 48 kHz 波形 ≈ 24 万采样点，必须先压缩成中间表示（§2-§3）。
2. **音频对"时间错位"极敏感**。人耳能感知 **20-40 ms** 差异（参考 Synchformer），视觉宽容得多。这是所有 V2A / JAVG 把"时序对齐"作为头号目标的原因。
3. **音频天然 1-2 通道**，没有 H×W 空间结构。但 mel-spec 把 1D 波形折叠成 (F, T) 让我们能复用 video / image 网络组件——但 F 轴与 H 轴语义完全不同（频率 vs 空间）。
4. **音频"语义"由频谱包络 + 时序模式共同编码**：例如"狗叫"在 mel 里是 200-2000 Hz 的脉冲条带；"玻璃破碎"是宽频高频瞬态。Video 中的"低层→高层"特征体系在 audio 中也存在，但表现在频域。

---

## 2. Audio 的物理与数字表示三层

理解一切音频模型的基础——**audio 在送入网络前一般要经过"波形 → 频谱 → latent" 三层抽象**：

```
┌────────────────┐    STFT/Mel    ┌──────────────────┐    encoder    ┌────────────┐
│ Waveform (1D)  │  ───────────►  │ Spectrogram (2D) │  ──────────►  │ Latent z   │
│ 16k-48k Hz     │                │ 64-128 mels×~50Hz│               │ 50-200 dim │
└────────────────┘                └──────────────────┘               └────────────┘
```

### 2.1 第一层：Waveform（波形）

最原始的数字音频：**一维时间序列**，归一化到 `[-1, 1]`。

- **采样率 (SR)**：**16 kHz**（语音/通用 SFX）、**24 kHz**（普通音乐）、**44.1 / 48 kHz**（音乐/电影行业）。
- **位深**：通常 16-bit PCM 或 float32。
- **声道**：mono（1）/ stereo（2，L/R）/ binaural / ambisonics（多通道）。

> 📌 **Video 类比**：waveform 像"超长 1D 视频，每秒 16k+ 帧，每帧 1 个标量像素"——直接 patchify 给 transformer token 数爆炸。

### 2.2 第二层：Spectrogram / Mel-Spectrogram

通过 **STFT (Short-Time Fourier Transform)** 把 1D 波形切成短窗 → 每窗 FFT，得到"时间×频率"二维矩阵。

**关键 STFT 超参**：

| 超参 | 含义 | 典型值 |
|---|---|---|
| `n_fft` | FFT 窗长（决定频率分辨率） | 1024 / 2048 |
| `hop_length` | 相邻窗的步长（**输出帧率 = SR/hop**） | 160 / 256 / 512 |
| `n_mels` (F) | mel 滤波器数 | **64**（LTX-2）/ **80**（Ovi/AudioLDM）/ **128**（DAC-VAE） |

**Mel-Spectrogram** = 把 STFT 线性频率轴用 **Mel 滤波器组**重映射到 ~64-128 个"感知线性"频段（人耳低频敏感、高频粗糙）。结果 `[B, F, T_a]`。

**举例**（Ovi 用法）：
- 16 kHz, 5 秒 → 80,000 采样点；
- `n_fft=1024, hop=256` → 帧率 16000/256 ≈ 62.5 Hz；
- 80 mel bins → mel `[1, 80, ~313]`，比 waveform 压缩 256×。

**LTX-2 audio VAE 用法**（`ltx-core/.../audio_vae/ops.py:8-55`）：
- `SR=16000, n_fft=1024, hop=160, n_mels=64, channels=2`（**stereo**）；
- 帧率 = 100 Hz；5 秒 stereo → mel `[1, 2, 64, 500]`。

**HunyuanVideo-Foley DAC-VAE**（`HunyuanVideo-Foley.pdf` §4.1）：
- 直接对 **48 kHz** 波形操作，**latent 帧率 50 Hz**（含 2× 时间下采样），latent dim **128**；
- 注：DAC 系列**不经过 mel-spec**，是端到端波形→latent 的 1D 卷积 codec（§3.3）。

### 2.3 第三层：Latent z（神经网络压缩）

在 mel-spec 或 waveform 之上，再训 **VAE / Codec encoder** 压缩到紧凑 latent（类似 video 里的 3D VAE）。

- 输入：mel `[B, F, T_a]` 或 waveform `[B, C, N]`；
- 输出：`z ∈ [B, T_z, D]`（多为 1D 时序 latent，**无空间维度**），其中：
  - `T_z` 为 latent 帧率，常见 **25 Hz - 100 Hz**；
  - `D` 常见 **20 / 64 / 128 / 256**。

**主流 Audio Latent Codec 一览**：

| Codec | 输入 SR | latent rate | latent dim | mono/stereo | 用途 |
|---|---|---|---|---|---|
| **MMAudio 1D mel-VAE** | 16 kHz | ~31 Hz (5s→157 token) | 20 (embed)/80 (mel) | mono | Ovi 复用 |
| **AudioLDM2 mel-VAE** | 16 kHz | ~25 Hz | – | mono | JavisDiT 复用 |
| **Music-DCAE** | mel-spec | t/f=8× | – | mono | UniVerse-1 音频专家 |
| **LTX-2 自训 causal mel-VAE** | 16 kHz | **25 Hz** | **128** | **stereo** | LTX-2 |
| **Kling-Foley Mel-VAE** | 44.1 kHz | **43 Hz** (1024× 下采样) | KL VAE | mono → Mono2Stereo | Kling-Foley §4.5 |
| **HunyuanVideo-Foley DAC-VAE** | **48 kHz** | **50 Hz** | **128** | mono | HunyuanVideo-Foley §4.1 |
| DAC | 44.1 kHz | 86 Hz | discrete (RVQ) | mono | 通用基线 |
| EnCodec / SoundStream | 24-48 kHz | 75 Hz | discrete (RVQ) | mono / stereo | 通用基线 |

> 📌 **Video 类比**：HunyuanVideo / Wan / OpenSora 的 3D VAE 把 video 从 `[3,T,H,W]` 压到 `[C,T',H',W']`，时空都下采样 4-8×；audio VAE 通常**只下采样时间轴**（约 100-1000×），channel 中等。**audio latent 是"无空间的纯时序序列"**。

### 2.4 三层 vs 网络的"工作位置"

| 层 | 谁在用 | 为什么 |
|---|---|---|
| Waveform 直接生成 | WaveNet, MelGAN, HiFi-GAN（vocoder） | 是 spec→波形的最后一步，非生成主体 |
| Mel-spec 上 diffusion | Diff-Foley, AudioLDM 早期 | 把 mel-spec 当 2D 图像扩散 |
| **Latent diffusion**（主流） | **MMAudio, Kling-Foley, HunyuanVideo-Foley, Ovi, LTX-2, JavisDiT, UniVerse-1, daVinci** | 计算高效；与 video latent 同构性好；适合 DiT |

> **结论**：当前 V2A / JAVG 几乎清一色 **latent flow matching**，与 video 主流（SVD/DiT）路径一致——这是"audio 与 video 联合训练"工程上可行的基础。

---

## 3. Audio 编码器：从波形到 Latent 的几条主流路径

把"5 秒 48 kHz stereo 波形（≈ 480k 采样）"压成"几百个 latent token"是 V2A 系统第一步，也是隐性瓶颈（codec 重建质量决定生成质量上界）。三大主流路径：

### 3.1 路径 A：Mel-VAE（最经典）

`waveform → STFT/Mel → 2D-CNN VAE encoder → latent z → 2D-CNN decoder → mel → vocoder → waveform`

**代表**：AudioLDM 系列、Stable Audio Open、**Kling-Foley**、JavisDiT 复用的 AudioLDM2、Make-An-Audio2。

**优点**：
- 中间 mel-spec 是"伪图像"，直接套 image VAE 架构；
- 训练简单，开源生态成熟；
- decoder 输出 mel-spec，再用 vocoder（HiFi-GAN/BigVGAN）回到波形——**vocoder 与 VAE 解耦**便于单独优化。

**缺点**：
- mel→waveform 是 lossy 的（相位被丢弃后由 vocoder 估计），**音乐/高频细节会损失**；
- 需独立训 vocoder，pipeline 是两阶段。

**Kling-Foley 实现细节**（`Kling-Foley.pdf` §4.5）：
- 编码器是 **32 层堆叠 1D 卷积**（结构类似 Make-An-Audio 2），从 44.1 kHz 波形得到 43 Hz latent（即 1024× 时间下采样）；
- **VAE 训练采用四阶段渐进式**（Algorithm 2）：
  - Stage 1：纯 `L_mse`（mel 重建）；
  - Stage 2：加 `L_kl`（**带 margin ∆ 防 KL collapse**：`L_kl = max(0, D_KL - ∆)`）；
  - Stage 3：加 `L_g + L_d`（GAN 对抗训练）；
  - Stage 4：**冻结 encoder + VAE，只训 decoder + discriminator** 进一步精修。
- decoder 输出单声道 mel → **Mono2Stereo 模块**预测 L/R 比例 → vocoder 出双声道波形（§4.6）。

> **Mono → Stereo as ratio prediction** 是聪明设计：把 stereo 数据稀缺问题变成"在 mono 基础上预测 [L/M, R/M] 比例"，**减少数据需求 + 训练稳定**。LTX-2 直接把 stereo 做进 VAE encoder（in_channels=2），是另一条路（更激进但需充足 stereo 数据）。

### 3.2 路径 B：1D Waveform CNN-VAE

`waveform → 1D-CNN encoder → latent z → 1D-CNN decoder → waveform`

**代表**：Stable Audio Open VAE、MMAudio 1D-VAE（被 Ovi 复用）。

**特点**：不经过 mel-spec，直接卷积下采样；decoder 直接出波形——**单阶段**，不需 vocoder；但需大量数据。

### 3.3 路径 C：DAC / EnCodec / SoundStream（Neural Audio Codec）

原本为**离散 token 化**（用于 AudioLM 等 AR LM）设计：
`waveform → 1D Conv encoder → RVQ (Residual Vector Quantization) → 离散 codes → decoder → waveform`

**代表**：DAC（Kumar et al., 2023）、EnCodec、SoundStream。

**HunyuanVideo-Foley 的"DAC-VAE"巧妙改造**（`HunyuanVideo-Foley.pdf` §4.1）：

> "we develop DAC-VAE by **replacing the Residual Vector Quantization (RVQ) blocks in DAC with a variational autoencoder architecture**. This approach employs Gaussian distribution modeling in the latent space and substitutes quantization loss with KL divergence regularization, thereby achieving continuous encoding."

即：保留 DAC 强大的 1D 卷积 encoder/decoder + adversarial training 框架，但把 "RVQ 离散量化" 换成 "高斯连续 latent + KL 正则"，得到**连续 latent**适合 diffusion / flow matching。

**重建质量对比**（HunyuanVideo-Foley Table 4，128-dim 版本）：

| 任务 | Method | PESQ↑ | STOI↑ | SI-SDR↑ | Mel-dist↓ | latent rate | latent dim |
|---|---|---|---|---|---|---|---|
| AudioSet | DAC (discrete) | 4.17 | 0.94 | 11.08 | 0.48 | 86 Hz | discrete |
| AudioSet | Stable Audio Open | 2.33 | 0.72 | 3.32 | 0.83 | 21.5 Hz | 64-d |
| AudioSet | **DAC-VAE 128 (HunyuanVideo-Foley)** | **4.45** | **0.98** | **14.76** | **0.27** | 50 Hz | 128 |
| LibriTTS Speech | DAC-VAE 128 | **4.50** | 0.99 | 14.37 | 0.26 | 50 Hz | 128 |
| Song Describer | DAC-VAE 128 | **4.45** | 0.99 | 17.40 | 0.29 | 50 Hz | 128 |

**结论**：DAC-VAE **在所有指标击败原 DAC（离散）和 Stable Audio Open**，且在 **48 kHz、50 Hz latent rate、128 dim** 这一更友好的扩散空间设置下取得最好结果。**channel 数 64 → 128 带来巨大跃升**（PESQ 3.59 → 4.45）——这与 video latent 的 "channel scaling 比下采样比例更关键" 经验一致。

> 📌 **Video 类比**：路径 C 类似把 VQGAN 的 "discrete tokens" 退化回 "continuous latent"，与 LDM/SD 走的路完全一致。给视频研究者一个直接迁移的工程提示：**任何 RVQ-codec 都可以通过"换 quant → 换 KL"改成 continuous latent**。

### 3.4 路径 D：Universal Audio Codec（多任务统一）

**Kling-Foley 提出的设计目标**（§4.5 + §6.5）：用同一个 codec 同时支持 **sound effect / music / speech / singing** 四类。

- 在 4 任务上对比 MMAudio codec，**Kling-Foley 全面胜出**（Table 3）；
- 关键是数据分布广 + 渐进式损失调度。

**HunyuanVideo-Foley DAC-VAE 同样展示 universal 能力**：在 sound (AudioSet) / music (Song Describer) / speech (LibriTTS) 三类上**一致击败**专用 DAC 与 Stable Audio Open。

### 3.5 三条路径横向对比

| 维度 | Mel-VAE (A) | 1D Waveform CNN-VAE (B) | DAC-VAE (C) |
|---|---|---|---|
| 输入 | mel-spec | waveform | waveform |
| 中间表示 | mel 频谱图 | 1D 信号 | 1D 信号 |
| 是否需要 vocoder | **是** | 否 | 否 |
| 训练阶段数 | 2（VAE + vocoder） | 1 | 1（含对抗） |
| 重建上界 | 受 vocoder 限制 | 取决数据规模 | **当前最高** |
| 计算量 | 中 | 中 | 高（48 kHz 直接卷积） |
| 主要采用者 | AudioLDM2 / **Kling-Foley** / Stable Audio | Ovi (mmaudio) / Stable Audio Open | **HunyuanVideo-Foley** |

---

## 4. Audio Vocoder：从频谱回到波形

只有路径 A（Mel-VAE）需要 vocoder。Vocoder 解决：**mel-spec 丢弃了相位信息，需从幅度谱估计相位 + 重建 1D 波形**。

| Vocoder | 范式 | SR | 通道 | 速度 | 出处 |
|---|---|---|---|---|---|
| WaveNet | 自回归 dilated CNN | 16-22 kHz | mono | 慢 | DeepMind 2016 |
| **HiFi-GAN** | GAN 卷积 | 22 / 24 / 44.1 kHz | mono | 实时 | NeurIPS 2020 |
| HiFi-GAN V1 | （HiFi-GAN 大版本） | 同上 | mono | 实时 | LTX-2 fine-tune 用 |
| **BigVGAN** | GAN + snake 激活 | 24 kHz | mono | 实时 | NVIDIA, ICLR 2023 |
| ADaMoSHiFiGAN-v1 | HiFi-GAN 变体 | 25.6 kHz | mono | 实时 | UniVerse-1 |

**LTX-2 的关键创新**（`LTX2.pdf` §3.3.1）：在 HiFi-GAN V1 基础上**把 channel 翻倍以支持 stereo 输出**，从 16 kHz mel-spec 直接重建 **24 kHz stereo 波形**。

**Vocoder 在 V2A pipeline 中的位置**：

```
DiT 输出 latent z → Audio VAE Decoder → mel-spec → Vocoder → waveform .wav
                                         └────────────────────┘
                                       这一段共同决定最终听感质量
```

> **给视频研究者的提示**：vocoder 是音频专属、技术成熟、几乎不再创新的模块——大多数 V2A 论文直接用 HiFi-GAN/BigVGAN 现成 checkpoint。如果你做 V2A，**不必自己训 vocoder**，但要知道它的存在和瓶颈（高频细节 / 相位伪影主要来自这里）。

---

## 5. Audio 条件信号与文本编码器（CLAP / T5 / Synchformer）

V2A 系统的输入除了 video 帧 + noisy audio latent，通常还有 **text caption** 与**音视频同步特征**。这些条件信号的来源决定了模型对齐能力的上限。

### 5.1 Text encoder：CLAP vs T5 vs LLM

| Encoder | 是否 audio-aligned | 维度 | 主要用途 |
|---|---|---|---|
| **T5 / T5-Base / umT5** | 否（纯文本） | 768-4096 | 通用文本（Kling-Foley、UniVerse-1、Ovi、JavisDiT） |
| **CLAP** (Elizalde et al., 2023) | **是**（双塔对齐音频） | 512 | 提供"文本-音频共享语义空间"，**HunyuanVideo-Foley 主选** |
| **LAION-CLAP** (Wu et al., 2024) | 是 | 512 | 同上，更大规模（音乐/SFX 强） |
| **Gemma3-12B / decoder-only LLM** | 否 | 3072+ | LTX-2 选用，强语义但需 thinking-tokens 修正 |
| **MetaCLIP (ViT-bigG-14)** | 视觉-文本 | 1280 | Kling-Foley **vision encoder** |
| **SigLIP-2** | 视觉-文本 | 1152 | HunyuanVideo-Foley **vision encoder** |
| **ImageBind text branch** | 视-音-文 三模态 | 1024 | JavisDiT 的 ST-Prior 估计；早期 V2A baseline |

**为什么 V2A 用 CLAP，JAVG 倾向 T5？**

- **CLAP**：双塔对比训练（audio↔text），text embedding **本身就在音频语义空间**，特别适合"以文为锚生成音频"的任务（TTA、TV2A）。HunyuanVideo-Foley 选 CLAP 合理。
- **T5 / umT5**：通用文本理解，更利于**同时驱动 video + audio**（JAVG 场景）。Ovi 论文 Table 3 消融显示，**统一 T5 prompt 同时给 video 和 audio 比"CLAP 给 audio + T5 给 video"显著更好**——video 细节会启发 audio，反之亦然。

### 5.2 Vision encoder：CLIP / SigLIP / MetaCLIP / Synchformer

V2A 的 vision encoder 通常**和 V2V 不同**：不需重建图像，但要捕捉**与声音相关的视觉语义和动作**。

| Vision encoder | 关注点 | 帧率 | 代表用法 |
|---|---|---|---|
| **CLIP ViT-L/14** | 全局语义 | 1-2 Hz | VTA-LDM, FoleyCrafter |
| **MetaCLIP ViT-bigG-14** | 强语义 + 多模态对齐 | – | **Kling-Foley** |
| **SigLIP-2** | 多语言 + dense feature | – | **HunyuanVideo-Foley** |
| **DINOv2 / V3** | 自监督密集特征 | – | UniVerse-1 ID metric |
| **Synchformer** (Iashin et al., 2024) | **稀疏同步线索**（口型、敲击瞬间） | **24-25 Hz**（高密度） | **Kling-Foley + HunyuanVideo-Foley + MMAudio + LTX-2** 一致采用 |

> 📌 **Synchformer 的关键作用**：与 CLIP/SigLIP "全局语义"互补，提供**逐帧同步线索**。**这是 V2A 系统能做到 ±20 ms 唇同步的关键模块**。

**HunyuanVideo-Foley 的 Synchformer 用法**（`HunyuanVideo-Foley.pdf` §3.3 Eq. 2-5）：
- 把 Synchformer 输出的 sync feature 与 flow matching timestep embedding **相加**得到条件信号 `c = c_sync + c_t`；
- 再通过 SiLU MLP 投影出 AdaLN 的 `(α, β, gate)`；
- 用 adaLN 调制每个 transformer block 的 normalize 后特征。

**Kling-Foley 的 Synchformer 用法**（`Kling-Foley.pdf` Algorithm 1 Stage 2）：
- `F_sync` 经投影 + 上采样 → frame-aligned sync feature，得到两类 token：
  - `align feature`（逐 token 注入 attention）；
  - `global feature`（与 duration/text 全局特征拼接，做 AdaLN 调制）。

### 5.3 三条平行注入路径

在 video 中你熟悉的"text → cross-attn → 视频 latent"是**单一路径**；audio 系统通常有**三条平行路径**：

```
                  ┌─── Text encoder (CLAP/T5)  ────► cross-attn / AdaLN
Audio noisy   ◄───┤
latent z      ◄───┤── Vision encoder (SigLIP/CLIP)  ──► joint self-attn or cross-attn
              ◄───┤
                  └─── Sync encoder (Synchformer)  ────► AdaLN modulation
```

**Kling-Foley 与 HunyuanVideo-Foley 都明确区分了"全局语义对齐"和"细粒度时序对齐"两个目标**，分别由 (CLAP/SigLIP) 和 (Synchformer) 承担——这是 V2A 系统的 standard practice。

---

## 6. V2A 代表工作深度解析

> 本节优先聚焦本目录新增的两篇 V2A 论文，并补充 V2A 领域必须了解的若干基线。**JAVG 系列工作（JavisDiT/UniVerse-1/Ovi/LTX-2/daVinci/Seedance）已在 `Joint_Audio_Video_Generation_Survey.md` 详尽分析，这里只在必要处对照引用**。

### 6.1 MMAudio（Cheng et al., CVPR 2025）— V2A 现代基线

**论文**：arXiv:2412.15322；**主页**：https://hkchengrex.com/MMAudio/

#### 核心设计
- **MMDiT (Multi-Modal Diffusion Transformer)**（来自 SD3）：text + video + audio 三流通过 joint self-attention 融合；
- 引入 **synchronization features (Synchformer)** 改善时序对齐；
- **多模态联合训练**：视频-音频对（VGGSound）+ 文本-音频对（WavCaps）混合训练，弥补 V2A 数据不足；
- **音频 1D-VAE @ 16 kHz + BigVGAN vocoder**（**被 Ovi 直接复用**）。

#### MMAudio Large 主要指标（VGGSound test）
- FD_PANNs **6.29**（KL 1.77, IB 29.26, DeSync 0.45）—— V2A SOTA 之一，被后续所有工作作为对照。

> 📌 **MMAudio 在本套讨论中的核心地位**：
> 1. **MMDiT block + joint self-attention** 设计被 Kling-Foley、HunyuanVideo-Foley **直接继承并改进**；
> 2. **1D mel-VAE** 是 Ovi 音频塔基础；
> 3. **VGGSound + WavCaps 联合训练范式** 是 Kling-Foley "flexible pairwise training" 思路源头。
>
> **理解 MMAudio = 理解 2025 V2A 半壁江山的起点**。

---

### 6.2 Kling-Foley（Kuaishou, 2025-06）

**论文**：Wang, Zeng, Qiang et al., "Kling-Foley: Multimodal Diffusion Transformer for High-Quality Video-to-Audio Generation", arXiv:2506.19774（本目录 `Kling-Foley.pdf`）。
**主页**：https://klingfoley.github.io/Kling-Foley/

#### 6.2.1 核心 Insight

针对 MMAudio 局限：
1. MMAudio 局限于 ambient sound + SFX，**不支持 BGM**（音乐）和**变长输入**；
2. 训练数据只有 VGGSound（550 h）+ WavCaps，规模有限。

**Kling-Foley 主张**（§1）：
> "We propose Kling-Foley... using **large-scale variable-length multimodal data**, combining video semantic alignment, audio-visual synchronization alignment, and text conditions to achieve **accurate joint control modeling of multi-scenario sound effects**."

具体贡献：
1. **Universal Latent Audio Codec**：sound effect / music / speech / singing 四类统一编码（§4.5）；
2. **Variable-duration support** + **stereo rendering**（Mono2Stereo）；
3. **大规模数据 + Kling-Audio-Eval benchmark**（21K 多模态评测样本，**首个含 video + video-caption + audio + audio-caption + sound-event-label 五项的工业级 benchmark**）。

#### 6.2.2 架构详解（`Kling-Foley.pdf` Fig. 2 + Algorithm 1）

**整体范式**：基于 SD3 MMDiT + FLUX 单模态 block 思路（§3.2、§4.1），用 flow matching 训练。

**5 个关键模块**：

1. **Conditioning Encoders**（§3.1）
   - Text：**T5-Base**（不是 CLAP）；
   - Vision：**MetaCLIP ViT-bigG-14-QuickGELU**；
   - Align：**Synchformer**。

2. **Multimodal Joint Conditioning**
   - `F_sync` 经投影 + 上采样 → frame-aligned sync feature；
   - 生成两类 token：**align feature** + **global feature**（含可学习 duration embedding，§4.2）；
   - duration embedding 由两个标量（`seconds-start`、`seconds-total`）经 "per-second learnable embedding" 得到——**支持任意时长**。

3. **Aligned RoPE Positional Embedding**（§3.4）
   - 仅对 visual / audio 应用 RoPE（**不给 text**，因为 text 没固有时序）；
   - **关键**：visual token 帧率 < audio token 帧率，因此 **proportionally scale visual RoPE 的频率分量** 来匹配 audio 的高时间分辨率；
   - 与 Ovi 的 "Audio RoPE freq × 31/157" **方向相反但目标相同**——都让两流位置编码"在同一时间尺度对齐"。

4. **MM-DiT Block + Audio-only Single-Modality Block**（§3.2 + §4.4）
   - 前 N1 个 MM-DiT block：text + video + audio 三流 joint self-attention（QKV 各自投影后**拼接成长序列**做 attention）；
   - 后 N2 个 single-modal block：**只保留 audio 流**——类比 FLUX "double stream + single stream" 设计；
   - 整个 block 由 sync feature + timestep embedding 通过 **AdaLN** 调制。

5. **Latent Audio Codec**（§4.5）— 见 §3.1：mel encoder（32 层 1D-Conv）+ KL VAE（margin ∆）+ mel decoder + discriminator；4 阶段渐进训练；**Mono2Stereo**（mono mel → 预测 L/R 比例 → vocoder×2 → stereo）。

#### 6.2.3 Flexible Pairwise Training（§3.2 + §4.4）

**单模型同时支持 TTA / V2A / TV2A**：
- 训练时随机 dropout 某模态（用 placeholder embedding `e_v, e_t` 代替）；
- 推理时灵活组合可用条件；
- 与 MMAudio "audio-video + audio-text 联合训练" 思路一致，但 Kling-Foley 把它系统化为 placeholder mechanism。

#### 6.2.4 Scaling 实验（§6.2）

维度 d、隐藏维 d_hidden、attention heads h 协同 scale，保持 `h/d ∈ [20, 100]`：
- 1.5B：17 heads, depth 23；
- 3B：23 heads, depth 27；
- 6B：32 heads, depth 27（仅 width scaling）。

> **Insight**：相比 video，audio scaling 法则尚处于探索期，但 Kling-Foley 给出明确的 1.5B → 6B 配方。

#### 6.2.5 主要结果（VGGSound test, §6.5 Table 2）

| Method | FD_PANNs↓ | KL↓ | IB↑ | DeSync↓ | SDR↑ | MCD↓ |
|---|---|---|---|---|---|---|
| MMAudio | 6.29 | 1.77 | 29.26 | 0.45 | -3.09 | 2.84 |
| **Kling-Foley** | 7.60 | 1.86 | **30.75** | **0.43** | **-2.41** | **2.60** |

- **语义对齐 (IB)、时序对齐 (DeSync)、音频质量 (SDR/MCD) 全面胜出**；
- 分布匹配 (FD/KL) 略输 MMAudio——论文坦诚归因于 **VGGSound 是 MMAudio 训练域**（§6.5），存在 in-domain 偏置。

#### 6.2.6 Kling-Audio-Eval Benchmark（§5.3，重要贡献）

| 数据集 | #clips | 时长 | video | video caption | audio | audio caption | #class |
|---|---|---|---|---|---|---|---|
| AudioSet | 18K | 50h | ✅ | ❌ | ✅ | ❌ | 527 |
| VGGSound | 15K | 41.7h | ✅ | ❌ | ✅ | ❌ | 309 |
| AudioCaps | 1K | 2.7h | ❌ | ❌ | ✅ | ✅ | – |
| Clotho | 1K | 6h | ❌ | ❌ | ✅ | ✅ | – |
| **Kling-Audio-Eval** | **21K** | **58.6h** | ✅ | ✅ | ✅ | ✅ | **1919** |

> 📌 **业界首个 5-属性齐全的 V2A benchmark**；HunyuanVideo-Foley（2025-08）也直接采用 Kling-Audio-Eval 作为主评测集。

#### 6.2.7 局限（§8）

- **复杂物理过程音效保真不足**（多人对话、连锁碰撞）；
- **>20s 视频出现 sync drift**（与 LTX-2、Seedance 一致痛点）；
- **小众场景**（文物修复、外科手术）样本不足。

---

### 6.3 HunyuanVideo-Foley（Tencent, 2025-08）

**论文**：Shan, Li, Cui et al., "HunyuanVideo-Foley: Multimodal Diffusion with Representation Alignment for High-Fidelity Foley Audio Generation", arXiv:2508.16930（本目录 `HunyuanVideo-Foley.pdf`）。
**主页**：https://szczesnys.github.io/hunyuanvideo-foley/

#### 6.3.1 核心 Insight：三大问题三大方法

> 三个 V2A 痛点（§1）：
> 1. **Multimodal Data Scarcity**（VGGSound 只有 ~550 h）；
> 2. **Modality Imbalance**（现有方法过度依赖 text，忽视 video 视觉语义——例如 prompt "海浪声" + 视频含海鸥/脚步，模型只生成海浪声）；
> 3. **Audio Quality**（背景噪声 / 语义不一致伪影）。

> 三个对应解：
> 1. **100k 小时 TV2A 数据 pipeline**（§3.1）；
> 2. **Modality-Balanced MMDiT**（双流 audio-video joint attention + text cross-attention，§3.3）；
> 3. **REPA Loss**（用预训练自监督音频 encoder 引导 latent，§3.4）。

#### 6.3.2 架构详解（`HunyuanVideo-Foley.pdf` Fig. 2）

**总览**：**N1 = 18 层 MMDiT (audio + video 双流) + N2 = 36 层单模态 audio DiT**，hidden_dim=1536, heads=12（§4.1）。

**模块逐一拆解**：

1. **Multimodal Encoders**（§3.3）
   - Video：**SigLIP-2** → `F_v ∈ [B, L_v, D]`（视觉语义）；
   - Text：**CLAP** → `F_t ∈ [B, L_t, D]`（文本语义，**注意是 CLAP 不是 T5**）；
   - Audio：**自训 DAC-VAE** → `x ∈ [B, L_a, D]`（continuous, 50 Hz, 128-dim, 48 kHz；§4.1 + Table 4）；
   - Sync：**Synchformer** → `F_s ∈ [B, L_s, D]`（同步线索）。

2. **Dual-Phase Attention with Interleaved RoPE**（§3.3，关键创新）
   - **第一相 Joint Self-Attention**：`audio_latent ⊕ visual_feature → Q=K=V`，用 **interleaved RoPE** 编码位置；
   - **第二相 Cross-Attention**：concatenated audio-visual 序列做 Q，**CLAP text** 作 K、V。
   - **Interleaved RoPE 具体做法**（§3.3 Eq. 1）：
     ```
     先把 audio (length L_a) 与 visual (length L_v) 各自 nearest-neighbor 插值到 L = max(L_a, L_v)；
     然后交错排列：F_av[:, 2t-1, :, :] = x[:, t, :, :]
                   F_av[:, 2t,   :, :] = F_v[:, t, :, :]
     对这个交错序列应用 RoPE（即相邻 audio/visual token 拿到连续位置编码）；
     最后再 decouple 回 audio + visual 序列做 self-attention。
     ```
   - **为什么这样做**：传统 RoPE 单独应用到两序列，position 0 audio 与 position 0 visual 没有"相邻"关系；交错后 audio[t] 与 visual[t] 在 RoPE 看来是 position 2t-1 与 2t，**位置相邻 → RoPE 自然引导对齐**。

3. **Synchronization-Modulated AdaLN**（§3.3 Eq. 2-5）
   - `c = c_sync + c_t`（sync feature + flow timestep embedding）；
   - 通过 SiLU MLP 投影出 (α, β, gate)；
   - block 内：`y_mod = LayerNorm(y) ⊙ (1+α) + β; y_out = y + y_attn ⊙ gate`；
   - **gate 初始化为 0** 保证训练稳定（"W_α, W_β, W_g initialized to zero vectors"）。

4. **REPA (Representation Alignment) Loss**（§3.4，第二大创新）
   - 思路源自 Yu et al. 2024 REPA（视觉 latent diffusion 加速训练的技巧）；
   - 在 audio 上的迁移：取**某中间 unimodal DiT 层**的隐状态 `h`，过 MLP 得 `H = MLP(h)`；
   - 目标特征：用预训练 **ATST-Frame** 自监督音频 encoder 抽 `F_r = E_ATST(x)`；
   - 损失：`L_REPA = - (F_r · H) / (|F_r| · |H|)` —— 余弦相似度最大化。
   - **效果**（§4.3 Table 6 ablation）：相比 w/o REPA，PQ 6.23→6.28, IB 0.31→0.33, CLAP 0.30→0.34；ATST 单独优于 EAT 单独以及两者结合（"feature distribution 不一致反而有害"）；
   - **REPA 应用位置消融**（Table 7）：UniDiT 浅层（layer 8）效果最好，比 MMDiT 阶段或两阶段都用更好。说明：**深层网络对 fine-grained 表征已强，REPA 在浅层注入"语义锚"最有效**。

5. **Hybrid MMDiT + UniDiT 设计**（§3.2）
   - 18 dual-stream blocks → 36 single-stream audio blocks；
   - 这种 "**先双流融合再单流深化**" 与 Kling-Foley 完全同构（FLUX 风格），但 HunyuanVideo-Foley 的 **N2/N1 = 2** 比例更高，说明对 audio 单独深化的重视；
   - **Ablation (Table 5)**：移除 unimodal DiT → DeSync 0.78→0.79, PQ 6.38→6.23——单流 block 是必要的。

#### 6.3.3 实验：3 数据集多角度领先

**Kling-Audio-Eval（Table 1）**：

| Method | FD_PaNNs↓ | KL↓ | PQ↑ | IB↑ | DeSync↓ | CLAP↑ |
|---|---|---|---|---|---|---|
| FoleyCrafter | 22.30 | 2.47 | 6.05 | 0.22 | 1.23 | 0.22 |
| V-AURA | 33.15 | 3.24 | 5.69 | 0.25 | 0.86 | 0.13 |
| Frieren | 16.86 | 2.95 | 5.72 | 0.21 | 0.86 | 0.16 |
| MMAudio (L-44.1kHz) | 9.01 | 2.17 | 5.94 | 0.30 | 0.56 | 0.27 |
| ThinkSound (w/o.CoT) | 9.92 | 2.39 | 5.78 | 0.22 | 0.67 | 0.22 |
| **HunyuanVideo-Foley** | **6.07** | **1.89** | **6.12** | **0.38** | **0.54** | 0.24 |

**MovieGen-Audio-Bench 主观评测（Table 3）**：

| Method | MOS-Q↑ | MOS-S↑ | MOS-T↑ |
|---|---|---|---|
| MMAudio | 3.58±0.84 | 3.63±1.00 | 3.47±1.03 |
| **HunyuanVideo-Foley** | **4.14±0.68** | **4.12±0.77** | **4.15±0.75** |

**关键观察**：
- IB（视觉语义对齐）相比 MMAudio 0.30→0.38，**+27%**——直接验证 "modality imbalance" 问题被 dual-phase attention 缓解；
- VGGSound 上 FD/KL 略输 MMAudio（与 Kling-Foley 类似的 in-domain 偏置）；
- 3 个数据集**所有主观维度 (MOS-Q/S/T) 都 +0.5 以上**，是相当显著的人评胜出。

#### 6.3.4 Ablation 重点（§4.3）

**Table 5：MMDiT 注意力策略消融**：

| 策略 | DeSync↓ | IB↑ | PQ↑ |
|---|---|---|---|
| Joint self-attention (text+audio+video 三流) | 1.05 | 0.31 | 6.32 |
| Parallel cross-attention (audio↔text 与 audio↔video 分开) | 0.81 | 0.26 | 6.33 |
| **Joint self-attn (audio+video) + cross-attn (text)** | **0.78** | **0.32** | **6.38** |
| w/o interleaved RoPE | 0.79 | 0.31 | 6.36 |

**Insight**：
- 三流全 join 不是最优——audio↔video 是**逐帧时序对齐**，audio↔text 是**全局语义引导**，**两类对齐用不同机制处理**显著更好；
- interleaved RoPE 比传统 RoPE DeSync 提升不大（0.79→0.78），但与 cross-attn 配合带来稳定提升。

#### 6.3.5 数据 Pipeline（§3.1，**100k 小时**）

```
原始视频 → 滤除无音频流
       → Scene detection + 切 8s 片段
       → Silence ratio > 80% 丢弃
       → Bandwidth detection（保留 SR > 32 kHz）
       → Audio quality (AudioBox-Aesthetic) + SNR 阈值
       → ImageBind 语义对齐 + AV-align 时序对齐
       → Speech-music detection + audio classification → 类别标签
       → GenAU caption 生成
最终 ~100k 小时 TV2A 数据集
```

#### 6.3.6 Bandwidth Tagging（§A.1，工程小技巧）

训练数据采样率混杂（16k~48k），给 SR ≥ 16 kHz 样本 caption 加 `"high-quality"` tag；推理时也加此 tag。模型学会"看到 high-quality tag → 生成富高频"，**显著改善生成 spectral 的高频保真**。

---

### 6.4 其它代表 V2A 工作快览

| 工作 | 时间 | 范式 | 关键特点 | arXiv |
|---|---|---|---|---|
| **SpecVQGAN** | 2021 | Visual feat → discrete spec tokens (transformer AR) | 早期视觉条件音频生成 | 2110.08791 |
| **Im2Wav** | 2022 | CLIP feature → autoregressive | 图像→音频 | – |
| **Diff-Foley** | 2023-06 | CAVP (contrastive audio-visual pretrain) + latent diffusion on mel | **首次把 contrastive AV pretrain 用于 V2A** | 2306.17203 |
| **V2A-Mapper** | 2023 | CLIP→CLAP 投影 + AudioLDM | 轻量级 mapper（不重训 TTA） | 2308.09300 |
| **Seeing & Hearing** | 2024 | ImageBind 把 video 转 text → AudioLDM | 跨模态对齐 via 共享 embedding | – |
| **FoleyCrafter** | 2024 | Pretrained TTA + Semantic Adapter + Temporal Controller | UNet cross-attn 注入 visual + onset | 2407.01494 |
| **VTA-LDM** | 2024 | CLIP-based vision + auxiliary embeddings | latent diffusion | 2407.07464 |
| **V-AURA** | 2024 | **High frame-rate (6×)** visual + autoregressive | 强调 motion 细节 | 2409.13689 |
| **Frieren** | 2024 | **Rectified Flow Matching** + reflow + 1-step distillation | V2A 高效推理 | 2406.00320 |
| **MMAudio** | 2024-12 / CVPR'25 | **MMDiT + 多模态联合训练 + Synchformer** | V2A 现代基线 | 2412.15322 |
| **ReWaS** | 2024 (AAAI) | Energy-based constraints + handcrafted audio feat | 处理 cross-modal gap | – |
| **VATT** | 2021 | Video-Audio-Text Transformer, convolution-free | 早期三模态对齐 | 2104.11178 |
| **ThinkSound** | 2025-06 | **Chain-of-Thought 三阶段 V2A** | LLM-driven 可交互生成 | 2506.21448 |
| **Kling-Foley** | 2025-06 | **MMDiT + Universal Codec + Mono2Stereo + Variable Duration** | 见 §6.2 | 2506.19774 |
| **HunyuanVideo-Foley** | 2025-08 | **MMDiT + REPA + DAC-VAE + Interleaved RoPE** | 见 §6.3 | 2508.16930 |

#### 6.4.1 Diff-Foley 与 CAVP（重要历史地位）

Diff-Foley 第一个把 **"对比学习预训练 (CAVP)"** 引入 V2A：先用大规模 audio-video 对训一个 audio-visual 共享 embedding 空间（类似 CLIP，但跨模态是 audio↔video 而非 image↔text），再在此 latent 上做 diffusion。这条路被 **JavisDiT 的 ST-Prior estimator**（用 ImageBind text encoder + 对比负样本）继承精神。

#### 6.4.2 MMAudio 的"双数据集联合训练"

V2A 高质量数据少（VGGSound ~550h），但 audio-text (AudioCaps/WavCaps) 数据多得多，MMAudio 提出**单模型同时见 audio-video 数据和 audio-text 数据**：

- 见 `(audio, video)`：text 用 placeholder；
- 见 `(audio, text)`：video 用 placeholder。

被 Kling-Foley 系统化为 "Flexible Pairwise Training"（§6.2.3）。

#### 6.4.3 Frieren 的 Rectified Flow

Frieren 是较早把 **rectified flow + reflow + 1-step distillation** 引入 V2A 的工作，对效率敏感的应用（实时 Foley）有借鉴价值。它的 "1-step" 思路在 daVinci-MagiHuman 的 DMD-2 蒸馏上有更彻底的实现。

---

## 7. 音频如何"加进"DiT 网络：注入位置与机制图谱

video 研究者最想理解的部分：**audio 不是 video 的一个新通道**，它需要独立的注入和对齐机制。下面以 DiT block 为单位梳理三种主流注入点。

### 7.1 注入位置 1：作为另一序列与 video token 共做 Self-Attention（Joint）

```
sequence = [video_tokens, audio_tokens, (text_tokens)]
attn = SelfAttention(sequence)
```

- **代表**：MMAudio、Kling-Foley、HunyuanVideo-Foley（前 18 层）、daVinci（全部 40 层，单流）；
- **优点**：信息流动最强，video 与 audio 直接对话；
- **缺点**：序列长度暴涨（attention O((Lv+La)²)），且 video token 数远超 audio token，需小心 token 比例（HunyuanVideo-Foley 用 nearest-neighbor 把短的插值到长的，再 interleaved RoPE 对齐）。

### 7.2 注入位置 2：Bidirectional Cross-Attention（双流）

```
in video stream:  Q=video,  K=V=audio   →  attended_v
in audio stream:  Q=audio,  K=V=video   →  attended_a
```

- **代表**：Ovi（双向 cross-attn + scaled RoPE）、LTX-2（双向 cross-attn + cross-modality AdaLN）、JavisDiT（MM-BiCrossAttn 复用 attention matrix）、UniVerse-1（frame-wise cross-attn via mel↔vid MLP）；
- **优点**：双流参数独立，可对各自模态深度优化；
- **缺点**：每层多一对 attention，单步成本高。

### 7.3 注入位置 3：AdaLN 调制 (sync feature → α, β, gate)

```
modulation_signal = c_sync + c_t   # sync feature 来自 Synchformer; c_t 是 timestep
α, β, gate = MLP(modulation_signal)
y_mod = LayerNorm(y) * (1+α) + β
y_out = y + Attention(y_mod) * gate
```

- **代表**：HunyuanVideo-Foley（核心机制 Eq. 2-5）、Kling-Foley、LTX-2（cross-modality AdaLN）、几乎所有 V2A/JAVG 工作；
- **优点**：参数少、训练稳定（gate 初始 0 保证 identity init），可注入"非 token 形式"的全局/帧级信号；
- **缺点**：表达力弱于 cross-attention，通常作辅助而非主路径。

### 7.4 三种注入位置的互补使用

**HunyuanVideo-Foley 是教科书级整合**：
- **Joint self-attention**（位置 1，audio+video）→ 细粒度时序；
- **Cross-attention from text (CLAP)**（位置 2 简化版，单向）→ 全局语义；
- **Sync-modulated AdaLN**（位置 3）→ 帧级唇同步。

**Kling-Foley 用法**：
- **Joint self-attention**（位置 1，三流：text+video+audio）；
- **AdaLN with align/global features**（位置 3）。

**LTX-2 用法**：
- **Bidirectional cross-attention**（位置 2，video↔audio）；
- **Text cross-attention**（位置 2 简化版）；
- **Cross-modality AdaLN**（位置 3 升级版，用对方 timestep 调制）。

> 📌 **给视频研究者的设计原则**：当你思考"如何把 audio 加入 video 网络"时，**先问自己三个问题**：
> 1. 我希望 audio 与 video **在哪个粒度对齐**？（帧级 sync → AdaLN with Synchformer；全局语义 → cross-attn with CLAP/T5；spatial × temporal → JavisDiT 风格 ST-Prior）
> 2. 两条流是否**对称**？（对称双流 → bidirectional cross-attn；不对称 → 主流加 cross-attn 注入）
> 3. **训练成本预算**？（敏感 → joint self-attn 共享主干；性能优先 → 双流 + bidirectional cross-attn）

---

## 8. 音视频对齐机制：spatial / temporal / semantic 三轴

这是 V2A / JAVG 的灵魂问题。"对齐"看起来只是"时间戳要对得上"——但实际上有三个独立的轴：

### 8.1 三轴对齐定义

| 对齐轴 | 含义 | 失败表现 | 主要解决机制 |
|---|---|---|---|
| **Temporal**（时序） | 事件起止时刻一致 | 鼓点提前 100 ms / 唇动后于声音 | Synchformer + AdaLN; RoPE 缩放; interleaved RoPE |
| **Spatial / Frequency** | 视觉对象位置 ↔ 音频频率分布 | 海鸥在画面右上角但声音是低频鸣 | JavisDiT 的 ST-Prior（spatial query × H×W vs audio M）；其它工作多忽略 |
| **Semantic**（语义） | 类别 / 物体 / 场景 一致 | prompt 说狗、视频是猫，声音是狗叫 | CLAP / T5 + cross-attention; ImageBind; CAVP |

### 8.2 主流对齐机制对照

| 工作 | Temporal | Spatial | Semantic |
|---|---|---|---|
| Diff-Foley | latent 时间步对齐 | – | **CAVP** |
| FoleyCrafter | onset detection + temporal controller | – | semantic adapter cross-attn |
| MMAudio | **Synchformer feature** | – | joint self-attn (text+video+audio) |
| Frieren | rectified flow | – | cross-modal fusion |
| V-AURA | **6× higher fps visual** | – | autoregressive |
| **Kling-Foley** | **Synchformer + Aligned RoPE (visual freq scaled)** + 1D-Conv local temporal | – | T5 + MetaCLIP via joint attention |
| **HunyuanVideo-Foley** | **Synchformer (AdaLN gating) + Interleaved RoPE** | – | CLAP via cross-attention（与 video joint attn 解耦） |
| JavisDiT | **Temporal Prior** (32 learnable tokens, ST-CrossAttn 沿 T 维) | **Spatial Prior** (32 tokens, ST-CrossAttn 沿 H×W 与 M 维)；**MM-BiCrossAttn 复用 attention matrix 双向** | T5 + ImageBind text encoder |
| UniVerse-1 | **frame-wise cross-attn**（每帧 video token 仅与对应帧 audio token 交互） | – | umT5 + lyric enc |
| Ovi | **Scaled RoPE**（audio freq × 31/157） | – | 统一 T5 prompt（Table 3 验证更好） |
| LTX-2 | **1D temporal RoPE + cross-modality AdaLN** | – | Gemma3-12B + thinking tokens |
| daVinci | **隐式**（单流 self-attn） | 隐式 | 统一 token 序列 |

### 8.3 关键 Insight

1. **几乎所有工作只处理 temporal + semantic，spatial / frequency 对齐被普遍忽略**——JavisDiT 是唯一显式建模 spatial × temporal 双轴的工作。从其 Fig. 7 看，spatial prior 确实定位到真正的发声对象（气泡而非旁边的潜水员）。
2. **Synchformer 已是 V2A temporal 对齐的事实标准**——MMAudio / Kling-Foley / HunyuanVideo-Foley / LTX-2 都用。
3. **RoPE 缩放是最简单的时序对齐手段**——Ovi 用 `audio_freq × 31/157`，Kling-Foley 反向用 `visual_freq × scale_up`，两者数学等价。
4. **HunyuanVideo-Foley 的 interleaved RoPE 是新方向**：与其缩放频率，不如把两序列 token 交错让 RoPE 自然引导对齐。

---

## 9. 评测指标：从 video 视角理解音频与跨模态指标

这是音频领域与视频领域**差异最大的部分之一**——音频圈惯用一套大型缩写指标体系，理解后可一一对应到 video 思维。

### 9.1 音频质量指标（单模态）

| 指标 | 含义 | 越高 / 越低 | Video 类比 |
|---|---|---|---|
| **FD-PANNs / FD-PaSST** | Fréchet Distance（在 PANNs/PaSST 特征空间） | ↓ | FVD (在 I3D/VideoMAE 特征空间) |
| **KL-PANNs** | KL Divergence (生成 vs 真实分布) | ↓ | (video 较少用) |
| **IS** (Inception Score) | 用 PANNs 分类器 | ↑ | IS (用 Inception) |
| **PQ** (Production Quality) | AudioBox-Aesthetic 子项：技术质量（清晰/动态/频率/空间感） | ↑ | 类似 LPIPS reverse |
| **PC** (Production Complexity) | AudioBox-Aesthetic 子项：音频复杂度（噪声多则 PC 高） | ↓**（注意！与名字直觉相反**）| – |
| **CE** (Content Enjoyment) | AudioBox-Aesthetic 子项：主观愉悦 | ↑ | – |
| **CU** (Content Usefulness) | AudioBox-Aesthetic 子项：内容可用性 | ↑ | – |
| **MOS-Q** | Mean Opinion Score: Quality | ↑ (1-5) | 人评 video quality |
| **PESQ** | Perceptual Evaluation of Speech Quality（专门 speech） | ↑ (1-4.5) | – |
| **STOI** | Short-Time Objective Intelligibility（speech 可懂度） | ↑ (0-1) | – |
| **SI-SDR** | Scale-Invariant Signal-to-Distortion Ratio | ↑ (dB) | PSNR (但 scale-invariant) |
| **SDR** | Signal-to-Distortion Ratio | ↑ (dB) | PSNR |
| **LSD** | Log-Spectral Distance | ↓ | – |
| **MCD** | Mel-Cepstral Distortion | ↓ | – |
| **Mel-Loss / STFT-Loss** | L1 distance in mel/STFT space | ↓ | L1 in pixel space |

### 9.2 跨模态对齐指标

| 指标 | 含义 | 越高 / 越低 | Video 类比 |
|---|---|---|---|
| **CLAP score** (LAION-CLAP) | 文本 ↔ 生成音频余弦相似度 | ↑ | CLIP score (text ↔ video) |
| **IB / IB-score** (ImageBind) | video ↔ audio 余弦相似度 (ImageBind 空间) | ↑ | (跨模态对齐) |
| **DeSync** (Synchformer) | 预测的 audio-video 时序错位（秒）| **↓**（越接近 0 越同步） | – |
| **AV-Align** (Yariv et al., 2024) | 光流 + onset 对齐（早期）| ↑ | – |
| **JavisScore** (JavisDiT) | ImageBind 滑窗 + 取最差 40% 帧平均 | ↑ | – |
| **MOS-S** | Mean Opinion Score: Semantic alignment | ↑ (1-5) | 人评语义对齐 |
| **MOS-T** | Mean Opinion Score: Temporal alignment | ↑ (1-5) | 人评时序对齐 |

### 9.3 公共基准

| 基准 | 提出者 | 规模 | 注释维度 | 何处使用 |
|---|---|---|---|---|
| **VGGSound** | Chen et al., 2020 | 15K test, 41.7h | video + audio + coarse label | 几乎所有 V2A 工作必报 |
| **AudioCaps** | Kim et al., 2019 | 1K test, 2.7h | audio + caption | TTA 评测 |
| **Clotho** | Drossos et al., 2020 | 1K test, 6h | audio + caption | TTA 评测 |
| **Epic-Sounds** | Huh et al., 2023 | 10K test, 13.9h | video + audio + action label | V2A 评测 |
| **AudioSet** | Gemmeke et al., 2017 | 18K test, 50h | video + audio + 527 classes | 大规模分类 |
| **MovieGen-Audio-Bench** | Polyak et al., 2025 | – | video + audio | HunyuanVideo-Foley / Kling-Foley 用 |
| **Kling-Audio-Eval** | Kling-Foley | **21K, 58.6h** | **5 项齐全**（video, video-cap, audio, audio-cap, label） | HunyuanVideo-Foley、社区新标准 |
| **JavisBench** | JavisDiT | 10K | 多事件复杂场景 | JAVG |
| **Verse-Bench** | UniVerse-1 | 600 | image-text prompts | JAVG |

> 📌 **重要警告**：跨论文比较时**绝不要直接比较数字**——`FD_PANNs 7.60`(Kling-Foley) 与 `FD_PANNs 6.07`(HunyuanVideo-Foley) **不是同一 benchmark**（前者 VGGSound，后者 Kling-Audio-Eval），不能直接说"HunyuanVideo-Foley 更好"。永远以同一论文同一表格内的对比为准。

---

## 10. 训练范式与数据

### 10.1 训练目标：Flow Matching 已是主流

| 目标 | 公式 | 代表工作 |
|---|---|---|
| **DDPM** ε-prediction | `L = E[‖ε - ε_θ(x_t, t)‖²]` | AudioLDM, AudioLDM2 |
| **Flow Matching** | `L = E[‖v_θ(t, C, x_t) - u(t, x_t)‖²]`，其中 `x_t = t·x_1 + (1-t)·x_0` | **MMAudio, Kling-Foley, HunyuanVideo-Foley, Ovi, LTX-2** |
| **Rectified Flow** | FM + reflow + 蒸馏 | Frieren, LTX-2 |
| **REPA loss**（辅助） | `L_REPA = - cos(F_ATST, MLP(h))` | **HunyuanVideo-Foley** |
| **SSL loss**（辅助） | cosine with MERT / mHuBERT | UniVerse-1 |
| **GAN loss**（VAE） | hinge + R1 penalty | Kling-Foley mel-VAE, DAC-VAE |

### 10.2 数据 pipeline 共性

V2A / JAVG 工作的数据 pipeline 高度相似：

```
原始视频
  ↓ 滤无音频流（HunyuanVideo-Foley §3.1）
  ↓ Scene detection + 切片（8-10 秒）
  ↓ 静音比阈值（HunyuanVideo-Foley: >80% silence 丢弃）
  ↓ 带宽 / SR 阈值（>= 16 kHz / 32 kHz）
  ↓ Audio quality（AudioBox-Aesthetic / SNR / MOS / clipping ratio）
  ↓ Voice Activity Detection（Kling-Foley §5.2: silence ratio < 0.2）
  ↓ CLAP / ImageBind 语义对齐过滤
  ↓ AV-Align / SyncNet 时序对齐过滤
  ↓ MLLM caption 生成（Qwen2.5-Omni / GenAU / Whisper）
最终：高质量 (video, audio, caption) 三元组
```

**数据量对比**：

| 工作 | 数据量 |
|---|---|
| VGGSound（原始基线） | ~550 h |
| MMAudio | VGGSound + WavCaps（约几千 h） |
| Ovi | "millions of videos"，数百万小时音频 |
| UniVerse-1 | **7,685 h**（1187 语音 + 3074 通用 + 3422 VGGSound/AS） |
| **Kling-Foley** | **100M+ 样本**（粒度细，未明示总小时数） |
| **HunyuanVideo-Foley** | **~100k 小时**（粒度粗，明确总小时数） |
| LTX-2 | "LTX-Video 子集" + 自训 captioner（未给小时数） |

### 10.3 三种数据对齐思路（互补）

来自主综述 §5：
- **离线 + strict filter**（Ovi、LTX-2、HunyuanVideo-Foley、Kling-Foley）：数据准备时严格过滤未对齐样本（SyncNet/AV-Align 阈值），caption 离线高质量生成；
- **动态 in-the-loop**（UniVerse-1）：训练时实时切片 + 实时 caption（Online Annotation）；
- **对比学习构造负样本**（JavisDiT）：**主动**构造 3 类异步样本（async-audio / aug-audio / aug-video），让模型从对比中学习"什么是同步"。

> 三种思路潜在最优组合：**离线过滤获得高质量 anchor + 对比学习增强异步判别 + 在线 caption refresh 维持时序一致**。

### 10.4 与 video 训练的关键差异

| 维度 | Video 训练（典型） | Audio 训练（V2A） |
|---|---|---|
| 主要瓶颈 | GPU 显存（H×W×T） | **数据**（高质量 (V, A, T) 三元组稀缺） |
| 数据清洗复杂度 | 中（aesthetic + motion + caption） | **高**（额外需 SNR / 带宽 / CLAP / SyncNet 多维过滤） |
| Caption 来源 | MLLM (Qwen2-VL, Tarsier) | **双重 caption**（audio caption + video caption + 融合） |
| Loss 复杂度 | 单一 FM loss | FM + REPA + SSL + GAN（VAE 阶段） |
| 训练稳定性技巧 | gradient checkpoint, mixed precision | + AdaLN gate zero-init、KL margin 防 collapse、CFG dropout 0.1 per modality |

---

## 11. Insight 与开放问题

### 11.1 给 Video 研究者的核心 Takeaway

1. **Audio 在 latent diffusion 范式下与 video 完全同构**——只是 latent 形状是 `[T, D]`（无空间维），decoder 后面接一个 vocoder（如果走 mel 路径）。
2. **三大 audio encoder 路径**（Mel-VAE / 1D Waveform CNN-VAE / DAC-VAE）在 2025-2026 已迅速向 **continuous DAC-VAE 收敛**——HunyuanVideo-Foley 的 DAC-VAE 在 48 kHz / 50 Hz / 128-dim 配置下重建质量已经远超 RVQ-discrete DAC 与 Stable Audio Open。
3. **Synchformer 是 V2A 时序对齐的事实标准**——任何 V2A 工作都会用，通常通过 AdaLN gate 注入。
4. **CLAP vs T5 的选择**反映目标：纯 V2A → CLAP（更易音频对齐）；JAVG 同时驱动 video+audio → T5（更通用）。
5. **三种 cross-modal 注入位置可以并用**：joint self-attn（细粒度）+ cross-attn（全局语义）+ AdaLN（同步信号）。HunyuanVideo-Foley 是这一组合的教科书。
6. **REPA / SSL loss 在浅层（Layer 8 / 12）有效**——HunyuanVideo-Foley 与 UniVerse-1 独立验证。
7. **音频带宽与空间感是当前瓶颈**：16 kHz mono 是绝大多数开源工作的默认，但 LTX-2 / Kling-Foley / HunyuanVideo-Foley / Seedance 都在推进 24-48 kHz + stereo。

### 11.2 开放问题

1. **长时音频生成**：>20 秒就开始 sync drift（Kling-Foley §8、LTX-2 §7、Seedance §2 共同确认）。
2. **多说话人 / 多对象 lip-sync**：LTX-2 / daVinci / Seedance 都把它列为局限。
3. **物理音频建模**：连锁碰撞 / 流体 / 复杂物理过程的声音生成（Kling-Foley §8）。
4. **空间音频 (binaural / ambisonics)**：当前 stereo 已是天花板，3D spatial 音频几乎没人做。
5. **细粒度 spatial × frequency 对齐**：除 JavisDiT 外几乎所有工作都忽略。
6. **DAC-VAE 是否真能成为 universal codec**：HunyuanVideo-Foley 在 sound/music/speech 三类都 SOTA，但 singing / 极端音乐（合成器、电吉他失真）尚未充分验证。
7. **评测协议碎片化**：VGGSound / Kling-Audio-Eval / MovieGen-Audio-Bench / JavisBench / Verse-Bench 各家自报 SOTA，需要社区统一。
8. **REPA encoder 的选择**：HunyuanVideo-Foley 用 ATST，UniVerse-1 用 MERT+mHuBERT 分开。是否有 universal audio SSL encoder（类似视觉的 DINOv2）？

---

## 附录 A：术语速查表

| 缩写 | 全称 | 中文 |
|---|---|---|
| V2A | Video-to-Audio | 视频生音频 |
| TTA | Text-to-Audio | 文生音频 |
| TV2A | Text-Video-to-Audio | 文+视生音频 |
| JAVG | Joint Audio-Video Generation | 视音联合生成 |
| STFT | Short-Time Fourier Transform | 短时傅里叶变换 |
| Mel | Mel-scale spectrogram | 梅尔频谱 |
| RVQ | Residual Vector Quantization | 残差矢量量化 |
| VAE | Variational AutoEncoder | 变分自编码器 |
| DAC | Descript Audio Codec | – |
| DiT | Diffusion Transformer | – |
| MMDiT | Multi-Modal DiT (SD3-style) | – |
| FM | Flow Matching | 流匹配 |
| RFM | Rectified Flow Matching | 整流流匹配 |
| AdaLN | Adaptive Layer Normalization | 自适应层归一化 |
| RoPE | Rotary Position Embedding | 旋转位置编码 |
| CFG | Classifier-Free Guidance | 无分类器引导 |
| CLAP | Contrastive Language-Audio Pretraining | 文本-音频对比预训练 |
| CAVP | Contrastive Audio-Visual Pretraining | 音视频对比预训练 |
| REPA | Representation Alignment | 表征对齐（loss） |
| SR | Sample Rate | 采样率 |
| BGM | Background Music | 背景音乐 |
| SFX | Sound Effects | 音效 |
| Foley | Foley sound (拟音) | 拟音 |
| LSE-C | Lip Sync Error - Confidence (SyncNet) | – |
| MOS | Mean Opinion Score | 平均主观评分 |
| FD | Fréchet Distance | – |
| KL | Kullback-Leibler Divergence | – |
| IB | ImageBind score | – |
| PESQ | Perceptual Evaluation of Speech Quality | – |
| STOI | Short-Time Objective Intelligibility | – |
| SI-SDR | Scale-Invariant Signal-to-Distortion Ratio | – |
| MCD | Mel-Cepstral Distortion | – |
| LSD | Log-Spectral Distance | – |
| PQ / PC / CE / CU | AudioBox-Aesthetic 四项子指标 | 制作质量/复杂度/愉悦/可用性 |
| ATST-Frame | Audio Teacher-Student Transformer (frame-level) | 自监督音频表示 |
| EAT | Efficient Audio Transformer | 自监督音频表示 |
| MERT | Music representation model | 音乐 SSL |
| mHuBERT | Multilingual HuBERT | 多语 speech SSL |
| PANNs | Pretrained Audio Neural Networks | 音频分类器（评测特征） |
| PaSST | Patchout faSt Spectrogram Transformer | 音频分类器 |

---

**报告结束**。同目录的 `Joint_Audio_Video_Generation_Survey.md` 是本文档的姐妹篇，专注 JAVG 6 篇工作的架构对比；本文档专注 audio 模态本身与 V2A 任务。
