# 自回归视频生成中的时序信息：哪些层真的需要 RoPE？

最近刷到一篇二月的工作——[Causality in Video Diffusers is Separable from Denoising](https://arxiv.org/abs/2602.10095)（SCD），思路和我今年二月做过的一个 idea 很接近。那个 idea 最后无疾而终，正好借这个机会把当时的实验整理出来。

> **SCD 一句话总结**：通过对预训练自回归视频扩散器（WAN-2.1）的逐层探测，作者发现两件事——(1) 早/中层在不同去噪步之间产生几乎相同的特征，跨步重复计算是浪费；(2) 越靠近输出的深层，cross-frame attention 越稀疏，几乎只看当前帧。基于此他们提出 SCD 架构：把"做时序因果推理的层"和"做去噪渲染的层"显式拆开——前者每帧只跑一次，后者每帧多步迭代。结论是 causal reasoning 在结构上是可以从 denoising 里分离出来的，且只集中在部分层。


## Motivation

自回归视频扩散模型（Self Forcing 等）在训练时模拟推理过程，用 KV cache 缓存历史帧，按块自回归地生成下一段视频。这类范式有一个老问题——**drift（漂移）**：一旦某一帧偏离训练 domain，错误会顺着自回归链放大，越往后越糟。

我们发现 drift 的一个重要成因是模型存在 shortcut：生成下一帧时，它倾向于**模仿最近的几帧**而不是综合整段历史。最近帧在时间上最近、特征最像，模型自然会偷懒。


差不多同期的一篇 LLM 工作 [DroPE](https://arxiv.org/abs/2512.12167) 给了我启发。

> **DroPE 一句话总结**：常规观点认为 transformer 离开 positional embedding 就没法工作；DroPE 反其道而行——把一个**已经训好**的 LLM 的 PE 在推理（甚至继续训练）时直接丢掉。结果发现模型不仅没崩，long-context 上的表现还更好。作者的解释是：PE 让模型过拟合到训练时见过的位置范围，丢掉 PE 反而迫使它依赖语义本身，从而 zero-shot 泛化到更长的 context。

把这个观察套到视频上很自然：**如果去掉历史帧之间的时序位置信息，模型是不是就没法只盯着"最近那帧"，从而被迫学习更全局的历史依赖？**

具体来说，自回归视频生成的 attention 里同时包含两类位置信息：
- **空间位置**：每帧内 token 的二维坐标，决定图像结构，不能动；
- **时序位置**：标记 token 来自第几帧，drift 的 shortcut 主要靠它建立。

我们想做的就是把 KV cache 里的时序 RoPE 拿掉，空间 RoPE 保留，强迫模型从历史的整体语义中学习，然后在 DMD loss 中获取连续性监督。

## 实验设置

- Baseline：Self Forcing
- 训练config：kv cache 最大 9 个 latent frame，无 sink frame，全文都是这个 config。
- 改动：训练时不向 KV cache 里的历史 token 加 temporal RoPE（history 的 temporal rope 全相同，但和当前 noise frame 的 rope 不同），空间 RoPE 保留

## 第一步：全部层都去掉时序 RoPE

最直接的版本——所有 transformer 层都不加 temporal RoPE。

![所有层去掉 temporal RoPE，kv cache 最大 size 为 9 帧，视频已加速](figures/causal_visual_reasoning/no_temporal.mp4)

结果在意料之中：完全没有时序信息，模型很难维持帧间连续性，画面质量明显下降。**但 drift 确实减小了**——后段帧不再被前面的伪影带偏。这说明"去掉时序信息减弱 shortcut"的方向是对的，只是粒度太粗。

## 第二步：哪些层真正在用时序信息？

既然全去掉过头，那就只去掉那些"主要靠最近帧偷懒"的层，保留那些"真正在做长程时序整合"的层。

我们先看一下 baseline 模型每层的 attention weight 在历史帧上的分布：

![不同 transformer layer 的 attention weight 在历史帧上的分布](figures/causal_visual_reasoning/attn_weight.png)


规律很清楚：
- **前 1/3 层**和**后 1/3 层**：attention 高度集中在最近的几帧；
- **中间 1/3 层**：attention 更均匀地分布到更早的历史帧。

我们的解释：前 1/3 层负责把 VAE latent 抬到一个适合推理的特征空间，后 1/3 层负责把推理结果落回 latent space 渲染当前帧——这两段都是"局部"操作，自然只看最近邻；中间 1/3 层才是真正在跨帧整合信息、做 causal visual reasoning 的地方。

## Ablation

按上面三段划分（前 / 中 / 后），每一段独立选择是否加 temporal RoPE，共 $2^3=8$ 种组合：

![8 种 ablation 组合的生成结果，✅表示加 temporal RoPE，❌表示去掉 temporal RoPE](figures/causal_visual_reasoning/ablation.mp4)

主要观察：

1. **三段都加 temporal RoPE（即原始 baseline）drift 最严重**。
2. **视频帧间连续性主要由前 2/3 层维持**：只要前 1/3 + 中间 1/3 中至少有一段保留 temporal RoPE，画面就会保持连续性，特别是中间 1/3 对于最终连续性的贡献最大；后 1/3 层加不加 RoPE 对连续性几乎没影响。

更激进地，我们把最后 1/3 层的 kv cache 全部去掉，让其完全只做 self attention，甚至得到了更好的 anti-drift 结果：

![最后 1/3 层只有 self attention 的生成结果（右），好于去掉 history 的 temporal 信息（中），好于 baseline（左）](figures/causal_visual_reasoning/only_self.mp4)


## 结论

- 自回归视频扩散的 drift 原因一部分来自**部分层对最近帧的过度依赖**，而这种依赖是由 temporal positional encoding 显式建立的。
- transformer 不同层的角色并不对称：**中间层做长程时序推理，外层做局部特征变换**。这一点和 SCD 的发现是类似的——**causal reasoning 集中在中间一段层里**。
- 实践含义：**对那些本就只看最近帧的层，temporal RoPE 不仅没必要，反而是 drift 的来源之一**。把它们的 temporal RoPE 去掉，既省掉一部分 RoPE 计算，又减轻 drift——一个看似增加学习难度的改动，反而带来更好的结果。

## Contact

如果有任何问题、讨论或建议，可以联系我。