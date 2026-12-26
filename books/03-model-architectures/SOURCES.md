# 模型卷一手资料与版本边界

原有章节的核查日为 **2026-11-01**。M18 至 M20 的资料在本页末尾另列。本卷代码为独立教学实现，不复制下列项目实现，不宣称能直接加载其checkpoint。论文公式、模型卡事实与课程自造示例分开呈现；模型规模和性能宣传不作为本地测量结果。

| ID | 一手来源 | 用途与边界 |
|---|---|---|
| S01 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | 原始encoder-decoder、多头、位置与残差结构 |
| S02 | [GQA](https://arxiv.org/abs/2305.13245) | MHA/MQA之间的KV头共享；训练转换并非任意删头 |
| S03 | [Transformers are RNNs / Linear Attention](https://arxiv.org/abs/2006.16236) | 可分解kernel与递推思想；本卷ELU+1示例独立编写 |
| S04 | [DeepSeek-V3技术报告](https://arxiv.org/abs/2412.19437)、[官方仓库](https://github.com/deepseek-ai/DeepSeek-V3) | MLA/MoE源码导读；本卷latent toy省略真实RoPE等分支 |
| S05 | [Mamba论文](https://arxiv.org/abs/2312.00752)、[官方实现](https://github.com/state-spaces/mamba) | selective state与reference scan阅读任务；不声称scalar toy是Mamba |
| S06 | [Attention Residuals官方仓库](https://github.com/MoonshotAI/Attention-Residuals)、[论文](https://arxiv.org/abs/2603.15031) | 深度attention及Full/Block区分；课程原语不是完整官方block |
| S07 | [mHC论文](https://arxiv.org/abs/2512.24880) | 多残差流约束混合的阅读对象；Sinkhorn仅为数学辅助实验 |
| S08 | [RMSNorm论文](https://arxiv.org/abs/1910.07467) | 不去均值的归一化；实际gain/epsilon须按模型核对 |
| S09 | [RoFormer / RoPE](https://arxiv.org/abs/2104.09864) | 旋转与相对点积性质；pair布局及长上下文策略另核对 |
| S10 | [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) | 门控FFN结构；课程SwiGLU数值例子为自造 |
| S11 | [Switch Transformers](https://arxiv.org/abs/2101.03961) | 稀疏专家、负载与容量学习；不把所有router都当softmax top-1 |
| S12 | [DPO论文](https://arxiv.org/abs/2305.18290) | 成对偏好目标；课程只检验小型标量loss与梯度方向 |
| S13 | [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300) | 组相对优势背景；课程clipped surrogate不是完整GRPO训练器 |
| S14 | [LoRA论文](https://arxiv.org/abs/2106.09685) | 低秩增量参数化；不等同MLA缓存设计 |
| S15 | [Vision Transformer](https://arxiv.org/abs/2010.11929) | patch序列化的原始阅读；课程patch+projection不具备视觉语义能力 |
| S16 | [Transformers官方仓库](https://github.com/huggingface/transformers) | configuration/modeling/processor/cache的真实源码研究 |
| S17 | [micrograd作者仓库](https://github.com/karpathy/micrograd) | 标量autograd的教学桥梁，非生产框架推荐 |
| S18 | [nanoGPT作者仓库](https://github.com/karpathy/nanoGPT) | 训练工程阅读桥梁；README已提及后续nanochat，课程不称其最新生产标准 |
| S19 | [DeepSeek-V4-Flash官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/README.md)、[配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) | CSA/HCA、mHC作为公开架构阅读方向 |
| S20 | [DeepSeek-V4.1-Flash官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/README.md) | CED、CSA2、Engram、修订残差的公开事实；不推导未公开实现 |
| S21 | [Kimi-K3官方仓库](https://github.com/MoonshotAI/Kimi-K3) | KDA与Gated MLA混合、AttnRes、多模态方向 |
| S22 | [MiMo-V2.6-Flash-MOPD官方模型卡](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/main/README.md) | SWA/GA混合、MoE和模态编码器；不误称为SSM |
| S23 | [PyTorch SDPA官方文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | 真实API mask/dropout/backend核对；stable是移动链接 |

## 怎样固定你自己的研究版本

上述GitHub/Hugging Face分支链接会变化。本次实际查询commit接口并读取了下列固定版本的目标文件，详见[固定版本源码工作坊](SOURCE_WALK.md)。其余分支链接仅表示核查日的公开资料；阅读任务要求你在实际checkout后记录`git rev-parse HEAD`，把代码路径与环境版本一起写进报告。论文可选择明确arXiv版本；新增版本可能修正公式或实验，需要保留引用版本。

| 项目 | 实际核查的commit | 读取文件 |
|---|---|---|
| Attention-Residuals | `85e22310fe5ee860b4a023de312d791de8a5a5e6` | `README.md`中的Full/Block说明与伪代码 |
| Mamba | `e9594ce1c732d97440f0332fdc43170a2294dbfa` | `mamba_ssm/ops/selective_scan_interface.py` |
| Transformers | `ca8c871ede62b521a75a2ddfc5e1968ac9c8e097` | `src/transformers/models/llama/modeling_llama.py` |

不要把“核查日”当作“已经下载并跑通官方完整实现”。本卷实际执行证据来自课程的NumPy tests和CPU小项目。PyTorch依赖、GPU后端与官方大模型权重均需在满足条件的环境另行验证。

## 如何引用本卷的简化实现

| 文件/函数 | 已完整实现的教学内容 | 不包含 |
|---|---|---|
| `core.OriginalTransformer` | 一层postnorm encoder/decoder、三类attention、正弦位置、FFN | 完整原论文训练配方、dropout、norm gain/bias |
| `core.TinyDecoder` | 多层GQA+RoPE+SwiGLU前向与KVstep | 训练梯度、真实tokenizer、生产cache分配 |
| `core.latent_attention` | 无位置分支的共同latent吸收等价 | 完整MLA、厂商checkpoint兼容 |
| `core.delta_recurrence` | 遗忘后delta写入与读取 | 完整KDA/gated delta block、GPU chunk kernel |
| `advanced.compressed_sparse_attention` | 因果均值压缩、选择、局部支路 | 学习压缩器、真实CSA2 indexer/跨层复用 |
| `advanced.conditional_ngram_memory` | 确定性token n-gram索引查表 | Engram训练/门控/完整哈希系统 |
| `advanced.block_depth_aggregate` | 可观察的block来源快照与深度聚合 | 官方AttnRes完整子层与优化 |
| `block_attnres_decoder.TinyBlockAttnResDecoder` | 实际GQA/RoPE+SwiGLU、Block AttnRes来源生命周期、full/step、显式最终深度读出 | 官方checkpoint、训练梯度、norm gain、dropout、生产优化；初始化及head约定见工作坊 |
| `advanced.clipped_policy_objective` | 标量importance ratio裁剪与解析梯度 | rollout、KL、token mask、分布式GRPO |

这种明确边界使你能把课程代码当正确性工具，再有步骤地进入真实实现，而不会把几个简化函数误认为旗舰系统已经复刻完成。

## 2026-12-26 新增结构的证据与复现实验

先读每行中间一栏，尝试在原文定位同一个对象，再核对最后一栏的实验。下列链接中的 `v1` 指指定的论文版本，`main` 指会随仓库更新的分支。复查线上变更时同时保存查阅日期、字段名和当时所见数值。

| 一手材料 | 要找的依据 | 在课程里怎么检验 |
|---|---|---|
| [GLM-5.4 官方结构说明](https://docs.z.ai/guides/llm/glm-5.4) 与 [配置](https://huggingface.co/zai-org/GLM-5.4/raw/main/config.json) | The Loop Architecture 的三项改动。`text_config` 中四个层数与趟数字段，另有局部窗口 | M18 由 26、28、2、24 推导执行次序。逐词元门、首趟稀疏历史与次趟窗口用独立小模型演示 |
| [Universal Transformer](https://arxiv.org/abs/1807.03819)、[循环深度与潜在推理](https://arxiv.org/abs/2502.05171)、[Ouro](https://arxiv.org/abs/2510.25741) | 跨步参数共享、改变推理深度、学习停止分别需要什么设计 | M18 把次数固定与允许可变分开，完整缓存对照可改成一、二、三趟。没有训练退出策略 |
| [MiniMax M4](https://arxiv.org/html/2612.11484v1)、[前代 MSA](https://arxiv.org/abs/2612.07395)、[开源实现](https://github.com/MiniMax-AI/MSA) | 报告 第 2.1 节中式 1 至 6 的主键与值、压缩选择、提前取材，第 2.2 节的视觉分组 | M19 比较两代预算，分开测试选块、取原行、分头归一化和流式封存。视觉例子只数位置。上游设备内核作阅读任务 |
| [Mixture-of-Depths](https://arxiv.org/abs/2404.02258) | 比较同一层内不同位置分配到的计算量，查推理时怎样处理因果性 | M20 用未来数扰动整段选择，前缀规则和固定阈值是分析对照 |
| [Engram](https://arxiv.org/html/2601.07372v1) 与 [Gated DeltaNet](https://arxiv.org/abs/2412.06464) | 局部组合寻址和上下文控制，对照改变递推状态的写入规则 | M20 观察碰撞、门和逐步更新，完整模型还有多分支、投影、归一化等实现细节 |
| [DeepSeek-V3](https://arxiv.org/html/2412.19437v1) 第 2.2 节与 [LLaDA](https://arxiv.org/abs/2502.09992) | 逐级辅助预测的真值偏移，对比遮盖条件下的恢复 | M20 检查标签下标、跨文档边界、损失与填空次序。分数由本地示例提供 |

`loop_depth.py`、`msa2.py`、`architecture_axes.py` 都与教材一起版本化。阅读产品说明时可先按机制提出假设，定位到配置或报告后再写可复算的数字。硬件吞吐量和质量指标需要另做实验。


### 亲自确认示例代码对应哪一代

1. 在 [GLM-5.4 配置页](https://huggingface.co/zai-org/GLM-5.4/blob/main/config.json) 查看文件记录。本次所见配置文件标示的[初次提交](https://huggingface.co/zai-org/GLM-5.4/commit/cd20088dd857fdd2f08cf7a040e7d82a1133e32c) 为 §cd20088§。若以后字段变化，先按 M18 的四项摘记做练习，再计算新版本的排程。
2. 阅读 [MiniMax 主分支取样提交的说明](https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/README.md)。页面顶部介绍 MSA2，后面的 MSA 示例才有 §page_size, topk = 128, 16§。在 [api.py](https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/python/fmha_sm100/api.py) 搜 §sparse_topk_select§，函数要求 §topk§ 等于 16。用 [强制首尾块测试](https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/tests/smoke/test_sparse_topk_forced.py) 检查这些参数的含义。把 128 直接作为这个函数的 `topk` 会触发限制。
3. 同页还提及由社区独立维护的分支。本次看到的 [nv_dev 说明快照](https://github.com/MiniMax-AI/MSA/blob/6cf16657b22e7bf9fdaf9e8f6dc9b07b09027a6b/README.md) 列出的主题为 MSA v1 和 M3.1 High-TPS。请先确认实际文件和函数支持的结构，再决定能否使用。M19 的 MSA2 定义以 M4 技术报告为准，课堂实验使用本地 NumPy。
