# 读到一个词，先做一次小判断

每行最左边列出教材里的中文说法和常用英文写法。先读中间的小例子，再点右侧章号回到完整实验。这里的词组按问题放在一起，同一行的几个词有时表示紧密相关的不同步骤。

在仓库目录输入 `python tools/course.py term KV` 直接查词。多个单词要加引号，例如 `python tools/course.py term "Loop Transformer"`。找不到时用 `python tools/course.py search 关键词 --limit 5` 查教材里的原句。

## 计算机、编程和数学

| 常见说法 | 先看这个例子 | 动手验证 |
|---|---|---|
| 终端 / terminal | 输入命令、看到文字输出的窗口。看到提示符后键入命令，提示符本身不用抄。再开一个窗口，两边的当前目录可能不同。 | [F01](../books/00-foundations/01-environment-and-learning.md) |
| 解释器 / interpreter | 负责读懂和执行程序的软件。运行 python demo.py 时，前一个名字找到执行者，后一个名字指定要读的文件。 | [F01](../books/00-foundations/01-environment-and-learning.md) |
| 虚拟环境 / venv | 为一个项目单独安排的 Python 与软件包目录。昨天安装过包今天却找不到，先用 import sys 和 print(sys.executable) 核对实际使用的解释器。 | [F01](../books/00-foundations/01-environment-and-learning.md) |
| 路径 / path | 用目录和文件名说明文件在哪里。相对路径从当前目录出发，所以在不同目录读 data.txt 可能拿到不同文件。 | [F02](../books/00-foundations/02-files-paths-and-encoding.md) |
| 字节 / byte / B | 八个二进制位组成一个字节。UTF-8 编码下 A 占一字节，中占三字节，两个字符合起来占四字节。 | [F02](../books/00-foundations/02-files-paths-and-encoding.md) |
| 命令解释器 / shell / Bash | 把一行文字拆成命令和参数并安排执行。Bash 是一种常见的命令解释器，带空格的文件名一般要用引号包住。 | [F03](../books/00-foundations/03-shell-pipes-and-text.md) |
| 管道 / pipe | 把前一个程序的普通输出交给下一个程序做输入。先单独运行前半段，再接上筛选，能看清哪一步把数据滤空。 | [F03](../books/00-foundations/03-shell-pipes-and-text.md) |
| 进程 / process | 运行中的一个程序实例。把同一脚本同时启动两次，会有两份各自变化的变量，进程编号也不同。 | [F04](../books/00-foundations/04-processes-permissions-environment.md) |
| 环境变量 / environment variable | 进程可以按名字读取的字符串设置。父进程启动子进程时通常会传给它一份，子进程修改自己的副本不会自动改回父进程。 | [F04](../books/00-foundations/04-processes-permissions-environment.md) |
| 请求 / HTTP | 请求是交给另一端的一次操作说明。HTTP 规定双方怎样表达请求和响应。收到响应还要检查状态和内容是否符合业务要求。 | [F05](../books/00-foundations/05-network-ssh-http-json.md) |
| 接口 / API | 双方约定怎样调用和返回结果。一个查天气接口可以约定输入城市、返回温度和单位。先用本地假数据检查格式就能发现漏字段。 | [F05](../books/00-foundations/05-network-ssh-http-json.md) |
| JSON | 用文本表示对象、数组、字符串等数据的格式。把数字 3 写成带双引号的字符串后，显示相近，读回来却可能无法参与数值加法。 | [F05](../books/00-foundations/05-network-ssh-http-json.md) |
| 函数 / function | 给一段可重复的操作取名字。调用时交给它输入，它可以返回结果。屏幕上印出 3 和把 3 交给下一行计算是两件事。 | [F06](../books/00-foundations/06-python-values-control-functions.md) |
| 下标 / index / 切片 | 在列表里找位置的编号。下标从零开始，[10,20,30] 的下标一取到 20。切片 [0:2] 取前两项，右端二不包含在内。 | [F06](../books/00-foundations/06-python-values-control-functions.md) |
| 迭代器 / iterator | 每次按需交出下一项的对象。一个已经读完的迭代器再遍历可能是空的，重新执行产生它的函数才能重读。 | [F07](../books/00-foundations/07-modules-objects-iterators.md) |
| 断言 / assert | 把必须成立的预期写进测试。断言总价等于 12，实算为 10 时就会在这里停下。输入验证应显式处理错误，别依赖可能关闭的断言。 | [F09](../books/00-foundations/09-testing-debugging-and-quality.md) |
| 回归测试 / regression | 把曾经出错的输入保存下来，改代码后再次运行。曾漏掉最后一个字符，就加一条只有一个字符的例子。 | [F09](../books/00-foundations/09-testing-debugging-and-quality.md) |
| 并发 / concurrency | 让多件任务在一段时间内都取得进展。甲等网络时先处理乙，即使只有一个执行线程也可以做到。 | [F11](../books/00-foundations/11-concurrency-async-and-cancellation.md) |
| 提交 / commit / Git | Git 用来保存和比较项目版本。一次提交记录一份项目快照和它从哪里演变而来。保存在本机后，还要推送才会更新远端分支。 | [F12](../books/00-foundations/12-git-from-snapshots-to-contribution.md) |
| 容器 / Docker | 容器为进程安排相对独立的文件和运行环境，Docker 是管理它们的一种工具。要让练习成果跨容器保留，先确认输出写进了持久目录。 | [F13](../books/00-foundations/13-docker-images-containers-volumes.md) |
| 向量 / vector | 按顺序排列的一组数。用身高和体重组成两项向量时，先约定顺序和单位，交换顺序会改变含义。 | [F14](../books/00-foundations/14-math-numpy-and-numerics.md) |
| 张量 / tensor / 形状 / shape / 轴 / axis | 可沿若干方向取数的数组。两行三列的形状是 (2,3)，沿第零轴挑一项得到整行，沿第一轴挑一项得到整列。 | [F14](../books/00-foundations/14-math-numpy-and-numerics.md) |
| 点积 / dot product | 两排等长的数在相同位置相乘再求和。(1,2) 和 (3,4) 的点积是 1×3+2×4=11。拿它衡量匹配时还要留意长度与尺度。 | [F14](../books/00-foundations/14-math-numpy-and-numerics.md) |
| 广播 / broadcasting | 在尺寸兼容时让同一排数参与多行计算。两行三列各加同一排三个数，每列加的量固定，结果仍是两行三列。 | [F14](../books/00-foundations/14-math-numpy-and-numerics.md) |

## 让模型使用工具

| 常见说法 | 先看这个例子 | 动手验证 |
|---|---|---|
| 智能体 / Agent | 程序让模型根据任务和已收到的结果决定下一步，再由程序检查和执行。例如先建议查订单，拿到查单结果后才组织回答。 | [A01](../books/01-agent-engineering/01-loop.md) |
| 宿主 / host / Harness | 宿主程序接收模型给的建议。负责组织循环、工具、状态和限制的代码常叫 Harness。看见“删除文件”的文字不等于文件已删。 | [A01](../books/01-agent-engineering/01-loop.md) |
| 消息 / message / role | 把对话的一段内容和说话者身份放在一起的记录。用户提问、模型建议和工具返回应该能分清来源。 | [A02](../books/01-agent-engineering/02-protocols.md) |
| 工具调用 / tool call / schema | 模型提出函数名和参数，宿主核对参数结构和权限后才真正执行。schema 描述允许哪些字段和类型，不能替代权限检查。 | [A03](../books/01-agent-engineering/03-tools.md) |
| 状态 / state / 事件 / event | 事件记录发生了什么，状态描述此刻已知什么。先收到 3 元再支出 1 元是两条事件，余额 2 元是当前状态。 | [A04](../books/01-agent-engineering/04-state-events.md) |
| 检查点 / checkpoint | 把后续继续执行所需的状态保存下来。助手可能要存未完成的工具调用，训练则可能要存权重、优化器和步数。先问恢复时要从哪一步继续。 | [A04](../books/01-agent-engineering/04-state-events.md) |
| 流式传输 / streaming / SSE | 对方可以分多次送来一条完整消息。SSE 是按文本事件传输的一种约定。一次收到的字节可能连一个汉字都拼不齐。 | [A05](../books/01-agent-engineering/05-streaming.md) |
| 重试 / retry / 超时 / timeout | 等待超过约定时长后，调用方可能选择再试。没等到响应时，另一端可能已经做完了事，先确认操作是否可以重复。 | [A06](../books/01-agent-engineering/06-reliability.md) |
| 上下文 / context | 本轮实际交给模型的输入材料。数据库里存过的内容，若这一轮没有取出并放进输入，模型未必能利用。 | [A07](../books/01-agent-engineering/07-context.md) |
| 幂等 / idempotency | 同一业务意图重复到达时，预期的最终效果与做一次相同。重发同一张票的确认请求要先识别旧请求，不能把一次购票变成两次扣款。 | [A10](../books/01-agent-engineering/10-durability.md) |
| 状态图 / workflow | 把工作步骤画成节点，把允许的下一步画成连线。例如查到资料去答复，查不到去补查。为循环写好退出条件。 | [A11](../books/01-agent-engineering/11-workflows.md) |
| 追踪 / trace | 按顺序记录一次任务经过的步骤。输出有误时，沿记录查看第一次拿到错误数据的是检索、工具执行还是回答整理。 | [A13](../books/01-agent-engineering/13-evaluation.md) |
| MCP | 让宿主与提供工具或数据的服务按照约定交换信息的协议。能发现一个工具只说明看到了它的声明，执行时仍要验证权限和参数。 | [A15](../books/01-agent-engineering/15-integrations.md) |

## 查资料和管理记忆

| 常见说法 | 先看这个例子 | 动手验证 |
|---|---|---|
| 检索 / retrieval | 从一批资料中取回与当前问题有关的部分。例如问退款条件，先找到写有时限和例外的条款，并记住它的出处。 | [R01](../books/02-retrieval-memory-graphs/01-evidence-and-retrieval.md) |
| 切块 / chunk | 把长文分成可以分别检索的小段。若把“仅适用于老用户”和后面的优惠金额分开，单独读金额就可能答错。 | [R02](../books/02-retrieval-memory-graphs/02-chunking-and-identities.md) |
| BM25 | 根据查询词在文档里的出现情况、词有多稀有和文档长度等给结果排序。只搜罕见产品编号时，词面匹配常有价值。 | [R03](../books/02-retrieval-memory-graphs/03-bm25-from-counts.md) |
| 嵌入 / embedding | 把一个对象表示为一排数。词表按编号取一行和把整段话编码成检索向量都叫嵌入。比较前先确认使用的是同一个表示空间。 | [R04](../books/02-retrieval-memory-graphs/04-vectors-and-indexes.md) |
| 召回率 / recall / 精确率 / precision | 应找到的五条里找回三条，召回率是五分之三。返回四条且其中三条相关，精确率是四分之三。两者的分母不同。 | [R05](../books/02-retrieval-memory-graphs/05-hybrid-rerank-evaluation.md) |
| 重排 / rerank | 先取出一批候选，再用更仔细的打分重新排序。如果正确证据没有进入候选，单靠重排无法把它找回来。 | [R05](../books/02-retrieval-memory-graphs/05-hybrid-rerank-evaluation.md) |
| 检索增强生成 / RAG | 先找资料，把选中的证据连同问题给模型，再核对回答能否由证据支持。搜到相近段落不代表段落支持每一句结论。 | [R06](../books/02-retrieval-memory-graphs/06-rag-and-citations.md) |
| 记忆 / memory | 先问保存在哪里、谁能更新、什么时候失效。用户偏好记录、模型参数和当前请求的历史数组都可能被叫作记忆，生命周期差别很大。 | [R09](../books/02-retrieval-memory-graphs/09-memory-lifecycle.md) |
| 知识图谱 / graph / 节点 / 边 | 用节点表示事物，用边表示关系。例如甲参与项目乙是一条带方向的关系。事实图记录关系，工作流图记录下一步能做什么。 | [R10](../books/02-retrieval-memory-graphs/10-knowledge-graphs.md) |
| 图检索 / GraphRAG | 从相关实体出发沿关系找到更多证据，或利用群组摘要回答全局问题。关系要能追到原始材料，不能只凭节点之间相连就断言因果。 | [R11](../books/02-retrieval-memory-graphs/11-graph-rag-and-global-questions.md) |

## 读模型和论文

| 常见说法 | 先看这个例子 | 动手验证 |
|---|---|---|
| 词元 / token / 分词器 | 模型处理文字时使用的单位。分词器把文字切成单位并给出编号。一个汉字、一个英文单词和一个词元没有固定的一一对应关系。 | [M01](../books/03-model-architectures/01-tokens-tensors.md) |
| 损失 / loss / 梯度 / gradient | 损失给预测错误程度打一个数值分。梯度描述各个参数轻微变化时损失怎么变。一次更新通常沿着让损失下降的方向试着走一小步。 | [M02](../books/03-model-architectures/02-gradients-training.md) |
| 注意力 / attention / Q / K / V | 用查询 Q 与每个键 K 算匹配分，再按权重汇总值 V。两个值 2 和 8 若各占一半就得到 5。键负责匹配，值负责提供内容。 | [M03](../books/03-model-architectures/03-attention.md) |
| Softmax | 把一组分数变成非负且总和为一的权重。两个相同的有限分数各得一半，所有分数同时加一百也不改变相对权重。 | [M03](../books/03-model-architectures/03-attention.md) |
| 因果遮罩 / mask | 预测下一词时屏蔽尚不允许看到的位置。把未来输入换掉后，当前输出应保持。填空任务中的 mask 还可以指输入里的空位标记。 | [M03](../books/03-model-architectures/03-attention.md) |
| Transformer / 编码器 / 解码器 | 通过注意力交换各位置的信息，再逐位置加工。原始结构由编码器读输入、解码器利用已读内容逐步产生结果，许多生成模型只保留解码器式主干。 | [M04](../books/03-model-architectures/04-original-transformer.md) |
| 权重 / weights / 参数 | 模型训练时学到的数。把不同输入送入同一层时可以复用同一套乘数。注意力权重又可指这次打分得到的比例，读代码时看它由何处产生。 | [M05](../books/03-model-architectures/05-dense-decoder.md) |
| 前向 / forward / logits | 从输入算到预测分数的过程叫前向。输出的原始候选分数叫 logits，还没有变成总和为一的概率。 | [M05](../books/03-model-architectures/05-dense-decoder.md) |
| 键值缓存 / KV / KV cache | 把读过位置的键和值留下，生成下一个词元时可以接着用。这些记录依赖当前输入和位置，同一套权重不意味着两次请求有同样的历史。 | [M06](../books/03-model-architectures/06-kv-gqa.md) |
| GQA / MQA | 多组查询共用较少的键值头。四个查询头共用两组键值时，可以每两个共享一组。若全部共用一组，常叫多查询注意力。 | [M06](../books/03-model-architectures/06-kv-gqa.md) |
| 旋转位置编码 / RoPE | 按位置给成对坐标转角度。查询和键之间的相对角度影响匹配，所以缓存截短后也要记住真实位置。 | [M06](../books/03-model-architectures/06-kv-gqa.md) |
| 潜在注意力 / MLA | 先存较窄的中间表示，再用它提供注意力所需信息。比较容量时还要把需要单独保存的位置部分计入。 | [M07](../books/03-model-architectures/07-latent-attention.md) |
| 混合专家 / MoE / 路由 | 准备多组负责加工的小网络，按输入选择其中一些。一个位置选两个专家，不代表它只看两个历史位置。 | [M08](../books/03-model-architectures/08-moe.md) |
| 稀疏注意力 / Top-k | 只从一部分位置读内容。Top-k 指按分数选前 k 项，先确定一项代表一个词元、一整个块还是一个专家。 | [M09](../books/03-model-architectures/09-sparse-attention.md) |
| 线性注意力 / DeltaNet | 一些注意力计算可重排成逐步读写固定大小的表。DeltaNet 类方法还会利用已记住的内容计算写入误差。固定状态容量不等于总时间固定。 | [M10](../books/03-model-architectures/10-linear-attention.md) |
| 状态空间 / SSM | 用一组随输入递推更新的内部数概括过去。读新位置时先看旧状态、当前输入分别怎样影响新状态。 | [M11](../books/03-model-architectures/11-state-space.md) |
| 残差 / AttnRes | 普通残差把新算出的变化加回旧数。注意力残差进一步让当前层按内容分配读取先前层结果的权重。它关心跨层信息来源。 | [M12](../books/03-model-architectures/12-hybrid-residuals.md) |
| 量化 / quantization | 用取值更少的编码近似原来的数，常要另存缩放系数。节省空间的同时要测误差，不能只比较整数位宽。 | [M13](../books/03-model-architectures/13-quantization.md) |
| 微调 / SFT / DPO | 微调在已有模型上继续训练。SFT 利用示范答案，DPO 利用同一条件下两份回答的偏好关系。两者构造的训练样本不同。 | [M14](../books/03-model-architectures/14-training-modalities.md) |
| 循环深度 / Loop Transformer / GLM-5.4 | 在一次前向中让同一组层多次加工隐藏状态。四套层按 0、1、2、1、2、3 的次序被调用六次。循环趟数和输出词元数分别计数。 | [M18](../books/03-model-architectures/18-loop-transformer.md) |
| MSA2 / MiniMax M4 / 选块 | 先用压缩提示选中值得细读的块，再回到这些块里的原始行逐头计算。压缩索引提示没有删掉主路径所需的每条历史。 | [M19](../books/03-model-architectures/19-minimax-msa2.md) |
| 多词元预测 / MTP | 训练时多设置更远的预测目标。辅助模块可以用第一个真词作条件去猜第二个。服务中一次接受几个词要另看验证过程。 | [M20](../books/03-model-architectures/20-architecture-axes.md) |
| 掩码扩散 / LLaDA | 从含有未知项的序列出发，经过多轮预测恢复空位。先填右边的空也可能合法，要先弄清哪些内容是题面给定的。 | [M20](../books/03-model-architectures/20-architecture-axes.md) |
| 条件记忆 / Engram | 从相邻词元直接计算表中地址，再让当前上下文影响写入量。推理时读取训练好的表，与助手往用户资料库新增一条偏好是两种操作。 | [M20](../books/03-model-architectures/20-architecture-axes.md) |

## 让多个请求一起运行

| 常见说法 | 先看这个例子 | 动手验证 |
|---|---|---|
| 推理 / inference / prefill / decode | 推理是用已有模型算结果。先处理用户已给的提示并建立状态，叫预填充。之后每步接着计算新词，叫解码。 | [S01](../books/04-inference-systems/01-request-lifecycle.md) |
| 批次 / batch / 调度 | 把多个请求安排进一次计算称为组批。调度器决定谁先走、每个请求这轮能处理多少个位置。 | [S02](../books/04-inference-systems/02-scheduling.md) |
| 分页 / page / 页表 | 把历史分成固定容量的小段，用页表记录逻辑顺序对应哪些实际存储块。相邻的两个逻辑页可以放在相距很远的地址。 | [S03](../books/04-inference-systems/03-paged-kv.md) |
| 前缀复用 / COW / 写时复制 | 多个请求的共同开头可以在条件满足时共享。共享页的一方要写新内容时先分出自己的副本，防止影响另一方。 | [S04](../books/04-inference-systems/04-prefix-cache.md) |
| 延迟 / 吞吐量 / latency / throughput | 延迟关心一份请求等多久，吞吐量关心一段时间总共交付多少。两个请求各等两秒、期间共交付六项，单看总量无法知道每项等待多久。 | [S08](../books/04-inference-systems/08-measurement.md) |
| 并行 / TP / PP / DP / EP | 张量并行拆同一层的数组计算，流水线并行让不同设备接力不同层，数据并行处理不同样本，专家并行分放不同专家。先画出每张卡拿到什么。 | [S10](../books/04-inference-systems/10-parallelism.md) |

## 把算式交给硬件

| 常见说法 | 先看这个例子 | 动手验证 |
|---|---|---|
| 步长 / stride / 布局 | 沿某个轴前进一步，存储位置需要移动多远。连续摆放两行三列，换到下一行同一列要跨过三个元素，按四字节一项就是十二字节。 | [K01](../books/05-kernels-hardware/01-addresses-layout.md) |
| 线程 / thread / warp / 线程块 | 线程是一条执行路径。NVIDIA GPU 按 32 个线程组成的线程束安排指令。多个线程束可以放在同一个线程块里合作。 | [K03](../books/05-kernels-hardware/03-cuda-execution.md) |
| 归约 / reduction | 让多个输入合成较少结果。把 [2,5,1] 求和得到 8，或取最大值得到 5，都是归约。先确认哪一条轴消失。 | [K05](../books/05-kernels-hardware/05-reductions-normalization.md) |
| 矩阵乘法 / GEMM | 用左边的一行和右边的一列做点积，得到结果表中的一个格子。两行三列乘三行四列，结果两行四列。 | [K06](../books/05-kernels-hardware/06-gemm.md) |
| FlashAttention / 在线归一化 | 分块读入分数，更新最大值、权重总和与加权结果，避免把完整分数表留在内存中。分块之后仍要保持同一套注意力定义。 | [K07](../books/05-kernels-hardware/07-online-attention.md) |
| 算子 / kernel / Triton | 算子描述做什么计算，设备内核描述怎样在设备上执行。Triton 用程序块组织一组数据的操作。一次算子调用可能启动多个内核。 | [K08](../books/05-kernels-hardware/08-triton-model.md) |
| 带宽 / bandwidth | 单位时间能搬运多少数据。每秒十亿字节和每秒十亿次运算是不同单位，估计耗时前先确定要搬多少字节、做多少次运算。 | [K14](../books/05-kernels-hardware/14-performance-method.md) |
