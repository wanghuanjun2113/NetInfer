# NetInfer 主分支架构

![分层图](framework.svg)

主进程中的 [Scheduler](../netinfer/scheduler.py) 分配和回收请求槽位与 KV 页。每个工作进程的 [State](../netinfer/state.py) 持有本卡页表、实际 KV 数据和 GDN 递推状态。

## 从请求到输出

![请求执行与 MTP](netinfer.svg)

```text
POST /v1/completions  或  /v1/chat/completions
    │
    ▼
Service.drive  ── Scheduler.schedule ── Step(rows)
    │                                │
    │                    四条进程管道，各发同一批
    │                                ▼
    │                   4 × worker，每进程一张 910B4
    │                   ├─ State 常驻权重、KV 页、卷积及 GDN 状态
    │                   └─ Runner 预填充或回放 Decode 图
    │                         │
    │                     16 × [3 层 GDN + 1 层全注意力]
    │                         │  各层均含 MLP，HCCL 合并行并行输出
    │                     词表分片取最大值，可选内置 MTP 草稿
    │                                │
    └── SSE / JSON ◀── Scheduler.commit ◀── rank 0 返回已验证 token
```

| 文件 | 职责 |
|---|---|
| [入口](../netinfer/__main__.py) 和 [HTTP](../netinfer/server.py) | 参数、分词、流式响应和取消请求 |
| [调度](../netinfer/scheduler.py) | 请求进度、每轮分块、预留 KV 页、EOS 与回收 |
| [运行时](../netinfer/runtime.py) | 四进程启动、共同提交新代码、失败退出 |
| [权重](../netinfer/weights.py) 和 [状态](../netinfer/state.py) | 校验目录、TP4 分片、常驻张量、批次位置 |
| [模型](../netinfer/model.py) 和 [算子](../netinfer/kernels.py) | W8A8 线性层、两类注意力、贪心解码和投机验证 |
| [预填充投影](../netinfer/native.py)、[矩阵乘](../native/w8.cpp) 和 [门控](../native/gate.hpp) | 可选的 CATLASS 量化矩阵乘，在片上完成门控激活 |
| [图](../netinfer/graph.py) | 固定批量捕图，逐步更新有效上下文长度 |
| [测试](../tests/) | 分页、状态隔离、服务、热更新、数值与图回放 |

## 一次前向

[forward](../netinfer/model.py) 对长输入和已捕图的预填充批次走两段流水。计算流依次处理前半和后半的注意力，通信流负责归并、残差、量化和收集。下一层用事件等待相应半段完成。两段在原请求中的位置、真实长度及 KV 页映射由 [half_batches](../netinfer/state.py) 维护。预填充结束时，内置 MTP 单层写入全部位置的 KV，通常只计算每个请求的末位查询。单条变长图用因果掩码计算后取真实末位。两种方式都只对真实末位执行 MTP 前馈层。

[segment_mtp](../netinfer/model.py) 处理已经对齐到分段边界的等长 1、2、4 条预填充图。每个 rank 复用首层残差里的本地词嵌入与末层状态，补入相邻段的边界词。每卡多加载 60 MiB 的原生 W8 输入及 K、V 权重，只把对应 KV 头的结果发给其他卡。三条请求、补齐或非图形状仍按原路径投影。

[Runner.match_prompt](../netinfer/graph.py) 按单条长度、起始位置和行数查找预填充图。等长首块覆盖 1–4 条 2048、1–2 条 4096、1 条 8192，后续 8192 的整块覆盖至 64K。单条 2049–8192 的其他首块向上补至 1024 的倍数，回放时更新真实末尾、三个卷积历史位置和临时页。完整空块在 GDN 中移至段首，避免末态多一次舍入。其他形状按需执行，较长尾块仅对线性层和通信补齐行数。

[PromptGraph.execute](../netinfer/graph.py) 在目标词表头已确定答案时通知 rank 0，通过另一条流把首个 token 交还调度器。MTP 在主流上继续写入草稿状态，下轮回放按主流顺序消费。该方式会把部分等待移到第二个文本块之前。

[DecodeGraph](../netinfer/graph.py) 为 1 到 16 的每种真实批量捕图，动态投机采用两种验证宽度。每轮从锁页内存传入槽号、当前位置、起始 token 和上次接受数，更新注意力的有效长度。相同 rank 的回放串行执行，因此不同图可以共用满足大小要求的注意力工作区。目标验证结束后，rank 0 在更新流上读回结果并交还调度器。主流继续写入下一轮草稿状态。下一次更新先等待前一轮回放消费完事件。

[prefetch](../netinfer/model.py) 在解码期间复用预填充的通信流，趁主流执行递推、注意力、归并和门控时，将下一次投影的一部分权重预取到 L2。预取量按实际投影行数选择，不使用用户文本内容。图回放结束前，主流等待已提交的预取完成。

[reduce](../netinfer/native.py) 在工作进程首次归并时按名称取得已有的 TP4 通信域，核对卡号与组大小。BF16 行投影的 AllReduce 直接使用当前 NPU 流，归并结果写回原处。预填充流水的 ReduceScatter 和 AllGather 继续用另一组 HOST 模式通信。

## 两种状态

全注意力每卡每层持有一个 KV 头，每 token 占 `16 × 2 × 256 × 2 = 16 KiB`。每个物理页按一个 KV 头、16 组通道、128 个位置、每组 16 个通道连续存放。[qkv](../netinfer/kernels.py) 在执行归一化和 RoPE 时直接写入 K、V。无历史首段同时产生连续的 K、V 供当前分块读取。每个请求按最大生成长度一次预留所需的 128-token 页。达到 16 个在途槽或可用页不足时，后来的请求排队。计时包含排队。内置 MTP 另占一层 KV，投机末尾单独留空间。

每层 GDN 每卡每槽维护 12 个 FP32 的 128×128 循环矩阵和短卷积历史。新请求从零初态开始，卷积忽略旧历史。每轮的第一个输入是上轮已确认的 token，处理后立即写回矩阵。余下位置各保存一个衰减值和两个向量，下一轮只重放连续通过验证的部分。两份记录交替读写，同一请求可以从 7 个验证位置缩到 4 个。

## 快速迭代

参考 [RSInfer 的事务协调](https://github.com/open-agent-infra/RSInfer/blob/502a47ae650de0e687385711d2a744b38a0fd1c8/engine/core/change/coordinator.py)和 [Qwen3.8 模型包](https://github.com/open-agent-infra/rsinfer-packages/blob/b5cbfe38995f0f501ad6fcc896005e2a243fa15e/packages/models/qwen38/DESIGN.md)，将常驻状态与计算代码分开。当前只支持在本机更新可信的 `model.py` 和 `kernels.py`，不提供远程代码上传接口。

1. 在单独的开发实例中修改这两个文件，向主进程发送 `SIGHUP`。它会排空此前已接收的请求，新到达的请求暂时等待。
2. 主进程读取同一份源码快照并传给四个 rank。任一 rank 无法加载、接口版本不符或固定探针输出发生改变时，保留原计算逻辑。
3. 新图和探针通过后共同提交，沿用原权重、通信组和状态池。设备致命错误、进程退出或集体通信超时会停止服务，需重启。权重、状态布局、原生算子库或进程协议变化也需重启。

探针只拦截部分回归。正式复测使用干净进程和冻结文件，不复用热更新会话。
