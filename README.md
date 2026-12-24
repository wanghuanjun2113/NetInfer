# NetInfer

面向 **Qwen3.8-27B W8A8** 的四卡文本推理引擎，使用 4 张 Ascend 910B4 做张量并行。NetInfer 自行加载权重、管理 KV 页和递推状态、调度请求、验证 MTP 草稿并通过 HTTP 返回文本。

[架构与执行流程](docs/architecture.md) · [运行与构建依赖](THIRD_PARTY.md) · [开发测试](tests/) · [实验分支](#实验分支)

| 项目 | 支持范围 |
|---|---|
| 模型 | Qwen3.8-27B ModelSlim W8A8，内置 W8 MTP 草稿头 |
| 硬件 | 4 × Ascend 910B4，TP4 |
| 请求 | 最多 16 条在途请求，单条输入最多 65,536 token，输出最多 4,096 token |
| 解码 | 贪心，单回答，支持流式返回 |
| 接口 | `/v1/completions`、`/v1/chat/completions` 的文本子集，`/health`、`/metrics` |

## 快速启动

使用安装了昇腾驱动和 Docker 的 AArch64 主机。自行准备匹配的权重目录，[check_model](netinfer/weights.py) 会校验模型配置、权重索引和分词器。可选的原生预填充投影需在启动前编译，未编译时使用 CANN。

[启动脚本](tools/serve.sh) 使用固定镜像和 Docker `--privileged`，请在可信环境中运行，先确认物理卡 0–3 空闲且可供当前作业使用。服务只绑定宿主回环地址。

```bash
git clone https://github.com/wanghuanjun2113/NetInfer.git
cd NetInfer
export MODEL_PATH=/path/to/Qwen3.8-27B-W8A8
bash tools/serve.sh
```

在同一台主机的另一个终端发起流式请求。

```bash
curl -fsS http://127.0.0.1:18639/health
curl -N http://127.0.0.1:18639/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"netinfer","messages":[{"role":"user","content":"为什么海水是咸的？"}],"temperature":0,"max_tokens":256,"stream":true}'
```

入口默认使用 `--drafts auto --chunk 8192 --pages 8720`。容器内直接启动可用 `python3 -m netinfer /model`，默认监听 127.0.0.1:8000。请沿用 [serve.sh](tools/serve.sh) 的 HCCL、可见卡及内存分配设置。限制为每个请求一个文本回答，贪心采样，输入最多 65,536 token，输出最多 4,096 token。聊天默认关闭思考。性能测试可传 `ignore_eos=true`，自然作答保留默认 EOS。连续生成过程中不共享跨请求前缀。

- `--drafts auto` 在 3 和 6 之间切换。每个请求维护前三个草稿全部命中的移动平均，当前批平均值超过 50% 时扩展。不读文本主题或数据集标签。
- `--drafts 0` 禁用投机，1 到 6 逐步复用权重中自带的 W8 MTP 层。草稿使用单独量化的 W8 词表投影，目标模型使用原始 BF16 输出头验证。切换需要重启。
- `--chunk` 限制一次预填充的总 token 数。 `--pages` 设置所有请求共享的 KV 页总数。 `--eager` 供对照图回放使用。
- 修改开发实例挂载的源码后，执行 `docker kill --signal HUP netinfer-q38`，观察前台的 `committed` 或 `rejected` 日志以及 `/health` 修订号。停止该实例用 `docker stop -t 30 netinfer-q38`。
- [开发探针](tools/probe.py) 读取每行一个 `{"id":"sample","prompt":[...整数 token ID...]}` 的 JSONL，调用 `/v1/completions`，将计时、实际 token ID、文本和停止原因写入新文件。请妥善保管这些输出。

## 框架分层

![NetInfer 框架分层图](docs/framework.svg)

[Service.drive](netinfer/server.py) 在主进程中驱动 [Scheduler](netinfer/scheduler.py)，后者管理槽位和物理页，并将请求组成预填充或解码批次。[Pool](netinfer/runtime.py) 将同一步骤发给四个工作进程。各进程用 [Runner](netinfer/graph.py) 选择图回放或直接调用 [forward](netinfer/model.py)，由 rank 0 把已验证结果交回主进程。

## 实验分支

`main` 保留默认引擎。下列分支用于对照实验，尚未在所有目标负载下同时达到首字延迟和逐 token 延迟的优化目标。不同实验切换时应重新启动服务。

| 分支 | 主要改动 |
|---|---|
| [trials/weight-window](https://github.com/wanghuanjun2113/NetInfer/tree/trials/weight-window) | 按层释放主机权重文件映射 |
| [trials/perf20-buckets](https://github.com/wanghuanjun2113/NetInfer/tree/trials/perf20-buckets) | 增加短输入的预填充图，减少补齐量 |
| [trials/perf20-gdn](https://github.com/wanghuanjun2113/NetInfer/tree/trials/perf20-gdn) | 提前提交递推更新，合并 GDN 投影和门控 |
| [trials/perf20-combined](https://github.com/wanghuanjun2113/NetInfer/tree/trials/perf20-combined) | 合并短输入图与 GDN 优化 |
| [trials/perf20-row-pair](https://github.com/wanghuanjun2113/NetInfer/tree/trials/perf20-row-pair) | 对部分已成批的双请求按真实行界分流 |
| [trials/perf20](https://github.com/wanghuanjun2113/NetInfer/tree/trials/perf20) | 探索将最后一个提示词作为解码种子，部分场景出现回退 |

## 测试

```bash
# 仅用标准库检查调度
python3 -m unittest tests.test_scheduler -v
# 目标镜像中，无需占卡
TRITON_INTERPRET=1 python3 -m unittest discover -v
# 目标镜像中，先确保只映射一个获准的空闲设备
NETINFER_TEST_DEVICE=1 python3 -m unittest tests.test_device tests.test_decode tests.test_kernels -v
```

单卡测试会用随机张量检查 W8、GDN、注意力、动态图参数和 MTP。多卡通信、端到端速度和任务精度需单独实测。

## 重建原生预填充投影

源码直接启动时默认调用 CANN。使用专用版本时，把与当前源码配套、为固定镜像和 910B4 编译的 `w8.so` 放在 `netinfer/` 下。启动日志会显示 `prefill: CATLASS` 或 `prefill: CANN`。只有两段流水中的四种投影调用该库。启用时，[pair_channels](netinfer/weights.py) 把每 128 个门控通道和相同的上投影通道放在一起。预填充时直接写激活结果，解码与单段路径复用同一份权重。MTP 的词表和层权重保持独立。原生库入口为 `netinfer_w8_v2`。更换库或调整权重布局后需要重启。

[构建脚本](native/build.sh)使用与服务相同的镜像，无需占卡。需提供 [CATLASS 固定提交](https://gitcode.com/cann/catlass/tree/4de8fe570a184d55f45787cdd807884458291297) 的源码目录，脚本核验头文件树。构建时使用干净的源码副本，避免重写运行中的共享库。

```bash
CATLASS_ROOT=/path/to/catlass bash native/build.sh
```
