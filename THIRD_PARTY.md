# 运行与构建依赖

下表列出四卡测试使用的环境。启动与原生库构建使用同一镜像。其他版本组合尚未验证。

| 层次 | 组件与版本 | 调用位置 |
|---|---|---|
| 硬件、系统 | 4 × Ascend 910B4，AArch64，宿主 openEuler 24.03 LTS-SP3，Docker 18.09.0 | `tools/serve.sh` |
| 驱动、固件 | 驱动 26.1.1，固件 9.0.0.9.220 | 宿主只读挂载 |
| 镜像内系统 | Ubuntu 22.04.5 LTS，glibc 2.35，Python 3.12.13 | `netinfer/__main__.py` |
| 昇腾运行栈 | CANN 9.3.0.P257，Runtime、HCCL、ops_nn、ops_transformer 9.3.0 | `runtime.py`、`native.py`、`model.py`、`graph.py` |
| 张量与图 | torch 2.10.0+cpu，torch_npu 2.10.0.post7 | NPU 后端由 torch_npu 提供 |
| 算子编译 | triton 3.6.0，triton_ascend 3.6.0.post2 | `kernels.py` 导入 Triton 和 CANN 扩展 |
| 线性注意力 | flash-linear-attention-npu-a2 26.11.0.dev20261126+7b0b1b7 | `model.py` 导入 `fla_npu.ops.ascendc` |
| 权重与文本 | safetensors 0.8.0，transformers 5.19.0，tokenizers 0.23.3，Jinja2 3.1.6 | `weights.py`、`server.py` 与聊天模板 |
| HTTP | aiohttp 3.14.5 | `server.py` |
| 原生库构建 | [CATLASS 4de8fe570a](https://gitcode.com/cann/catlass/tree/4de8fe570a184d55f45787cdd807884458291297)，镜像自带 Bisheng clang 15.0.5 | `native/build.sh`、`native/w8.cpp`、`native/gate.hpp` |

镜像固定为 `quay.io/ascend/vllm-ascend@sha256:d1e08b0bf3d85124c20a253adfa9d8ff10754367c432fd1e8cfb27bd8a8e070e`。镜像中可见 vllm 0.34.0+empty 和 vllm_ascend 0.34.0rc1。服务有自己的加载器、调度器和前向，源码不直接导入这两个包。请保留匹配镜像，未验证移除其随附依赖的环境。FLA 的分发元数据声明了 `expecttest`，现场镜像未检出该模块。测试使用原样镜像，没有额外安装。

源码仓库不包含模型权重、运行镜像或 `w8.so`。可选的原生投影需要另行准备固定版本的 CATLASS 头文件并运行 [native/build.sh](native/build.sh)。[netinfer/native.py](netinfer/native.py) 还会通过 `ctypes` 调用 `libhccl.so`。CATLASS 的许可和声明见 [LICENSES](LICENSES/)。
