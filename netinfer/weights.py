"""Load just the language model and its optional built-in MTP head."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open

from . import TP

# Several dense Qwen releases share the qwen3_5 architecture identifier.
FILES = {
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "quant_model_description.json": "ae7835acbab2264a4e9940e1b45507fdc80be75b527fec2dbc21f0701c7c178b",
    "quant_model_weights.safetensors.index.json": "939c73d639e0ad8b758e7d9f17b282b0d2ce5fbc39ce751fbd2b49ef508cbe92",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
}


def check_model(path: Path):
    for name, digest in FILES.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} does not match Qwen3.8-27B-W8A8 (ModelSlim)")


def shard(x: torch.Tensor, rank: int, dim=0, parts=None):
    """Split each projection first. Q/K/V have unequal, independently sharded sizes."""
    if parts:
        return torch.cat([shard(t, rank) for t in x.split(parts)])
    if x.size(dim) % TP:
        raise ValueError("uneven TP partition")
    return x.chunk(TP, dim)[rank]


class Matrix(NamedTuple):
    w: torch.Tensor
    scale: torch.Tensor
    paired: bool = False


class Delta(NamedTuple):
    conv: torch.Tensor
    log_a: torch.Tensor
    bias: torch.Tensor
    norm: torch.Tensor


class Full(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor


class Layer(NamedTuple):
    before: torch.Tensor
    after: torch.Tensor
    project: Matrix
    attention: Delta | Full
    output: Matrix
    gate_up: Matrix
    down: Matrix


class Draft(NamedTuple):
    embedding_norm: torch.Tensor
    hidden_norm: torch.Tensor
    fc: Matrix
    layer: Layer
    norm: torch.Tensor
    head: Matrix
    prompt_fc: Matrix | None = None
    prompt_kv: Matrix | None = None


class Weights(NamedTuple):
    embedding: torch.Tensor
    layers: tuple[Layer, ...]
    norm: torch.Tensor
    head: torch.Tensor
    draft: Draft | None


def pair_channels(left, right, block=128):
    """Interleave gate/up tiles or the K/V channels owned by each peer."""
    return torch.stack([t.unflatten(0, (-1, block)) for t in (left, right)], dim=1).flatten(0, 2)


def load(path: Path, rank: int, drafts: int, *, pair_gate=False) -> Weights:
    import torch_npu

    index = json.loads((path / "quant_model_weights.safetensors.index.json").read_bytes())["weight_map"]
    with ExitStack() as stack:
        files = {}

        def get(key):
            name = index[key]
            if name not in files:
                files[name] = stack.enter_context(safe_open(path / name, framework="pt"))
            return files[name].get_tensor(key)

        def norm(key):
            return (1 + get(key + ".weight")).npu()

        def linear(*keys, row=False, paired=False, replicate=False):
            weights, scales = [], []
            for key in keys:
                w, scale = get(key + ".weight"), get(key + ".weight_scale").flatten()
                if w.dtype != torch.int8 or get(key + ".weight_offset").count_nonzero():
                    raise ValueError(f"expected symmetric W8 weights at {key}")
                parts = (2048, 2048, 6144) if key.endswith(".in_proj_qkv") else None
                weights.append(w if replicate else shard(w, rank, dim=int(row), parts=parts))
                scales.append(scale if row or replicate else shard(scale, rank, parts=parts))
            if replicate and len(keys) == 2:
                # All-to-all sends each peer its own 256 K and 256 V channels.
                w, s = pair_channels(*weights, block=256), pair_channels(*scales, block=256)
            elif paired:
                w, s = pair_channels(*weights), pair_channels(*scales)
            else:
                w, s = torch.cat(weights), torch.cat(scales)
            # Align the fused QKV/Z/B/A projection to an NZ tile.
            if pad := -w.shape[0] % 32:
                w = torch.nn.functional.pad(w, (0, 0, 0, pad))
                s = torch.nn.functional.pad(s, (0, pad))
            if row:
                nz = torch_npu.npu_format_cast(w.npu().T.contiguous(), 29)
            else:
                nz = torch_npu.npu_format_cast(w.npu(), 29).T
            return Matrix(nz, s.bfloat16().npu(), paired)

        def layer(base, full, paired=False):
            if full:
                p = base + "self_attn."
                project = linear(p + "q_proj", p + "k_proj", p + "v_proj")
                attn = Full(norm(p + "q_norm"), norm(p + "k_norm"))
                output = linear(p + "o_proj", row=True)
            else:
                p = base + "linear_attn."
                project = linear(*(p + "in_proj_" + part for part in ("qkv", "z", "b", "a")))
                conv = shard(get(p + "conv1d.weight"), rank, parts=(2048, 2048, 6144))
                attn = Delta(conv.squeeze(1).T.contiguous().npu(),
                             shard(get(p + "A_log"), rank).float().npu(),
                             shard(get(p + "dt_bias"), rank).float().npu(),
                             get(p + "norm.weight").npu())
                output = linear(p + "out_proj", row=True)
            return Layer(norm(base + "input_layernorm"), norm(base + "post_attention_layernorm"),
                         project, attn, output, linear(base + "mlp.gate_proj", base + "mlp.up_proj", paired=paired),
                         linear(base + "mlp.down_proj", row=True))

        root = "model.language_model."
        emb = shard(get(root + "embed_tokens.weight"), rank).npu()
        layers = []
        for i in range(64):
            layers.append(layer(f"{root}layers.{i}.", i % 4 == 3, pair_gate))
            # Finished layers own NPU tensors. Drop their host mappings before the next group.
            if (i + 1) % 8 == 0:
                stack.close()
                files.clear()
        head = shard(get("lm_head.weight"), rank).npu()
        mtp = None
        if drafts:
            # This approximation is only used to propose tokens. Verification keeps the original BF16 head.
            q, scales = torch_npu.npu_dynamic_quant(head)
            draft_head = Matrix(torch_npu.npu_format_cast(q.T.contiguous(), 29), scales.bfloat16())
            attn = "mtp.layers.0.self_attn."
            mtp = Draft(norm("mtp.pre_fc_norm_embedding"), norm("mtp.pre_fc_norm_hidden"),
                        linear("mtp.fc"), layer("mtp.layers.0.", True), norm("mtp.norm"), draft_head,
                        linear("mtp.fc", replicate=True),
                        linear(attn + "k_proj", attn + "v_proj", replicate=True))
        return Weights(emb, tuple(layers), norm(root + "norm"), torch_npu.npu_format_cast(head, 29), mtp)
