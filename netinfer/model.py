"""Replaceable forward path. Persistent tensors are owned by State, never this module."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu as npu
from fla_npu.ops.ascendc import (
    causal_conv1d_fn,
    causal_conv1d_update,
    chunk_gated_delta_rule_fwd,
    recurrent_gated_delta_rule,
)

from . import PAGE, TP, VOCAB, kernels
from .state import Batch, State, verify
from .weights import Delta, Layer, Matrix

ABI = 1
SHARD = VOCAB // TP


def matmul(q, scale, w: Matrix):
    return npu.npu_quant_matmul(q, w.w, w.scale, pertoken_scale=scale, output_dtype=torch.bfloat16)


def linear(x, w):
    return matmul(*npu.npu_dynamic_quant(x), w)


def scatter_sum(x):
    local = x.new_empty((x.shape[0] // TP, x.shape[1]))
    dist.reduce_scatter_tensor(local, x)
    return local


def row(q, scale, w, comm):
    if comm is not None:
        return npu.npu_mm_reduce_scatter_base(
            q, w.w, comm, TP, x1_scale=scale, x2_scale=w.scale.float(),
            output_dtype=torch.bfloat16, comm_mode="aiv")
    return reduce(matmul(q, scale, w))


def column(q, scale, w, sp):
    if sp:
        q = gather(q).flatten(0, 1)
        scale = gather(scale).flatten()
    return matmul(q, scale, w)


def project(x, residual, gamma, w, sp):
    q, _, residual, scale, _ = npu.npu_add_rms_norm_dynamic_quant(
        x, residual, gamma, output_mask=[True, False])
    return column(q, scale, w, sp), residual


def reduce(x):
    dist.all_reduce(x)
    return x


def gather(x):
    out = x.new_empty((TP * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(out, x.contiguous())
    return out.view(TP, *x.shape)


def embed(s: State, ids, sp=False):
    local = ids - s.rank * SHARD
    hidden = F.embedding(local.clamp(0, SHARD - 1), s.weights.embedding)
    return (scatter_sum if sp else reduce)(hidden.masked_fill(((local < 0) | (local >= SHARD))[:, None], 0))


def greedy(s: State, hidden, draft=False):
    # Exchange two scalars per token and rank. Ties go to the lowest global ID.
    logits = linear(hidden, s.weights.draft.head) if draft else F.linear(hidden, s.weights.head)
    score, idx = logits.max(dim=1)
    best = gather(torch.stack((score.float(), idx.float() + s.rank * SHARD)))
    rank = best[:, 0].argmax(dim=0, keepdim=True)
    return best[:, 1].gather(0, rank).flatten().int()


def delta(x, w: Delta, s: State, b: Batch, i: int):
    conv, recurrent = s.conv[i], s.ssm[i]
    mixed = x[:, :2560].contiguous()
    if b.prefill:
        packed = causal_conv1d_fn(mixed, w.conv, None, conv_states=conv,
                                  query_start_loc=b.starts, cache_indices=b.slots,
                                  has_initial_state=b.initial, activation="silu", head_num=20)
        q, k, v = (part.unsqueeze(0) for part in packed.split((4, 4, 12), dim=0))
        decay, beta = kernels.gates(x, w)
        # The FLA prefill kernel returns a new final state. Fresh rows never read a previous occupant.
        initial = s.zero_state[:len(b.rows)] if b.cold else recurrent.index_select(0, b.state_ids)
        if b.mixed:
            initial.masked_fill_(~b.initial[:, None, None, None], 0.)
        out, final, *_ = chunk_gated_delta_rule_fwd(
            q, k, v, decay, beta, initial_state=initial,
            output_final_state=True, chunk_size=64, cu_seqlens=b.cu, chunk_indices=b.chunks,
            scale=128 ** -0.5, layout="BNSD", use_qk_l2norm_in_kernel=True,
            disable_recompute=False, state_v_first=True)
        recurrent.index_copy_(0, b.state_ids, final.to(recurrent.dtype))
    else:
        packed = causal_conv1d_update(
            mixed, conv, w.conv, conv_state_indices=b.slots, query_start_loc=b.starts,
            num_accepted_tokens=b.accepted, max_query_len=b.width, activation="silu",
            out=torch.empty_like(mixed))
        q, k, v = packed.view(-1, 20, 128).split((4, 4, 12), dim=1)
        out = recurrent_gated_delta_rule(
            q, k, v, recurrent, beta=x[:, 4096:4108].contiguous(), g=x[:, 4108:4120].contiguous(),
            scale=128 ** -0.5, actual_seq_lengths=b.counts, ssm_state_indices=b.state_ids,
            num_accepted_tokens=b.accepted, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, A_log=w.log_a, dt_bias=w.bias)
    return kernels.norm_gate(out, x, w.norm)


def full(x, w, s: State, b: Batch, i: int):
    q, k, v, gate = kernels.qkv(x, w, b.trig)
    kc, vc = s.kv[i]
    npu.npu_scatter_pa_kv_cache(k, v, kc, vc, b.locations, cache_mode="Norm")
    causal = b.prefill or b.width > 1
    args = dict(query=q, key=k if b.cold else kc.flatten(2), value=v if b.cold else vc.flatten(2),
                num_heads=6, num_key_value_heads=1, input_layout="TND", scale=1 / 16,
                actual_seq_lengths=b.cu[1:], actual_seq_lengths_kv=b.cu[1:] if b.cold else b.kv_lengths,
                block_table=None if b.cold else b.table, block_size=PAGE,
                atten_mask=s.mask if causal else None, sparse_mode=3 if causal else 0)
    if b.capture is not None:
        out = b.capture.attention(args)
    else:
        out = npu.npu_fused_infer_attention_score(**args)[0]
    return (out * gate.sigmoid()).view(-1, 1536)


def layer(x, residual, w: Layer, s: State, b: Batch, i: int, sp=None):
    if residual is None:
        q, scale = npu.npu_dynamic_quant(npu.npu_rms_norm(x, w.before)[0])
        x, residual = column(q, scale, w.project, sp), x
    else:
        x, residual = project(x, residual, w.before, w.project, sp)
    if isinstance(w.attention, Delta):
        x = delta(x, w.attention, s, b, i - i // 4)
    else:
        x = full(x, w.attention, s, b, i // 4)
    x = row(*npu.npu_dynamic_quant(x), w.output, sp)
    x, residual = project(x, residual, w.after, w.gate_up, sp)
    ff = npu.npu_dynamic_quant(npu.npu_swiglu(x)) if b.prefill else kernels.swiglu(x)
    return row(*ff, w.down, sp), residual


def mtp(s, b, ids, hidden):
    w = s.weights.draft
    x = npu.npu_rms_norm(embed(s, ids), w.embedding_norm)[0]
    h = npu.npu_rms_norm(hidden, w.hidden_norm)[0]
    x = gather(linear(torch.cat((x, h), dim=-1), w.fc)).transpose(0, 1).reshape(-1, 5120)
    x, residual = layer(x, None, w.layer, s, b, 64)
    return npu.npu_add_rms_norm(x, residual, w.norm)[0]


def propose(s: State, b: Batch, hidden, target, last):
    if b.prefill:
        # Shift inside each request. At a chunk boundary use the known prompt continuation.
        ids = b.ids.roll(-1)
        ids.index_copy_(0, b.last, torch.where(b.future < 0, target, b.future))
    else:
        ids = target
    h = mtp(s, b, ids, hidden).index_select(0, last)
    if s.width > 2:
        s.hidden.index_copy_(0, b.slots.long(), h)
    s.draft.index_copy_(0, b.slots.long(), greedy(s, h, draft=True)[:, None])


def forward(s: State, b: Batch):
    # Defer extra proposals until the accepted context length is known to the next step.
    # This lets one graph cover every per-request rejection pattern without a host sync.
    if not b.prefill and b.width > 2:
        ids = list(b.ids.view(-1, 2).unbind(1))
        h = s.hidden.index_select(0, b.slots)
        for offset in range(b.width - 2):
            h = mtp(s, b.draft_step(offset), ids[-1].contiguous(), h)
            ids.append(greedy(s, h, draft=True))
        b.ids = torch.stack(ids, dim=1).flatten()
    sp = None
    if b.prefill and b.ids.numel() >= 2048 and b.ids.numel() % TP == 0:
        sp = dist.group.WORLD._get_backend(torch.device("npu")).get_hccl_comm_name(s.rank)
    x, residual = embed(s, b.ids, sp), None
    for i, w in enumerate(s.weights.layers):
        x, residual = layer(x, residual, w, s, b, i, sp)
    hidden = npu.npu_add_rms_norm(x, residual, s.weights.norm)[0]
    if sp:
        hidden = gather(hidden).flatten(0, 1)
    target = greedy(s, hidden.index_select(0, b.last) if b.prefill else hidden)
    if s.width == 1:
        return target[:, None]
    if b.prefill:
        propose(s, b, hidden, target, b.last)
        return target[:, None]
    # A rejected proposal can never become output. Its KV is overwritten on the next step.
    tokens, last = verify(b.ids.view(-1, b.width), target)
    propose(s, b, hidden, target, last)
    return tokens
