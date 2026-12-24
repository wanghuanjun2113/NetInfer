"""Replaceable forward path. Persistent tensors are owned by State, never this module."""

from copy import copy

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu as npu
from fla_npu.ops.ascendc import (
    causal_conv1d_fn,
    causal_conv1d_update,
    chunk_fwd_h,
    chunk_fwd_o,
    chunk_gated_delta_rule_fwd_prepare,
    recurrent_gated_delta_rule,
)

from . import PAGE, TP, VOCAB, kernels
from .native import reduce
from .scheduler import Step
from .state import Batch, State, half_batches, verify
from .weights import Delta, Layer, Matrix

ABI = 9
SHARD = VOCAB // TP


def matmul(q, scale, w: Matrix):
    out = npu.npu_quant_matmul(q, w.w, w.scale, pertoken_scale=scale, output_dtype=torch.bfloat16)
    if w.paired:
        # Eager CANN path uses contiguous gate and up halves.
        out = out.view(len(q), 34, 2, 128).transpose(1, 2).reshape(len(q), 8704)
    return out


def linear(x, w):
    return matmul(*npu.npu_dynamic_quant(x), w)


def scatter_sum(x, group=None):
    local = x.new_empty((x.shape[0] // TP, x.shape[1]))
    dist.reduce_scatter_tensor(local, x, group=group)
    return local


def prefetch(stream, after, matrix, mib):
    """Read part of the next NZ weight while the main stream computes the current output."""
    if stream is None or matrix is None:
        return
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        w = matrix.w
        src = w if w.is_contiguous() else w.T
        npu.npu_prefetch(src, after, min(mib << 20, w.numel() * w.element_size()))


def row(q, scale, w, sp, small, stream, upcoming, mib):
    if small:
        acc = npu.npu_quant_matmul(q, w.w, w.scale, output_dtype=torch.int32)
        prefetch(stream, acc, upcoming, mib)
        return reduce(kernels.rescale(acc, w.scale, scale))
    return (scatter_sum if sp else reduce)(matmul(q, scale, w))


def column(q, scale, w, sp):
    if sp:
        q = gather(q).flatten(0, 1)
        scale = gather(scale).flatten()
    return matmul(q, scale, w)


def norm_quant(x, residual, weight, separate=False):
    if residual is None:
        y, residual = npu.npu_rms_norm(x, weight)[0], x
    elif separate:
        # Preserve the original BF16 rounding point before GDN projections.
        y, _, residual = npu.npu_add_rms_norm(x, residual, weight)
    else:
        q, _, residual, scale, _ = npu.npu_add_rms_norm_dynamic_quant(
            x, residual, weight, output_mask=[True, False])
        return q, scale, residual
    q, scale = npu.npu_dynamic_quant(y)
    return q, scale, residual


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


def delta(x, w: Delta, s: State, b: Batch, i: int, scales=(None, None)):
    conv, recurrent = s.conv[i], s.ssm[i]
    if not b.prefill and s.width > 1:
        out = kernels.decode_gdn(x, w, conv, recurrent, b.slots, s.updates[i], b.replay,
                                 b.accepted, b.width, sw=scales[0], sa=scales[1])
        return kernels.norm_gate(out, x, w.norm, *scales)
    if b.prefill:
        if len(b.rows) == 1 and not len(x) % 64:
            packed = kernels.prefill_conv(x, w, conv, b.slots, b.cold, b.tail)
        else:
            packed = causal_conv1d_fn(x[:, :2560].contiguous(), w.conv, None, conv_states=conv,
                                      query_start_loc=b.starts, cache_indices=b.slots,
                                      has_initial_state=b.initial, activation="silu", head_num=20)
        q, k, v = (part.unsqueeze(0) for part in packed.split((4, 4, 12), dim=0))
        decay, beta = kernels.gates(x, w, b.tail, headed=True)
        # The FLA prefill kernel returns a new final state. Fresh rows never read a previous occupant.
        initial = s.zero_state[:len(b.rows)] if b.cold else kernels.transpose_states(recurrent, b.slots)
        if b.mixed:
            initial.masked_fill_(~b.initial[:, None, None, None], 0.)
        args = dict(cu_seqlens=b.cu, chunk_indices=b.chunks, chunk_size=64)
        # Keep the per-head layout across preparation, recurrence and output.
        q, k, _, _, _, g, wy, u, _ = chunk_gated_delta_rule_fwd_prepare(
            q, k, v, decay, beta, use_qk_l2norm_in_kernel=True, output_a=False, **args)
        history, updated, final = chunk_fwd_h(k, wy, u, g=g, initial_state=initial,
                                              output_final_state=True, **args)
        out = chunk_fwd_o(q, k, updated, history, 128 ** -0.5, g=g, output_layout="BNSD", **args)
        kernels.transpose_states(recurrent, b.slots, final)
        return kernels.norm_gate(out, x, w.norm, tail=b.tail, headed=True)
    else:
        mixed = x[:, :2560].contiguous()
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


def full(x, w, s: State, b: Batch, i: int, scales=(None, None), prompt_kv=None):
    draft_prompt = i == 16 and b.prefill
    last_only = draft_prompt and not b.padded
    cold = b.cold and not last_only
    if prompt_kv is None:
        q, k, v, gate = kernels.qkv(x, w, b.trig, *scales, b.locations, s.kv[i], dense=cold)
    else:
        q, _, _, gate = kernels.qkv(x, w, b.trig.index_select(0, b.last))
        k, v = s.kv[i]
        kernels.store_prompt_kv(prompt_kv, w.k, b.trig, b.locations, k, v)
    # The one-layer MTP needs K/V for all positions, but only the last query
    # of each prefill row is consumed. Keep absolute RoPE and full history.
    if last_only and prompt_kv is None:
        q = q.index_select(0, b.last)
        gate = gate.index_select(0, b.last)
    causal = (b.prefill or b.width > 1) and not last_only
    args = dict(query=q, key=k, value=v,
                num_heads=6, num_key_value_heads=1, input_layout="TND", scale=1 / 16,
                actual_seq_lengths=tuple(range(1, len(b.slots)+1)) if last_only else b.cu[1:],
                actual_seq_lengths_kv=b.cu[1:] if cold else b.kv_lengths,
                block_table=None if cold else b.table, block_size=PAGE,
                atten_mask=s.mask if causal else None, sparse_mode=3 if causal else 0)
    if b.capture is not None and not b.prefill:
        out = b.capture.attention(args)
    else:
        out = npu.npu_fused_infer_attention_score(**args)[0]
    if draft_prompt and b.padded:
        # Causality excludes all dummy keys for the last real query.
        out = out.index_select(0, b.last)
        gate = gate.index_select(0, b.last)
    return kernels.apply_gate(out, gate)


def layer(x, residual, w: Layer, s: State, b: Batch, i: int, sp=None):
    gdn = isinstance(w.attention, Delta)
    stream = s.transfer if not b.prefill and s.width > 1 else None
    q, scale, residual = norm_quant(x, residual, w.before, gdn)
    # Fold W8 scales into the consumer where cheaper than the native epilogue.
    direct = not b.prefill and (not gdn or s.width > 1) and len(q) <= (32 if gdn else 128)
    if direct:
        x = npu.npu_quant_matmul(q, w.project.w, w.project.scale, output_dtype=torch.int32)
        scales = w.project.scale, scale
    else:
        x = column(q, scale, w.project, sp)
        scales = None, None
    prefetch(stream, x, w.output, 8)
    if gdn:
        x = delta(x, w.attention, s, b, i - i // 4, scales)
    else:
        x = full(x, w.attention, s, b, i // 4, scales)
        if i == 64 and b.prefill:
            residual = residual.index_select(0, b.last)
    return finish_layer(x, residual, w, s, b, i, sp, stream)


def finish_layer(x, residual, w, s, b, i, sp=None, stream=None):
    gate, down, proj = (28, 16, 20) if len(x) > 32 else (20, 10, 16)
    small = not b.prefill and len(x) <= 128
    x = row(*npu.npu_dynamic_quant(x), w.output, sp, small, stream, w.gate_up, gate)
    q, scale, residual = norm_quant(x, residual, w.after)
    if small:
        acc = npu.npu_quant_matmul(q, w.gate_up.w, w.gate_up.scale, output_dtype=torch.int32)
        prefetch(stream, acc, w.down, down)
        ff = kernels.swiglu(acc, w.gate_up.scale, scale, paired=w.gate_up.paired)
    else:
        x = column(q, scale, w.gate_up, sp)
        ff = npu.npu_dynamic_quant(npu.npu_swiglu(x)) if b.prefill else kernels.swiglu(x)
    next_matrix = s.weights.layers[i + 1].project if i + 1 < len(s.weights.layers) else None
    return row(*ff, w.down, sp, small, stream, next_matrix, proj), residual


def draft_projection(s, ids, hidden):
    w = s.weights.draft
    x = npu.npu_rms_norm(embed(s, ids), w.embedding_norm)[0]
    h = npu.npu_rms_norm(hidden, w.hidden_norm)[0]
    return linear(torch.cat((x, h), dim=-1), w.fc)


def mtp(s, b, ids, hidden):
    w = s.weights.draft
    if len(ids) > 4096:
        local = torch.cat([draft_projection(s, i, h) for i, h in zip(ids.split(4096), hidden.split(4096))])
    else:
        local = draft_projection(s, ids, hidden)
    x = gather(local).transpose(0, 1).reshape(-1, 5120)
    x, residual = layer(x, None, w.layer, s, b, 64)
    return npu.npu_add_rms_norm(x, residual, w.norm)[0]


def last_rows(s, chunks, count):
    """Each of the two halves is partitioned over four ranks in sequence order."""
    out = chunks[0].new_zeros((count, 5120))
    for i in range(count):
        segment = (i + 1) * (2 * TP // count) - 1
        if segment % TP == s.rank:
            out[i].copy_(chunks[segment // TP][-1])
    return reduce(out)


def segment_mtp(s, batch, embeddings, hidden, target):
    """Process only local prompt rows. Exchange K/V, not the complete hidden state."""
    b = copy(batch)
    n, size = len(b.ids), len(b.ids) // (2 * TP)
    draft = s.weights.draft
    w = draft.layer
    # The next token is local except at the right edge of each of the eight segments.
    boundary = b.ids.view(2 * TP, size)[:, 0].roll(-1)
    segment = b.last // size
    boundary.index_copy_(0, segment, torch.where(b.future < 0, target, b.future))
    edge = embed(s, boundary)
    r = s.rank
    shifted = torch.cat((embeddings[0][1:], edge[r:r+1], embeddings[1][1:], edge[TP+r:TP+r+1]))
    e = npu.npu_rms_norm(shifted, draft.embedding_norm)[0]
    h = npu.npu_rms_norm(hidden, draft.hidden_norm)[0]
    local = linear(torch.cat((e, h), dim=-1), draft.prompt_fc)
    last = last_rows(s, local.chunk(2), len(b.rows))
    q, scale, _ = norm_quant(local, None, w.before)
    source = matmul(q, scale, draft.prompt_kv).view(-1, TP, 512).transpose(0, 1).contiguous()
    kv = torch.empty_like(source)
    dist.all_to_all_single(kv, source, group=s.prefill_group)
    # AllToAll receives the first and second half together from each source rank.
    b.trig = b.trig.view(2, TP, size, 64).transpose(0, 1).reshape(n, 64)
    b.locations = b.locations.view(2, TP, size).transpose(0, 1).reshape(n)
    b.last = (2 * (segment % TP) + segment // TP + 1) * size - 1
    q, scale, _ = norm_quant(last, None, w.before)
    # Keep the channel-then-row scaling of a large prefill GEMM on the few final queries.
    accum = npu.npu_quant_matmul(q, w.project.w, w.project.scale, output_dtype=torch.int32)
    x = ((accum.float() * w.project.scale.float()) * scale[:, None]).bfloat16()
    attended = full(x, w.attention, s, b, 16, prompt_kv=kv.view(n, 512))
    x, residual = finish_layer(attended, last, w, s, b, 64)
    return npu.npu_add_rms_norm(x, residual, draft.norm)[0]


def propose(s: State, b: Batch, hidden, target, last, parts=None):
    if parts is not None:
        h = segment_mtp(s, b, *parts, target)
    elif b.prefill:
        # Shift inside each request. At a chunk boundary use the known prompt continuation.
        ids = b.ids.roll(-1)
        ids.index_copy_(0, b.last, torch.where(b.future < 0, target, b.future))
        h = mtp(s, b, ids, hidden)
    else:
        h = mtp(s, b, target, hidden).index_select(0, last)
    if s.width > 2:
        s.hidden.index_copy_(0, b.slots.long(), h)
    s.draft.index_copy_(0, b.slots.long(), greedy(s, h, draft=True)[:, None])


def schedule_exchange(s, out, residual, weight, last=False, split=False, compact=False):
    comm = s.transfer
    # Allocate the return buffers on their consuming stream. Retain the source
    # until this stream waits for the transfer, rather than accumulating deferred frees.
    if last:
        tensors = (out.new_empty((len(out) // TP, 5120)) if compact else torch.empty_like(out),)
    else:
        tensors = out.new_empty(out.shape, dtype=torch.int8), out.new_empty(out.shape[0], dtype=torch.float32)
    comm.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(comm):
        local = scatter_sum(out, s.prefill_group)
        if last:
            h = npu.npu_add_rms_norm(local, residual, weight)[0]
            if compact:
                tensors[0].copy_(h)
            else:
                dist.all_gather_into_tensor(tensors[0], h, group=s.prefill_group)
            residual = None
        else:
            q, sc, residual = norm_quant(local, residual, weight, split)
            dist.all_gather_into_tensor(tensors[0], q, group=s.prefill_group)
            dist.all_gather_into_tensor(tensors[1], sc, group=s.prefill_group)
        return comm.record_event(), tensors, residual, out


def wait_exchange(item):
    event, tensors, residual, _ = item
    current = torch.npu.current_stream()
    current.wait_event(event)
    return tensors, residual


def align_rows(x):
    """Align the projections and collectives without changing attention or recurrent lengths."""
    padding = -len(x) % 128
    return F.pad(x, (0, 0, 0, padding)) if padding else x


def pipeline(s, batch, compact=False, *, halves=None):
    """Data flow per half: TP GEMM -> RS -> local residual/quant -> AG -> next TP GEMM."""
    if halves is None:
        halves = batch.halves or half_batches(s, batch)
    layers = s.weights.layers
    mm = s.prefill_mm or matmul
    items = []
    for half in halves:
        ids = half.ids - s.rank * SHARD
        embedding = F.embedding(ids.clamp(0, SHARD - 1), s.weights.embedding)
        embedding.masked_fill_(((ids < 0) | (ids >= SHARD))[:, None], 0)
        items.append(schedule_exchange(s, align_rows(embedding), None, layers[0].before))
        del embedding

    if compact:
        # The first residual is exactly the local, unnormalized word embedding.
        embeddings = tuple(item[2] for item in items)
    for i, w in enumerate(layers):
        # Main stream preserves GDN state and KV order even for a cut inside a request.
        for j, b in enumerate(halves):
            quant, residual = wait_exchange(items[j])
            items[j] = None
            x = mm(*quant, w.project)[:len(b.ids)]
            del quant
            if isinstance(w.attention, Delta):
                x = delta(x, w.attention, s, b, i - i // 4)
            else:
                x = full(x, w.attention, s, b, i // 4)
            out = mm(*npu.npu_dynamic_quant(align_rows(x)), w.output)
            items[j] = schedule_exchange(s, out, residual, w.after)
            del out, x
        last = i + 1 == len(layers)
        gamma = s.weights.norm if last else layers[i + 1].before
        split = not last and isinstance(layers[i + 1].attention, Delta)
        for j in range(2):
            quant, residual = wait_exchange(items[j])
            items[j] = None
            if w.gate_up.paired and s.prefill_mm:
                x = mm(*quant, w.gate_up, gate=True)
            else:
                x = npu.npu_swiglu(mm(*quant, w.gate_up))
            del quant
            out = mm(*npu.npu_dynamic_quant(x), w.down)
            items[j] = schedule_exchange(s, out, residual, gamma, last, split, compact)
            del out, x
    if compact:
        hidden = tuple(wait_exchange(item)[0][0] for item in items)
        return last_rows(s, hidden, len(batch.rows)), (embeddings, torch.cat(hidden))
    return torch.cat([wait_exchange(item)[0][0][:len(b.ids)] for item, b in zip(items, halves, strict=True)])


def split_pair(b):
    # Stay within the measured range for two equally loaded, already SP-aligned rows.
    if not b.cold or len(b.rows) != 2:
        return False
    left, right = b.lengths
    n = left + right
    return (min(left, right) >= 20 * PAGE and abs(left - right) <= 2 * PAGE
            and n < 6144 and n % TP == 0 and n % (2 * PAGE) != 0)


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
    n = b.ids.numel()
    parts = None
    if b.prefill and (b.halves or n >= 6144 or (n >= 4096 and n % 256 == 0)):
        # Only captured equal-length prompts end on all the required rank boundaries.
        if s.width > 1 and b.halves and not b.padded and len(b.rows) in (1, 2, 4):
            hidden, parts = pipeline(s, b, compact=True)
        else:
            hidden = pipeline(s, b)
    elif b.prefill and split_pair(b):
        # Keep b.halves unset. The compact draft path assumes equal rank segments.
        pair = tuple(Batch(s, Step(True, (r,))) for r in b.rows)
        hidden = pipeline(s, b, halves=pair)
    else:
        sp = b.prefill and n >= 2048 and n % TP == 0
        x, residual = embed(s, b.ids, sp), None
        for i, w in enumerate(s.weights.layers):
            x, residual = layer(x, residual, w, s, b, i, sp)
        hidden = npu.npu_add_rms_norm(x, residual, s.weights.norm)[0]
        if sp:
            hidden = gather(hidden).flatten(0, 1)
    target = greedy(s, hidden.index_select(0, b.last) if b.prefill and parts is None else hidden)
    if s.width == 1:
        return target[:, None]
    if b.prefill:
        tokens, last = target[:, None], b.last
    else:
        tokens, last = verify(b.ids.view(-1, b.width), target)
    if b.capture is not None and s.rank == 0:
        b.capture.verified = torch.npu.ExternalEvent()
        b.capture.verified.record()
    propose(s, b, hidden, target, last, parts)
    if not b.prefill and s.transfer is not None:
        torch.npu.current_stream().wait_stream(s.transfer)
    return tokens
