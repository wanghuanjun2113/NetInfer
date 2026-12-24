"""Fixed 910B4 TP4 layouts. Keep FP32 until the final BF16 stores."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice

ABI = 10


@triton.jit
def _rotate(x, gamma, angles, R: tl.constexpr):
    inv = (1. / tl.sqrt(tl.sum(x * x, axis=1) / 256. + 1.e-6))[:, None]
    y = x * inv * gamma.to(tl.float32)
    u = extract_slice(y, (0, 0), (R, 32), (1, 1))
    v = extract_slice(y, (0, 32), (R, 32), (1, 1))
    cos = tl.load(angles + tl.arange(0, 32)[None, :]).to(tl.float32)
    sin = tl.load(angles + 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
    y = insert_slice(y, u * cos - v * sin, (0, 0), (R, 32), (1, 1))
    return insert_slice(y, u * sin + v * cos, (0, 32), (R, 32), (1, 1))


@triton.jit
def _store_pair(K, V, pos, key, value):
    base = (pos // 128) * 32768 + (pos % 128) * 16
    addr = base + tl.arange(0, 16)[:, None] * 2048 + tl.arange(0, 16)[None, :]
    tl.store(K + addr, key.reshape(16, 16))
    tl.store(V + addr, value.reshape(16, 16))


@triton.jit
def _prompt_kv(X, KW, ROT, LOC, K, V):
    row = tl.program_id(0) * 8
    t = row + tl.arange(0, 8)[:, None]
    d = tl.arange(0, 256)
    key = tl.load(X + t * 512 + d[None, :]).to(tl.float32)
    value = tl.load(X + t * 512 + 256 + d[None, :])
    rotated = _rotate(key, tl.load(KW + d)[None, :], ROT + t * 64, 8)
    for j in tl.static_range(8):
        k = extract_slice(rotated, (j, 0), (1, 256), (1, 1))
        v = extract_slice(value, (j, 0), (1, 256), (1, 1))
        _store_pair(K, V, tl.load(LOC + row + j).to(tl.int32), k, v)


def store_prompt_kv(x, weight, angles, positions, k, v):
    _prompt_kv[(len(x) // 8,)](x, weight, angles, positions, k, v)


@triton.jit
def _qkv(X, QW, KW, ROT, Q, K, V, G, SW, SA, LOC, KD, VD):
    t = tl.program_id(0)
    pairs = tl.load(X + t * 3584 + tl.arange(0, 3584)).reshape(7, 512)
    if SW is not None:
        scale = tl.load(SW + tl.arange(0, 3584)).reshape(7, 512).to(tl.float32)
        pairs = (pairs.to(tl.float32) * (scale * tl.load(SA + t))).to(tl.bfloat16)
    x = extract_slice(pairs, (0, 0), (7, 256), (1, 1)).to(tl.float32)
    other = extract_slice(pairs, (0, 256), (7, 256), (1, 1))
    d = tl.arange(0, 256)
    gamma = tl.broadcast_to(tl.load(QW + d)[None, :], (7, 256))
    gamma = insert_slice(gamma, tl.load(KW + d)[None, :], (6, 0), (1, 256), (1, 1))
    y = _rotate(x, gamma, ROT + t * 64, 7)
    q = t * 1536 + tl.arange(0, 1536)
    key = extract_slice(y, (6, 0), (1, 256), (1, 1))
    value = extract_slice(other, (6, 0), (1, 256), (1, 1))
    tl.store(Q + q, extract_slice(y, (0, 0), (6, 256), (1, 1)).reshape(1536))
    tl.store(G + q, extract_slice(other, (0, 0), (6, 256), (1, 1)).reshape(1536))
    if LOC is not None:
        # Store the 16 feature groups directly into one physical 128-token page.
        pos = tl.load(LOC + t).to(tl.int32)
        _store_pair(K, V, pos, key, value)
    if KD is not None:
        tl.store(KD + t * 256 + d, key.reshape(256))
        tl.store(VD + t * 256 + d, value.reshape(256))


def qkv(x, norm, trig, sw=None, sa=None, locations=None, cache=None, dense=False):
    n = x.shape[0]
    q = x.new_empty((n, 6, 256), dtype=torch.bfloat16)
    kc, vc = cache if cache is not None else (None, None)
    if dense or locations is None:
        k = x.new_empty((n, 1, 256), dtype=torch.bfloat16)
        v = torch.empty_like(k)
    else:
        k = v = None
    gate = torch.empty_like(q)
    _qkv[(n,)](x, norm.q, norm.k, trig, q, kc, vc, gate, sw, sa, locations, k, v)
    # A cold prefill also reads K and V in the original dense token order.
    return (q, k, v, gate) if k is not None else (q, kc, vc, gate)


@triton.jit
def _apply_gate(X, G, OUT):
    j = tl.program_id(0) * 1536 + tl.arange(0, 1536)
    x = tl.load(X + j).to(tl.float32)
    gate = tl.sigmoid(tl.load(G + j).to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + j, x * gate.to(tl.float32))


def apply_gate(x, gate):
    out = x.new_empty((len(x), 1536))
    _apply_gate[(len(x),)](x, gate, out)
    return out


@triton.jit
def _shift(t, n, TAIL):
    # Put empty 64-token chunks first. The final GDN state is exported
    # in FP32 only for the last chunk, while internal states round to BF16.
    last = tl.load(TAIL + 2).to(tl.int32)
    index = t + ((n - last - 1) // 64) * 64
    return tl.where(index < n, index, index - n)


@triton.jit(do_not_specialize=["n"])
def _gates(X, A, DT, G, B, n, TAIL, HEAD: tl.constexpr):
    t = tl.program_id(0) * 64 + tl.arange(0, 64)[:, None]
    h = tl.arange(0, 16)[None, :]
    p = t * 4128 + 4096 + h
    valid = (h < 12) & (t < n)
    a = tl.load(X + p + 12, valid, 0.).to(tl.float32)
    b = tl.load(X + p, valid, 0.).to(tl.float32)
    s = a + tl.load(DT + h, h < 12, 0.)
    decay = -tl.exp(tl.load(A + h, h < 12, 0.)) * tl.where(s > 20., s, tl.log(1. + tl.exp(s)))
    beta = tl.sigmoid(b)
    dst = t
    if TAIL is not None:
        last = tl.load(TAIL + 2).to(tl.int32)
        decay = tl.where(t <= last, decay, 0.)
        beta = tl.where(t <= last, beta, 0.)
        dst = _shift(t, n, TAIL)
    if HEAD:
        # Compute offsets in output order. Transposing the index expression
        # itself produced wrong addresses on this Triton Ascend build.
        head = tl.arange(0, 16)[:, None]
        pos = tl.program_id(0) * 64 + tl.arange(0, 64)[None, :]
        mask = (head < 12) & (pos < n)
        tl.store(G + head * n + pos, tl.trans(decay), mask)
        tl.store(B + head * n + pos, tl.trans(beta), mask)
    else:
        tl.store(G + dst * 12 + h, decay, valid)
        tl.store(B + dst * 12 + h, beta, valid)


def gates(x, w, tail=None, headed=False):
    n = x.shape[0]
    # A rotated, padded tail is cheaper to store sequentially and transpose once.
    direct = headed and tail is None
    shape = (1, 12, n) if direct else (1, n, 12)
    g, beta = x.new_empty(shape, dtype=torch.float32), x.new_empty(shape)
    _gates[(triton.cdiv(n, 64),)](x, w.log_a, w.bias, g, beta, n, tail, direct)
    if headed and not direct:
        return g.transpose(1, 2).contiguous(), beta.transpose(1, 2).contiguous()
    return g, beta


@triton.jit(do_not_specialize=["rows"])
def _norm_gate(X, PROJ, W, OUT, rows, SW, SA, TAIL, BLOCK: tl.constexpr, HEAD: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    d = tl.arange(0, 128)[None, :]
    source = row
    if TAIL is not None:
        source = _shift(row // 12, rows // 12, TAIL) * 12 + row % 12
    if HEAD:
        source = source % 12 * (rows // 12) + source // 12
    x = tl.load(X + source * 128 + d, row < rows, 0.).to(tl.float32)
    z = tl.load(PROJ + row // 12 * 4128 + 2560 + row % 12 * 128 + d, row < rows, 0.).to(tl.float32)
    if SW is not None:
        gain = tl.load(SW + 2560 + row % 12 * 128 + d).to(tl.float32) * tl.load(SA + row // 12, row < rows, 0.)
        z = (z * gain).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / 128. + 1.e-6)
    tl.store(OUT + row * 128 + d, x * inv[:, None] * w * (z * tl.sigmoid(z)), row < rows)


def norm_gate(x, projection, weight, sw=None, sa=None, tail=None, headed=False):
    rows = projection.shape[0] * 12
    out = x.new_empty((projection.shape[0], 1536))
    block = 32 if rows >= 1024 else 4
    _norm_gate[(triton.cdiv(rows, block),)](x, projection, weight, out, rows, sw, sa, tail, block, headed)
    return out


@triton.jit
def _swiglu(X, Y, S, W, A, PAIRED: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 4352)
    g = col // 128 * 256 + col % 128 if PAIRED else col
    u = g + 128 if PAIRED else col + 4352
    gate = tl.load(X + row * 8704 + g).to(tl.float32)
    up = tl.load(X + row * 8704 + u).to(tl.float32)
    if W is not None:
        # For small-M quantized GEMM the scales are multiplied before
        # applying them to the accumulator. Rounding here affects token ties.
        act = tl.load(A + row)
        gate = (gate * (tl.load(W + g).to(tl.float32) * act)).to(tl.bfloat16).to(tl.float32)
        up = (up * (tl.load(W + u).to(tl.float32) * act)).to(tl.bfloat16).to(tl.float32)
    value = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(value), axis=0)
    scale = amax / 127.
    q = tl.extra.cann.libdevice.nearbyint(value / tl.where(amax == 0., 1., scale))
    tl.store(Y + row * 4352 + col, q.to(tl.int8))
    tl.store(S + row, scale)


def swiglu(x, weight=None, activation=None, *, paired=False):
    # The packaged SwiGLU + quant op accepts at most 8192 input columns.
    y = x.new_empty((x.shape[0], 4352), dtype=torch.int8)
    scale = x.new_empty((x.shape[0],), dtype=torch.float32)
    _swiglu[(x.shape[0],)](x, y, scale, weight, activation, paired)
    return y, scale


@triton.jit
def _conv_gates(X, CONV, WEIGHTS, LOG_A, DT, SLOTS, ACCEPTED, QKV, GATES, SW, SA,
                W: tl.constexpr, HISTORY: tl.constexpr, PACK: tl.constexpr):
    h = tl.program_id(0)
    row = tl.program_id(1)
    t = tl.arange(0, W)
    if h == 20:
        j = tl.arange(0, 16)
        base = X + row * W * 4128 + 4096 + t[:, None] * 4128 + j[None, :]
        keep = (t[:, None] < W) & (j[None, :] < 12)
        bias = tl.load(DT + j, j < 12, 0.)
        z = tl.load(base + 12, keep, 0.)
        b = tl.load(base, keep, 0.)
        if SW is not None:
            scale = tl.load(SA + row * W + t)[:, None]
            wb = tl.load(SW + 4096 + j).to(tl.float32)
            wa = tl.load(SW + 4108 + j).to(tl.float32)
            z = (z.to(tl.float32) * (scale * wa[None, :])).to(tl.bfloat16)
            b = (b.to(tl.float32) * (scale * wb[None, :])).to(tl.bfloat16)
        z = z.to(tl.float32) + bias[None, :]
        a = -tl.exp(tl.load(LOG_A + j, j < 12, 0.))
        beta = tl.sigmoid(b.to(tl.float32))
        decay = tl.exp(a[None, :] * tl.where(z > 20., z, tl.log(1. + tl.exp(z))))
        off = (row * 2 * W + t[:, None]) * 16 + j[None, :]
        tl.store(GATES + off, decay)
        tl.store(GATES + off + W * 16, beta)
    else:
        d = tl.arange(0, 128)
        slot = tl.load(SLOTS + row)
        skip = tl.load(ACCEPTED + row) - 1
        line = CONV + slot * HISTORY * 2560 + h * 128
        old = tl.load(line + (skip + tl.arange(0, 3)[:, None]) * 2560 + d[None, :])
        new = tl.load(X + (row * W + t[:, None]) * 4128 + h * 128 + d[None, :])
        if SW is not None:
            scale = tl.load(SA + row * W + t)[:, None]
            ww = tl.load(SW + h * 128 + d).to(tl.float32)
            new = (new.to(tl.float32) * (ww[None, :] * scale)).to(tl.bfloat16)
        buf = tl.zeros((W + 3, 128), dtype=tl.bfloat16)
        buf = insert_slice(buf, old, (0, 0), (3, 128), (1, 1))
        buf = insert_slice(buf, new, (3, 0), (W, 128), (1, 1))
        out = tl.zeros((W, 128), dtype=tl.float32)
        for k in tl.static_range(4):
            x = extract_slice(buf, (k, 0), (W, 128), (1, 1)).to(tl.float32)
            weight = tl.load(WEIGHTS + k * 2560 + h * 128 + d).to(tl.float32)
            out += x * weight[None, :]
        hist = extract_slice(buf, (1, 0), (W + 2, 128), (1, 1))
        tl.store(line + tl.arange(0, W + 2)[:, None] * 2560 + d[None, :], hist)
        out = (out * tl.sigmoid(out)).to(tl.bfloat16).to(tl.float32)
        if h < 8:
            ratio = tl.where(h < 4, 0.08838834764831845, 1.)
            out *= (ratio * tl.rsqrt(tl.sum(out * out, 1) + 1.e-6))[:, None]
        if PACK:
            # Each KV head group consumes one contiguous [K(8), Q(8)] tile.
            # Value rows retain their order. No padded row reaches the update log.
            dst = tl.where(h < 8, 2 * (h % 4) + (h < 4).to(tl.int32), h)
            if W != 8:
                out = insert_slice(tl.zeros((8, 128), tl.float32), out, (0, 0), (W, 128), (1, 1))
            tl.store(QKV + ((row * 20 + dst) * 8 + tl.arange(0, 8)[:, None]) * 128 + d[None, :], out)
        else:
            tl.store(QKV + ((row * 20 + h) * W + t[:, None]) * 128 + d[None, :], out)


def prepare_gdn(x, w, conv, slots, accepted, width, sw=None, sa=None, packed=False):
    n = len(slots)
    qkv = x.new_empty((n, 20, 8 if packed else width, 128), dtype=torch.float32)
    gates = x.new_empty((n, 2, width, 16), dtype=torch.float32)
    _conv_gates[(21, n)](x, conv, w.conv, w.log_a, w.bias, slots, accepted, qkv, gates, sw, sa,
                         width, conv.shape[1], packed)
    return qkv, gates


@triton.jit
def _restore(S, SLOT, LOG, PAST, row, h, i, j, CAP: tl.constexpr):
    slot = tl.load(SLOT + row)
    past = tl.load(PAST + row)
    # The sign selects the read buffer. No tile overwrites keys another tile might still need.
    old = tl.where(past > 0, 1, 0)
    source = LOG + ((2 * slot + old) * 12 + h) * CAP * 264
    addr = S + (slot * 12 + h) * 16384 + i[:, None] * 128 + j[None, :]
    s = tl.load(addr)
    for t in range(1, tl.abs(past)):
        r = source + 264 * (t - 1)
        u = tl.load(r + i)
        k = tl.load(r + 128 + j)
        s = s * tl.load(r + 256) + u[:, None] * k[None, :]
    return s, addr, slot, old


@triton.jit
def _replay_verify(QKV, G, S, SLOT, LOG, PAST, Y, W: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr):
    tile, h, row = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i = tile * B + tl.arange(0, B)
    j = tl.arange(0, 128)
    s, addr, slot, old = _restore(S, SLOT, LOG, PAST, row, h, i, j, CAP)
    dest = LOG + ((2 * slot + 1 - old) * 12 + h) * CAP * 264
    for t in range(W):
        q = tl.load(QKV + ((row * 20 + h // 3) * W + t) * 128 + j)
        k = tl.load(QKV + ((row * 20 + 4 + h // 3) * W + t) * 128 + j)
        v = tl.load(QKV + ((row * 20 + 8 + h) * W + t) * 128 + i)
        decay = tl.load(G + (row * 2 * W + t) * 16 + h)
        beta = tl.load(G + ((row * 2 + 1) * W + t) * 16 + h)
        s = s * decay
        u = (v - tl.sum(s * k[None, :], 1)) * beta
        s = s + u[:, None] * k[None, :]
        tl.store(Y + ((row * W + t) * 12 + h) * 128 + i, tl.sum(s * q[None, :], 1))
        if t == 0:
            # The seed was already verified in the previous step.
            tl.store(addr, s)
        else:
            record = dest + (t - 1) * 264
            tl.store(record + i, u)
            if tile == 0:
                tl.store(record + 128 + j, k)
                tl.store(record + 256, decay)


@triton.jit
def _commit(S, SLOT, LOG, PAST, CAP: tl.constexpr):
    tile, h, row = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i = tile * 64 + tl.arange(0, 64)
    j = tl.arange(0, 128)
    state, addr, _, _ = _restore(S, SLOT, LOG, PAST, row, h, i, j, CAP)
    tl.store(addr, state)


def commit(state, slots, log, past):
    _commit[(2, 12, len(slots))](state, slots, log, past, log.shape[-2])


@triton.jit
def _project(QKV, S, SLOT, A, B):
    h, row = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOT + row)
    i = tl.arange(0, 128)
    t = tl.arange(0, 16)
    qk = tl.load(QKV + (row * 10 + h // 3) * 2048 + t[:, None] * 128 + i[None, :])
    state = tl.load(S + (slot * 12 + h) * 16384 + i[:, None] * 128 + i[None, :])
    p = tl.dot(qk, tl.trans(state), input_precision="ieee")
    g = tl.dot(qk, tl.trans(qk), input_precision="ieee")
    tl.store(A + (row * 12 + h) * 2048 + t[:, None] * 128 + i[None, :], p)
    tl.store(B + (row * 12 + h) * 256 + t[:, None] * 16 + t[None, :], g)


@triton.jit
def _gated(X, SW, SA, WEIGHT, QKV, G, SLOT, LOG, PAST, Y, A, B, W: tl.constexpr, CAP: tl.constexpr):
    h, row = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOT + row)
    old = tl.load(PAST + row)
    dest = LOG + ((2 * slot + tl.where(old > 0, 0, 1)) * 12 + h) * CAP * 264
    i = tl.arange(0, 128)
    z = tl.arange(0, 16)
    p = tl.load(A + (row * 12 + h) * 2048 + z[:, None] * 128 + i[None, :])
    gram = tl.load(B + (row * 12 + h) * 256 + z[:, None] * 16 + z[None, :])
    values = tl.zeros((W, 128), tl.float32)
    for t in tl.static_range(W):
        v = tl.load(QKV + ((row * 20 + 8 + h) * 8 + t) * 128 + i)
        k = tl.load(QKV + (row * 10 + h // 3) * 2048 + t * 128 + i)
        decay = tl.load(G + (row * 2 * W + t) * 16 + h)
        beta = tl.load(G + ((row * 2 + 1) * W + t) * 16 + h)
        p *= decay
        u = (v - extract_slice(p, (t, 0), (1, 128), (1, 1)).reshape(128)) * beta
        # Each rank-one state correction changes its projection on r by (k dot r) * u.
        p += extract_slice(gram, (0, t), (16, 1), (1, 1)) * u[None, :]
        out = extract_slice(p, (t + 8, 0), (1, 128), (1, 1)).reshape(128)
        values = insert_slice(values, out[None, :], (t, 0), (1, 128), (1, 1))
        r = dest + t * 264
        tl.store(r + i, u)
        tl.store(r + 128 + i, k)
        tl.store(r + 256, decay)
    pos = row * W + tl.arange(0, W)
    c = 2560 + h * 128 + i
    gate = tl.load(X + pos[:, None] * 4128 + c[None, :]).to(tl.float32)
    if SW is not None:
        factor = tl.load(SA + pos)[:, None] * tl.load(SW + c).to(tl.float32)[None, :]
        gate = (gate * factor).to(tl.bfloat16).to(tl.float32)
    values = values.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(values * values, 1) / 128. + 1.e-6)
    weight = tl.load(WEIGHT + i).to(tl.float32)
    result = values * inv[:, None] * weight[None, :] * (gate * tl.sigmoid(gate))
    tl.store(Y + (pos[:, None] * 12 + h) * 128 + i[None, :], result)


def decode_gdn(x, w, conv, state, slots, log, past, accepted, width, block=64, sw=None, sa=None,
               project=False, ready=None):
    n, cap = len(slots), log.shape[-2]
    qkv, gates = prepare_gdn(x, w, conv, slots, accepted, width, sw, sa, project)
    y = x.new_empty((n * width, 12, 128), dtype=torch.bfloat16)
    if not project:
        _replay_verify[(128 // block, 12, n)](qkv, gates, state, slots, log, past, y, width, cap, block)
        return norm_gate(y, x, w.norm, sw, sa)
    if ready is None:
        commit(state, slots, log, past)
    else:
        torch.npu.current_stream().wait_event(ready)
    projected = qkv.new_empty((n, 12, 16, 128))
    gram = qkv.new_empty((n, 12, 16, 16))
    _project[(12, n)](qkv, state, slots, projected, gram)
    _gated[(12, n)](x, sw, sa, w.norm, qkv, gates, slots, log, past, y, projected, gram, width, cap)
    return y.view(-1, 1536)


@triton.jit(do_not_specialize=["n"])
def _conv(X, WEIGHT, HISTORY, OUT, n, TAIL, SLOT, STRIDE: tl.constexpr, COLD: tl.constexpr, T: tl.constexpr):
    tile, h = tl.program_id(0), tl.program_id(1)
    t = tile * T + tl.arange(0, T)[:, None]
    d = h * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(X + t * 4128 + d)
    p = tl.arange(0, 3)[:, None]
    if tile == 0:
        base = HISTORY + tl.load(SLOT) * STRIDE
        if COLD:
            old = tl.zeros((3, 128), tl.bfloat16)
        else:
            old = tl.load(base + p * 2560 + d)
        last = n - 3 + p
        if TAIL is not None:
            last = tl.load(TAIL + tl.arange(0, 3)).to(tl.int32)[:, None]
        newest = tl.load(X + last * 4128 + d)
        tl.store(base + p * 2560 + d, newest)
    else:
        old = tl.load(X + (tile * T - 3 + p) * 4128 + d)
    buf = tl.zeros((T + 3, 128), tl.bfloat16)
    buf = insert_slice(buf, old, (0, 0), (3, 128), (1, 1))
    buf = insert_slice(buf, x, (3, 0), (T, 128), (1, 1))
    y = tl.zeros((T, 128), tl.float32)
    for k in tl.static_range(4):
        window = extract_slice(buf, (k, 0), (T, 128), (1, 1))
        y += window.to(tl.float32) * tl.load(WEIGHT + k * 2560 + d).to(tl.float32)
    if TAIL is not None:
        t = _shift(t, n, TAIL)
    off = (h * n + t) * 128 + tl.arange(0, 128)[None, :]
    tl.store(OUT + off, y * tl.sigmoid(y))


def prefill_conv(x, w, bank, slot, cold, tail=None):
    n = len(x)
    out = x.new_empty((20, n, 128))
    _conv[(n // 64, 20)](x, w.conv, bank, out, n, tail, slot, bank.stride(0), cold, 64)
    return out


@triton.jit
def _rescale(ACC, WEIGHT, ACT, OUT, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    x = tl.load(ACC + row * 5120 + j).to(tl.float32)
    w = tl.load(WEIGHT + j).to(tl.float32)
    tl.store(OUT + row * 5120 + j, x * (w * tl.load(ACT + row)))


def rescale(acc, weight, activation):
    n = len(acc)
    block = 256 if n < 4 else 512 if n < 8 else 1280 if n < 16 else 2560 if n < 32 else 5120
    out = acc.new_empty((n, 5120), dtype=torch.bfloat16)
    _rescale[(n, 5120 // block)](acc, weight, activation, out, block)
    return out


@triton.jit
def _state_copy(A, B, ROWS, SCATTER: tl.constexpr, BLOCK: tl.constexpr):
    vi, kj, h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(ROWS + h // 12)
    selected = slot * 12 + h % 12
    src, dst = (h, selected) if SCATTER else (selected, h)
    i = vi * BLOCK + tl.arange(0, BLOCK)
    j = kj * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(A + src * 16384 + i[:, None] * 128 + j[None, :])
    tl.store(B + dst * 16384 + j[:, None] * 128 + i[None, :], tl.trans(x))


def transpose_states(pool, slots, final=None):
    """Convert between FLA K×V and decode V×K while moving only the selected slots."""
    block = 16
    local = final if final is not None else pool.new_empty((len(slots), 12, 128, 128))
    a, b = (local, pool) if final is not None else (pool, local)
    _state_copy[(128 // block, 128 // block, len(slots) * 12)](a, b, slots, final is not None, block)
    return local
