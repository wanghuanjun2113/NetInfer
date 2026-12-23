"""Fixed 910B4 TP4 layouts. Keep FP32 until the final BF16 stores."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice


@triton.jit
def _qkv(X, QW, KW, ROT, Q, K, V, G):
    t = tl.program_id(0)
    pairs = tl.load(X + t * 3584 + tl.arange(0, 3584)).reshape(7, 512)
    x = extract_slice(pairs, (0, 0), (7, 256), (1, 1)).to(tl.float32)
    other = extract_slice(pairs, (0, 256), (7, 256), (1, 1))
    d = tl.arange(0, 256)
    gamma = tl.broadcast_to(tl.load(QW + d)[None, :], (7, 256))
    gamma = insert_slice(gamma, tl.load(KW + d)[None, :], (6, 0), (1, 256), (1, 1))
    inv = (1. / tl.sqrt(tl.sum(x * x, axis=1) / 256. + 1.e-6))[:, None]
    y = x * inv * gamma.to(tl.float32)
    u = extract_slice(y, (0, 0), (7, 32), (1, 1))
    v = extract_slice(y, (0, 32), (7, 32), (1, 1))
    cos = tl.load(ROT + t * 64 + tl.arange(0, 32)).to(tl.float32)[None, :]
    sin = tl.load(ROT + t * 64 + 32 + tl.arange(0, 32)).to(tl.float32)[None, :]
    y = insert_slice(y, u * cos - v * sin, (0, 0), (7, 32), (1, 1))
    y = insert_slice(y, u * sin + v * cos, (0, 32), (7, 32), (1, 1))
    q = t * 1536 + tl.arange(0, 1536)
    k = t * 256 + d
    tl.store(Q + q, extract_slice(y, (0, 0), (6, 256), (1, 1)).reshape(1536))
    tl.store(G + q, extract_slice(other, (0, 0), (6, 256), (1, 1)).reshape(1536))
    tl.store(K + k, extract_slice(y, (6, 0), (1, 256), (1, 1)).reshape(256))
    tl.store(V + k, extract_slice(other, (6, 0), (1, 256), (1, 1)).reshape(256))


def qkv(x, norm, trig):
    n = x.shape[0]
    q, k = x.new_empty((n, 6, 256)), x.new_empty((n, 1, 256))
    v, gate = torch.empty_like(k), torch.empty_like(q)
    _qkv[(n,)](x, norm.q, norm.k, trig, q, k, v, gate)
    return q, k, v, gate


@triton.jit(do_not_specialize=["n"])
def _gates(X, A, DT, G, B, n):
    t = tl.program_id(0) * 64 + tl.arange(0, 64)[:, None]
    h = tl.arange(0, 16)[None, :]
    p = t * 4128 + 4096 + h
    valid = (h < 12) & (t < n)
    a = tl.load(X + p + 12, valid, 0.).to(tl.float32)
    b = tl.load(X + p, valid, 0.).to(tl.float32)
    s = a + tl.load(DT + h, h < 12, 0.)
    decay = -tl.exp(tl.load(A + h, h < 12, 0.)) * tl.where(s > 20., s, tl.log(1. + tl.exp(s)))
    tl.store(G + t * 12 + h, decay, valid)
    tl.store(B + t * 12 + h, tl.sigmoid(b), valid)


def gates(x, w):
    n = x.shape[0]
    g, beta = x.new_empty((1, n, 12), dtype=torch.float32), x.new_empty((1, n, 12))
    _gates[(triton.cdiv(n, 64),)](x, w.log_a, w.bias, g, beta, n)
    return g, beta


@triton.jit(do_not_specialize=["rows"])
def _norm_gate(X, PROJ, W, OUT, rows, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    d = tl.arange(0, 128)[None, :]
    x = tl.load(X + row * 128 + d, row < rows, 0.).to(tl.float32)
    z = tl.load(PROJ + row // 12 * 4128 + 2560 + row % 12 * 128 + d, row < rows, 0.).to(tl.float32)
    w = tl.load(W + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / 128. + 1.e-6)
    tl.store(OUT + row * 128 + d, x * inv[:, None] * w * (z * tl.sigmoid(z)), row < rows)


def norm_gate(x, projection, weight):
    rows = projection.shape[0] * 12
    out = x.new_empty((projection.shape[0], 1536))
    block = 32 if rows >= 1024 else 4
    _norm_gate[(triton.cdiv(rows, block),)](x, projection, weight, out, rows, block)
    return out


@triton.jit
def _swiglu(X, Y, S):
    row = tl.program_id(0)
    col = tl.arange(0, 4352)
    gate = tl.load(X + row * 8704 + col).to(tl.float32)
    up = tl.load(X + row * 8704 + 4352 + col).to(tl.float32)
    value = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(value), axis=0)
    scale = amax / 127.
    q = tl.extra.cann.libdevice.nearbyint(value / tl.where(amax == 0., 1., scale))
    tl.store(Y + row * 4352 + col, q.to(tl.int8))
    tl.store(S + row, scale)


def swiglu(x):
    # The packaged SwiGLU + quant op accepts at most 8192 input columns.
    y = x.new_empty((x.shape[0], 4352), dtype=torch.int8)
    scale = x.new_empty((x.shape[0],), dtype=torch.float32)
    _swiglu[(x.shape[0],)](x, y, scale)
    return y, scale
