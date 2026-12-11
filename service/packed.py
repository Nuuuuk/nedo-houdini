"""Upstream's fused network kernels with a scale per group of points, in one call.

Upstream's four kernels (nedo/nn/fused.py) scale every point's gradient by one RMS, pool one feature vector and
step every point by one learned scale. Here the points lie in a padded layout where each group starts on a block
boundary, so a block of rows belongs to one group, and the kernels look their group up per block: the RMS from
that group's statistics, the pool and the step scale in that group's row. The first kernel, the statistics per
part, is upstream's as it is. The other three are upstream's with those lookups and nothing else changed; when
upstream's change, these follow.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from nedo.nn.fused import (
    MIN_LOG_SCALE,
    POOL_SCALE,
    TINY,
    FusedOptimizer,
    _gelu,
    _linear,
    _normalize,
    _silu,
    _weights,
    fused_reduce,
)
from nedo.nn.network import MeshGraph
from nedo.state import History


@triton.jit
def encode(
    RAW,
    LG,
    LU,
    LS,
    PIN,
    STAT,
    PART_GROUP,
    BLOCK_GROUP,
    W1,
    B1,
    W2,
    B2,
    GAMMA,
    BETA,
    H0,
    V,
    N,
    PARTS: tl.constexpr,
    BM: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    group = tl.load(BLOCK_GROUP + pid)
    part = tl.arange(0, PARTS)
    mine = tl.load(PART_GROUP + part) == group
    peaks = tl.load(STAT + part, mine, 0.0)
    squares = tl.load(STAT + PARTS + part, mine, 0.0)
    free = tl.load(STAT + 2 * PARTS + part, mine, 0.0)
    peak = tl.max(peaks, 0)
    ratio = peaks / tl.where(peak > 0, peak, 1.0)
    mean_square = tl.sum(squares * ratio * ratio, 0) / tl.maximum(3.0 * tl.sum(free, 0), 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_square, TINY)), TINY)

    rows = pid * BM + tl.arange(0, BM)
    col = tl.arange(0, 16)
    valid = (rows < N)[:, None]
    at = rows[:, None] * 3 + col[None, :]
    is_update = (col >= 6) & (col < 9)
    x = tl.load(RAW + at, valid & (col < 3)[None, :], 0.0)
    x += tl.load(LG + at - 3, valid & ((col >= 3) & (col < 6))[None, :], 0.0)
    x += tl.load(LU + at - 6, valid & is_update[None, :], 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    x = tl.where(pinned[:, None] & (col >= 3)[None, :], 0.0, x)
    step = tl.maximum(tl.exp(tl.load(LS + group * 3 + col - 6, is_update, 0.0)), TINY)
    x = x / tl.where(col < 6, rms, step)[None, :]
    dtype = W1.dtype.element_ty
    f = (10.0 * libdevice.tanh(x * 0.1)).to(dtype)

    w = _weights(W1, 0, 0, 96, 16, 64)
    xa = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    w = _weights(W1, 0, 64, 96, 16, 32)
    xb = _silu(tl.dot(f, w, out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    ha = _linear(xa, xb, W2, B2, 0, 96, 64)
    hb = _linear(xa, xb, W2, B2, 64, 96, 32)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty))
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty))
    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + ca)[None, :] + tl.load(BETA + ca)[None, :]
    hb = hb * tl.load(GAMMA + cb)[None, :] + tl.load(BETA + cb)[None, :]
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty))
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty))


@triton.jit
def update(
    V,
    NEIGHBORS,
    BLOCK_DEGREE,
    INV_DEGREE,
    H0,
    P,
    BP,
    W3,
    B3,
    W4,
    B4,
    D1,
    BD1,
    D2,
    BD2,
    POOL,
    DIRECTION,
    BLOCK_GROUP,
    BLOCK_END,
    PADDED: tl.constexpr,
    BM: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty

    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        ma += tl.load(V + source[:, None] * 96 + ca[None, :]).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :]).to(tl.float32)
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    ma *= inverse
    mb *= inverse
    ra = tl.load(H0 + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
    rb = tl.load(H0 + rows[:, None] * 96 + cb[None, :]).to(tl.float32)
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear(pa, pb, P, BP, 0, 96, 64)
    rb += _linear(pa, pb, P, BP, 64, 96, 32)
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    ha = tl.zeros((BM, 64), tl.float32)
    hb = tl.zeros((BM, 32), tl.float32)
    for chunk in range(6):
        t = _gelu(_linear(xa, xb, W3, B3, chunk * 64, 384, 64)).to(dtype)
        ha = tl.dot(t, _weights(W4, chunk * 64, 0, 96, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _weights(W4, chunk * 64, 64, 96, 64, 32), hb, out_dtype=tl.float32)
    ha += tl.load(B4 + ca)[None, :] + ra
    hb += tl.load(B4 + cb)[None, :] + rb

    ha, hb = _normalize(ha, hb, EPS)
    pool = POOL + tl.load(BLOCK_GROUP + pid) * 128
    keep = (rows < tl.load(BLOCK_END + pid))[:, None]  # the group's own rows, not the padding after them
    tl.atomic_add(pool + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.atomic_add(pool + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear(xa, xb, D1, BD1, 0, 96, 64)).to(dtype)
    ub = _silu(_linear(xa, xb, D1, BD1, 64, 96, 32)).to(dtype)
    direction = libdevice.tanh(_linear(ua, ub, D2, BD2, 0, 16, 16))
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=(dcol < 4)[None, :])


@triton.jit
def finish(
    POOL, DIRECTION, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW, BLOCK_GROUP, BLOCK_FIRST, COUNT, ROWS: tl.constexpr
):
    pid = tl.program_id(0)
    group = tl.load(BLOCK_GROUP + pid)
    k = tl.arange(0, 128)
    pooled = tl.load(POOL + group * 128 + k).to(tl.float32) * (1.0 / POOL_SCALE) / tl.load(COUNT + group)
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    last = tl.load(LS + group * 3 + col, col < 3, 0.0)
    log_scale = tl.maximum(last + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE)
    if tl.load(BLOCK_FIRST + pid) != 0:
        tl.store(LS_NEW + group * 3 + col, log_scale, col < 3)
    rows = pid * ROWS + tl.arange(0, ROWS)
    mask = (rows >= 0)[:, None] & (col < 3)[None, :]
    direction = tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], tl.exp(log_scale)[None, :] * direction, mask)


class Fused:
    """the network over groups of points, each a range (a, b) with its own gradient RMS and step scale"""

    def __init__(self, network, edges, ranges):
        device = edges.device
        sizes = [b - a for a, b in ranges]
        # rows per part of the statistics, upstream's rule; every group starts on a part
        rows = max(64, triton.next_power_of_2(triton.cdiv(sum(sizes), 256)))
        starts = [0]
        for size in sizes:
            starts.append(starts[-1] + triton.cdiv(size, rows) * rows)
        total = starts.pop()
        # where each point sits in the padded layout, and the point each padded row reads (padding reads point 0
        # and counts as pinned)
        self.slot = torch.cat([s + torch.arange(n, device=device) for s, n in zip(starts, sizes)])
        self.source = torch.zeros(total, dtype=torch.long, device=device)
        self.source[self.slot] = torch.arange(len(self.slot), device=device)
        self.pinned = torch.ones(total, dtype=torch.uint8, device=device)

        e = self.slot[edges].T
        loops = torch.arange(total, device=device).expand(2, -1)
        self.kernels = k = FusedOptimizer(
            network, MeshGraph.build(torch.cat((e, e.flip(0), loops), dim=1), total), total
        )

        def per(step, values):  # a value per group, repeated over the group's blocks of `step` rows
            ends = torch.tensor([*starts[1:], total], device=device) // step
            counts = ends - torch.tensor(starts, device=device) // step
            return torch.repeat_interleave(torch.as_tensor(values, device=device), counts)

        groups = range(len(sizes))
        self.rows, self.parts = rows, total // rows
        self.parts_padded = triton.next_power_of_2(self.parts)
        self.part_group = torch.full((self.parts_padded,), -1, dtype=torch.int32, device=device)
        self.part_group[: self.parts] = per(rows, groups)
        self.block_group = per(k.block, groups).to(torch.int32)
        self.block_end = per(k.block, [s + n for s, n in zip(starts, sizes)]).to(torch.int32)
        self.block_first = torch.zeros(total // k.block, dtype=torch.int32, device=device)
        self.block_first[torch.tensor(starts, device=device) // k.block] = 1
        self.count = torch.tensor(sizes, dtype=torch.float32, device=device)
        self.stat = torch.zeros(3 * self.parts_padded, device=device)
        self.pool = torch.zeros(len(sizes) * 128, dtype=torch.int64, device=device)

    def __call__(self, *, gradient, history, pinned, graph):
        k, total = self.kernels, len(self.source)
        blocks = (total // k.block,)
        self.pinned.index_copy_(0, self.slot, pinned.view(torch.uint8))
        packed = [
            torch.index_select(v[0], 0, self.source)
            for v in (gradient, history.last_gradient, history.last_update)
        ]
        raw = torch.empty_like(packed[0])
        update_ = torch.empty_like(packed[0])
        log_scale = torch.empty_like(history.log_scale)
        self.pool.zero_()
        fused_reduce[(self.parts,)](
            packed[0],
            self.pinned,
            raw,
            self.stat,
            self.pool,
            total,
            self.parts_padded,
            self.rows,
            num_warps=4,
        )
        encode[blocks](
            raw,
            packed[1],
            packed[2],
            history.log_scale,
            self.pinned,
            self.stat,
            self.part_group,
            self.block_group,
            k.w1,
            k.b1,
            k.w2,
            k.b2,
            k.gamma,
            k.beta,
            k.h0,
            k.v,
            total,
            self.parts_padded,
            k.block,
            k.eps,
            num_warps=k.warps,
            num_stages=1,
        )
        update[blocks](
            k.v,
            k.neighbors,
            k.block_degree,
            k.inverse_degree,
            k.h0,
            k.p,
            k.bp,
            k.w3,
            k.b3,
            k.w4,
            k.b4,
            k.d1,
            k.bd1,
            k.d2,
            k.bd2,
            self.pool,
            k.direction,
            self.block_group,
            self.block_end,
            k.padded,
            k.block,
            k.eps,
            num_warps=k.warps,
            num_stages=1,
        )
        finish[blocks](
            self.pool,
            k.direction,
            history.log_scale,
            k.s1,
            k.bs1,
            k.s2,
            k.bs2,
            update_,
            log_scale,
            self.block_group,
            self.block_first,
            self.count,
            k.block,
            num_warps=4,
        )
        moved = torch.index_select(update_, 0, self.slot)[None]
        return moved, History(torch.index_select(raw, 0, self.slot)[None], moved, log_scale)
