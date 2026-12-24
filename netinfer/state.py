"""Rank-local, long-lived device allocations. Only the scheduler owns page lifetimes."""

import itertools
from copy import copy

import torch

from . import PAGE, SLOTS, TABLE_WIDTH
from .scheduler import Row, Step
from .weights import Weights


class State:
    def __init__(self, rank: int, weights: Weights, pages: int, drafts: int):
        self.rank, self.weights, self.width = rank, weights, 1 + drafts
        self.prefill_group = None
        self.transfer = None
        self.prefill_mm = None
        n = SLOTS + 1  # Slot zero is reserved by the convolution operator.
        self.table = torch.full((n, TABLE_WIDTH), pages, device="npu", dtype=torch.int32)
        self.scratch = torch.arange(pages, pages + n, device="npu", dtype=torch.int32)
        self.draft = torch.zeros((n, 1), device="npu", dtype=torch.int32)
        self.hidden = torch.zeros((n, 5120), device="npu", dtype=torch.bfloat16)
        # Each row gets its own scratch page for warmup and capture.
        # Physical page layout for FIA: one head, D1, position in page, D0.
        self.kv = [torch.empty((2, pages + n, 1, 16, PAGE, 16), dtype=torch.bfloat16, device="npu")
                   for _ in range(16 + bool(drafts))]
        self.ssm = torch.zeros((48, n, 12, 128, 128), dtype=torch.float32, device="npu")
        # Double-buffer rank-one updates (128 correction, 128 key, 1 decay, 7 pad).
        self.updates = torch.empty((48, 2 * n, 12, drafts + 1, 264), dtype=torch.float32, device="npu")
        self.side = torch.zeros(n, dtype=torch.int32, device="npu")
        self.zero_state = torch.zeros((SLOTS, 12, 128, 128), dtype=torch.float32, device="npu")
        self.conv = torch.zeros((48, n, 3 + drafts, 2560), dtype=torch.bfloat16, device="npu")
        self.mask = torch.ones(2048, 2048, dtype=torch.bool).triu_(1).npu()
        freqs = 1 / (10_000_000 ** (torch.arange(0, 64, 2).float() / 64))
        phase = torch.outer(torch.arange(TABLE_WIDTH * PAGE).float(), freqs)
        self.rope = torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16().npu()
        self.offset = torch.arange(self.width, device="npu", dtype=torch.int32)

    def admit(self, step: Step):
        fresh = [row for row in step.rows if row.pages]
        if not fresh:
            return
        for row in fresh:
            self.side[row.slot] = 0
            self.table[row.slot, :len(row.pages)].copy_(torch.tensor(row.pages, dtype=torch.int32), non_blocking=True)


def decode_input(step: Step, *, pinned=False) -> torch.Tensor:
    rows = [(r.slot, r.start, r.ids[0], r.accepted) for r in step.rows]
    return torch.tensor(list(zip(*rows)), dtype=torch.int32, pin_memory=pinned)


class Batch:
    """Build common metadata once, before entering the 64 decoder layers."""

    def __init__(self, state: State, step: Step, inputs=None, capture=None):
        device = state.table.device
        self.prefill = step.prefill
        self.capture = capture
        self.width = step.width or state.width
        self.kv_lengths = [row.start + (len(row.ids) if step.prefill else self.width) for row in step.rows]
        if step.prefill:
            self.rows = step.rows
            self.halves = None
            self.padded = False
            self.tail = None

            def tensor(seq, dtype=torch.int32):
                return torch.tensor(list(seq), dtype=dtype, device=device)

            self.slots = tensor(row.slot for row in step.rows)
            self.ids = tensor(t for row in step.rows for t in row.ids)
            self.initial = tensor((bool(row.start) for row in step.rows), torch.bool)
            self.lengths = [len(row.ids) for row in step.rows]
            self.chunks = tuple(i for j, size in enumerate(self.lengths)
                                for chunk in range((size + 63) // 64) for i in (j, chunk))
            self.cu = tuple(itertools.accumulate(self.lengths, initial=0))
            self.last = tensor((end - 1 for end in self.cu[1:]), torch.long)
            self.pos = tensor(p for r in step.rows for p in range(r.start, r.start + len(r.ids)))
            self.future = tensor(r.next_id if r.next_id is not None else -1 for r in step.rows)
            self.state_ids = self.slots.long()
            self.starts = tensor(self.cu)
            index = tensor(i for i, n in enumerate(self.lengths) for _ in range(n))
            self.cold = all(r.start == 0 for r in step.rows)
            self.mixed = not self.cold and any(r.start == 0 for r in step.rows)
        else:
            self.slots, pos, seed, accepted = inputs.unbind()
            self.ids = seed
            if state.width > 1:
                drafts = state.draft.index_select(0, self.slots)
                self.ids = torch.cat((seed[:, None], drafts), dim=1).view(-1)
            n = self.slots.shape[0]
            self.accepted = accepted if state.width > 1 else None
            offset = state.offset[:self.width]
            self.pos = (pos[:, None] + offset).view(-1)
            self.state_ids = self.slots
            if state.width > 1:
                # Sign selects the buffer. Magnitude 2 means the previous graph logged
                # the seed too. Both kernels replay abs(replay)-1 updates for this slot.
                side = state.side.index_select(0, self.slots)
                self.replay = side.sign() * (accepted + (side.abs() == 2))
                self.project = (self.width == 7 and n >= 4) or (self.width == 4 and n >= 8)
                mark = 2 if self.project else 1
                state.side.index_copy_(0, self.slots.long(), torch.where(side > 0, -mark, mark).int())
            self.cu = tuple(range(0, (n + 1) * self.width, self.width))
            self.starts = torch.arange(n + 1, device=device, dtype=torch.int32) * self.width
            self.counts = torch.cat((self.starts[:1], self.starts[1:] - self.starts[:-1]))
            self.cold = False
            index = torch.arange(n, device=device, dtype=torch.int32)[:, None].expand(-1, self.width).flatten()

        self.table = state.table.index_select(0, self.slots)
        flat = index * TABLE_WIDTH + self.pos // PAGE
        blocks = self.table.flatten().index_select(0, flat)
        self.locations = (blocks * PAGE + self.pos % PAGE).long()
        self.trig = state.rope.index_select(0, self.pos)

    def draft_step(self, offset):
        """Only the draft attention layer sees this one-token input."""
        b = copy(self)
        b.width = 1
        b.cu = tuple(range(len(self.slots) + 1))
        b.kv_lengths = [length - self.width + offset + 1 for length in self.kv_lengths]
        b.locations = self.locations[offset::self.width].contiguous()
        b.trig = self.trig[offset::self.width].contiguous()
        return b


def half_batches(s, batch):
    """Choose a page-aligned cut near the midpoint and retain the original request offsets."""
    half = (batch.ids.numel() + 127) // 256 * 128
    a, b = [], []
    left = half
    for row in batch.rows:
        n = min(len(row.ids), left)
        if n:
            a.append(Row(row.slot, row.start, row.ids[:n]))
        if n < len(row.ids):
            b.append(Row(row.slot, row.start + n, row.ids[n:]))
        left -= n
    return Batch(s, Step(True, tuple(a))), Batch(s, Step(True, tuple(b)))


def verify(inputs, predictions):
    """Keep predictions through the first mismatch, or through the bonus if all match."""
    predictions = predictions.view_as(inputs)
    prefix = torch.ones_like(inputs[:, 0], dtype=torch.bool)
    keep = [prefix]
    for i in range(1, inputs.shape[1]):
        prefix = prefix & (inputs[:, i] == predictions[:, i - 1])
        keep.append(prefix)
    mask = torch.stack(keep, dim=1)
    base = torch.arange(inputs.shape[0], device=inputs.device) * inputs.shape[1]
    last = base + mask.long().sum(dim=1) - 1
    return torch.where(mask, predictions, -1), last
