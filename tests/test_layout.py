import unittest
from types import SimpleNamespace

import torch

from netinfer import PAGE, SLOTS, TABLE_WIDTH
from netinfer.scheduler import Row, Step
from netinfer.state import Batch, decode_input
from netinfer.weights import shard


class TestLayout(unittest.TestCase):
    def setUp(self):
        rows = SLOTS * 3 // 2
        self.s = SimpleNamespace(
            width=2, offset=torch.arange(2, dtype=torch.int32),
            draft=torch.arange(100, 100 + rows, dtype=torch.int32).view(-1, 1),
            rope=torch.arange(TABLE_WIDTH * PAGE).view(-1, 1),
            table=torch.arange(rows * TABLE_WIDTH, dtype=torch.int32).reshape(rows, -1),
        )

    def test_tp_projection(self):
        weights = torch.arange(10240)
        for rank in range(4):
            q, k, v = shard(weights, rank, parts=(2048, 2048, 6144)).split((512, 512, 1536))
            self.assertEqual(q[0], rank * 512)
            self.assertEqual(k[0], 2048 + rank * 512)
            self.assertEqual(v[0], 4096 + rank * 1536)

    def test_mixed_chunk(self):
        self.s.table[2, :2] = torch.tensor([23, 3])
        b = Batch(self.s, Step(True, (Row(2, 127, [12, 13], next_id=14), Row(3, 0, [15] * 65))))
        self.assertFalse(b.cold)
        self.assertEqual(b.initial.tolist(), [True, False])
        self.assertEqual(b.cu, (0, 2, 67))
        self.assertEqual(b.chunks, (0, 0, 1, 0, 1, 1))
        self.assertEqual(b.kv_lengths, [129, 65])
        self.assertEqual(b.last.tolist(), [1, 66])
        self.assertEqual(b.future.tolist(), [14, -1])
        self.assertEqual(b.locations[:2].tolist(), [23 * PAGE + 127, 3 * PAGE])
        self.assertEqual(b.pos[:4].tolist(), [127, 128, 0, 1])

    def test_verify_and_padding(self):
        for n in range(1, SLOTS + 1):
            step = Step(False, tuple(Row(j + 1, 127, [j], accepted=1 + j % 2) for j in range(n)))
            size = 1 << (n - 1).bit_length()
            b = Batch(self.s, step, decode_input(step, size))
            self.assertEqual(b.counts.tolist(), [0] + [2] * size)
            self.assertEqual(b.ids[:2].tolist(), [0, 101])
            self.assertEqual(b.accepted[:n].tolist(), [1 + j % 2 for j in range(n)])
            self.assertEqual(b.kv_lengths, [129] * n + [2] * (size - n))
            self.assertEqual(len(set(b.locations.tolist())), size * 2)
            self.assertEqual(len(set(b.state_ids.tolist())), size * 2)
            self.assertTrue(all(slot > SLOTS for slot in b.slots[n:].tolist()))
            self.assertEqual(b.trig[:2].flatten().tolist(), [127, 128])

    def test_limit_crossing(self):
        step = Step(False, (Row(1, 69631, [3]),))
        b = Batch(self.s, step, decode_input(step, 1))
        self.assertEqual(b.pos.tolist(), [69631, 69632])
        self.assertEqual(b.locations.tolist(), [TABLE_WIDTH * PAGE + p for p in b.pos.tolist()])
