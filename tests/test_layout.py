import unittest
from types import SimpleNamespace

import torch

from netinfer import PAGE, SLOTS, TABLE_WIDTH
from netinfer.scheduler import Row, Step
from netinfer.state import Batch, decode_input, half_batches, verify
from netinfer.weights import pair_channels, shard


class TestLayout(unittest.TestCase):
    def setUp(self):
        rows = SLOTS + 1
        self.s = SimpleNamespace(
            side=torch.zeros(rows, dtype=torch.int32),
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

    def test_prompt_kv_order_for_all_to_all(self):
        k = torch.arange(1024 * 8).view(1024, 8)
        v = k + 12345
        both = pair_channels(k, v, block=256).view(4, 2, 256, 8)
        for rank in range(4):
            self.assertTrue(torch.equal(both[rank, 0], shard(k, rank)))
            self.assertTrue(torch.equal(both[rank, 1], shard(v, rank)))

    def test_pair_channels_uses_same_permutation_for_scales_and_weights(self):
        ids = torch.arange(8704)
        x = ids[:, None].expand(-1, 3)
        paired = pair_channels(*x.chunk(2)).view(34, 256, 3)
        scales = pair_channels(*ids.chunk(2))
        self.assertTrue(torch.equal(paired[:, :128].reshape(-1, 3), x[:4352]))
        self.assertTrue(torch.equal(paired[:, 128:].reshape(-1, 3), x[4352:]))
        self.assertTrue(torch.equal(scales, paired[:, :, 0].flatten()))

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

    def test_half_batches_keep_real_lengths_and_locations(self):
        rows = (Row(5, 127, [1] * 2049), Row(8, 0, [2] * 4095), Row(1, 0, [3] * 2045))
        batch = Batch(self.s, Step(True, rows))
        left, right = half_batches(self.s, batch)
        self.assertEqual(left.lengths, [2049, 2047])
        self.assertEqual(right.lengths, [2048, 2045])
        self.assertEqual(left.kv_lengths, [2176, 2047])
        self.assertEqual(right.kv_lengths, [4095, 2045])
        self.assertTrue(left.mixed and right.mixed)
        self.assertEqual(right.slots.tolist(), [8, 1])
        for name in ("ids", "pos", "locations", "trig"):
            joined = torch.cat([getattr(part, name) for part in (left, right)])
            self.assertTrue(torch.equal(joined, getattr(batch, name)))

    def test_aligned_cut_between_requests(self):
        for size in (2048, 4096):
            rows = (Row(5, 0, [1] * size), Row(8, 0, [2] * size))
            left, right = half_batches(self.s, Batch(self.s, Step(True, rows)))
            self.assertTrue(left.cold and right.cold)
            self.assertEqual(left.slots.tolist(), [5])
            self.assertEqual(right.slots.tolist(), [8])
            self.assertEqual((len(left.ids), len(right.ids)), (size, size))

    def test_all_decode_batch_sizes(self):
        for n in range(1, SLOTS + 1):
            step = Step(False, tuple(Row(j + 1, 127, [j], accepted=1 + j % 2) for j in range(n)))
            b = Batch(self.s, step, decode_input(step))
            self.assertEqual(b.counts.tolist(), [0] + [2] * n)
            self.assertEqual(b.ids[:2].tolist(), [0, 101])
            self.assertEqual(b.accepted[:n].tolist(), [1 + j % 2 for j in range(n)])
            self.assertEqual(b.kv_lengths, [129] * n)
            self.assertEqual(len(set(b.locations.tolist())), n * 2)
            self.assertEqual(b.slots.tolist(), list(range(1, n+1)))
            self.assertEqual(b.trig[:2].flatten().tolist(), [127, 128])

    def test_limit_crossing(self):
        step = Step(False, (Row(1, 69631, [3]),))
        b = Batch(self.s, step, decode_input(step))
        self.assertEqual(b.pos.tolist(), [69631, 69632])
        self.assertEqual(b.locations.tolist(), [TABLE_WIDTH * PAGE + p for p in b.pos.tolist()])

    def test_draft_positions_follow_each_accepted_prefix(self):
        self.s.width = 4
        self.s.offset = torch.arange(4, dtype=torch.int32)
        step = Step(False, (Row(1, 127, [1]), Row(3, 254, [5], accepted=4)))
        b = Batch(self.s, step, decode_input(step))
        self.assertEqual(b.state_ids.tolist(), [1, 3])
        self.assertEqual(b.kv_lengths, [131, 258])
        for j in (0, 1):
            draft = b.draft_step(j)
            self.assertEqual(draft.kv_lengths, [128 + j, 255 + j])
            self.assertEqual(draft.trig.flatten().tolist(), [127 + j, 254 + j])
            self.assertEqual(draft.cu, (0, 1, 2))
            self.assertEqual(draft.locations.tolist(), b.locations[j::4].tolist())

    def test_all_rejection_points(self):
        for width in range(2, 8):
            inputs = torch.arange(width).repeat(width, 1)
            target = inputs + 1
            for i in range(width - 1):
                target[i, i] = 9  # Includes a matching suffix after a mismatch.
            result, last = verify(inputs, target.flatten())
            self.assertEqual(last.tolist(), [i * (width + 1) for i in range(width)])
            for i in range(width):
                self.assertEqual(result[i, :i + 1].tolist(), target[i, :i + 1].tolist())
                self.assertEqual(result[i, i + 1:].tolist(), [-1] * (width - i - 1))

    def test_projected_log_includes_seed_across_batch_changes(self):
        self.s.width = 7
        self.s.offset = torch.arange(7, dtype=torch.int32)

        def decode(slots, width, counts):
            rows = tuple(Row(i, 150, [2], accepted=a) for i, a in zip(slots, counts, strict=True))
            step = Step(False, rows, width)
            return Batch(self.s, step, decode_input(step))

        wide = decode([2, 5, 3, 7], 7, [1] * 4)
        self.assertTrue(wide.project)
        self.assertEqual(wide.replay.tolist(), [0] * 4)
        narrow = decode([7, 2], 4, [7, 1])
        self.assertFalse(narrow.project)
        self.assertEqual(narrow.replay.tolist(), [8, 2])
        self.s.side[3] = 0  # A new request now uses this slot.
        mixed = decode([2, 5, 3, 7], 7, [2, 3, 1, 4])
        self.assertEqual(mixed.replay.tolist(), [-2, 4, 0, -4])

    def test_shorter_graph_replays_exact_prefix(self):
        self.s.width = 7
        self.s.offset = torch.arange(7, dtype=torch.int32)
        step = Step(False, (Row(1, 127, [1], accepted=4), Row(3, 255, [2], accepted=2)), 4)
        b = Batch(self.s, step, decode_input(step))
        self.assertEqual(b.state_ids.tolist(), [1, 3])
        self.assertEqual(b.replay.tolist(), [0, 0])
        second = Batch(self.s, step, decode_input(step))
        third = Batch(self.s, step, decode_input(step))
        self.assertEqual(second.replay.tolist(), [4, 2])
        self.assertEqual(third.replay.tolist(), [-4, -2])
        self.assertEqual(b.pos.tolist(), [127, 128, 129, 130, 255, 256, 257, 258])
        self.assertEqual(b.kv_lengths, [131, 259])
        self.assertEqual(b.cu, (0, 4, 8))
