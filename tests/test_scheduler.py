import random
import unittest

from netinfer import EOS, PAGE, SLOTS, TABLE_WIDTH, VOCAB
from netinfer.scheduler import Request, Scheduler


class TestScheduler(unittest.TestCase):
    def test_prompt_seed_shares_decode_with_active_request(self):
        s = Scheduler(256, 8192, drafts=6, adaptive=True)
        live = Request(10, [3] * 2048, 8)
        tail = Request(11, [2] * 4096 + [7], 4)
        for req in (live, tail):
            s.submit(req)
        first = s.schedule()
        self.assertEqual([len(row.ids) for row in first.rows], [2048, 4096])
        self.assertEqual(first.rows[1].next_id, 7)
        self.assertEqual(list(s.commit(first, [[22], [90]])), [(10, [22], None)])
        step = s.schedule()
        self.assertFalse(step.prefill)
        self.assertEqual([(r.start, r.ids) for r in step.rows], [(2048, [22]), (4096, [7])])
        list(s.commit(step, [[21], [31, 32]]))
        self.assertEqual(tail.done, 4098)
        self.assertEqual(tail.generated, [31, 32])
        s.cancel(live.id)
        follow = s.schedule()
        self.assertEqual(follow.rows[0].ids, [32])
        self.assertEqual(follow.rows[0].accepted, 2)
        self.assertEqual(list(s.commit(follow, [[EOS[0], 77]])), [(11, [EOS[0]], "stop")])
        self.assertEqual(len(s.free), 256)

    def test_prompt_seed_natural_chunk_and_limit(self):
        for n in (2049, 3073, 8193, 16385):
            s = Scheduler(256, 8192, drafts=3)
            s.submit(Request(0, [3] * (n-1) + [7], 1))
            while (step := s.schedule()).prefill:
                self.assertIsNotNone(step.rows[0].next_id)
                self.assertEqual(list(s.commit(step, [[0]])), [])
            self.assertEqual((step.rows[0].start, step.rows[0].ids), (n-1, [7]))
            self.assertEqual(list(s.commit(step, [[1, 2, 3]])), [(0, [1], "length")])
            self.assertEqual(len(s.free), 256)

    def test_draft_depth_uses_history_and_resets_on_slot_reuse(self):
        s = Scheduler(8, 2048, 6, adaptive=True)
        s.submit(Request(9, [4], 128))
        list(s.commit(s.schedule(), [[5]]))
        self.assertEqual(s.schedule().width, 4)
        list(s.commit(s.schedule(), [[1, 2, 3, 4]]))
        self.assertEqual(s.schedule().width, 7)
        list(s.commit(s.schedule(), [[1] * 6]))
        self.assertEqual(s.schedule().width, 7)
        for _ in range(5):
            list(s.commit(s.schedule(), [[0]]))
        self.assertEqual(s.schedule().width, 4)
        s.cancel(9)
        s.submit(Request(10, [1], 9))
        list(s.commit(s.schedule(), [[1]]))
        self.assertEqual(s.active[1].third_hit, 0.5)
        self.assertEqual(s.schedule().width, 4)

    def test_inputs(self):
        for ids, limit in [([], 1), ([0] * 65537, 1), ([1], 0), ([1], 4097), ([VOCAB], 4),
                           ([-1], 2), ([True], 2), ([1], 1.5)]:
            with self.subTest(size=len(ids), limit=limit), self.assertRaises(ValueError):
                Request(0, ids, limit)

    def test_shrink_after_full_acceptance_in_a_mixed_batch(self):
        s = Scheduler(8, 2048, 6, adaptive=True)
        for i in range(4):
            s.submit(Request(i, [4], 128))
        list(s.commit(s.schedule(), [[5]] * 4))
        list(s.commit(s.schedule(), [[1] * 4] * 3 + [[2]]))
        self.assertEqual(s.schedule().width, 7)
        list(s.commit(s.schedule(), [[1] * 7] + [[2]] * 3))
        step = s.schedule()
        self.assertEqual(step.width, 4)
        self.assertEqual([r.accepted for r in step.rows], [7, 1, 1, 1])

    def test_chunk_and_rollback(self):
        s = Scheduler(5, chunk=3, drafts=1)
        r = Request(1, [11, 12, 13, 14, 15], 6)
        s.submit(r)
        step = s.schedule()
        self.assertEqual(step.rows[0].ids, [11, 12, 13])
        self.assertEqual(step.rows[0].next_id, 14)
        self.assertEqual(list(s.commit(step, [[101]])), [])
        step = s.schedule()
        self.assertEqual((step.rows[0].start, step.rows[0].pages), (3, ()))
        self.assertEqual(list(s.commit(step, [[16]])), [(1, [16], None)])
        for count, start, ids in [(1, 5, [17, 18]), (2, 7, [19]), (1, 8, [20, 21])]:
            step = s.schedule()
            row = step.rows[0]
            self.assertEqual((row.start, row.accepted), (start, count))
            self.assertEqual(row.ids, [r.generated[-1]])
            list(s.commit(step, [ids]))
        self.assertEqual(r.generated, list(range(16, 22)))
        self.assertIsNone(s.schedule())
        self.assertEqual(len(s.free), 5)

    def test_length_eos_and_cancellation(self):
        s = Scheduler(2, 4096, 1)
        for i in range(4):
            s.submit(Request(i, [0], 2, bool(i % 2)))
        step = s.schedule()
        self.assertEqual(len(s.pending), 2)
        self.assertEqual(list(s.commit(step, [[EOS[0]], [EOS[1]]])), [
            (0, [EOS[0]], "stop"), (1, [EOS[1]], None)])
        s.cancel(3)
        self.assertEqual(list(s.commit(s.schedule(), [[9, 10]])), [(1, [9], "length")])
        list(s.commit(s.schedule(), [[7]]))
        self.assertEqual(list(s.commit(s.schedule(), [[EOS[0], 9]])), [(2, [EOS[0]], "stop")])
        self.assertIsNone(s.schedule())

    def test_largest_batch_queue(self):
        s = Scheduler(TABLE_WIDTH * 12, 8192, 1)
        for i in range(SLOTS):
            s.submit(Request(i, [1] * 65536, 4096))
        step = s.schedule()
        self.assertEqual(len(s.active), 12)
        self.assertEqual(len(s.pending), 4)
        self.assertEqual(len(s.free), 0)
        self.assertEqual(len(step.rows[0].pages), TABLE_WIDTH)
        self.assertEqual(step.rows[0].pages[-1] * PAGE, 65536 + 4096)
        s.cancel(0)
        self.assertEqual(s.schedule().rows[0].slot, 2)
        self.assertEqual(s.active[1].id, 12)

    def test_full_context_fits_sixteen_slots(self):
        s = Scheduler(TABLE_WIDTH * SLOTS, 8192, 6, adaptive=True)
        for i in range(SLOTS):
            s.submit(Request(i, [i] * 65536, 4096, ignore_eos=True))
        seen = 0
        while step := s.schedule():
            if not seen:
                self.assertEqual((len(s.pending), len(s.active), len(s.free)), (0, SLOTS, 0))
            for row in step.rows:
                emitted = len(row.ids) if step.prefill else step.width
                self.assertLessEqual(row.start + emitted, TABLE_WIDTH * PAGE)
            outputs = [[17] * (1 if step.prefill else step.width) for _ in step.rows]
            seen += sum(len(tokens) for _, tokens, _ in s.commit(step, outputs))
        self.assertEqual(seen, SLOTS * 4096)
        self.assertEqual(sorted(s.free), list(range(TABLE_WIDTH * SLOTS)))

    def test_progress_and_exclusive_ownership(self):
        rng = random.Random(38)
        for drafts in (0, 1, 6):
            s = Scheduler(52, 193, drafts, adaptive=drafts == 6)
            requests = [Request(i, [i] * rng.randint(1, 898), rng.randint(1, 31)) for i in range(150)]
            for r in requests:
                s.submit(r)
            cancelled = set()
            while (step := s.schedule()) is not None:
                used = [p for req in s.active.values() for p in req.pages]
                self.assertEqual(sorted(used + s.free), list(range(52)))
                self.assertEqual(sorted(list(s.active) + s.slots), list(range(1, SLOTS + 1)))
                outputs = []
                for row in step.rows:
                    r = s.active[row.slot]
                    self.assertEqual(row.start, len(r.prompt) + len(r.generated) - 1 if r.generated else r.done)
                    self.assertLessEqual(row.start + len(row.ids) + drafts, len(r.pages) * PAGE)
                    n = 1 if step.prefill else rng.randint(1, step.width)
                    outputs.append([r.id] * n)
                list(s.commit(step, outputs))
                if s.active and rng.random() < 0.15:
                    r = rng.choice(list(s.active.values()))
                    s.cancel(r.id)
                    cancelled.add(r.id)
            self.assertEqual(len(s.free), 52)
            for r in requests:
                if r.id not in cancelled:
                    self.assertEqual(r.generated, [r.id] * r.limit)


if __name__ == "__main__":
    unittest.main()
