"""NPU-only operator checks. No model weights or benchmark cases required."""

import os
import unittest
from types import SimpleNamespace

if os.environ.get("NETINFER_TEST_DEVICE") != "1":
    raise unittest.SkipTest("set NETINFER_TEST_DEVICE=1 on an idle 910B4")

import torch
import torch_npu as npu

from netinfer.graph import DecodeGraph, PromptGraph, Runner
from netinfer.kernels import apply_gate, norm_gate, prepare_gdn, qkv, rescale, swiglu
from netinfer.model import delta, full, linear
from netinfer.scheduler import Row, Step
from netinfer.state import Batch, State, decode_input, half_batches
from netinfer.weights import Delta, Full, Matrix, pair_channels


class TestDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format = True
        print("device", torch.npu.get_device_name(0), torch.npu.device_count(), flush=True)
        torch.manual_seed(42)
        cls.s = State(0, SimpleNamespace(embedding=torch.zeros(1).npu()), pages=32, drafts=1)
        cls.s.table[:, 0] = cls.s.scratch

    def test_linear(self):
        w = torch.randint(-120, 121, (5120, 4128), dtype=torch.int8)
        x = torch.randn((3, 5120)).bfloat16().npu()
        scale = torch.rand(4128).bfloat16() / 128
        y = linear(x, Matrix(npu.npu_format_cast(w.npu(), 29), scale.npu()))
        q, s = npu.npu_dynamic_quant(x)
        want = (q.cpu().float() @ w.float()) * s.cpu().view(-1, 1) * scale
        torch.testing.assert_close(y.cpu(), want.bfloat16(), atol=.02, rtol=.01)

    def test_norm_quant(self):
        for tokens in (1, 16, 2048):
            x = torch.randn(tokens, 5120).bfloat16().npu()
            residual = torch.randn_like(x)
            gamma = torch.randn(5120).bfloat16().npu()
            ref, _, summed = npu.npu_add_rms_norm(x, residual, gamma)
            q0, scale0 = npu.npu_dynamic_quant(ref)
            q, _, out, scale, _ = npu.npu_add_rms_norm_dynamic_quant(
                x, residual, gamma, output_mask=[True, False])
            self.assertTrue(torch.equal(out.cpu(), summed.cpu()))
            self.check_quant("norm", q, scale, q0, scale0)

    def test_swiglu_quant(self):
        for tokens in (1, 16, 2048):
            x = torch.randn(tokens, 8704).bfloat16().npu()
            q0, scale0 = npu.npu_dynamic_quant(npu.npu_swiglu(x))
            q, scale = swiglu(x)
            self.check_quant("swiglu", q, scale, q0, scale0)
            q, scale = npu.npu_dequant_swiglu_quant(x, activate_left=True, quant_mode=1)
            self.check_quant("dequant_swiglu", q, scale, q0, scale0)

    def test_small_int32_epilogue(self):
        for n in (1, 4, 7, 16, 24, 64, 112, 128):
            a = torch.rand(n, device="npu") / 64
            for width in (5120, 8704):
                w = torch.rand(width, device="npu").bfloat16() / 128
                acc = torch.randint(-200000, 200000, (n, width), device="npu", dtype=torch.int32)
                expected = (acc.float() * (w.float() * a[:, None])).bfloat16()
                if width == 5120:
                    self.assertTrue(torch.equal(rescale(acc, w, a).cpu(), expected.cpu()))
                else:
                    q, s = swiglu(acc, w, a)
                    q0, s0 = swiglu(expected)
                    self.assertTrue(torch.equal(q.cpu(), q0.cpu()))
                    self.assertTrue(torch.equal(s.cpu(), s0.cpu()))

    def test_attention_epilogue(self):
        def inputs(n, columns):
            a = torch.rand(n, device="npu") / 64
            w = torch.rand(columns, device="npu").bfloat16() / 256
            acc = torch.randint(-200000, 200000, (n, columns), device="npu", dtype=torch.int32)
            return acc, w, a, (acc.float() * (w.float() * a[:, None])).bfloat16()

        def bf(*dims):
            return torch.randn(*dims, device="npu", dtype=torch.bfloat16)

        full = Full(bf(256), bf(256))
        for n in (1, 7, 64, 128):
            acc, w, a, ref = inputs(n, 3584)
            trig = bf(n, 64)
            for raw, fused in zip(qkv(ref, full, trig), qkv(acc, full, trig, w, a), strict=True):
                self.assertTrue(torch.equal(raw.cpu(), fused.cpu()))

        gdn = Delta(bf(4, 2560), torch.full((12,), -2., device="npu"), torch.zeros(12, device="npu"), bf(128))
        slots = torch.tensor([2, 1], device="npu", dtype=torch.int32)
        for width in (4, 7):
            acc, w, a, ref = inputs(2 * width, 4128)
            conv = bf(3, 9, 2560)
            other = conv.clone()
            x, gate = prepare_gdn(ref, gdn, conv, slots, slots, width)
            y, fused = prepare_gdn(acc, gdn, other, slots, slots, width, w, a)
            self.assertTrue(torch.equal(conv.cpu(), other.cpu()))
            self.assertTrue(torch.equal(x.cpu(), y.cpu()))
            self.assertTrue(torch.equal(gate[..., :12].cpu(), fused[..., :12].cpu()))
            z = bf(2 * width, 12, 128)
            self.assertTrue(torch.equal(norm_gate(z, ref, gdn.norm).cpu(), norm_gate(z, acc, gdn.norm, w, a).cpu()))

    def test_paired_gate_decode_layout(self):
        for n in (1, 4, 7, 16, 28, 64, 112, 128):
            acc = torch.randint(-250000, 250000, (n, 8704), dtype=torch.int32)
            sw = (torch.rand(8704) / 128).bfloat16()
            sa = torch.rand(n, device="npu") / 64
            raw = pair_channels(*acc.T.chunk(2)).T.contiguous().npu()
            paired = pair_channels(*sw.chunk(2)).npu()
            q, scale = swiglu(raw, paired, sa, paired=True)
            expected, ref = swiglu(acc.npu(), sw.npu(), sa)
            self.assertTrue(torch.equal(q.cpu(), expected.cpu()))
            self.assertTrue(torch.equal(scale.cpu(), ref.cpu()))

    def check_quant(self, op, q, scale, q0, scale0):
        a, b = q.cpu().float() * scale.cpu()[:, None], q0.cpu().float() * scale0.cpu()[:, None]
        cos = torch.cosine_similarity(a, b).min().item()
        print(op, q.shape, "minimum cosine", cos, "int8 mismatch", (q != q0).float().mean().item(), flush=True)
        self.assertGreater(cos, .999)

    def test_attention(self):
        s = self.s
        w = Full(torch.ones(256).bfloat16().npu(), torch.ones(256).bfloat16().npu())
        x = torch.randn(260, 3584).bfloat16().npu()

        def run(state, b):
            y = full(x.index_select(0, b.pos), w, state, b, 0)
            return y if b.prefill else y.view(len(b.slots), -1, 1536)

        stream, update = torch.npu.Stream(), torch.npu.Stream()
        graph = DecodeGraph(s, run, 2, torch.npu.graph_pool_handle(), stream, update)
        pre = Step(True, (Row(2, 0, [1] * 127, (4, 7, 9)), Row(3, 0, [2] * 129, (6, 2, 3))))
        s.admit(pre)
        run(s, Batch(s, pre))
        for pos in (127, 129, 131):
            step = Step(False, (Row(2, pos, [5]), Row(3, pos + 2, [7])))
            out = graph.replay(s, run, step).cpu()
            eager = run(s, Batch(s, step, decode_input(step).npu())).cpu()
            torch.testing.assert_close(out, eager, atol=.001, rtol=.01)
            self.assertTrue(out.isfinite().all())

    def test_direct_kv_and_gate(self):
        x = torch.randn(43, 3584).bfloat16().npu()
        w = Full(torch.ones(256).bfloat16().npu(), torch.ones(256).bfloat16().npu())
        trig = torch.randn(43, 64).bfloat16().npu()
        addresses = torch.randperm(128*3)[:len(x)].npu()
        expected = torch.randn(2, 3, 128, 1, 256).bfloat16().npu()

        def pages(t):
            return t.view(2, 3, 128, 16, 16).transpose(2, 3).contiguous().unsqueeze(2)

        initial = pages(expected)
        q, k, v, g = qkv(x, w, trig)
        npu.npu_scatter_pa_kv_cache(k, v, expected[0], expected[1], addresses, cache_mode="Norm")
        for dense in (True, False):
            target = initial.clone()
            actual, keys, values, gate = qkv(x, w, trig, locations=addresses, cache=target, dense=dense)
            self.assertTrue(torch.equal(pages(expected).cpu(), target.cpu()))
            self.assertTrue(torch.equal(q.cpu(), actual.cpu()))
            self.assertTrue(torch.equal(g.cpu(), gate.cpu()))
            for returned, ref in zip((keys, values), (k, v) if dense else target, strict=True):
                self.assertTrue(torch.equal(returned.cpu(), ref.cpu()))
        self.assertTrue(torch.equal((q * g.sigmoid()).flatten(1).cpu(), apply_gate(actual, gate).cpu()))

    def test_gdn(self):
        s = self.s
        w = Delta(torch.randn(4, 2560).bfloat16().npu(), torch.full((12,), -2.).npu(),
                  torch.zeros(12).npu(), torch.ones(128).bfloat16().npu())
        x = torch.randn(144, 4128).bfloat16().npu()

        def run(step, vals):
            s.admit(step)
            b = Batch(s, step, None if step.prefill else decode_input(step).npu())
            return delta(vals, w, s, b, 0).cpu().float()

        pre = run(Step(True, (Row(1, 0, [1] * 127, (0, 1)),)), x[:127])
        first = run(Step(False, (Row(1, 127, [3]),)), x[127:129])
        second = run(Step(False, (Row(1, 128, [5], accepted=1),)), x[128:130])
        third = run(Step(False, (Row(1, 130, [6], accepted=2),)), x[130:132])
        ref = run(Step(True, (Row(2, 0, [2] * 132, (2, 3)),)), x[:132])
        joined = torch.cat([pre, first[:1], second, third])
        cos = torch.cosine_similarity(joined, ref)
        print("prefill vs recurrent min cosine", cos.min().item(), flush=True)
        self.assertGreater(cos.min().item(), .98)
        torch.testing.assert_close(first[1], second[0], atol=.001, rtol=.01)

    def test_rejected_history(self):
        w = Delta(torch.randn(4, 2560).bfloat16().npu(), torch.full((12,), -2.).npu(),
                  torch.zeros(12).npu(), torch.ones(128).bfloat16().npu())
        for width in (4, 7):
            s = State(0, None, pages=32, drafts=width - 1)
            x = torch.randn(160, 4128).bfloat16().npu()
            initial = Step(True, (Row(1, 0, [1] * 160, (0, 1)),))
            s.admit(initial)
            ref = delta(x, w, s, Batch(s, initial), 0).cpu().float()
            scores = []
            for accepted in range(1, width + 1):
                pre = Step(True, (Row(2, 0, [0] * 125, (2, 3)),))
                s.admit(pre)
                delta(x[:125], w, s, Batch(s, pre), 0)
                # Poison the rejected suffix, including the state on the other side of page 0.
                proposed = x[125:125 + width].clone()
                proposed[accepted:].mul_(-10.)
                step = Step(False, (Row(2, 125, [11]),))
                delta(proposed, w, s, Batch(s, step, decode_input(step).npu()), 0)
                start = 125 + accepted
                step = Step(False, (Row(2, start, [33], accepted=accepted),))
                out = delta(x[start:start + width], w, s, Batch(s, step, decode_input(step).npu()), 0)
                scores.append(torch.cosine_similarity(out.cpu().float(), ref[start:start + width]).min().item())
            print("verify width", width, "cosines", scores, flush=True)
            self.assertGreater(min(scores), .98)
            del s

    def test_cold_slot_reuse_in_mixed_prefill(self):
        s = self.s
        w = Delta(torch.randn(4, 2560).bfloat16().npu(), torch.full((12,), -2.).npu(),
                  torch.zeros(12).npu(), torch.ones(128).bfloat16().npu())
        x = torch.randn(192, 4128).bfloat16().npu()

        def run(segments, values):
            step = Step(True, segments)
            s.admit(step)
            return delta(values, w, s, Batch(s, step), 0).cpu()

        expected = run((Row(1, 0, [0] * 128, (1,)),), x[:128])
        run((Row(2, 0, [0] * 64, (2,)),), x[128:])
        s.ssm[0, 1].fill_(float("nan"))
        actual = run((Row(2, 64, [0] * 64), Row(1, 0, [0] * 128, (1,))),
                     torch.cat([x[128:], x[:128]]))
        torch.testing.assert_close(actual[64:], expected, atol=.001, rtol=.01)
        self.assertEqual(s.zero_state.count_nonzero().item(), 0)

    def test_projected_prefix_survives_rejections_and_batch_changes(self):
        w = Delta(torch.randn(4, 2560).bfloat16().npu(), torch.full((12,), -2.).npu(),
                  torch.zeros(12).npu(), torch.ones(128).bfloat16().npu())
        s = State(0, None, pages=32, drafts=6)
        # Use slots 9..16 as serial references with different rejected suffixes.
        pos, prev = [0] * 9, [1] * 9
        for width, slots in [(7, range(1, 9)), (4, [7, 2]), (4, range(8, 0, -1)),
                             (7, [4, 1, 3, 6]), (4, [1, 6, 7]), (7, range(1, 9))]:
            rows = tuple(Row(i, pos[i], [0], accepted=prev[i]) for i in slots)
            step = Step(False, rows, width)
            x = torch.randn(len(slots) * width, 4128).bfloat16().npu()
            b = Batch(s, step, decode_input(step).npu())
            actual = delta(x, w, s, b, 0).cpu().float().view(len(slots), width, -1)
            for j, row in enumerate(rows):
                i = row.slot
                count = (i + pos[i]) % width + 1
                one = Step(False, (row._replace(slot=i + 8),), width)
                values = x[j * width:(j + 1) * width].clone()
                values[count:].mul_(-5.)
                ref = delta(values, w, s, Batch(s, one, decode_input(one).npu()), 0).cpu().float()
                cos = torch.cosine_similarity(actual[j, :count], ref[:count])
                self.assertGreater(cos.min().item(), .9999)
                pos[i] += count
                prev[i] = count

    def test_changing_verify_width(self):
        w = Delta(torch.randn(4, 2560).bfloat16().npu(), torch.full((12,), -2.).npu(),
                  torch.zeros(12).npu(), torch.ones(128).bfloat16().npu())
        s = State(0, None, pages=32, drafts=6)
        x = torch.randn(192, 4128).bfloat16().npu()

        def prefill(slot, n):
            step = Step(True, (Row(slot, 0, [0] * n, (2 * slot, 2 * slot + 1)),))
            s.admit(step)
            return delta(x[:n], w, s, Batch(s, step), 0)

        ref = prefill(1, len(x)).cpu().float()
        start, accepted = 118, 1
        prefill(2, start)
        for width, count in [(4, 2), (7, 7), (4, 4), (7, 4), (4, 3), (7, 1), (4, 4), (7, 5)]:
            step = Step(False, (Row(2, start, [0], accepted=accepted),), width)
            values = x[start:start + width].clone()
            values[count:].mul_(-10.)
            y = delta(values, w, s, Batch(s, step, decode_input(step).npu()), 0)
            cos = torch.cosine_similarity(y[:count].cpu().float(), ref[start:start + count])
            self.assertGreater(cos.min().item(), .98)
            start += count
            accepted = count

    def test_prefill_continuation_matches_mixed_rows(self):
        s = self.s
        w = Delta(torch.randn(4, 2560).bfloat16().npu(), torch.full((12,), -2.).npu(),
                  torch.zeros(12).npu(), torch.ones(128).bfloat16().npu())
        x = torch.randn(320, 4128).bfloat16().npu()

        def run(rows, values):
            step = Step(True, rows)
            s.admit(step)
            return delta(values, w, s, Batch(s, step), 0).cpu()

        whole = run((Row(1, 0, [2] * 256, (7, 1)), Row(2, 0, [2] * 64, (2,))), x)
        s.conv[0, 3].fill_(torch.nan)
        a = run((Row(3, 0, [2] * 128, (9, 10)),), x[:128])
        b = run((Row(3, 128, [2] * 128),), x[128:256])
        torch.testing.assert_close(torch.cat([a, b]), whole[:256], rtol=.01, atol=.001)
        torch.testing.assert_close(s.ssm[0, 3].cpu(), s.ssm[0, 1].cpu(), rtol=.001, atol=.0001)
        self.assertTrue(torch.equal(s.conv[0, 3, :3].cpu(), s.conv[0, 1, :3].cpu()))

    def test_prompt_handoff_and_immediate_reuse(self):
        s = self.s

        def run(state, b):
            first = b.ids.index_select(0, b.last) + 3
            if b.capture is not None:
                b.capture.verified = torch.npu.ExternalEvent()
                b.capture.verified.record()
            state.draft.index_copy_(0, b.state_ids, (first-1)[:, None])
            return first

        stream, update = torch.npu.Stream(), torch.npu.Stream()
        graph = PromptGraph(s, run, stream, torch.npu.graph_pool_handle(), update_stream=update)
        rows = {}
        for t in range(20):
            slot = 1 + (t*3) % 7
            step = Step(True, (Row(slot, 0, [t]*2048, tuple(range(16))),))
            s.admit(step)
            visible = graph.replay(Batch(s, step))
            self.assertEqual(visible.device.type, "cpu")
            self.assertEqual(visible.item(), t+3)
            rows[slot] = t+2
        for slot, token in rows.items():
            self.assertEqual(s.draft[slot].item(), token)

    def test_prompt_graph_selection_and_padding(self):
        s = self.s

        def run(state, b):
            return torch.cat((b.last, b.halves[1].tail, b.locations))

        graph = PromptGraph(s, run, torch.npu.Stream(), torch.npu.graph_pool_handle(), 3072, padded=True)
        runner = Runner(s, None, False)
        runner.prompt = {(3072, 0, 0): graph}
        for n in (2049, 3008, 3072, 2951):
            pages = tuple(torch.randperm(32)[:(n + 127) // 128].tolist())
            step = Step(True, (Row(8, 0, [1] * n, pages),))
            self.assertIs(runner.match_prompt(step), graph)
            out = runner(step).cpu()
            self.assertEqual(out[:4].tolist(), [n - 1, n - 1539, n - 1538, n - 1537])
            self.assertTrue(torch.equal(out[4:4+n], Batch(s, step).locations.cpu()))
            self.assertTrue((out[4+len(pages)*128:] >= 32*128).all())
            self.assertEqual(len(set(out[4:].tolist())), 3072)
        for n in (2048, 3073):
            step = Step(True, (Row(8, 0, [1] * n),))
            with self.assertRaises(ValueError):
                graph.replay(Batch(s, step))
        self.assertIsNone(runner.match_prompt(Step(True, (Row(8, 1024, [1] * 3008),))))

    def test_short_padded_graph_uses_smallest_available_size(self):
        runner = Runner(self.s, None, False)
        for n in (3072, 2560, 2304):
            runner.prompt[n, 0, 0] = n
        for n, selected in [(2049, 2304), (2304, 2304), (2305, 2560), (2561, 3072), (3072, 3072)]:
            row = Row(3, 0, [1] * n)
            self.assertEqual(runner.match_prompt(Step(True, (row,))), selected)
            self.assertIsNone(runner.match_prompt(Step(True, (row, row._replace(slot=4)))))

    def test_three_row_graph_changes_slot_order_on_both_sides_of_cut(self):
        s = self.s

        def run(state, b):
            parts = b.halves or half_batches(state, b)
            return torch.cat([torch.cat([p.slots, p.table[:, 0], p.locations.int()]) for p in parts])

        graph = PromptGraph(s, run, torch.npu.Stream(), torch.npu.graph_pool_handle(), 1024, count=3)
        for slots in ((11, 6, 2), (2, 11, 6), (16, 3, 5)):
            pages = torch.randperm(32)[:24].view(3, 8).tolist()
            rows = tuple(Row(j, 0, [j] * 1024, tuple(p)) for j, p in zip(slots, pages, strict=True))
            step = Step(True, rows)
            s.admit(step)
            b = Batch(s, step)
            self.assertTrue(torch.equal(run(s, b).cpu(), graph.replay(b).cpu()))

    def test_prompt_graph_refreshes_slot_and_page_map(self):
        s = self.s
        w = Delta(torch.randn(4, 2560).bfloat16().npu(), torch.full((12,), -2.).npu(),
                  torch.zeros(12).npu(), torch.ones(128).bfloat16().npu())
        values = torch.randn(64, 4128).bfloat16().npu()

        def run(state, b):
            pieces = b.halves or half_batches(state, b)
            hidden = [delta(values.index_select(0, part.ids.long()), w, state, part, 0) for part in pieces]
            fields = [b.future, *(part.slots for part in pieces), *(part.table[:, 0] for part in pieces),
                      *(part.locations.int() for part in pieces)]
            return torch.cat(hidden), torch.cat(fields)

        graph = PromptGraph(s, run, torch.npu.Stream(), torch.npu.graph_pool_handle())
        for slot in (2, 1, 9, 2):
            ids = torch.randint(0, 64, (2048,)).tolist()
            pages = tuple(torch.randperm(32)[:16].tolist())
            step = Step(True, (Row(slot, 0, ids, pages, next_id=slot+2),))
            s.admit(step)
            b = Batch(s, step)
            expected, fields = run(s, b)
            end = s.ssm[0, slot].cpu()
            s.ssm[0, slot].fill_(torch.nan)
            y, observed = graph.replay(b)
            self.assertTrue(torch.equal(fields.cpu(), observed.cpu()))
            torch.testing.assert_close(expected.cpu(), y.cpu())
            torch.testing.assert_close(end, s.ssm[0, slot].cpu())

        graph = PromptGraph(s, run, torch.npu.Stream(), torch.npu.graph_pool_handle(), 2048, 2048)
        for slot in (3, 2):
            ids = torch.randint(0, 64, (2048,)).tolist()
            step = Step(True, (Row(slot, 2048, ids, tuple(torch.randperm(32).tolist())),))
            s.admit(step)
            b = Batch(s, step)
            state, conv = s.ssm[0, slot], s.conv[0, slot]
            start, history = torch.randn_like(state), torch.randn_like(conv)
            state.copy_(start)
            conv.copy_(history)
            expected, fields = run(s, b)
            end, tail = state.cpu(), conv.cpu()
            state.copy_(start)
            conv.copy_(history)
            y, observed = graph.replay(b)
            self.assertTrue(torch.equal(fields.cpu(), observed.cpu()))
            torch.testing.assert_close(expected.cpu(), y.cpu())
            torch.testing.assert_close(end, state.cpu())
            torch.testing.assert_close(tail, conv.cpu())
