"""NPU-only operator checks. No model weights or benchmark cases required."""

import os
import unittest
from types import SimpleNamespace

if os.environ.get("NETINFER_TEST_DEVICE") != "1":
    raise unittest.SkipTest("set NETINFER_TEST_DEVICE=1 on an idle 910B4")

import torch
import torch_npu as npu

from netinfer.graph import DecodeGraph
from netinfer.model import delta, full, linear
from netinfer.scheduler import Row, Step
from netinfer.state import Batch, State, decode_input
from netinfer.weights import Delta, Full, Matrix


class TestDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format = True
        print("device", torch.npu.get_device_name(0), torch.npu.device_count(), flush=True)
        torch.manual_seed(42)
        cls.s = State(0, SimpleNamespace(embedding=torch.zeros(1).npu()), pages=32, drafts=1)

    def test_linear(self):
        w = torch.randint(-120, 121, (5120, 4128), dtype=torch.int8)
        x = torch.randn((3, 5120)).bfloat16().npu()
        scale = torch.rand(4128).bfloat16() / 128
        y = linear(x, Matrix(npu.npu_format_cast(w.npu(), 29), scale.npu()))
        q, s = npu.npu_dynamic_quant(x)
        want = (q.cpu().float() @ w.float()) * s.cpu().view(-1, 1) * scale
        torch.testing.assert_close(y.cpu(), want.bfloat16(), atol=.02, rtol=.01)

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
            eager = run(s, Batch(s, step, decode_input(step, 2).npu())).cpu()
            torch.testing.assert_close(out, eager, atol=.001, rtol=.01)
            self.assertTrue(out.isfinite().all())

    def test_gdn(self):
        s = self.s
        w = Delta(torch.randn(4, 2560).bfloat16().npu(), torch.full((12,), -2.).npu(),
                  torch.zeros(12).npu(), torch.ones(128).bfloat16().npu())
        x = torch.randn(144, 4128).bfloat16().npu()

        def run(step, vals):
            s.admit(step)
            b = Batch(s, step, None if step.prefill else decode_input(step, 1).npu())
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
