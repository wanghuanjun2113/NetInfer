"""Exercise the actual MTP, GDN and FIA path with small random weights on a single device.

Only peer collectives are replaced. TP4 logits and real quality need the separate
four-rank test with the checkpoint.
"""

import os
import unittest

if os.environ.get("NETINFER_TEST_DEVICE") != "1":
    raise unittest.SkipTest("set NETINFER_TEST_DEVICE=1 on an idle 910B4")

from unittest.mock import patch

import torch
import torch_npu

from netinfer import model
from netinfer.graph import Runner
from netinfer.scheduler import Row, Step
from netinfer.state import Batch, State, decode_input
from netinfer.weights import Delta, Draft, Full, Layer, Matrix, Weights


def random_weights():
    def fp(*shape):
        return torch.randn(*shape).bfloat16().npu()

    def matrix(k, n):
        x = torch.randint(-50, 50, (k, n), dtype=torch.int8).npu()
        return Matrix(torch_npu.npu_format_cast(x, 29), torch.full((n,), .0003).bfloat16().npu())

    def layer(full):
        attn = Full(fp(256), fp(256)) if full else Delta(fp(4, 2560), torch.zeros(12).npu(),
                                                          torch.zeros(12).npu(), fp(128))
        return Layer(fp(5120), fp(5120), matrix(5120, 3584 if full else 4128), attn,
                     matrix(1536, 5120), matrix(5120, 8704), matrix(4352, 5120))

    draft = Draft(fp(5120), fp(5120), matrix(10240, 1280), layer(True), fp(5120), matrix(5120, 2048))
    return Weights(fp(2048, 5120), (layer(False), layer(True)), fp(5120), fp(2048, 5120), draft)


class TestDecode(unittest.TestCase):
    @torch.inference_mode()
    def test_step(self):
        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format = True
        torch.manual_seed(3008)
        s = State(0, random_weights(), pages=32, drafts=6)
        s.transfer = torch.npu.Stream()
        s.table[:, 0] = s.scratch
        pre = Step(True, (Row(1, 0, [1] * 125, (0, 1)), Row(2, 0, [55] * 132, (7, 5))))
        with patch.object(model, "reduce", lambda x: x), \
                patch.object(model, "gather", lambda x: torch.stack([x] * 4)), \
                patch.object(model, "SHARD", 2048):
            runner = Runner(s, model.forward, True, adaptive=True)
            buffers = runner.graphs[4, 1].workspaces
            self.assertEqual(len({w.data_ptr() for w in buffers.values()}), 1)

            def tokens(captured):
                s.admit(pre)
                out = model.forward(s, Batch(s, pre)).tolist()
                pos = [125, 132]
                sequence = [list(t) for t in out]
                for n, width in ((2, 4), (1, 7), (2, 7), (2, 4), (1, 4), (2, 7), (2, 7), (2, 7)):
                    selected = tuple(Row(i + 1, pos[i], [out[i][-1]], accepted=len(out[i])) for i in range(n))
                    step = Step(False, selected, width)
                    if captured:
                        y = runner(step)
                        self.assertEqual(y.device.type, "cpu")
                    else:
                        y = model.forward(s, Batch(s, step, decode_input(step).npu()))
                    out[:n] = [[t for t in row if t >= 0] for row in y.tolist()]
                    for i in range(n):
                        pos[i] += len(out[i])
                        sequence[i].extend(out[i])
                return sequence

            stream, s.transfer = s.transfer, None
            baseline = tokens(False)
            s.transfer = stream
            self.assertEqual(tokens(True), baseline)
            print("eager and graph agree", baseline, flush=True)
