"""Run in the pinned image with TRITON_INTERPRET=1 (CPU), or on one 910B4."""

import os
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import torch
import torch.nn.functional as F

if find_spec('torch_npu') is None:
    raise unittest.SkipTest('requires the pinned Ascend image')

from netinfer import kernels
from netinfer.weights import Full


class KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2718)
        cls.device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "npu"

    def check(self, got, expected):
        self.assertEqual(got.shape, expected.shape)
        torch.testing.assert_close(got.cpu().float(), expected.float(), rtol=0.01, atol=2e-5)

    def test_qkv_rope(self):
        for n in [1, 19]:
            x = torch.randn(n, 3584).bfloat16()
            w = Full(torch.randn(256).bfloat16(), torch.randn(256).bfloat16())
            angle = torch.rand(n, 32) * 10
            trig = torch.cat([torch.cos(angle), torch.sin(angle)], dim=1).bfloat16()
            q, k, v, g = kernels.qkv(x.to(self.device), Full(*(p.to(self.device) for p in w)), trig.to(self.device))
            raw, gate = x.view(n, 7, 512).chunk(2, -1)
            self.check(g, gate[:, :6])
            self.check(v, gate[:, 6:])
            for got, orig, gamma in [(q, raw[:, :6], w.q), (k, raw[:, 6:], w.k)]:
                y = F.rms_norm(orig.float(), (256,), gamma.float(), eps=1.e-6)
                u, d, tail = y.split([32, 32, 192], -1)
                cos, sin = trig[:, None, :].float().chunk(2, -1)
                want = torch.cat([u * cos - d * sin, d * cos + u * sin, tail], -1)
                self.check(got, want.bfloat16())

    def test_gdn_gate(self):
        for n in [1, 7, 65, 129]:
            proj = torch.randn(n, 4128).bfloat16()
            y = torch.randn(n, 12, 128).bfloat16()
            a, dt = torch.randn(12), torch.randn(12)
            w = SimpleNamespace(log_a=a.to(self.device), bias=dt.to(self.device))
            g, beta = kernels.gates(proj.to(self.device), w)
            self.check(g[0], -a.exp() * F.softplus(proj[:, 4108:4120].float() + dt))
            self.check(beta[0], proj[:, 4096:4108].float().sigmoid().bfloat16())
            norm = torch.randn(128).bfloat16()
            o = kernels.norm_gate(y.to(self.device), proj.to(self.device), norm.to(self.device))
            expected = F.rms_norm(y.float(), (128,), norm.float(), eps=1.e-6)
            expected *= F.silu(proj[:, 2560:4096].reshape(n, 12, 128).float())
            self.check(o, expected.view(n, 1536).bfloat16())


if __name__ == "__main__":
    unittest.main()
