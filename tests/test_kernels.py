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

    def test_prompt_kv_matches_dense_projection(self):
        x = torch.randn(24, 3584).bfloat16().to(self.device)
        gamma = torch.randn(256).bfloat16().to(self.device)
        trig = torch.randn(24, 64).bfloat16().to(self.device)
        slots = torch.randperm(384)[:24].to(self.device)
        cache = torch.randn(2, 3, 1, 16, 128, 16).bfloat16().to(self.device)
        reference = cache.clone()
        kernels.qkv(x, Full(gamma, gamma), trig, locations=slots, cache=reference)
        kernels.store_prompt_kv(x[:, -512:].contiguous(), gamma, trig, slots, *cache)
        self.assertTrue(torch.equal(cache.cpu(), reference.cpu()))

    def test_gdn_gate(self):
        for n in [1, 7, 65, 129]:
            proj = torch.randn(n, 4128).bfloat16()
            y = torch.randn(n, 12, 128).bfloat16()
            a, dt = torch.randn(12), torch.randn(12)
            w = SimpleNamespace(log_a=a.to(self.device), bias=dt.to(self.device))
            g, beta = kernels.gates(proj.to(self.device), w)
            self.check(g[0], -a.exp() * F.softplus(proj[:, 4108:4120].float() + dt))
            self.check(beta[0], proj[:, 4096:4108].float().sigmoid().bfloat16())
            by_head = kernels.gates(proj.to(self.device), w, headed=True)
            for actual, control in zip(by_head, (g, beta), strict=True):
                self.assertTrue(torch.equal(actual.cpu(), control.transpose(1, 2).cpu()))
            norm = torch.randn(128).bfloat16()
            o = kernels.norm_gate(y.to(self.device), proj.to(self.device), norm.to(self.device))
            expected = F.rms_norm(y.float(), (128,), norm.float(), eps=1.e-6)
            expected *= F.silu(proj[:, 2560:4096].reshape(n, 12, 128).float())
            self.check(o, expected.view(n, 1536).bfloat16())
            heads = y.to(self.device).transpose(0, 1).contiguous()[None]
            actual = kernels.norm_gate(heads, proj.to(self.device), norm.to(self.device), headed=True)
            self.assertTrue(torch.equal(o.cpu(), actual.cpu()))

    def test_replay_with_reordered_slots_and_rejected_tails(self):
        # The reference saves the actual state after each accepted prefix. The
        # device saves the first (certain) row and logs only tentative updates.
        saved = torch.randn(3, 12, 128, 128)
        state = saved.clone().to(self.device)
        log = torch.full((6, 12, 6, 264), torch.nan, device=self.device)
        past = torch.zeros(3, dtype=torch.int32)
        for width, slots, keep in [(7, [1, 2], [7, 2]), (4, [2, 1], [1, 4]), (7, [1], [3]), (4, [1, 2], [2, 3])]:
            # Keep the oracle in FP32 so BF16 rounding differences in the CPU
            # interpreter cannot hide a prefix or buffer-indexing error.
            qkv = torch.randn(len(slots), 20, width, 128)
            qkv[:, :8] = F.normalize(qkv[:, :8], dim=3)
            gates = torch.rand(len(slots), 2, width, 16)
            got = torch.empty(len(slots) * width, 12, 128, device=self.device)
            kernels._replay_verify[(2, 12, len(slots))](
                qkv.to(self.device), gates.to(self.device), state,
                torch.tensor(slots, dtype=torch.int32, device=self.device), log, past[slots].to(self.device),
                got, width, 6, 64)
            want = []
            for i, (slot, count) in enumerate(zip(slots, keep)):
                h = saved[slot]
                for j in range(width):
                    q, k, v = qkv[i, :, j].split([4, 4, 12])
                    q, k = q.repeat_interleave(3, 0), k.repeat_interleave(3, 0)
                    decay, beta = gates[i, :, j, :12]
                    h = h * decay[:, None, None]
                    u = (v - (h * k[:, None]).sum(2)) * beta[:, None]
                    h = h + u[:, :, None] * k[:, None]
                    want.append((h * q[:, None]).sum(2))
                    if j == 0:
                        torch.testing.assert_close(state[slot].cpu(), h, atol=1.e-4, rtol=.001)
                    if j + 1 == count:
                        saved[slot] = h
                past[slot] = count if past[slot] <= 0 else -count
            torch.testing.assert_close(got.cpu(), torch.stack(want), rtol=.0001, atol=1.e-5)


if __name__ == "__main__":
    unittest.main()
