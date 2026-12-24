import asyncio
import contextlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
from tokenizers import Tokenizer, models

from netinfer.runtime import Config, Pool, probe, stage
from netinfer.server import Service


class Stub:
    config = Config(Path("/unused"), chunk=128)
    revision = "initial"

    def __init__(self):
        self.evidence = []

    def step(self, step):
        self.evidence.append(self.revision)
        return [[1] if step.prefill else [2, 3] for row in step.rows]

    def reload(self):
        self.revision = "second"


class Tokens:
    backend_tokenizer = Tokenizer(models.WordLevel({"A": 1, "B": 2, "C": 3}))

    def encode(self, text, **_):
        return [1] * len(text)

    def decode(self, ids, **_):
        return self.backend_tokenizer.decode(ids)

    def apply_chat_template(self, messages, **_):
        return messages[-1]["content"]


class TestEndpoints(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.service = Service(Stub(), Tokens())
        self.client = TestClient(TestServer(self.service.app()))
        await self.client.start_server()
        self.driver = asyncio.create_task(self.service.drive())

    async def asyncTearDown(self):
        await self.client.close()
        self.driver.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.driver

    async def test_stream_ids(self):
        resp = await self.client.post("/v1/completions", json={
            "model": "netinfer", "prompt": [8, 9], "max_tokens": 4, "temperature": 0,
            "ignore_eos": True, "stream": True, "return_token_ids": True,
            "stream_options": {"include_usage": True},
        })
        self.assertEqual(resp.status, 200)
        payload = (await resp.text()).strip().split("\n\n")
        self.assertEqual(payload.pop(), "data: [DONE]")
        chunks = [json.loads(line[6:]) for line in payload]
        self.assertEqual(chunks.pop()["usage"], {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6})
        choices = [c["choices"][0] for c in chunks]
        self.assertEqual([ch["token_ids"] for ch in choices], [[1], [2, 3], [2]])
        self.assertEqual([ch.get("prompt_token_ids") for ch in choices], [[8, 9], None, None])
        self.assertEqual([ch["finish_reason"] for ch in choices], [None, None, "length"])
        self.assertEqual("".join(ch["text"] for ch in choices), Tokens().decode([1, 2, 3, 2]))

    async def test_chat_and_bad_requests(self):
        body = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 2}
        resp = await self.client.post("/v1/chat/completions", json=body)
        data = await resp.json()
        self.assertEqual(data["usage"]["prompt_tokens"], 5)
        self.assertEqual(data["choices"][0]["message"]["content"], Tokens().decode([1, 2]))
        for body in [{"prompt": [1], "temperature": 0.5}, {"model": "other"},
                     {"prompt": []}, {"prompt": [2], "max_tokens": 4097},
                     {"prompt": [1], "ignore_eos": "false"}, {"prompt": [1], "stream_options": []}]:
            resp = await self.client.post("/v1/completions", json=body)
            self.assertEqual(resp.status, 400)
        for messages in ([], [None], [{"role": "user", "content": [{"type": "image"}]}]):
            resp = await self.client.post("/v1/chat/completions", json={"messages": messages})
            self.assertEqual(resp.status, 400)
        self.assertFalse(self.service.queues)

    async def test_seed_batch_excludes_first_token_from_decode_counter(self):
        self.service.scheduler.chunk = 8192
        response = await self.client.post("/v1/completions", json={
            "prompt": [1] * 2049, "max_tokens": 3, "return_token_ids": True})
        self.assertEqual((await response.json())["choices"][0]["token_ids"], [2, 3, 2])
        self.assertEqual(self.service.delivered, 2)
        self.assertEqual(self.service.steps, 2)

    async def test_partial_final_group_metrics(self):
        # Verify two full draft groups. Clip the last group at the output budget.
        self.service.scheduler.drafts = 3
        self.service.accepted = [0, 0, 0]
        self.service.proposed = [0, 0, 0]
        groups = iter([[[1]], [[2, 3, 2]], [[3, 1, 2, 1]]])
        self.service.pool.step = lambda step: next(groups)
        response = await self.client.post("/v1/completions", json={"prompt": [1], "max_tokens": 5})
        self.assertEqual((await response.json())["usage"]["completion_tokens"], 5)
        metrics = await (await self.client.get("/metrics")).text()
        self.assertIn("netinfer:decode_steps_total 2\n", metrics)
        self.assertIn("netinfer:decode_delivered_total 4\n", metrics)
        self.assertIn("vllm:spec_decode_num_draft_tokens_total 6\n", metrics)
        self.assertIn("vllm:spec_decode_num_accepted_tokens_total 5\n", metrics)
        for pos, count in enumerate((2, 2, 1)):
            self.assertIn(f'spec_decode_num_accepted_tokens_per_pos_total{{position="{pos}"}} {count}\n', metrics)

    async def test_concurrent_and_release(self):
        async def generate(i):
            body = {"prompt": [1] * (123 + i), "max_tokens": 5 + i, "return_token_ids": True}
            response = await self.client.post("/v1/completions", json=body)
            data = await response.json()
            self.assertEqual(len(data["choices"][0]["token_ids"]), 5 + i)
            self.assertEqual(data["usage"]["total_tokens"], 128 + 2 * i)
        await asyncio.gather(*(generate(i) for i in range(16)))
        self.assertFalse(self.service.queues)
        self.assertFalse(self.service.scheduler.active)
        metrics = await (await self.client.get("/metrics")).text()
        self.assertIn("vllm:kv_cache_usage_perc 0.0", metrics)
        self.assertIn("vllm:spec_decode_num_accepted_tokens_total ", metrics)

    async def test_reload_drains(self):
        first = asyncio.create_task(self.client.post("/v1/completions", json={"prompt": [1], "max_tokens": 24}))
        for _ in range(100):
            await asyncio.sleep(.001)
            if self.service.pool.evidence:
                break
        self.service.pending.put_nowait(None)
        second = await self.client.post("/v1/completions", json={"prompt": [1], "max_tokens": 1})
        self.assertEqual((await first).status, 200)
        self.assertEqual(second.status, 200)
        self.assertEqual(self.service.pool.evidence, ["initial"] * 13 + ["second"])


class TestChanges(unittest.TestCase):
    def test_isolated(self):
        good = b"ABI=9\ndef forward(*args):return kernels.k\n"
        first, run = stage((b"ABI=9\nk=2", good))
        second, new = stage((b"ABI=9\nk=3", good))
        self.assertNotEqual(first, second)
        self.assertEqual((run(), new()), (2, 3))
        with self.assertRaises(ValueError):
            stage((b"ABI=9", b"ABI=7"))
        with self.assertRaises(ValueError):
            stage((b"ABI=7", good))
        with self.assertRaises(SyntaxError):
            stage((b"", b"foo("))
        with self.assertRaises(TypeError):
            stage((b"ABI=9", b"ABI=9\ndef forward():pass"))
        self.assertEqual(run(), 2)

    def test_probe_checks_fixed_output_not_fixed_steps(self):
        import torch

        for width in (1, 2, 4, 7):
            def run(step):
                if step.prefill:
                    return torch.tensor([[0]])
                seed = step.rows[0].ids[0]
                return torch.arange(seed + 1, seed + width + 1)[None, :]

            self.assertEqual(probe(run), list(range(8)))

    def test_probe_covers_both_adaptive_graphs(self):
        import torch

        calls = []

        def run(step):
            if step.prefill:
                return torch.tensor([[0]])
            n = step.width or 7
            calls.append((n, step.rows[0].accepted))
            return torch.arange(step.rows[0].ids[0]+1, step.rows[0].ids[0]+n+1)[None]

        self.assertEqual(probe(run, adaptive=True), list(range(8)))
        self.assertEqual(calls, [(4, 1), (7, 4)])

    def test_no_partial_commit(self):
        code = b"ABI=9\nk=1", b"ABI=9\ndef forward(s,b):return 1"
        digest, _ = stage(code)
        pool = Pool(Config(Path("/unused")))
        pool.reference = [7]
        pool.revision = "previous"
        for phase in ("prepare", "check"):
            with patch("netinfer.runtime.sources", return_value=code), patch.object(pool, "rpc") as rpc:
                replies = [[digest] * 4, [[7]] * 4, None]
                if phase == "prepare":
                    replies = [[digest] * 3 + ["invalid"], None]
                else:
                    replies[1][2] = [8]
                rpc.side_effect = replies
                self.assertFalse(pool.reload())
                self.assertEqual(rpc.call_args.args, ("abort",))
                self.assertEqual(pool.revision, "previous")
