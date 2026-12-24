"""A small OpenAI-compatible text endpoint. All scheduling decisions live on one event loop."""

import asyncio
import itertools
import json
import signal
import time

from aiohttp import web
from tokenizers.decoders import DecodeStream

from . import PAGE
from .runtime import Pool
from .scheduler import Request, Scheduler


class Service:
    def __init__(self, pool, tokenizer):
        self.pool, self.tokenizer = pool, tokenizer
        cfg = pool.config
        self.scheduler = Scheduler(cfg.pages, cfg.chunk, cfg.drafts, cfg.adaptive)
        self.queues = {}
        self.pending = asyncio.Queue()
        self.cancelled = set()
        self.sequence = itertools.count()
        self.steps = self.delivered = 0
        self.accepted = [0] * cfg.drafts
        self.proposed = [0] * cfg.drafts

    async def drive(self):
        scheduler = self.scheduler
        reload = False
        while True:
            if not scheduler.active and not scheduler.pending:
                if reload:
                    await asyncio.to_thread(self.pool.reload)
                    reload = False
                item = await self.pending.get()
                if item is None:
                    reload = True
                    continue
                if item.id in self.queues:
                    scheduler.submit(item)
            while not reload and not self.pending.empty():
                item = self.pending.get_nowait()
                if item is None:
                    reload = True
                    break
                if item.id in self.queues:
                    scheduler.submit(item)
            for rid in self.cancelled:
                scheduler.cancel(rid)
            self.cancelled.clear()
            step = scheduler.schedule()
            if step is None:
                continue
            outputs = await asyncio.to_thread(self.pool.step, step)
            if not step.prefill:
                first = {scheduler.active[row.slot].id for row in step.rows
                         if not scheduler.active[row.slot].generated}
                self.steps += len(step.rows)
                for pos in range(step.width - 1):
                    self.proposed[pos] += len(step.rows)
                for ids in outputs:
                    for pos in range(len(ids) - 1):
                        self.accepted[pos] += 1
            for rid, ids, reason in scheduler.commit(step, outputs):
                if not step.prefill:
                    self.delivered += len(ids) - (rid in first)
                if rid in self.queues:
                    self.queues[rid].put_nowait((ids, reason))

    def metrics(self, _):
        s = self.scheduler
        rows = [
            f'vllm:cache_config_info{{block_size="{PAGE}",num_gpu_blocks="{s.capacity}",enable_prefix_caching="False"}} 1',
            f"vllm:kv_cache_usage_perc {1 - len(s.free) / s.capacity}",
            f"vllm:num_requests_running {len(s.active)}",
            f"vllm:num_requests_waiting {len(s.pending) + self.pending.qsize()}",
            "vllm:num_preemptions_total 0",
            f"netinfer:decode_steps_total {self.steps}",
            f"netinfer:decode_delivered_total {self.delivered}",
        ]
        if s.drafts:
            rows.extend([f"vllm:spec_decode_num_drafts_total {self.steps}",
                         f"vllm:spec_decode_num_draft_tokens_total {sum(self.proposed)}",
                         f"vllm:spec_decode_num_accepted_tokens_total {sum(self.accepted)}"])
            rows.extend(f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} {count}'
                        for i, count in enumerate(self.accepted))
            rows.extend(f'netinfer:spec_decode_num_proposed_tokens_per_pos_total{{position="{i}"}} {count}'
                        for i, count in enumerate(self.proposed))
        return web.Response(text="\n".join(rows) + "\n")

    def parse(self, body, chat):
        if not isinstance(body, dict) or body.get("model", "netinfer") != "netinfer":
            raise ValueError("expected model=netinfer")
        if body.get("temperature", 0) != 0 or body.get("n", 1) != 1 or body.get("stop"):
            raise ValueError("only greedy single-output decoding without stop strings is supported")
        if any(type(body.get(key, False)) is not bool for key in ("stream", "return_token_ids", "ignore_eos")):
            raise ValueError("stream, return_token_ids and ignore_eos must be booleans")
        if not isinstance(body.get("stream_options", {}), dict):
            raise ValueError("expected stream_options to be an object")
        if chat:
            messages = body["messages"]
            if not isinstance(messages, list) or not messages or not all(
                isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
                for m in messages
            ):
                raise ValueError("messages must contain a role and text content")
            opts = body.get("chat_template_kwargs", {})
            if not isinstance(opts, dict) or type(opts.get("enable_thinking", False)) is not bool:
                raise ValueError("expected a boolean enable_thinking option")
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=opts.get("enable_thinking", False))
        else:
            text = body["prompt"]
        if isinstance(text, str):
            text = self.tokenizer.encode(text, add_special_tokens=False)
        if not isinstance(text, list):
            raise ValueError("expected a string or token IDs")
        return Request(next(self.sequence), text, body.get("max_tokens", 128), body.get("ignore_eos", False))

    async def completion(self, request):
        chat = request.path == "/v1/chat/completions"
        try:
            body = await request.json()
            r = self.parse(body, chat)
        except (KeyError, ValueError, TypeError) as err:
            return web.json_response({"error": {"message": str(err)}}, status=400)
        stream = body.get("stream", False)
        want_ids = body.get("return_token_ids", False)
        header = dict(id=f"netinfer-{r.id}", model="netinfer", created=int(time.time()),
                      object=("chat.completion.chunk" if stream else "chat.completion") if chat else "text_completion")

        async def send(choices, **extra):
            data = json.dumps(dict(header, choices=choices, **extra), ensure_ascii=False)
            await response.write(f"data: {data}\n\n".encode())

        if stream:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
            await response.prepare(request)
            decoder = DecodeStream(skip_special_tokens=True)
        q = self.queues[r.id] = asyncio.Queue()
        self.pending.put_nowait(r)
        reason, generated = None, []
        try:
            while reason is None:
                ids, reason = await q.get()
                generated.extend(ids)
                if stream:
                    text = "".join(decoder.step(self.tokenizer.backend_tokenizer, t) or "" for t in ids)
                    choice = dict(index=0, finish_reason=reason)
                    if want_ids:
                        choice["token_ids"] = ids
                        if not chat and len(generated) == len(ids):
                            choice["prompt_token_ids"] = r.prompt
                    if chat:
                        choice["delta"] = {"content": text}
                        if len(generated) == len(ids):
                            choice["delta"]["role"] = "assistant"
                    else:
                        choice["text"] = text
                    await send([choice])
        finally:
            del self.queues[r.id]
            if not reason:
                self.cancelled.add(r.id)

        usage = dict(prompt_tokens=len(r.prompt), completion_tokens=len(generated),
                     total_tokens=len(r.prompt) + len(generated))
        if stream:
            if (body.get("stream_options") or {}).get("include_usage"):
                await send([], usage=usage)
            await response.write(b"data: [DONE]\n\n")
            return response
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        choice = dict(index=0, finish_reason=reason)
        if want_ids:
            choice["token_ids"] = generated
            if not chat:
                choice["prompt_token_ids"] = r.prompt
        if chat:
            choice["message"] = {"role": "assistant", "content": text}
        else:
            choice["text"] = text
        return web.json_response(dict(header, choices=[choice], usage=usage))

    def app(self):
        app = web.Application()

        async def health(_):
            return web.json_response({"revision": self.pool.revision})

        async def metrics(request):
            return self.metrics(request)

        app.add_routes([web.get("/health", health), web.get("/metrics", metrics),
                        web.post("/v1/completions", self.completion),
                        web.post("/v1/chat/completions", self.completion)])
        return app


async def serve(config, host, port):
    from transformers import AutoTokenizer

    from .weights import check_model

    check_model(config.model)
    pool = Pool(config)
    try:
        pool.start()
        tokenizer = AutoTokenizer.from_pretrained(config.model, local_files_only=True)
        service = Service(pool, tokenizer)
        loop = asyncio.get_running_loop()
        done = loop.create_future()
        loop.add_signal_handler(signal.SIGHUP, service.pending.put_nowait, None)
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, lambda: done.done() or done.set_result(None))
        server = web.AppRunner(service.app(), handler_cancellation=True, access_log=None, shutdown_timeout=2.)
        await server.setup()
        await web.TCPSite(server, host, port).start()
        print(f"NetInfer ready at {host}:{port}, KV capacity={config.pages * PAGE}", flush=True)
        driver = asyncio.create_task(service.drive())
        await asyncio.wait([driver, done], return_when=asyncio.FIRST_COMPLETED)
        await server.cleanup()
        if driver.done():
            driver.result()
        else:
            driver.cancel()
    finally:
        pool.close()
