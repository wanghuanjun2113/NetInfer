"""One coordinator and four isolated rank processes. Changes only run between requests."""

import contextlib
import gc
import hashlib
import inspect
import linecache
import multiprocessing as mp
import pickle
import socket
import time
import traceback
from dataclasses import dataclass
from datetime import timedelta
from multiprocessing.connection import wait
from pathlib import Path
from types import ModuleType

from . import TP
from .scheduler import Row, Step


@dataclass(frozen=True)
class Config:
    model: Path
    pages: int = 8720
    chunk: int = 8192
    drafts: int = 1
    graphs: bool = True
    adaptive: bool = False


def sources():
    return tuple(Path(__file__).with_name(name + ".py").read_bytes() for name in ("kernels", "model"))


def stage(code):
    """Load a private source snapshot. An aborted edit must not mutate the active globals."""
    digest = hashlib.sha256(b"\x00".join(code)).hexdigest()
    modules = []
    for name, src in zip(("kernels", "model"), code, strict=True):
        filename = f"<netinfer.{name}.{digest}>"
        linecache.cache[filename] = (len(src), None, src.decode().splitlines(True), filename)
        mod = ModuleType("netinfer." + name)
        mod.__package__ = "netinfer"
        mod.__file__ = filename
        exec(compile(src, filename, "exec"), mod.__dict__)
        modules.append(mod)
    kernels, model = modules
    if model.ABI != 10 or kernels.ABI != 10 or not callable(model.forward):
        raise ValueError("incompatible model ABI")
    inspect.signature(model.forward).bind(None, None)
    model.kernels = kernels
    return digest, model.forward


def probe(run, adaptive=False):
    """Fixed probe on scratch requests, only while the service is drained."""
    first = [248045, 846, 198, 17, 10, 17, 28, 248046, 198, 248045, 74455, 198]
    tokens = run(Step(True, (Row(1, 0, first, (0,)),)))[0].tolist()
    accepted = 1
    while len(tokens) < 8:
        row = Row(1, len(first) + len(tokens) - 1, [tokens[-1]], accepted=accepted)
        width = 4 if adaptive and len(tokens) == 1 else 0
        more = [i for i in run(Step(False, (row,), width))[0].tolist() if i >= 0]
        if not more:
            raise RuntimeError("no verified output from probe")
        accepted = len(more)
        tokens.extend(more)
    return tokens[:8]


def worker(rank, port, config, channel):
    import torch
    import torch.distributed as dist
    import torch_npu

    try:
        torch.set_num_threads(1)
        torch.npu.set_device(rank)
        device = torch.npu.get_device_name(rank)
        if torch.npu.device_count() != TP or not device.endswith("910B4"):
            raise RuntimeError(f"expected four visible 910B4s, got {torch.npu.device_count()} x {device}")
        torch.npu.config.allow_internal_format = True
        dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                                world_size=TP, timeout=timedelta(seconds=180))
        from .graph import Runner
        from .native import LIBRARY, prefill_backend
        from .state import State
        from .weights import load

        with torch.inference_mode():
            start = time.monotonic()
            weights = load(config.model, rank, config.drafts, pair_gate=LIBRARY.is_file())
            torch.npu.synchronize()
            torch.npu.empty_cache()
            print(f"rank={rank} device={device} weights={time.monotonic()-start:.2f}s", flush=True)
            state = State(rank, weights, config.pages, config.drafts)
            state.prefill_mm = prefill_backend(weights)
            if rank == 0:
                print("prefill:", "CATLASS" if state.prefill_mm else "CANN", flush=True)
            # Run prefill transfers on a separate HOST-mode group, leaving the
            # default AIV group for small, latency-sensitive decode collectives.
            opts = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
            opts.hccl_config = {"hccl_op_expansion_mode": 1}
            state.prefill_group = dist.new_group(backend="hccl", pg_options=opts)
            state.transfer = torch.npu.Stream()
            channel.send(("ok", None))
            active = staged = None
            while True:
                command, payload = channel.recv()
                if command == "stop":
                    break
                if command == "step":
                    result = active(payload)
                    reply = result.tolist() if rank == 0 else None
                    del result
                elif command == "prepare":
                    torch.npu.synchronize()
                    try:
                        reply, staged = stage(payload)
                    except Exception:
                        staged = None
                        reply = traceback.format_exc(limit=4)
                elif command == "check":
                    # Only one graph pool fits next to the model and long-context cache.
                    # Keep the previous callable until all ranks vote to commit.
                    if active is not None:
                        active.graphs.clear()
                        active.prompt = None
                        gc.collect()
                        torch.npu.empty_cache()
                    staged = Runner(state, staged, config.graphs, config.adaptive)
                    reply = probe(staged, config.adaptive)
                elif command == "commit":
                    active, staged, reply = staged, None, None
                elif command == "abort":
                    rebuild = isinstance(staged, Runner) and active is not None
                    staged, reply = None, None
                    if rebuild and config.graphs:
                        torch.npu.synchronize()
                        gc.collect()
                        torch.npu.empty_cache()
                        active = Runner(state, active.forward, True, config.adaptive)
                else:
                    raise RuntimeError(command)
                channel.send(("ok", reply))
        dist.destroy_process_group()
    except BaseException:
        with contextlib.suppress(BrokenPipeError, OSError):
            channel.send(("error", traceback.format_exc()))
        raise
    finally:
        channel.close()


class Pool:
    def __init__(self, config):
        self.config = config
        self.workers = []
        self.channels = []
        self.reference = None
        self.revision = None

    def start(self):
        ctx = mp.get_context("spawn")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        for rank in range(TP):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(rank, port, self.config, child), daemon=True)
            proc.start()
            child.close()
            self.channels.append(parent)
            self.workers.append(proc)
        self._collect(480)
        if not self.reload():
            raise RuntimeError("initial forward check failed")

    def _collect(self, timeout):
        outstanding = set(self.channels)
        until = time.monotonic() + timeout
        output = {}
        while outstanding:
            ready = wait(outstanding, max(0., until - time.monotonic()))
            if not ready:
                raise TimeoutError("rank did not respond")
            for channel in ready:
                status, value = channel.recv()
                if status != "ok":
                    raise RuntimeError(value)
                output[channel] = value
                outstanding.remove(channel)
        return [output[c] for c in self.channels]

    def rpc(self, command, payload=None, timeout=180):
        message = pickle.dumps((command, payload), protocol=5)
        for channel in self.channels:
            channel.send_bytes(message)
        return self._collect(timeout)

    def reload(self):
        start = time.monotonic()
        code = sources()
        digest = hashlib.sha256(b"\x00".join(code)).hexdigest()
        if self.revision == digest:
            return True
        prepared = self.rpc("prepare", code)
        if not all(p == digest for p in prepared):
            self.rpc("abort")
            print("rejected source", next(p for p in prepared if p != digest), flush=True)
            return False
        probes = self.rpc("check", timeout=560)
        if any(p != probes[0] for p in probes) or (self.reference and probes[0] != self.reference):
            self.rpc("abort")
            print("rejected probe", probes, flush=True)
            return False
        self.rpc("commit")
        self.revision, self.reference = digest, probes[0]
        print(f"committed {digest[:12]} in {time.monotonic()-start:.2f}s probe={probes[0]}", flush=True)
        return True

    def step(self, step):
        results = self.rpc("step", step)[0]
        return [[token for token in row if token >= 0] for row in results]

    def close(self):
        for c in self.channels:
            try:
                c.send(("stop", None))
            except (BrokenPipeError, OSError):
                pass
            c.close()
        until = time.monotonic() + 10
        for p in self.workers:
            p.join(max(0., until - time.monotonic()))
            if p.is_alive():
                p.terminate()
                p.join(3)
            if p.is_alive():
                p.kill()
                p.join()
