"""Capture the decode step. FIA consumes host lengths, so refresh its tasks on every replay."""

import torch
import torch_npu as npu

from . import CONTEXT, PAGE, SLOTS
from .scheduler import Row, Step
from .state import Batch, State, decode_input


class DecodeGraph:
    def __init__(self, state: State, forward, size, pool, stream, update_stream, width=0, workspaces=None):
        self.size = size
        self.width = width or state.width
        self.tasks = []
        self.verified = None
        self.workspaces = workspaces if workspaces is not None else {}
        self.update_stream = update_stream
        sample = Step(False, tuple(Row(j + 1, 0, [42]) for j in range(size)), self.width)
        self.inputs = decode_input(sample).npu()
        self.graph = torch.npu.NPUGraph()
        self.signature = self.identity(state, forward)
        with torch.npu.stream(stream):
            forward(state, Batch(state, sample, self.inputs))
        with torch.npu.graph(self.graph, stream=stream, pool=pool):
            self.result = forward(state, Batch(state, sample, self.inputs, self))

        if self.verified is not None:
            self.fence = torch.npu.NPUGraph()
            with torch.npu.graph(self.fence, stream=self.update_stream, pool=pool):
                self.verified.wait(self.update_stream)
                self.verified.reset(self.update_stream)

    @staticmethod
    def identity(s, forward):
        return (forward, s.weights.embedding.data_ptr(), s.kv[0].data_ptr(), s.table.data_ptr(),
                s.ssm.data_ptr(), s.conv.data_ptr(), s.draft.data_ptr(), s.rope.data_ptr(),
                s.hidden.data_ptr(), s.side.data_ptr(), s.updates.data_ptr())

    def attention(self, args):
        q = args["query"]
        shape = self.size, q.shape[0]
        if shape not in self.workspaces:
            # All attention calls on this rank run serially. Query the size for
            # every distinct shape but never replace a captured buffer in place.
            requested = npu._npu_fused_infer_attention_score_get_max_workspace(**args)
            self.workspaces[shape] = next(
                (buf for buf in self.workspaces.values()
                 if buf.dtype == requested.dtype and buf.numel() >= requested.numel()), requested)
        out = torch.empty_like(q)
        args.update(workspace=self.workspaces[shape], out=[out, q.new_empty(1)])
        stream = torch.npu.current_stream()
        ready = torch.npu.ExternalEvent()
        ready.wait(stream)
        ready.reset(stream)
        torch.npu.graph_task_group_begin(stream)
        npu.npu_fused_infer_attention_score.out(**args)
        # The capture sample starts at zero, so the captured length is the step offset.
        self.tasks.append((torch.npu.graph_task_group_end(stream), ready, args, args["actual_seq_lengths_kv"][0]))
        return out

    def replay(self, state, forward, step):
        if self.identity(state, forward) != self.signature:
            raise RuntimeError("resident model changed after graph capture")
        self.inputs.copy_(decode_input(step, pinned=True), non_blocking=True)
        positions = [r.start for r in step.rows]
        lengths = {off: [pos + off for pos in positions] for off in range(1, self.width + 1)}
        # Rank 0 can return before the previous MTP tail completes. Do not
        # reuse its attention events until that tail has consumed them.
        self.update_stream.wait_stream(torch.npu.current_stream())
        self.graph.replay()
        with torch.npu.stream(self.update_stream):
            for handle, event, args, offset in self.tasks:
                args["actual_seq_lengths_kv"] = lengths[offset]
                torch.npu.graph_task_update_begin(self.update_stream, handle)
                npu.npu_fused_infer_attention_score.out(**args)
                torch.npu.graph_task_update_end(self.update_stream)
                event.record(self.update_stream)
            # Hand verified tokens to the scheduler while the last draft is
            # computed. The next graph and all KV writes stay on the main stream.
            if self.verified is not None:
                self.fence.replay()
                return self.result.cpu()
        return self.result


class PromptGraph:
    """One fixed span of a request. Both halves read the same live page table."""

    def __init__(self, state, forward, stream, pool, length=2048, offset=0):
        ids = [42] * length
        sample = Step(True, (Row(1, offset, ids, tuple(range((offset + length) // PAGE))),))
        torch.npu.synchronize()
        state.admit(sample)
        self.batch = b = Batch(state, sample)
        b.halves = []
        half = length // 2
        for start in (0, half):
            part = Batch(state, Step(True, (Row(1, offset + start, ids[:half]),)))
            part.ids = b.ids[start:start+half]
            part.locations = b.locations[start:start+half]
            part.slots, part.table, part.state_ids = b.slots, b.table, b.state_ids
            b.halves.append(part)
        self.graph = torch.npu.NPUGraph()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            forward(state, b)
        with torch.npu.graph(self.graph, stream=stream, pool=pool):
            self.result = forward(state, b)
        with torch.npu.stream(stream):
            self.graph.replay()

    def replay(self, batch):
        for field in ("ids", "slots", "state_ids", "table", "locations", "future"):
            getattr(self.batch, field).copy_(getattr(batch, field))
        self.graph.replay()
        return self.result


class Runner:
    def __init__(self, state, forward, graphs, adaptive=False):
        self.state, self.forward = state, forward
        self.graphs = {}
        self.prompt = {}
        if graphs:
            state.table[:, 0] = state.scratch
            stream, update = torch.npu.Stream(), torch.npu.Stream()
            pool = torch.npu.graph_pool_handle()
            workspaces = {}
            torch.npu.synchronize()
            for width in ((state.width, 4) if adaptive else (state.width,)):
                for size in range(SLOTS, 0, -1):
                    self.graphs[width, size] = DecodeGraph(state, forward, size, pool, stream, update, width,
                                                           workspaces)
            if state.prefill_group is not None:
                self.prompt[2048, 0] = PromptGraph(state, forward, stream, pool)
                for offset in range(0, CONTEXT, 8192):
                    self.prompt[8192, offset] = PromptGraph(state, forward, stream, pool, 8192, offset)
            torch.npu.synchronize()

    def __call__(self, step):
        s = self.state
        if step.prefill:
            s.admit(step)
            batch = Batch(s, step)
            if self.prompt and len(step.rows) == 1:
                graph = self.prompt.get((len(batch.ids), step.rows[0].start))
                if graph:
                    return graph.replay(batch)
            return self.forward(s, batch)
        if self.graphs:
            return self.graphs[step.width or s.width, len(step.rows)].replay(s, self.forward, step)
        inputs = decode_input(step).npu()
        return self.forward(s, Batch(s, step, inputs))
