"""Capture the decode step. FIA consumes host lengths, so refresh its tasks on every replay."""

import torch
import torch_npu as npu

from . import CONTEXT, PAGE, SLOTS
from .scheduler import Row, Step
from .state import Batch, State, decode_input, half_batches


def wait_graph(stream, event):
    """Make the rank-zero result visible without waiting for the following MTP work."""
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        event.wait(stream)
        event.reset(stream)
    return graph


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
            self.fence = wait_graph(self.update_stream, self.verified)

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
    """One uniform prefill shape. Both halves use the current call’s slots, page map and input."""

    def __init__(self, state, forward, stream, pool, length=2048, offset=0, count=1, padded=False,
                 update_stream=None):
        ids = [42] * length
        pages = (offset + length) // PAGE
        sample = Step(True, tuple(Row(j + 1, offset, ids, tuple(range(j * pages, (j + 1) * pages)))
                                  for j in range(count)))
        torch.npu.synchronize()
        state.admit(sample)
        self.batch = b = Batch(state, sample)
        self.length = count * length
        b.padded = padded
        self.scratch = state.scratch
        b.halves = half_batches(state, b)
        half = self.length // 2
        for index, part in enumerate(b.halves):
            start = index * half
            part.ids = b.ids[start:start + half]
            part.locations = b.locations[start:start + half]
            if count == 1:
                part.slots, part.table, part.state_ids = b.slots, b.table, b.state_ids
            else:
                part.route = slice(0, len(part.rows)) if not index else slice(-len(part.rows), None)
            if index and padded:
                part.tail = torch.arange(half - 3, half, device=b.ids.device)
        self.graph = torch.npu.NPUGraph()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            forward(state, b)
        self.verified = None
        b.capture = self
        with torch.npu.graph(self.graph, stream=stream, pool=pool):
            self.result = forward(state, b)
        b.capture = None
        if self.verified is not None:
            self.update_stream = update_stream if update_stream is not None else torch.npu.Stream()
            self.fence = wait_graph(self.update_stream, self.verified)
        with torch.npu.stream(stream):
            self.execute()

    def execute(self):
        if self.verified is None:
            self.graph.replay()
            return self.result
        self.update_stream.wait_stream(torch.npu.current_stream())
        self.graph.replay()
        with torch.npu.stream(self.update_stream):
            self.fence.replay()
            return self.result.cpu()

    def replay(self, batch):
        target = self.batch
        n = len(batch.ids)
        if n != self.length and not (target.padded and self.length - 1024 < n < self.length):
            raise ValueError("invalid prefill size for graph")
        for field in ("slots", "state_ids", "table", "future", "last"):
            getattr(target, field).copy_(getattr(batch, field))
        if len(batch.rows) > 1:
            for part in target.halves:
                for field in ("slots", "state_ids", "table"):
                    getattr(part, field).copy_(getattr(batch, field)[part.route])
        target.ids[:n].copy_(batch.ids)
        if target.padded:
            # Only three real convolution positions are handed to the next step.
            end = n - self.length // 2
            target.halves[-1].tail.copy_(torch.arange(end - 3, end, device=batch.ids.device))
        if n == self.length:
            target.locations.copy_(batch.locations)
        else:
            target.ids[n:].zero_()
            pages = (n + PAGE - 1) // PAGE
            limit = self.length // PAGE
            target.table[0, pages:limit].copy_(self.scratch[:limit - pages])
            blocks = target.table[0].index_select(0, target.pos // PAGE)
            target.locations.copy_(blocks * PAGE + target.pos % PAGE)
        return self.execute()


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
                def prompt(*args, **kwargs):
                    return PromptGraph(state, forward, stream, pool, *args, update_stream=update, **kwargs)

                for length in (2048, 4096, 8192):
                    for count in range(1, 8192 // length + 1):
                        self.prompt[length, 0, count] = prompt(length, count=count)
                # Count zero denotes a single cold row with a variable final segment.
                # Bound extra rows to 20% on short prompts. Both pipeline halves
                # must still be multiples of the native 128-row projection tile.
                for length in (2304, 2560, 3072, 3584, 4096, 4608, 5120, 6144, 7168, 8192):
                    self.prompt[length, 0, 0] = prompt(length, padded=True)
                for offset in range(8192, CONTEXT, 8192):
                    self.prompt[8192, offset, 1] = prompt(8192, offset)
            torch.npu.synchronize()

    def match_prompt(self, step):
        if not self.prompt:
            return None
        rows = step.rows
        length, start = len(rows[0].ids), rows[0].start
        if any(r.start != start or len(r.ids) != length for r in rows):
            return None
        graph = self.prompt.get((length, start, len(rows)))
        if graph is None and len(rows) == 1 and start == 0 and 2048 < length <= 8192:
            size = min(n for n, _, count in self.prompt if count == 0 and n >= length)
            return self.prompt[size, 0, 0]
        return graph

    def __call__(self, step):
        s = self.state
        if step.prefill:
            s.admit(step)
            batch = Batch(s, step)
            graph = self.match_prompt(step)
            if graph is not None:
                return graph.replay(batch)
            return self.forward(s, batch)
        if self.graphs:
            return self.graphs[step.width or s.width, len(step.rows)].replay(s, self.forward, step)
        inputs = decode_input(step).npu()
        return self.forward(s, Batch(s, step, inputs))
