"""Single owner for request progress, physical KV pages and recurrent slots."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NamedTuple

from . import CONTEXT, EOS, MAX_NEW, PAGE, SLOTS, VOCAB


@dataclass(slots=True)
class Request:
    id: int
    prompt: list[int]
    limit: int
    ignore_eos: bool = False
    generated: list[int] = field(default_factory=list)
    done: int = 0         # Committed input positions, excluding the last emitted token.
    slot: int = 0
    pages: tuple[int, ...] = ()
    accepted: int = 1
    third_hit: float = 0.5

    def __post_init__(self):
        if not 1 <= len(self.prompt) <= CONTEXT:
            raise ValueError(f"prompt must contain 1..{CONTEXT} tokens")
        if type(self.limit) is not int or not 1 <= self.limit <= MAX_NEW:
            raise ValueError(f"max_tokens must be in 1..{MAX_NEW}")
        if any(type(t) is not int or not 0 <= t < VOCAB for t in self.prompt):
            raise ValueError("invalid token ID")


class Row(NamedTuple):
    slot: int
    start: int
    ids: list[int]
    pages: tuple[int, ...] = ()  # Only sent once, at admission.
    next_id: int | None = None   # First token of the next prefill chunk.
    accepted: int = 1


class Step(NamedTuple):
    prefill: bool
    rows: tuple[Row, ...]
    width: int = 0   # Seed + proposals. Zero selects the fixed capacity for probes.


class Scheduler:
    def __init__(self, pages: int, chunk: int, drafts: int, adaptive=False):
        self.chunk = chunk
        self.drafts = drafts
        self.adaptive = adaptive
        self.capacity = pages
        self.free = list(range(pages - 1, -1, -1))
        self.slots = list(range(SLOTS, 0, -1))  # Slot zero is reserved by the conv operator.
        self.pending: deque[Request] = deque()
        self.active: dict[int, Request] = {}
        self.decode_due = False

    def submit(self, r: Request):
        if self._size(r) > self.capacity:
            raise ValueError("request exceeds the entire KV pool")
        self.pending.append(r)

    def _size(self, r: Request) -> int:
        return (len(r.prompt) + r.limit + self.drafts + PAGE - 1) // PAGE

    def release(self, slot: int):
        r = self.active.pop(slot)
        self.free.extend(reversed(r.pages))
        self.slots.append(slot)
        r.pages = ()
        r.slot = 0

    def cancel(self, request_id: int):
        for r in self.active.values():
            if r.id == request_id:
                self.release(r.slot)
                return
        self.pending = deque(r for r in self.pending if r.id != request_id)

    def schedule(self) -> Step | None:
        while self.pending and self.slots:
            size = self._size(self.pending[0])
            if size > len(self.free):
                break
            r = self.pending.popleft()
            r.slot = self.slots.pop()
            r.pages = tuple(self.free.pop() for _ in range(size))
            self.active[r.slot] = r

        prefill, decode = [], []
        for r in self.active.values():
            # A previous chunk used next_id to prepare MTP for this last input.
            tail = self.drafts and r.done >= 2048 and r.done + 1 == len(r.prompt)
            (decode if r.generated or tail else prefill).append(r)
        if decode and (self.decode_due or not prefill):
            self.decode_due = False
            width = self.drafts + 1
            if self.adaptive and sum(r.third_hit for r in decode) <= 0.5 * len(decode):
                width = 4
            return Step(False, tuple(Row(r.slot, r.done, [(r.generated or r.prompt)[-1]], accepted=r.accepted)
                                     for r in decode), width)
        if not prefill:
            return None
        left, rows = self.chunk, []
        for r in prefill:
            end = min(r.done + left, len(r.prompt))
            # Keep an aligned first chunk on the prompt graph. A one-token
            # remainder fits in the seed position of the next decode batch.
            if self.drafts and not r.done and end == len(r.prompt) and 2048 < end <= 8192 and end % 1024 == 1:
                end -= 1
            rows.append(Row(r.slot, r.done, r.prompt[r.done:end], r.pages if not r.done else (),
                            r.prompt[end] if end < len(r.prompt) else None))
            left -= end - r.done
            if not left:
                break
        self.decode_due = True
        return Step(True, tuple(rows))

    def commit(self, step: Step, outputs: list[list[int]]) -> Iterable[tuple[int, list[int], str | None]]:
        """Workers return only verified tokens, including a correction or bonus."""
        for row, tokens in zip(step.rows, outputs, strict=True):
            r = self.active[row.slot]
            if step.prefill:
                r.done += len(row.ids)
                if row.next_id is not None:
                    continue
            else:
                r.accepted = len(tokens)
                r.done += r.accepted
                if self.adaptive:
                    r.third_hit += (float(r.accepted >= 4) - r.third_hit) / 8
            if not 1 <= len(tokens) <= (1 if step.prefill else step.width):
                raise RuntimeError("invalid number of verified tokens")
            tokens = tokens[:r.limit - len(r.generated)]
            reason = None
            if not r.ignore_eos:
                for i, token in enumerate(tokens):
                    if token in EOS:
                        tokens, reason = tokens[:i + 1], "stop"
                        break
            r.generated.extend(tokens)
            if len(r.generated) == r.limit and not reason:
                reason = "length"
            if reason:
                self.release(row.slot)
            yield r.id, tokens, reason
