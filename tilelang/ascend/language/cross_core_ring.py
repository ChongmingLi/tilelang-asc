"""Declarative cross-core producer/consumer ring channels for Ascend NPU."""

from __future__ import annotations

from tvm import ir, tirx
from tvm.script import tirx as _T
from tvm.tirx.script.builder.ir import attr

__all__ = ["CrossCoreRing"]

_VALID_ROLES = frozenset({"cube", "vector", "vector0", "vector1"})
_VECTOR_ROLES = frozenset({"vector", "vector0", "vector1"})
_VALID_PIPES = frozenset({"PIPE_S", "PIPE_M", "PIPE_MTE1", "PIPE_MTE2", "PIPE_MTE3", "PIPE_V", "PIPE_FIX"})
_CUBE_PIPES = frozenset({"PIPE_S", "PIPE_M", "PIPE_MTE1", "PIPE_MTE2", "PIPE_FIX"})
_VECTOR_PIPES = frozenset({"PIPE_S", "PIPE_V", "PIPE_MTE2", "PIPE_MTE3"})

_FALLBACK_RING_COUNTER = [0]


def _next_ring_id() -> str:
    from tilelang.language.eager.builder import Builder

    builder = Builder.current()
    if builder is not None:
        idx = getattr(builder, "_ascend_cross_core_ring_counter", 0)
        setattr(builder, "_ascend_cross_core_ring_counter", idx + 1)
        return f"ring_{idx}"
    idx = _FALLBACK_RING_COUNTER[0]
    _FALLBACK_RING_COUNTER[0] = idx + 1
    return f"ring_{idx}"


def _normalize_pipe(pipe: str | None, role: str, arg_name: str) -> str:
    if pipe is None:
        return "AUTO"
    if not isinstance(pipe, str):
        raise TypeError(f"CrossCoreRing {arg_name} must be a pipe string or None, got {type(pipe).__name__}")
    normalized = pipe if pipe.startswith("PIPE_") else f"PIPE_{pipe}"
    if normalized not in _VALID_PIPES:
        raise ValueError(f"CrossCoreRing {arg_name}={pipe!r} is not a supported Ascend pipe")
    allowed = _CUBE_PIPES if role == "cube" else _VECTOR_PIPES
    if normalized not in allowed:
        raise ValueError(f"CrossCoreRing {arg_name}={normalized!r} is not valid on role {role!r}")
    return normalized


def _normalize_slot(slot: int | tirx.PrimExpr, slots: int) -> tirx.PrimExpr:
    if isinstance(slot, bool):
        raise TypeError("CrossCoreRing slot must be an integer or PrimExpr, not bool")
    if isinstance(slot, int):
        if slot < 0 or slot >= slots:
            raise ValueError(f"CrossCoreRing slot {slot} out of range [0, {slots})")
        return tirx.IntImm("int32", slot)
    if isinstance(slot, tirx.PrimExpr):
        if isinstance(slot, tirx.IntImm):
            val = int(slot.value)
            if val < 0 or val >= slots:
                raise ValueError(f"CrossCoreRing slot {val} out of range [0, {slots})")
        return slot
    raise TypeError(f"CrossCoreRing slot must be an int or PrimExpr, got {type(slot).__name__}")


class _CrossCoreRing:
    """Declarative Mode-4 cross-core producer/consumer ring channel."""

    def __init__(
        self,
        buf: tirx.Buffer | None = None,
        slots: int = 1,
        *,
        producer: str,
        consumer: str,
        producer_pipe: str | None = None,
        consumer_pipe: str | None = None,
        producer_wait_pipe: str | None = None,
        producer_arrive_pipe: str | None = None,
        consumer_wait_pipe: str | None = None,
        consumer_arrive_pipe: str | None = None,
        name: str | None = None,
    ) -> None:
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1 or slots > 16:
            raise ValueError(f"CrossCoreRing slots must be an int in [1, 16], got {slots!r}")
        if producer not in _VALID_ROLES:
            raise ValueError(f"CrossCoreRing producer must be one of {sorted(_VALID_ROLES)}, got {producer!r}")
        if consumer not in _VALID_ROLES:
            raise ValueError(f"CrossCoreRing consumer must be one of {sorted(_VALID_ROLES)}, got {consumer!r}")
        if not ((producer == "cube" and consumer in _VECTOR_ROLES) or (consumer == "cube" and producer in _VECTOR_ROLES)):
            raise ValueError(
                f"CrossCoreRing must connect 'cube' with a vector role ('vector', 'vector0', or 'vector1'), "
                f"got producer={producer!r}, consumer={consumer!r}"
            )
        if buf is not None and not isinstance(buf, tirx.Buffer):
            raise TypeError(f"CrossCoreRing buf must be a Buffer or None, got {type(buf).__name__}")

        self.ring_id = name if name is not None else _next_ring_id()
        self.buf = buf
        self.slots = slots
        self.producer = producer
        self.consumer = consumer
        self.producer_wait_pipe = _normalize_pipe(
            producer_wait_pipe if producer_wait_pipe is not None else producer_pipe, producer, "producer_wait_pipe"
        )
        self.producer_arrive_pipe = _normalize_pipe(
            producer_arrive_pipe if producer_arrive_pipe is not None else producer_pipe, producer, "producer_arrive_pipe"
        )
        self.consumer_wait_pipe = _normalize_pipe(
            consumer_wait_pipe if consumer_wait_pipe is not None else consumer_pipe, consumer, "consumer_wait_pipe"
        )
        self.consumer_arrive_pipe = _normalize_pipe(
            consumer_arrive_pipe if consumer_arrive_pipe is not None else consumer_pipe, consumer, "consumer_arrive_pipe"
        )

    def _metadata(self, op_kind: str) -> dict:
        meta = {
            "ring_id": tirx.StringImm(self.ring_id),
            "op": tirx.StringImm(op_kind),
            "slots": tirx.IntImm("int32", self.slots),
            "producer": tirx.StringImm(self.producer),
            "consumer": tirx.StringImm(self.consumer),
            "producer_wait_pipe": tirx.StringImm(self.producer_wait_pipe),
            "producer_arrive_pipe": tirx.StringImm(self.producer_arrive_pipe),
            "consumer_wait_pipe": tirx.StringImm(self.consumer_wait_pipe),
            "consumer_arrive_pipe": tirx.StringImm(self.consumer_arrive_pipe),
        }
        if self.buf is not None:
            meta["buf_data"] = self.buf.data
        return meta

    def _emit_op(self, op_kind: str, slot: int | tirx.PrimExpr = 0):
        slot_expr = _normalize_slot(slot, self.slots)
        call = tirx.Call(
            "void",
            ir.Op.get("tl.ascend_cross_core_ring_op"),
            [tirx.StringImm(self.ring_id), tirx.StringImm(op_kind), slot_expr],
            annotations=self._metadata(op_kind),
        )
        _T.evaluate(call)

    def produce(self, slot: int | tirx.PrimExpr = 0):
        """Scoped producer critical section for ``slot``."""
        slot_expr = _normalize_slot(slot, self.slots)
        return attr(self._metadata("produce"), "tl.ascend_cross_core_ring", slot_expr)

    def consume(self, slot: int | tirx.PrimExpr = 0):
        """Scoped consumer critical section for ``slot``."""
        slot_expr = _normalize_slot(slot, self.slots)
        return attr(self._metadata("consume"), "tl.ascend_cross_core_ring", slot_expr)

    def acquire_produce(self, slot: int | tirx.PrimExpr = 0):
        """Wait for ``slot`` to be free before writing (split-phase produce)."""
        return self._emit_op("acquire_produce", slot)

    def release_produce(self, slot: int | tirx.PrimExpr = 0):
        """Signal ``slot`` ready after writing (split-phase produce)."""
        return self._emit_op("release_produce", slot)

    def acquire_consume(self, slot: int | tirx.PrimExpr = 0):
        """Wait for ``slot`` to be ready before reading (split-phase consume)."""
        return self._emit_op("acquire_consume", slot)

    def release_consume(self, slot: int | tirx.PrimExpr = 0):
        """Signal ``slot`` free after reading (split-phase consume)."""
        return self._emit_op("release_consume", slot)

    def seed(self):
        """Explicitly seed all ``slots`` initial free credits from the consumer side.

        Optional: if omitted, ``LowerCrossCoreRings`` automatically seeds the
        ring at the entry of the consumer core/subcore region.
        """
        return self._emit_op("seed", 0)

    def drain(self):
        """Explicitly drain all ``slots`` trailing credits on the producer side.

        Optional: if omitted, ``LowerCrossCoreRings`` automatically drains the
        ring at the exit of the producer core/subcore region.
        """
        self._emit_op("drain", 0)


def CrossCoreRing(
    buf: tirx.Buffer | None = None,
    slots: int = 1,
    *,
    producer: str,
    consumer: str,
    producer_pipe: str | None = None,
    consumer_pipe: str | None = None,
    producer_wait_pipe: str | None = None,
    producer_arrive_pipe: str | None = None,
    consumer_wait_pipe: str | None = None,
    consumer_arrive_pipe: str | None = None,
    name: str | None = None,
) -> _CrossCoreRing:
    """Create a declarative Mode-4 cross-core producer/consumer ring channel."""
    ring = _CrossCoreRing(
        buf=buf,
        slots=slots,
        producer=producer,
        consumer=consumer,
        producer_pipe=producer_pipe,
        consumer_pipe=consumer_pipe,
        producer_wait_pipe=producer_wait_pipe,
        producer_arrive_pipe=producer_arrive_pipe,
        consumer_wait_pipe=consumer_wait_pipe,
        consumer_arrive_pipe=consumer_arrive_pipe,
        name=name,
    )
    from tilelang.language.eager.builder import Builder

    if Builder.current() is not None:
        return _T.meta_var(ring)
    return ring
