"""Ascend distributed Host API.

Use init to create groups on local devices, or bind to borrow framework groups.
Kernel mesh dimensions describe topology over the ordered group members.
Submit with work = kernel(*args, ctx=ctx) and wait for completion with dist.wait(work).
"""

from __future__ import annotations

from threading import RLock

from ._mesh import InitConfig, MeshBuffer, MeshContext, MeshWork
from ._rank import BoundWindow, CommRW, Mc2Config, RankContext, RankWork

__all__ = [
    "CommRW",
    "InitConfig",
    "Mc2Config",
    "init",
    "bind",
    "bind_window",
    "alloc_local",
    "alloc_window",
    "host",
    "wait",
    "close",
    "finalize",
]

_lock = RLock()
_owner = None
_bindings = set()


def init(*, devices, config: InitConfig) -> MeshContext:
    """Create the declared groups once, in device order, before any kernel runs.

    AIV protocols request a window group. mc2_engine requests an independent
    collective group. Use protocols=() for pure MC2.
    """
    global _owner
    with _lock:
        if _bindings:
            raise RuntimeError("Finalize bound ranks before initializing a standalone context")
        if _owner is not None:
            raise RuntimeError("A standalone context is already active in this process")
        ctx = MeshContext(devices, config)
        _owner = ctx
        try:
            ctx._start()
        except Exception:
            try:
                ctx._finalize()
            except Exception as cleanup:
                raise RuntimeError("Context initialization and cleanup failed. Restart this process") from cleanup
            _owner = None
            raise
        return ctx


def bind(*, group=None, mc2: Mc2Config | None = None, mc2_window=False, current_stream=None, commrw=None, library=None) -> RankContext:
    """Borrow a framework rank and its existing groups without creating one.

    group supplies AIV windows and optional CommRW queues. mc2 supplies a
    separate group for ordinary collectives. For both, the framework must
    confirm matching ranks and independent workspaces via
    mc2.group.validate_aiv_group(group, commrw). Enable mc2_window for CCU
    writes to the AIV group's own window.
    """
    with _lock:
        if _owner is not None:
            raise RuntimeError("Finalize the standalone context before binding a rank")
        # A collective can overwrite a live window even if the groups were bound separately.
        for active in _bindings:
            if (isinstance(mc2, Mc2Config) and mc2.group is active.group) or (active._mc2 is not None and active._mc2.group is group):
                raise ValueError("AIV and MC2 require independent communication groups")
        ctx = RankContext(group=group, mc2=mc2, mc2_window=mc2_window, current_stream=current_stream, commrw=commrw, library=library)
        for active in _bindings:
            if ctx.device == active.device and ctx._queues & active._queues:
                ctx.finalize()
                raise ValueError("CommRW channels already bound on this device")
        _bindings.add(ctx)
        return ctx


def bind_window(ctx, tensor, *, peer_ptrs=None, owner=None, signal=False):
    """Borrow a contiguous view without copying, registering or clearing it.

    peer_ptrs are the addresses of that exact view mapped into this rank,
    in group order. CTP-only views can derive addresses from the bound arena.
    Pass owner to retain a framework allocation whose views do not own storage.
    Set signal=True for a 64-byte aligned uint64 view in the CommRW arena.
    The caller initializes the counters. Binding preserves their current values.
    """
    if not isinstance(ctx, RankContext):
        raise TypeError("Expected a framework context from dist.bind")
    if type(signal) is not bool:
        raise TypeError("signal must be a boolean")
    return ctx._bind_window(tensor, peer_ptrs, owner, signal=signal)


def _require_standalone(ctx):
    if not isinstance(ctx, MeshContext):
        raise TypeError("Expected a standalone context from dist.init")


def alloc_window(shape, dtype=None, *, ctx: MeshContext, protocols=None, signal=False):
    """Allocate a peer-visible window on every device in a standalone context.

    Data windows require a dtype and are left uninitialized. With signal=True,
    allocate zeroed uint64 counters on a context with UB_CTP. The dtype may be omitted.
    """
    _require_standalone(ctx)
    if protocols is not None and set(protocols) != set(ctx.protocols):
        raise ValueError("Windows use the complete protocol set of their registered arena")
    if type(signal) is not bool:
        raise TypeError("signal must be a boolean")
    if not signal:
        if dtype is None:
            raise TypeError("Data windows require a dtype")
        return ctx._buffer(shape, dtype, shared=True)

    if "ub_ctp" not in ctx.protocols:
        raise NotImplementedError("Signal windows require UB_CTP")
    import numpy as np

    if dtype is not None and np.dtype(dtype) != np.uint64:
        raise TypeError("Signal windows require uint64")
    buf = ctx._buffer(shape, "uint64", shared=True, signal=True)
    try:
        zeros = np.zeros(buf.shape, dtype=np.uint64)
        for rank in range(ctx.size):
            buf.copy_from(rank, zeros)
    except Exception:
        ctx._close_buffer(buf)
        raise
    return buf


def alloc_local(shape, dtype, *, ctx: MeshContext):
    """Allocate rank-local buffers on all devices in a standalone context."""
    _require_standalone(ctx)
    return ctx._buffer(shape, dtype, shared=False)


class _Host:
    @staticmethod
    def barrier(*, ctx: MeshContext):
        """Drain all private streams of a standalone context."""
        _require_standalone(ctx)
        with ctx._lock:
            ctx._require()
            work = ctx._work
            if work is not None:
                ctx._wait(work)
            else:
                ctx._sync()
            return MeshWork(ctx, _done=True)


host = _Host()


def wait(work):
    """Wait for the submitted work and propagate any error."""
    if isinstance(work, RankWork):
        return work._ctx.wait(work)
    if isinstance(work, MeshWork):
        return work._ctx._wait(work)
    raise TypeError("Expected a work handle from a distributed kernel or dist.host.barrier")


def close(resource):
    """Release a bound window or standalone buffer after all local and remote accesses finish."""
    if isinstance(resource, BoundWindow):
        return resource._ctx.close_window(resource)
    if isinstance(resource, MeshBuffer):
        return resource._ctx._close_buffer(resource)
    raise TypeError("Expected a bound window or standalone buffer")


def finalize(*, ctx):
    """Drain pending work. Destroy owned groups and release borrowed sessions."""
    global _owner
    with _lock:
        if isinstance(ctx, RankContext):
            ctx.finalize()
            _bindings.discard(ctx)
        elif isinstance(ctx, MeshContext):
            if ctx is not _owner and not ctx._closed:
                raise ValueError("Context is not owned by this runtime")
            ctx._finalize()
            if ctx is _owner:
                _owner = None
        else:
            raise TypeError("Expected a context from dist.init or dist.bind")
