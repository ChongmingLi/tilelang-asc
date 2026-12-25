"""Ascend distributed Host API.

Use init to create groups on local devices, or bind to borrow framework groups.
Kernel mesh dimensions describe topology over the ordered group members.
Submit with work = kernel(*args, ctx=ctx) and wait for completion with dist.wait(work).
"""

from __future__ import annotations

from threading import RLock

from ._context import CommContext
from ._mesh import InitConfig, MeshBuffer, MeshWork, _OwnedCommRuntime
from ._rank import BoundWindow, CommRW, Mc2Config, RankWork, _BoundCommRuntime

__all__ = [
    "CommContext",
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


def init(*, devices, config: InitConfig) -> CommContext:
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
        runtime = _OwnedCommRuntime(devices, config)
        _owner = runtime
        try:
            runtime._start()
            return CommContext(runtime, owned=True)
        except Exception:
            try:
                runtime._finalize()
            except Exception as cleanup:
                raise RuntimeError("Context initialization and cleanup failed. Restart this process") from cleanup
            _owner = None
            raise


def bind(*, group=None, mc2: Mc2Config | None = None, mc2_window=False, current_stream=None, commrw=None, library=None) -> CommContext:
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
        for binding in _bindings:
            active = binding._runtime
            if (isinstance(mc2, Mc2Config) and mc2.group is active.group) or (active._mc2 is not None and active._mc2.group is group):
                raise ValueError("AIV and MC2 require independent communication groups")
        runtime = _BoundCommRuntime(
            group=group, mc2=mc2, mc2_window=mc2_window, current_stream=current_stream, commrw=commrw, library=library
        )
        for binding in _bindings:
            active = binding._runtime
            if runtime.device == active.device and runtime._queues & active._queues:
                runtime.finalize()
                raise ValueError("CommRW channels already bound on this device")
        ctx = CommContext(runtime, owned=False)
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
    if not isinstance(ctx, CommContext) or ctx.owns_resources:
        raise TypeError("Expected a framework context from dist.bind")
    if type(signal) is not bool:
        raise TypeError("signal must be a boolean")
    return ctx._runtime._bind_window(tensor, peer_ptrs, owner, signal=signal)


def _owned_runtime(ctx):
    if not isinstance(ctx, CommContext) or not ctx.owns_resources:
        raise TypeError("Expected a standalone context from dist.init")
    return ctx._runtime


def alloc_window(shape, dtype=None, *, ctx: CommContext, protocols=None, signal=False):
    """Allocate a peer-visible window on every device in a standalone context.

    Data windows require a dtype and are left uninitialized. With signal=True,
    allocate zeroed uint64 counters on a context with UB_CTP. The dtype may be omitted.
    """
    runtime = _owned_runtime(ctx)
    if protocols is not None and set(protocols) != set(runtime.protocols):
        raise ValueError("Windows use the complete protocol set of their registered arena")
    if type(signal) is not bool:
        raise TypeError("signal must be a boolean")
    if not signal:
        if dtype is None:
            raise TypeError("Data windows require a dtype")
        return runtime._buffer(shape, dtype, shared=True)

    if "ub_ctp" not in runtime.protocols:
        raise NotImplementedError("Signal windows require UB_CTP")
    import numpy as np

    if dtype is not None and np.dtype(dtype) != np.uint64:
        raise TypeError("Signal windows require uint64")
    buf = runtime._buffer(shape, "uint64", shared=True, signal=True)
    try:
        zeros = np.zeros(buf.shape, dtype=np.uint64)
        for rank in ctx.local_ranks:
            buf.copy_from(rank, zeros)
    except Exception:
        runtime._close_buffer(buf)
        raise
    return buf


def alloc_local(shape, dtype, *, ctx: CommContext):
    """Allocate rank-local buffers on all devices in a standalone context."""
    return _owned_runtime(ctx)._buffer(shape, dtype, shared=False)


class _Host:
    @staticmethod
    def barrier(*, ctx: CommContext):
        """Drain all private streams of a standalone context."""
        runtime = _owned_runtime(ctx)
        with runtime._lock:
            runtime._require()
            work = runtime._work
            if work is not None:
                runtime._wait(work)
            else:
                runtime._sync()
            return MeshWork(runtime, _done=True)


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
        if not isinstance(ctx, CommContext):
            raise TypeError("Expected a context from dist.init or dist.bind")
        runtime = ctx._runtime
        if not ctx.owns_resources:
            runtime.finalize()
            _bindings.discard(ctx)
            return
        if runtime is not _owner and not runtime._closed:
            raise ValueError("Context is not owned by this runtime")
        runtime._finalize()
        if runtime is _owner:
            _owner = None
