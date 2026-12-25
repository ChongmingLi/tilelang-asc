"""Common public context and the per-rank submission shared by both resource owners."""

from __future__ import annotations

from dataclasses import dataclass

from ._mc2_runtime import _submit_rank


@dataclass(frozen=True)
class LocalRank:
    rank: int
    device: int
    native: object

    def submit(self, kernel, stream, pointers, record, fn):
        # Both runtimes have already selected the stream and checked the local buffers.
        if kernel.invoke is not None:
            kernel.invoke(self.device, stream, pointers, record)
        else:
            _submit_rank(self.native, fn, kernel.blocks, stream, pointers, record, scalar_types=kernel.scalar_types)


class CommContext:
    """Communication resources created by dist.init or borrowed by dist.bind.

    local_ranks and devices pair group ranks with devices in this process.
    """

    def __init__(self, runtime, *, owned):
        self._runtime = runtime
        self.owns_resources = owned
        self.size = runtime.size
        self.local_ranks = tuple(r.rank for r in runtime.ranks)
        self.devices = tuple(r.device for r in runtime.ranks)
        self.protocols = runtime.protocols
        self.lanes = runtime.lanes
        self.mc2_engine = runtime.mc2_engine
        if not owned:
            self.rank, self.device = self.local_ranks[0], self.devices[0]
        self._limits = runtime._limits
        self._launch = runtime.launch

    @property
    def group(self):
        """The borrowed AIV group, if any. Do not retain it after finalize."""
        return None if self.owns_resources else self._runtime.group
