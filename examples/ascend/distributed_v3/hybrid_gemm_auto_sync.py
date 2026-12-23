"""Apply two weight shards to each rank's input without manual L1/L2 sync."""

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

M, K, N = 32, 64, 64


@tilelang.jit(target="ascend", execution_backend="distributed")
def hybrid_gemm_auto_sync():
    @T.prim_func
    def sharded_linear_auto(
        X: T.Tensor((M, K), "float32"),
        W: T.Tensor((N, K), "float32"),
        PeerX: T.Tensor((M, K), "float32"),
        Send: T.Tensor((M, N), "float32"),
        Y: T.Tensor((2 * M, N), "float32"),
        Ready: T.Tensor((1,), "uint64"),
    ):
        with T.MixedKernel(1, sids=1, mesh=(2,)) as (rank, bx, sid):
            peer = 1 - rank
            x = T.alloc_l1((M, K), "float32")
            w = T.alloc_l1((N, K), "float32")
            acc = T.alloc_l0c((M, N), "float32")
            tile = T.alloc_shared((M, K), "float32")
            ch = T.channel(peer, protocol="ub_ctp")
            T.set_hf32_mode(None)

            # Vector pulls peer activations via UB_MEM while Cube computes the local shard.
            T.copy(T.remote(X[:, :], peer=peer), tile)
            T.copy(tile, PeerX)

            # Cube computes our own block first.
            T.copy(W, w)
            T.copy(X, x)
            T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, Y[rank * M, 0])

            # Cube consumes PeerX from Vector and produces Send.
            T.copy(PeerX, x)
            T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, Send)

            # Vector pushes Send to peer's Y and waits for the peer's push.
            T.write(
                ch,
                Send[:, :],
                T.remote(Y[rank * M : rank * M + M, :], peer=peer),
                notify=(T.remote(Ready[0], peer=peer), 1),
            )
            T.drain(ch)
            T.wait_until(Ready[0], 1, cond="eq", scope="window")

    return sharded_linear_auto


# Keep the PrimFunc available to callers that inspect the generated code.
sharded_linear_auto = hybrid_gemm_auto_sync.get_tir()


def check(ctx, kernel):
    rng = np.random.default_rng(2)
    inputs = rng.standard_normal((2, M, K), dtype=np.float32)
    weights = rng.standard_normal((2, N, K), dtype=np.float32)
    x = dist.alloc_window((M, K), "float32", ctx=ctx)
    w = dist.alloc_local((N, K), "float32", mesh=ctx)
    peer_x = dist.alloc_local((M, K), "float32", mesh=ctx)
    send = dist.alloc_window((M, N), "float32", ctx=ctx)
    y = dist.alloc_window((2 * M, N), "float32", ctx=ctx)
    ready = dist.alloc_window((1,), ctx=ctx, signal=True)  # A fresh, zeroed slot for this single launch.
    for rank in range(2):
        x.copy_from(rank, inputs[rank])
        w.copy_from(rank, weights[rank])

    dist.wait(dist.launch(kernel, x, w, peer_x, send, y, ready, ctx=ctx))
    for rank in range(2):
        # The first M rows use W[0]. The last M rows use W[1].
        expected = np.vstack([inputs[rank] @ shard.T for shard in weights])
        np.testing.assert_allclose(y.numpy(rank), expected, rtol=1e-4, atol=2e-5)
        np.testing.assert_array_equal(ready.numpy(rank), [1])


if __name__ == "__main__":
    from _mesh_example import run_example

    run_example(hybrid_gemm_auto_sync, check)
