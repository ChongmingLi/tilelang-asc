# TileLang Ascend FlashMLA 深度技术研究报告

> 分析对象：`examples/ascend/flashmla/`（Ascend 950 / dav-3510 稀疏 FlashMLA），以及其依赖的 `tilelang/ascend/` 后端与 `src/ascend/` 编译器实现。
>
> 阅读约定：全文使用三种标记区分信息可靠度——
>
> - **【源码确认】**：可直接从当前仓库代码（含行号）确认。
> - **【原理解释】**：基于 Attention/MLA 算法、编译器与 NPU 硬件原理的解释，代码中无直接字面依据。
> - **【优化推导】**：基于现有实现推断出的优化方向或性能结论，尚未在硬件上验证。
>
> 报告中所有性能数字均来自仓库内文档，不做任何编造。

---

## 目录

1. [FlashMLA 算法原理](#1-flashmla-算法原理)
2. [Ascend FlashMLA 源码结构](#2-ascend-flashmla-源码结构)
3. [核心 Kernel 实现](#3-核心-kernel-实现)
4. [TileLang 编程模型](#4-tilelang-编程模型)
5. [昇腾 A5（dav-3510）硬件架构](#5-昇腾-a5dav-3510硬件架构)
6. [算子执行与硬件映射](#6-算子执行与硬件映射)
7. [TileLang 编译执行流程](#7-tilelang-编译执行流程)
8. [性能分析与优化方向](#8-性能分析与优化方向)
9. [技术总结](#9-技术总结)
10. [后续学习路线与知识清单](#10-后续学习路线与知识清单)

---

# 1. FlashMLA 算法原理

## 1.1 标准 Attention 回顾

### 1.1.1 数学定义

对单个 batch、单个 head：

$$
S = \frac{QK^\top}{\sqrt{d}},\qquad P = \mathrm{softmax}(S)\ \text{(按行)},\qquad O = PV
$$

其中（`B`=batch，`H`=head 数，`Sq`=query 长度，`Skv`=KV 长度，`d`=head dim）：

| 张量 | 形状 | 含义 |
|---|---|---|
| `Q` | `[B, H, Sq, d]` | 每个 query token 在每个 head 上的“提问向量” |
| `K` | `[B, H, Skv, d]` | 每个历史 token 的“索引向量” |
| `V` | `[B, H, Skv, d_v]` | 每个历史 token 的“内容向量” |
| `S`/`P` | `[B, H, Sq, Skv]` | 注意力分数/概率矩阵 |
| `O` | `[B, H, Sq, d_v]` | 输出 |

`S[i,j] = q_i · k_j / √d` 是 query i 与历史 token j 的相似度；softmax 把每行变成和为 1 的权重；`O[i] = Σ_j P[i,j] · v_j` 是对 V 的加权平均。

### 1.1.2 MHA / MQA / GQA 的区别

| 变体 | K/V 的 head 数 | KV Cache 大小 | 说明 |
|---|---|---|---|
| MHA | `H`（与 Q 相同） | `2·B·H·Skv·d` | 质量最好，Cache 最大 |
| MQA | `1` | `2·B·Skv·d` | 所有 head 共享 1 组 K/V，Cache 最小，质量下降 |
| GQA | `G`（`1<G<H`） | `2·B·G·Skv·d` | 分组共享，折中 |
| MLA | 用 1 个**低秩隐向量**替代 K/V | `B·Skv·(d_c + d_r)` | 压缩率远高于 MQA/GQA |

### 1.1.3 标准 Attention 的两类开销

1. **计算开销**：`2·Sq·Skv·d`（QKᵀ） + `2·Sq·Skv·d_v`（PV）。
2. **访存开销**：需要写/读 `Sq×Skv` 的分数矩阵；`Sq` 很大时该中间矩阵可达数 GB，而且它是 HBM↔片上反复搬运的对象。

> 【原理解释】Attention 是典型的 **memory-bound** 算子（尤其是在 decode 阶段 `Sq=1`）：算术强度低，瓶颈在把 K/V 从 HBM 搬到计算单元，而不是乘加本身。优化的主线始终是：**减少搬运字节数** + **让搬运与计算重叠**。

### 1.1.4 FlashAttention：分块 + Online Softmax

FlashAttention 的核心是把 `[Sq, Skv]` 的分数矩阵切成 `TileQ × TileK` 的小块，逐块计算，并用 **online softmax** 增量维护统计量，从而**永不物化完整分数矩阵**。

对一行 query，遍历 KV 块 `j=1..T`，维护运行最大值 `m`、运行分母 `ℓ`、运行输出累加器 `acc`：

$$
m^{(j)}=\max(m^{(j-1)},\ \max_k S_{jk}),\quad
\ell^{(j)}=e^{m^{(j-1)}-m^{(j)}}\ell^{(j-1)}+\sum_k e^{S_{jk}-m^{(j)}},\quad
acc^{(j)}=e^{m^{(j-1)}-m^{(j)}}acc^{(j-1)}+\sum_k e^{S_{jk}-m^{(j)}}v_k
$$

最终 `O = acc / ℓ`，`LSE = m + log ℓ`。

**【源码确认】** 本仓库 Ascend 实现完全遵循这一范式，最终输出 `LSE` 的定义与上式一致，见 [kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L578-L597)：

```python
maximum  = T.simd.vmuls(rmax, scale)          # m * scale
scaling  = T.simd.vmuls(smax, scale)
logsum   = T.simd.vadd(T.simd.vln(rsum), scaling)   # LSE = ln(ℓ) + m*scale
```

## 1.2 MLA（Multi-head Latent Attention）原理

### 1.2.1 要解决的问题

DeepSeek 系列模型在推理时 KV Cache 是显存与带宽的主要消费者。MQA/GQA 通过“共享 KV”压缩，但会损失表达能力。MLA 换了个思路：**不压缩 head 数，而是压缩每个 token 的 KV 表示维度**——把高维 K/V 投影到一个低秩隐空间（latent），只缓存隐向量。

### 1.2.2 数学形式

对 token t，令 `h_t` 为 hidden state：

$$
c_t = W_{DKV}\,h_t \in \mathbb{R}^{d_c}\quad(\text{KV latent，}d_c=512)
$$
$$
k_t^{R} = \mathrm{RoPE}(W_{KR} h_t)\in\mathbb{R}^{d_r}\quad(\text{解耦的 RoPE 分量})
$$

K/V 不再单独存储，而是由 `c_t` 现场“上投影”得到：

$$
k_t^{C}=W_{UK}c_t,\qquad v_t^{C}=W_{UV}c_t
$$

Query 侧同样低秩：

$$
q_t^{C}=W_{UK}^{\top}q_t^{nope},\quad q_t^{R}=\mathrm{RoPE}(W_{QR}q_t^{nope})
$$

于是分数可以**吸收（absorb）**掉上投影矩阵：

$$
(q_t)^\top k_s = (q_t^{C})^\top c_s + (q_t^{R})^\top k_s^{R}
=\tilde q_t^\top\begin{bmatrix}c_s\\ k_s^R\end{bmatrix},\qquad \tilde q_t = \begin{bmatrix}W_{UK}^\top q_t^{nope}\\ q_t^R\end{bmatrix}
$$

输出侧：

$$
u_t=\sum_s \alpha_{ts}\,c_s \in \mathbb{R}^{d_c},\qquad o_t = W_{UV}\,u_t
$$

**关键结论**：

- KV Cache 只需存 `[c_s; k_s^R]`，大小从 `2·H·d` 降到 `d_c + d_r`（如 512+64=576，而 MHA 可能是 128 head × 2 × 128 = 32768）。
- **上投影矩阵 `W_UK/W_UV` 被乘进 Q 或延迟到输出**，因此 Kernel 内的 K 与 V 是**同一段 latent 数据**（`c_s` 同时充当 key 和 value）。这是 MLA 不同于 MHA/GQA 的最重要工程特征。

### 1.2.3 与本仓库实现的对应关系

**【源码确认】** README 声明本算子 `H=64, Dqk=Dv=512`，Q/输出为 BF16，见 [README.md](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/README.md#L16-L19)。Kernel 中：

- Q 形状 `(nq, 64, 512)`，每个 query token 64 个 head、每 head 512 维（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L690-L698)）。
- KV 形状：prefill 为 `(nk, 512)` BF16（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L708)）。
- 输出 `O (nq, 64, 512)`：**latent 空间**注意力输出（即上式 `u_t`），`W_UV` 上投影在本 Kernel 之外完成。

**【原理解释】** 因为 `Dqk = Dv = 512 = d_c`，且 QK 与 PV 使用的是同一块从 HBM 取回的 512 维 latent，这直接解释了代码中一个非常“反直觉”的写法——同一个 L0B 物理缓冲 `bq` 既做 QK 的 B 操作数（K-major），又通过 `T.view` 变成 `bv` 做 PV 的 B 操作数（MN-major），见 [kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L334-L337)：

```python
bq = T.alloc_l0b((64, 128), "bfloat16")
# QK and PV keep distinct layouts on one physical versioned ring.
bv = T.view(bq, shape=(64, 128))
```

> 也就是说：**“K 和 V 是同一份数据”这一 MLA 数学事实，在 Kernel 里表现为“一次搬运、两次 GEMM”。**

## 1.3 FlashMLA（本实现实际支持的形态）

### 1.3.1 通用 FlashMLA 与本次实现的区别

| 维度 | FlashMLA（DeepSeek 开源 CUDA 版） | 本 Ascend 实现 |
|---|---|---|
| 关注阶段 | 以 decode 为主（`Sq` 很小） | prefill（BF16、长 `Sq`）与 decode（FP8/FP4 打包）双路 |
| KV 读取 | dense，连续块 | **稀疏 top-k 索引**（`Indices`），按索引 gather |
| 分数矩阵 | 分块 online softmax | 同样分块 + online softmax，但每块按 **64 个被选 token** 组织 |
| 输出 | latent 512 维 | 相同 |
| 其他 | — | attention sink、无效索引、变长（per-query length）、分页/打包 KV（528B/288B 记录） |

**【源码确认】** 本实现是 **FlashMLA PR #229 的 Ascend 移植**，且是“稀疏”版本（README 第 3-5 行 “Sparse attention kernels ... adapted from FlashMLA PR #229”），顶部注释也写明 `topk extents divisible by 64`。

> 因此：**这不是经典 dense FlashMLA，而是 “稀疏 MLA（top-k 选 token）+ FlashAttention 式分块 online softmax”**。理解这点后，代码里的 `Indices`、gather、`valid_limit`、每 64 token 一个 tile 才说得通。

### 1.3.2 稀疏化在这里如何工作

**【源码确认】** 三个关键机制：

1. **索引即“分块地址”**：每个 query token 自带 `topk` 个 int32 索引，每 **64 个索引**组成一个 KV tile；`nb0 = topk // 64` 个主 cache tile（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L48-L49)）。
2. **无效索引哨兵**：`index = -1`（或超出 `Lengths`）→ 转成 `uint32` 后是 `0xFFFFFFFF` → 被 clamp 成 `valid_limit`（decode 为 `2^31`，prefill 为 `nk`），于是 DMA 的 burst 数为 0，且 softmax 掩码判定为无效（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L44)、[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L206-L221)）。
3. **成对 gather**：索引两两成对（min/max 构成一个 `StridedTensor` 的 2 行 burst），一次 DMA 取回 2 个 token —— 所以 burst 数只能是 0 或 2，README 明确写了 “Pair gathers use a zero-or-two burst count”（[README.md](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/README.md#L61-L64)）。

### 1.3.3 KV Cache 的两种物理布局

| 阶段 | 格式 | 每个 token 的字节数 | 说明 |
|---|---|---|---|
| prefill | BF16 连续 | `512 × 2 = 1024 B` | `T.StridedTensor((nk,2,512),(512,stride*512,1),"bfloat16")`（kernel.py#L311-L316） |
| decode 主 cache | FP8 打包 | `528 B` = 512B 数据 + 16B E8M0 block scale | `kv_storage_bytes // 528`（kernel.py#L263-L276） |
| decode 额外 cache | FP8 打包 | `528 B` | 同上 |
| decode 额外 cache | FP4 打包 | `288 B` = 256B 数据（512 个 4bit）+ 32B scale | `extra_storage_bytes // 288`（kernel.py#L248-L261） |

**【原理解释】** 528B 记录说明：512 维 latent 按 32 元素一组量化（512/32=16 组，每组 1 字节 E8M0 指数），所以 `512 + 16 = 528`。FP4 的 288B = 512 个 4bit（256B）+ 32B scale，对应 16 元素一组（512/16=32 个 scale）。这与 DeepSeek V4.1 的 “FP8 主 cache + FP4 额外 cache” 分层缓存设计一致（README 提到 topk=128 from FP8 main cache, topk=512 from FP4 extra cache）。

## 1.4 完整计算流程（结合源码）

一次 Kernel 执行（一个 query token × `nb` 个 KV tile）的计算流程如下。分支与循环均来自真实代码：

```mermaid
flowchart TD
    A["输入：Q[nq,64,512] BF16<br/>KV cache / Indices[nq,topk] / Lengths / Sink"] --> B["grid = min(nq,32) 个 Block<br/>每个 Block 处理 qidx = bx + 32*job"]
    B --> C["外层持久循环 step in ceildiv(nq-bx,32)*nb<br/>job=step//nb, k=step%nb"]
    C --> D{"direct_query_masks?<br/>(prefill + 5<=nb0<=10)"}
    D -->|是| D1["load_metadata 直接写<br/>group_smaller/larger[(job%2)*stride + k*32]"]
    D -->|否| D2["load_metadata 写 group_*，再快照<br/>当前 tile 的 smaller/larger[32]"]
    D1 --> E["gather_kv：按 16 对索引<br/>StridedTensor 2 行 burst<br/>→ UB(raw8/raw4/kv)"]
    D2 --> E
    E --> F{"decode?"}
    F -->|是| G1["dequantize：FP8/FP4 → BF16<br/>并直接写入 NZ 排布 UB(nz)"]
    F -->|否| G2["向量单元做 ND→NZ<br/>（vsstb 逐 32B 块搬移）"]
    G1 --> H["UB → L1：nz[:32,:] → kv_l1_{sid}<br/>（两个 AIV 各 32 个 token，合起来 64）"]
    G2 --> H
    H --> I["Cube: for d in 0..3 (4 个 128 维切片)<br/>L1→L0A(q) / L1→L0B(kv)<br/>MAD 累加 → cq[64,64]"]
    I --> J["dual_copy: L0C(64,64) --M 切分--> p(32,64) 每个 AIV"]
    J --> K["softmax_vf：带掩码行最大值<br/>→ 条件重标定(lazy rescale)<br/>→ exp → bf16 概率 s(32,64)"]
    K --> L["s → s_l1（L1, 64x64）"]
    L --> M["PV: s_l1 → L0A(P)<br/>kv_l1 → L0B(V, 复用同一物理缓冲)<br/>for d in 0..3 累加到 cpv[d]"]
    M --> N{"需要重标定?<br/>delta > 6/scale"}
    N -->|是| O1["dual_copy(cpv[d]→out)<br/>scale_output_vf(add=True)：旧累加器乘 factor 后加新块"]
    N -->|否| O2["直接累加（首块 clear_accum=True）"]
    O1 --> P{"k == nb-1 ?"}
    O2 --> P
    P -->|否| C
    P -->|是| Q["final_output_vf：除 denorm、转 BF16<br/>打包进 final 前半部分"]
    Q --> R["写出 O[qidx, sid*32:(sid+1)*32, :]<br/>以及 LSE / Max"]
    R --> C
```

**关键顺序说明**【源码确认】：

- 外层循环是**展平**的 `step`（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L455-L458)），`job`/`k` 由除法取模得到，便于把“跨 query 的 KV 流”当作一条持久流水线（persistent kernel）。
- `for d in T.Pipelined(4, num_stages=4)`：QK 在 512 维上分 4 段，每段 128 维，`clear_accum=(d==0)`（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L528-L533)）。
- PV 也分 4 段（每段 128 个输出维度），一段一个 L0C 累加器 `cpv[d]`，在整个 `nb` 个 KV tile 上跨 tile 累加（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L626-L649)）。
- 只有当 `scores` 的 block 最大值相对上一轮增长超过 `6/scale` 时，才做一次累加器重标定（`scale_output_vf`）；否则跳过，见 §3.5。

---

# 2. Ascend FlashMLA 源码结构

## 2.1 文件清单

**【源码确认】** `examples/ascend/flashmla/` 共 8 个文件，职责如下（与 README 表格一致）：

| 文件 | 职责 | 核心函数 | 输入/输出 | 被谁调用 |
|---|---|---|---|---|
| [kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py) | **算子唯一实现**（prefill/decode 共用一份参数化 Kernel） | `sparse_attention(nq, nk, topk, **kwargs)` 及其内部 `@T.macro`：`pv_gemm`、`softmax_vf`、`scale_output_vf`、`final_output_vf`、`load_metadata`、`gather_kv`、`attention_body` | 返回 `T.prim_func`；10 个张量参数（见 §3.1） | `prefill.py`、`decode.py` |
| [prefill.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/prefill.py) | BF16 预编译入口 | `compile_prefill(nq, nk, topk, **kwargs)` | `tilelang.compile(..., target="ascend", out_idx=[5,6,7], compile_flags=["-Ofast","-mllvm","-enable-hiipu-vf-loop-unroll"])` | `testing.py`、`test_flashmla.py` |
| [decode.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/decode.py) | FP8/FP4 解码入口 | `compile_decode(nq, nk, topk, **kwargs)` | `out_idx=[8,9]`，`kv_format="fp8"` | `testing.py` |
| [quantization.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/quantization.py) | decode 侧 KV 反量化 + 直接写 NZ 排布 | `dequantize(raw, scales, nz, fp4)`（`@T.macro`） | 输入 `raw`（528B/288B 记录）、输出 `scales`、`nz`（NZ 排布 BF16） | `kernel.py`（Stage 2 分支） |
| [testing.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/testing.py) | 把 FlashMLA 参考实现的测试输入适配成 Kernel 入参 | `prepare_prefill`、`prepare_decode` | 返回 `(kernel, run)` | `run_prefill.py`、`run_decode.py`、测试 |
| [run_prefill.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/run_prefill.py) | prefill 正确性对比 + 性能测试 | `main()` | 输出 JSON（含 `tflops`、`pipe_profile`） | 人工调用 |
| [run_decode.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/run_decode.py) | decode 正确性对比 + 性能测试 | `main()` | 同上 | 人工调用 |
| [test_flashmla.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/test_flashmla.py) | 设备回归测试（版本复用、重标定、索引组尾块、Q 预取边界） | 5 个 `test_*` | — | `pytest` |
| [README.md](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/README.md) | 使用说明、性能数据、已知 workaround | — | — | — |

**目录外但必须一起读的依赖**（本次分析已向上追踪）：

| 模块 | 作用 |
|---|---|
| `tilelang/ascend/language/`（`kernel.py`、`frame.py`、`allocate.py`、`copy_op.py`、`gemm_op.py`、`simd.py`、`annotations.py`、`schedule_hint.py`） | TileLang Ascend 方言：混合核、内存池、DMA、MAD、SIMD 微指令、版本/布局注解 |
| `tilelang/ascend/pipeline.py`、`backend.py` | Ascend Pass 流水线与后端注册 |
| `tilelang/layout/ascend.py` | `make_ascend_major_k_layout` / `major_mn` / `l0c` / `compact_nz` |
| `src/ascend/transform/*.cc` | 调度、同步、版本物化、AIC/AIV 拆分等 C++ Pass |
| `src/ascend/codegen/codegen_ascend.cc`、`src/tl_templates/ascend/simd_inst.h` | AscendC 代码生成与 SIMD 设备函数库 |
| `tilelang/contrib/bisheng.py`、`src/ascend/runtime/ascend_module.cc` | 用 bisheng 编译 `.asc` → `.aibin`；用 ACL 加载与发射 |

## 2.2 调用链（含编译与执行）

```mermaid
flowchart TB
    subgraph PY["Python 调度层"]
        R1["run_prefill.py / run_decode.py<br/>--mode bench/correctness"]
        R2["testing.py<br/>prepare_prefill / prepare_decode"]
        R3["prefill.py / decode.py<br/>compile_prefill / compile_decode"]
    end
    subgraph KT["TileLang Kernel 定义层"]
        K1["kernel.py::sparse_attention()<br/>生成 T.prim_func 宏程序"]
        K2["quantization.py::dequantize<br/>@T.macro"]
    end
    subgraph TL["TileLang 语言/图构建"]
        L1["tilelang.compile(func, target='ascend',<br/>out_idx=..., compile_flags=[...])"]
        L2["T.macro 展开 / TVMScript 解析<br/>→ 初始 TIR"]
    end
    subgraph CP["编译器（C++）"]
        C1["AscendPassPipeline<br/>(tilelang/ascend/pipeline.py)"]
        C2["布局推断 / OOB padding / RewriteDualCopy"]
        C3["AutoSchedule: MaterializeScheduleUnits →<br/>AssignCore → EstimateLatency → AutoSchedule(Z3)<br/>→ InsertSync → MaterializeMultiBuffer"]
        C4["LowerScheduledTIR: 拆 CUBE / VECTOR 两个 SBlock"]
        C5["AscendLowerTileOp / SimdVF 并行化 / VectorizeLoop"]
        C6["SplitHostDevice / MakePackedAPI / MergeUB"]
    end
    subgraph CG["代码生成"]
        G1["codegen_ascend.cc<br/>AscendC 源码 (__mix__(1,2) / __vector__ / __cube__)"]
        G2["simd_inst.h<br/>CCE MicroAPI SIMD 设备函数"]
        G3["（可选）codegen_pto.cc：PTO 路线"]
    end
    subgraph RT["编译与运行时"]
        T1["bisheng：--cce-aicore-only → .o<br/>ld.lld → CCE ELF (.aibin)"]
        T2["AscendBinaryCache 缓存"]
        T3["ascend_module.cc: aclrtBinaryLoadFromData<br/>aclrtBinaryGetFunction"]
        T4["aclrtLaunchKernelWithHostArgs<br/>num_blocks = grid.x*grid.y*grid.z"]
        T5["NPU：AIC(Cube) + 2×AIV(Vector) 执行"]
    end
    R1 --> R2 --> R3 --> K1
    K1 --> K2
    K1 --> L1 --> L2 --> C1
    C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> G1
    G1 --> G2 --> T1 --> T2 --> T3 --> T4 --> T5
    C6 -.-> G3
    R3 -->|"返回 JITKernel"| R2
    R2 -->|"kernel(q, kv, indices, sink, lengths)"| T4
```

**【源码确认】** 各环节证据：

- 入口：`tilelang.compile(sparse_attention(...), target="ascend", out_idx=..., compile_flags=[...])`，见 [prefill.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/prefill.py#L8-L14)。
- Pass 流水线装配：`tilelang/ascend/pipeline.py` 的 `AscendPassPipelineBody`，末尾注册 `ascend_pipeline = PassPipeline("ascend", ...)`；由 `tilelang/ascend/backend.py:56-67` 注册进 `BackendModule(pipelines={"ascend": ...})`。
- AIC/AIV 拆分：`src/ascend/transform/lower_scheduled_tir.cc:693-751`，分别以 `kCoreCube` 与 `vector_mask` 生成两个 `SBlock`（`"CUBE"` / `"VECTOR"`）。
- 设备代码形态：`src/ascend/codegen/codegen_ascend.cc:355-369` 输出 `__global__ __mix__(1, 2)`（dav-3510 物理 1 AIC : 2 AIV）、`__global__ __vector__`、`__global__ __cube__`。
- 编译：`tilelang/ascend/backend.py:15-50` → `tilelang/contrib/bisheng.py:210-231`（两阶段 `.o` + `ld.lld` 链接成 CCE ELF）。
- 加载/发射：`src/ascend/runtime/ascend_module.cc:515-532`（`aclrtBinaryLoadFromData`）、`:640-651`（block 数）、`:676-680`（`aclrtLaunchKernelWithHostArgs`）。
- Kernel 名 `main_kernel`：`run_prefill.py:146` 用 `needle = "main_kernel"` 从 profiler 中筛出本 Kernel 的耗时。

> **技术路线结论**【源码确认】：本实现走的是 **AscendC 代码生成 + bisheng 编译 + ACL 运行时** 路线（默认），另有可选的 **PTO 路线**（`target="pto"`：`ptodsl → ptoas → bisheng`，见 `tilelang/ascend/execution_backend.py` 与 `src/ascend/codegen/codegen_pto.cc`）。**不是** Triton、也不是手写 AscendC 算子。

---

# 3. 核心 Kernel 实现

本章逐个函数、逐段代码分析 [kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py)。它是 prefill 与 decode 的**同一份参数化实现**，通过 `kv_format`/`extra_topk`/`extra_format` 等编译期常量生成不同变体。

## 3.1 函数签名与张量参数

```python
def sparse_attention(nq, nk, topk, *, sink=True, variable_lengths=False,
                     scale=512 ** (-0.5), q_strides=None, index_stride=None,
                     kv_format="bf16", extra_topk=0, extra_format="fp8",
                     extra_index_stride=None, variable_extra_lengths=False,
                     kv_storage_bytes=1, extra_storage_bytes=1,
                     cache_hint=0, pipeline_stages=True):
```

| 参数 | 类型 | 含义 | 对代码的影响 |
|---|---|---|---|
| `nq` | int（编译期常量） | query token 总数（`batch × s_q`） | 决定 grid 与循环次数 |
| `nk` | int | KV token 数（prefill 用于 clamp 上限） | `valid_limit = nk`（prefill） |
| `topk` | int，64 的倍数 | 每个 query 选择的 KV 数 | `nb0 = topk//64` |
| `sink` | bool | 是否启用 attention sink | k==nb-1 时给分母加 `exp(sink - m)` |
| `variable_lengths` | bool | 是否按 `Lengths[qidx]` 截断 | 影响有效索引判断 |
| `scale` | float | softmax 缩放（默认 `1/√512`） | 所有 exp 前乘它 |
| `q_strides` | tuple | Q 的 stride（支持非连续） | 生成 `T.StridedTensor` |
| `kv_format` | `"bf16"`/`"fp8"` | prefill / decode | `decode = kv_format != "bf16"` |
| `extra_topk` / `extra_format` | int / `"fp8"`/`"fp4"` | 第二级 cache 的 token 数与格式 | `nb = nb0 + extra_topk//64` |
| `kv_storage_bytes` | int | 主 cache 总字节数 | 构造 `StridedTensor` 第一维 |
| `cache_hint` | 0/1 | 复用时切换 L2 策略 | `gather_cache_policy` |
| `pipeline_stages` | bool | 开/关软件流水线 | 测试里同时覆盖两种 |

**【源码确认】** 编译期派生量（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L42-L59)）：

```python
decode = kv_format != "bf16"
extra_fp4 = extra_format == "fp4"
valid_limit = T.uint32(2147483648) if decode else nk   # 2^31 或 nk
nb0 = topk // 64
nb  = nb0 + extra_topk // 64
q_prefetch = pipeline_stages and 4 <= nb <= 15
q_slots = 2 if q_prefetch else 1
q_lead_shift = nb - 4 if q_prefetch else 0
index_group = min(640, max(topk, extra_topk))          # 一次加载的索引组大小
gather_cache_policy = "normal_lv" if not decode or cache_hint else "notalloc_clean"
direct_query_masks = not decode and pipeline_stages and extra_topk == 0 and 5 <= nb0 <= 10
query_mask_stride = index_group // 2 + 32
```

这些常数全部参与 **流水线相位/版本数** 的推导，是理解整个 Kernel 的“旋钮”。

**张量参数（decode 版 10 个入/出参）**【源码确认】（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L686-L701)）：

| # | 名称 | 形状 / dtype | 方向 | 说明 |
|---|---|---|---|---|
| 0 | `Q` | `StridedTensor((nq,64,512), q_strides, "bfloat16")` | in | 吸收后的 query |
| 1 | `KV` | `Tensor((kv_storage_bytes,), "uint8")` | in | FP8 打包主 cache |
| 2 | `Indices` | `StridedTensor((nq,topk),(index_stride,1),"int32")` | in | top-k 索引，`-1` 表示无效 |
| 3 | `Sink` | `Tensor((64,), "float32")` | in | 每个 head 一个 sink logit |
| 4 | `Lengths` | `Tensor((nq,), "int32")` | in | 每个 query 的有效 topk 长度 |
| 5 | `ExtraKV` | `Tensor((extra_storage_bytes,), "uint8")` | in | FP8/FP4 额外 cache |
| 6 | `ExtraIndices` | `StridedTensor((nq,max(extra_topk,1)), ...)` | in | 额外索引 |
| 7 | `ExtraLengths` | `Tensor((nq,), "int32")` | in | 额外有效长度 |
| 8 | `O` | `Tensor((nq,64,512), "bfloat16")` | out | latent 输出 |
| 9 | `LSE` | `Tensor((nq,64), "float32")` | out | log-sum-exp |

prefill 版为 8 个参数，多一个 `Max`（输出每行最大分数），索引变为 `[5,6,7]` 输出（[prefill.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/prefill.py#L12)）。

## 3.2 片上资源分配（Tile 与缓冲区）

**【源码确认】** `attention_body` 开头一次性分配所有片上缓冲（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L327-L369)）。下表是按声明推导出的物理大小（`版本数 × 单份大小`）：

### L1（Cube 的输入暂存，512 KiB 池）

| 缓冲 | 逻辑形状 | 单份大小 | 版本数 | 合计 | 用途 |
|---|---|---|---|---|---|
| `q_l1` | `(q_slots, 64, 512)` bf16 | 128 KiB（2 槽） | 1（槽位显式） | 128 KiB | 一个 query token 的完整 Q（64 head × 512） |
| `kv_l1_0` | `(32, 512)` bf16 | 32 KiB | 4 | 128 KiB | AIV0 负责的 32 个 KV token |
| `kv_l1_1` | `(32, 512)` bf16 | 32 KiB | 4 | 128 KiB | AIV1 负责的 32 个 KV token |
| `s_l1` | `(64, 64)` bf16 | 8 KiB | 2 | 16 KiB | 拼合后的概率矩阵 P（64 head × 64 token） |
| **合计** | | | | **400 KiB** | ≤ 512 KiB |

**【源码确认】** 四个 L1 缓冲还被显式固定了基地址（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L370-L377)）：

```python
T.annotate_buffer_addresses({kv_l1_0: 0, q_l1: 131072, kv_l1_1: 262144, s_l1: 393216})
```

即每块 128 KiB 对齐、互不重叠。**【源码确认】** 该 API 还有两条硬性要求（`annotations.py:50-62`）：地址须按池对齐（UB/SS 32B、L1/L0A/L0B 512B、L0C 1024B），且**被放置的存储必须同时给出显式正版本数（未版本化也要写 1）**——这就是 Kernel 里连 `cq`/`cpv` 这种单实例缓冲也要出现在版本表里的原因。

**【原理解释】** 固定地址的好处是：多版本轮转时地址可由“基址 + 版本号 × stride”算成常量偏移，DMA 描述符不需要每次重算，同时避免分配器把不同版本切碎而导致 L1 碎片。

### L0A / L0B / L0C（Cube 的直接操作数 / 累加器）

| 缓冲 | 形状 | 大小 | 版本 | 布局 | 用途 |
|---|---|---|---|---|---|
| `aq` | `(64,128)` bf16 | 16 KiB | 4 | `major_k` | Q 的 128 维切片 / P（PV 的 A） |
| `bq` | `(64,128)` bf16 | 16 KiB | 4 | `major_k` | KV 的 128 维切片（QK 的 B） |
| `bv` | `T.view(bq)` | 同 bq | 同 bq | `major_mn` | KV 的 128 维切片（PV 的 B） |
| `cq` | `(64,64)` f32 | 16 KiB | 1 | L0C fractal | QKᵀ 分数（4 次 d 累加后） |
| `cpv` | `(4,64,128)` f32 | 128 KiB | 1 | L0C fractal | PV 的 4 段输出累加器，跨全部 KV tile 保留 |

> **L0A/L0B 各 64 KiB 被 4 个版本塞满**：16 KiB × 4 = 64 KiB，正好等于硬件容量。这解释了为什么 `aq/bq` 的版本数不能更大。
> **L0C 144 KiB / 256 KiB**：`cpv` 128 KiB 常驻，意味着“一个 query token 的 PV 累加器一次都不落 UB/HBM”，直到 `k == nb-1` 才整体搬出（见 §3.7）。这是本实现最核心的数据复用手段。

### UB（Vector 的工作区，248 KiB 池）

| 缓冲 | 逻辑形状 | 单份 | 版本 | 用途 |
|---|---|---|---|---|
| `kv` | `(32, 512)` bf16（prefill） | 32 KiB | 3 | gather 回来的 BF16 KV（ND 排布） |
| `raw8` | `(32, 544)` uint8 | 17 KiB | 3 | FP8 原始记录（含 16B scale 区） |
| `raw4` | `(32, 288)` uint8 | 9 KiB | 3 | FP4 原始记录 |
| `scales` | `(1024,)` bf16 | 2 KiB | 1 | 反量化得到的 scale |
| `nz` | `(33, 512)` bf16 | 33 KiB | 1 | NZ 排布，准备拷往 L1 |
| `p` | `(32, 64)` f32 | 8 KiB | 1 | L0C 的分数降落点（每 AIV 32 head） |
| `s` | `(32, 64)` bf16 | 4 KiB | 1 | 概率（NZ 排布） |
| `accum` | `(32, 512)` f32 | 64 KiB | 1 | PV 输出累加器的 UB 镜像 |
| `out` | `(32, 128)` f32 | 4 KiB | 2 | 单个 d 切片的 Fixpipe 落点 |
| `final` | `T.view(accum,(32,1024),"bfloat16")` | — | — | 打包后的 BF16 输出视图 |
| `maxima/scaling_max/sums/denorm/factors/delta/attn_sink` | `(64,)` f32 | 256 B × 7 | 1~2 | online-softmax 统计量（8 lane 复制） |
| `indices/group_smaller/group_larger/smaller/larger` | 见代码 | 2.5 KiB 等 | 1/5~6 | 索引与配对后的地址 |
| `ss`/`ss_result` | `(2,)`/`(1,)` uint32 | 8 B | 2/1 | **SS（Scalar Buffer）**：Cube→Vector 的标量握手（“是否需要重标定”） |

**【推导】** prefill 分支 UB 占用约 `96(kv) + 33(nz) + 64(accum) + 8(p) + 4(s) + 8(out) + 2.5(indices) + 6(索引组) ≈ 222 KiB`，接近 248 KiB 上限——**UB 是本 Kernel 最紧张的资源**，所以 KV 的 UB 镜像只能开 3 个版本、`p`/`s`/`accum` 都只有 1 份。

### 布局注解

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L378-L391)）：

```python
T.annotate_layout({
    aq: make_ascend_major_k_layout(aq),        # (.., mn, k) -> [k/C0, mn/16, mn%16, k%C0]
    bq: make_ascend_major_k_layout(bq),
    bv: make_ascend_major_mn_layout(bv),       # (.., k, mn) -> [mn/C0, k/16, k%16, mn%C0]
    q_l1: make_ascend_major_k_layout(q_l1),
    kv_l1_0/1: make_ascend_major_k_layout(...),
    s_l1: make_ascend_major_k_layout(s_l1),
    nz: make_ascend_compact_nz_layout(nz),     # 已按 NZ 生产，只需保证 pitch
    s: make_ascend_compact_nz_layout(s),
    p: make_ascend_l0c_layout(p),              # (m,n) -> [n/16, m/16, m%16, n%16]
})
```

各布局的物理映射（`tilelang/layout/ascend.py` 文档字符串）：

| 布局 | 物理解释 | 为什么需要 |
|---|---|---|
| `major_k` | 归约轴 K 按 C0（32B）分组，且是**外层**主序 | Cube 读 L1/L0 时要求 K 连续成块，这是 ND2NZ（“NZ 排布”）的本质 |
| `major_mn` | 输出轴 MN 按 C0 分组为主序 | PV 中 B 的“连续轴”是 V 维而不是 token 维 |
| `l0c` | `[N/16, M/16, 16, 16]` | L0C 累加器的硬件分形（fractal）排布，Fixpipe 搬出时保持 |
| `compact_nz` | `[C0-group, rows, C0]`，不把前导维补到 16 | 已用 `vsstb` 直接写 NZ 的 UB，只需固定 32B pitch |

## 3.3 并行结构：Block、AIC、AIV 与 `sid`

```python
with T.MixedKernel(min(nq, 32)) as (bx, sid):
```

**【源码确认】** 这是整个并行策略的入口（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L329)）：

- `T.MixedKernel(N)`：启动 `N` 个“混合核”Block，每个 Block 由一个 **AIC（Cube）+ 两个 AIV（Vector）** 组成（`__mix__(1,2)`）。
- `bx ∈ [0, N)`：Block 序号（也就是 AI Core 序号）。
- `sid ∈ {0,1}`：子块（sub-block）号，即 AIV0/AIV1。它同时承担三件事：
  1. 决定 KV 数据落到 `kv_l1_0` 还是 `kv_l1_1`（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L519-L522)）——每个 AIV 只把**自己那 32 个 token** 搬进自己独占的 L1 区；
  2. 决定 softmax 结果写到 `s_l1` 的哪 32 行（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L575)）；
  3. 决定输出/权重按 head 切分的哪一半（`sid*32`，见 kernel.py#L596、#L660、#L663）。

**任务映射**【源码确认】：

```python
for step in T.Pipelined(T.ceildiv(nq - bx, 32) * nb, num_stages=6 + q_lead_shift, ...):
    job  = step // nb
    k    = step % nb
    qidx = bx + job * 32
```

- 全网格最多 32 个 Block；Block `bx` 处理 query 下标 `bx, bx+32, bx+64, ...`（**步长 32 的循环分配**，不是连续切分）。
- 每个 `(job, k)` 对应 **1 个 query token × 1 个 KV tile（64 个被选 token）**。
- 因为 `nq` 常远大于 32，这是典型的 **persistent kernel**：核不退出，持续消费 KV 流，省掉反复启动开销。

**【原理解释】** 32 这个上界来自芯片侧 AIC 数量（grid 上限即核数上限）。用“步长 32”而不是“连续 32 个”是为了让相邻 job 的 Q 行在 GM 上分布更均匀，便于 L2 命中和输出写合并。

## 3.4 索引处理：`load_metadata`

**功能**：把一个 query 的索引按 64 个一组读入 UB，并**两两配对**成 `(lo, hi)`，同时把无效索引替换成哨兵。

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L191-L228)）：

```python
x   = T.reinterpret("uint32x64", T.simd.vld(indices[group_k * 64]))   # 64 个 int32 → uint32
pos = T.simd.vci(group_k * 64, "int32")                                # 0..63 递增
x   = T.simd.vsel(x, T.simd.vdup(valid_limit, "uint32"),
                  T.simd.vcmps(pos, valid_len, op="lt"))               # 越界位置 → 哨兵
even, odd = T.simd.vdintlv(x, x)                                       # 偶/奇 lane 拆分
lo = T.simd.vmins(T.simd.vmin(even, odd), valid_limit)                  # 每对的较小者
hi = T.simd.vmax(even, odd)                                            # 每对的较大者
```

逐段解释：

1. **`vld` + `reinterpret`**：一次 256B 向量读，把 64 个 int32 索引读进一个向量寄存器。
2. **`vci` + `vcmps` + `vsel`**：生成 `0..63` 的位置向量，与 `valid_len` 比较；超出 `valid_len`（变长场景）的位置被替换成 `valid_limit`（哨兵）。`vsel(真值, 假值, mask)` 是向量选择。
3. **`vdintlv`（de-interleave）**：`[i0,i1,i2,i3,...]` → `even=[i0,i2,...]`，`odd=[i1,i3,...]`。于是第 j 对索引就是 `(even[j], odd[j])`。
4. **`lo/hi`**：取每对的 min/max。为什么？因为 DMA 一次要搬 2 个 token，硬件描述符是“起始地址 + 2 行 + 行间 stride”，所以需要 `lo` 作起点、`hi - lo` 作 stride。
5. **哨兵 clamp**：`lo` 被 `vmins(..., valid_limit)` 兜底，保证不会算出越界地址。

`direct_query_masks` 分支（prefill 且 `5 ≤ nb0 ≤ 10`）额外把结果**按 `(job%2)` 双缓冲**写到 `group_smaller/larger`，再在每个 tile 开始时快照 32 个地址到 `smaller/larger`：

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L222-L228)）：

```python
# Snapshot only the active tile's masks; the index group may
# be replaced while a previous tile is still in softmax.
T.simd.vsts(smaller[0], T.simd.vld(group_smaller[group_tile * 32]), pairs32, extent=32)
```

【原理解释】注释点明了原因：索引组（最多 640 个）会在前一个 tile 还在做 softmax 时被下一组覆盖，所以必须“快照”当前 tile 要用的 32 个地址，避免数据竞争。

## 3.5 KV 取数：`gather_kv`

**功能**：按配对索引，把 64 个被选 token 的 KV 记录搬进 UB。每个 AIV 负责 32 个 token（16 对）。

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L230-L325)）：

```python
second  = T.if_then_else(hi < valid_limit, hi, lo)
n_burst = T.alloc_var("int32", init=T.if_then_else(lo < valid_limit, 2, 0))
safe_lo = T.if_then_else(n_burst == 0, T.uint32(0), lo)
stride  = T.Cast("int64", second - lo)

main_pairs = T.StridedTensor((kv_storage_bytes // 528, 2, 528),
                             (528, stride * 528, 1), "uint8", data=KV.data)
for _ in T.Serial(1):
    T.assume(n_burst > 0)
    T.assume(n_burst == 0 or safe_lo < main_pairs.shape[0])
    T.copy(main_pairs[safe_lo, :n_burst, :], raw8[i*2 : i*2+n_burst, :528],
           l2_cache_ctrl=gather_cache_policy)
```

要点：

1. **`T.StridedTensor((tokens, 2, 528), (528, stride*528, 1))`**：把“一维字节数组”重解释成 3 维视图——第 0 维是 token 号，第 1 维是“一对中的第几个”，第 2 维是记录内偏移。于是 `main_pairs[lo, 0..2, :]` 就是“从 token lo 开始，步长 stride 的 2 行 × 528B”，**一次 DMA 描述符取回 2 个任意位置的 token**。
2. **`n_burst` 只能是 0 或 2**：`lo < valid_limit` 才发 2 行；如果整对无效则 0 行，且 `safe_lo=0` 保证地址合法。**0 burst 时 UB 内容保持不变**（README 明确要求）。
3. **`T.assume` 是给编译器看的**：`T.assume(n_burst > 0)` 让代码生成不去插入“如果 burst 为 0 就跳过”的守卫分支（否则会破坏 DMA 描述符的连续性），但运行时仍按真实 `n_burst` 发 DMA。README 特别标注这是 **codegen workaround，不是输入不变量**（[README.md](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/README.md#L61-L64)）。
4. **`l2_cache_ctrl`**：decode 默认 `"notalloc_clean"`（不复用、清 L2 分配），`cache_hint=1` 时改 `"normal_lv"`。`testing.py` 里 `reuse_cache` 条件（cache 小于 8 MiB 且访问次数多）会自动开启它（[testing.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/testing.py#L66-L73)）。
5. 三个分支（FP4 额外 cache / FP8 / BF16）结构相同，只是记录宽度 288/528/512×2 与目标缓冲不同。

> **性能含义**【优化推导】：每个 token 一次 DMA 手里的“有效载荷”只有 528B（FP8）而步长可达任意距离，属于**小粒度随机读**。能否达到高带宽，关键看 `topk` 个 token 的地址分布与 L2 命中率（见 §8.4）。

## 3.6 UB→NZ→L1：两条“格式转换”路径

Cube 只能吃 NZ（分形）排布，而 gather 回来的是 ND（行主序）。两条路径：

### prefill：向量单元做 ND→NZ

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L506-L518)）：

```python
nd_mask = T.simd.pset(16)
src_ptr = T.simd.make_ubuf_ptr(T.access_ptr(kv[0, 0], "r", extent=16384), "bfloat16")
dst0 = T.simd.make_ubuf_ptr(T.access_ptr(nz[0, 0],   "w", extent=16896), "bfloat16")
dst1 = T.simd.make_ubuf_ptr(T.access_ptr(nz[0, 128], "w", extent=12672), "bfloat16")
for _col in T.unroll(2, unroll_factor=1):
    for row in T.unroll(32):
        x0, src_ptr = T.simd.vld(src_ptr, post_inc=128)          # 读 128 个 bf16（256B）
        x1, src_ptr = T.simd.vld(src_ptr, post_inc=T.if_then_else(row == 31, -15744, 384))
        config = (33 << 16) | T.if_then_else(row == 31, 497, 1)
        dst0 = T.simd.vsstb(x0, dst0, config, nd_mask, update=True)  # 32B 块散写
        dst1 = T.simd.vsstb(x1, dst1, config, nd_mask, update=True)
```

- `make_ubuf_ptr` / `post_inc` / `update=True`：让指针像 C 语言 `*p++` 一样自增，避免每行重算地址（见 simd.py 的 `vsstb` 文档）。
- 每行 512 个 bf16 分两次（0..255 / 256..511）；`vsstb` 按 32B 块散写，`config` 的高 16 位是“目的块步长（33）”，低 16 位是行内步长（最后一行 497，用来跳过 33 行里的填充行）。
- 这一步本质是**用向量指令手工完成 ND→NZ 重排**，因为数据是“按对随机 gather”来的，无法直接用硬件 ND2NZ DMA。

### decode：反量化时直接产出 NZ

**【源码确认】** [quantization.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/quantization.py) 的 `dequantize`：

```python
# 第一段：从 528B 记录的尾部 16B 提取 block scale，转成 bf16（指数域）
row_indices = T.simd.vmuls(T.simd.vshrs(arange, 4), 528)     # 每 16 个元素跳 528B
packed  = T.simd.vgather2(raw[row * 8, 512], scale_indices, m16)
clamped = T.simd.vmins(packed, 0xE0)
bits    = T.simd.vshls(clamped, 7)                            # 8bit 指数 → bf16
# 第二段：FP8 → BF16（走 fp32 再取高 16 位），乘 scale，直接 vsstb 成 NZ
bits   = T.simd.vld(raw[row, chunk * 128], "UNPK_B8")          # 8bit 拆成 16bit lane
even   = T.simd.vcvt(packed_fp8, "float32", m8, part=0)
odd    = T.simd.vcvt(packed_fp8, "float32", m8, part=2)
value  = T.reinterpret("bfloat16x128",
          T.simd.vor(T.simd.vshrs(even_bits, 16), odd_bits))    # (f32>>16) 拼成两路 bf16
dequant = T.simd.vmul(value, sf[chunk], m16)
T.simd.vsstb(dequant, nz[row, chunk * 128], 33 << 16, m16)      # 直接写 NZ
```

三个值得学的技巧：

1. **scale 也是“从数据流里 gather”出来的**：`vgather2` 用整数索引一次性取出 128 个 scale 字节，避免 16 条标量读。
2. **`(f32 >> 16)` 截断成 BF16**：BF16 就是 FP32 的高 16 位，所以不必用昂贵的转换指令；把 even/odd 两路的高 16 位用 `vor` 拼成一个 32 位字，正好装 2 个 BF16，一条 `vsts` 写 128 个 BF16。
3. **写的时候就按 NZ 布局**（`33<<16` 块步长）：省掉一次 ND→NZ 重排，也省掉 `nz` 的第二个版本（版本数只有 1）。

## 3.7 QK 与 PV：Cube 上的两段 GEMM

### 3.7.1 QKᵀ

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L523-L534)）：

```python
T.set_mmad_direction("m")
for d in T.Pipelined(4, num_stages=4):
    T.copy(q_l1[job % q_slots, :, d*128:(d+1)*128], aq)
    with T.Task():
        T.copy(kv_l1_0[:, d*128:(d+1)*128], bq[:32, :], l0_pitch=4)
        T.copy(kv_l1_1[:, d*128:(d+1)*128], bq[32:, :], l0_pitch=4)
    T.gemm(aq, bq, cq, transpose_B=True, clear_accum=d == 0,
           unit_flag_ctrl=T.if_then_else(d == 3, 3, 2))
T.dual_copy(cq, p, unit_flag_ctrl=3)
```

几何：`aq = Q[64 head, 128]`，`bq = KV[64 token, 128]`，`transpose_B=True` → `cq[m,n] = Σ_k aq[m,k]·bq[n,k]`，即 **64 head × 64 token 的分数块**。

- **K 维切 4 段**（512 = 4×128）：为了适配 L0A/L0B 容量（各 64 KiB，4 版本已占满），同时让 Q 的切片与 K 的切片在 L0 里轮转，`num_stages=4` 使 4 段可以流水。
- **`clear_accum=(d==0)`**：第 0 段清零，后 3 段累加 —— 标准的 sub-K 累加。
- **`l0_pitch=4`（QK）/ `l0_pitch=8`（PV）**：显式给出目的 L0 的行 pitch（以 32B / 16 元素为一块计）。虽然两者源切片都是 512 列中的 128 列，但目的端布局不同（`major_k` vs `major_mn`），行跨度含义也不同，所以必须分别指定，编译器不会自动猜。
- **`unit_flag_ctrl`**：Cube 的“单元标志”控制，把 MAD 完成信号直接挂到 Fixpipe 上，省掉一次显式同步：`2` 表示与流水化的搬出配合，`3` 表示最后一段并触发下游。**【原理解释】** 这是 Ascend 上降低 Cube→Vector 同步开销的标准手段（对应 CUDA 的 `mma` + `commit_group` 思想）。
- **`T.dual_copy(cq, p, unit_flag_ctrl=3)`**：把 `(64,64)` 的 L0C 结果按 **M 切分**成两个 `(32,64)`，分别落到两个 AIV 的 `p`。这是硬件 dual-destination 能力，不需要写两遍。

### 3.7.2 PV

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L626-L649)）：

```python
T.set_mmad_direction("n")
for _pv_region in T.Pipelined(1, num_stages=4):
    T.copy(s_l1, aq[:, :64])                     # P (64 head × 64 token) → L0A
    clear = T.alloc_var("int32", init=T.Cast("int32", ss_pairs[0] != T.uint64(0)))
    if ss_result[0] != 0:                        # 需要重标定
        for d in T.Pipelined(4, num_stages=2):
            T.dual_copy(cpv[d], out)
            scale_output_vf(True, d, factors, out, accum)   # accum = accum*factor + new
        emitted += 1
        for d in T.Pipelined(4, num_stages=2):
            with T.Task():
                T.copy(kv_l1_0[:, d*128:(d+1)*128], bv[:32, :], l0_pitch=8)
                T.copy(kv_l1_1[:, d*128:(d+1)*128], bv[32:, :], l0_pitch=8)
            pv_gemm(k, ..., True, d, aq, bv, cpv)
    else:
        ...  # 不重标定，直接累加
```

几何：`aq[:, :64] = P[64 head, 64 token]`，`bv = KV[64 token, 128 V-dim]`，未转置 B（`b_k = 64, b_n = 128`），所以 `cpv[d][m,n] = Σ_t P[m,t]·KV[t, 128d+n]`。

**四个 `d` 的意义**：输出 V 维 512 被切成 4×128，每个 `d` 对应一个独立的 L0C 累加器 `cpv[d]`。它们**跨全部 `nb` 个 KV tile 累加**，直到 `k == nb-1` 才整体落下。所以：

- 一次 query 只需在最后把 128 KiB 的累加器搬出一次；
- 中间 tile 的重标定只需对“已搬出的部分”（`accum`）做，不必动 L0C（见下节）。

### 3.7.3 `pv_gemm` 宏与 `unit_flag` 的精细控制

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L61-L75)）：

```python
with T.Task():
    if (unit_flag != 0) if nb == 2 else (k == 0 or k == nb - 1):
        T.gemm(aq[:, :64], bv, cpv[d, :, :], clear_accum=clear,
               unit_flag_ctrl=unit_flag if nb == 2 else T.if_then_else(k == nb - 1, 3, 2))
    else:
        T.gemm(aq[:, :64], bv, cpv[d, :, :], clear_accum=clear, unit_flag_ctrl=0)
```

【原理解释】注释解释了设计意图：“Keep the zero-flag path explicit so intermediate rescale drains retain their ordinary M/FIX synchronization.” 即：

- **首/末 tile** 使用 `unit_flag`（2/3），让 Cube→Fixpipe 走硬件流水，省同步；
- **中间 tile** 用 `0`（手动同步），因为中间 tile 之后可能马上要 `dual_copy`（重标定），必须走普通的 M（Matrix）→ FIX 事件，不能和硬件 unit flag 混淆。

这是典型的“**快路径 / 慢路径分离**”：绝大多数迭代走硬件标志，只有边界走显式同步。

## 3.8 Online Softmax：`softmax_vf`

这是全 Kernel 最复杂的部分（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L78-L152)）。它在一个 `T.SimdVF()` 融合区里完成：掩码构造 → 行最大值 → 条件重标定 → exp/求和 → 转 BF16 概率。

### 3.8.1 掩码：按 16 个 token 一组

```python
for col in T.unroll(4):
    lo = T.simd.vld(T.access_ptr(smaller[mask_base + col*8], "r", extent=8), "BLK")
    hi = T.simd.vld(T.access_ptr(larger[mask_base + col*8], "r", extent=8), "BLK")
    paired, ignored = T.simd.vintlv(lo, hi)          # 16 lane: lo0,hi0,lo1,hi1,...
    masks[col] = T.simd.vcmps(paired, valid_limit, op="lt")
```

4 个掩码覆盖 64 个 token（每个 16 个）。`vintlv`（interleave）把 `lo/hi` 交错还原成原始 token 顺序；与 `valid_limit` 比较即得“这个 token 有效”。

### 3.8.2 行最大值（局部）

```python
for r in T.unroll(8, unroll_factor=1):
    rm = T.alloc_var("float32x64", init=T.simd.vdup(-3.4e38, "float32"))
    if not first:
        rm = T.simd.vld(maxima[r * 8], "E2B_B32")
    for col in T.unroll(4):
        x  = T.simd.vld(p[r*4, col*16])                 # 一个 256B 寄存器
        rm = T.simd.vmax(rm, x, masks[col], mode="MODE_MERGING")
    reduced = T.simd.vcgmax(rm)                          # 分组最大值归约
    even, odd = T.simd.vdintlv(reduced, reduced)
    rmax = T.simd.vmax(even, odd)                        # 两两合并
    repeated, _ = T.simd.vintlv(rmax, rmax)
    T.simd.vsts(maxima[r*8], repeated, eight)            # 复制存储（8 lane）
```

关键点：

- **`p` 是 L0C 分形排布**（`make_ascend_l0c_layout`），逻辑 `(m,n)` 映射到 `[n/16, m/16, m%16, n%16]`。因此**一个 256B 向量寄存器连续读出来的是“4 个 head × 16 个 token”**，而不是“1 个 head × 64 个 token”。**【源码确认】**布局公式来自 `tilelang/layout/ascend.py` 的 `make_ascend_l0c_layout` 文档。
- **`vcgmax`（grouped max）** 正是为此准备的：一条指令完成寄存器内的分组归约，比 `vcmax` 的整寄存器归约更细粒度。
- **`MODE_MERGING`**：不满足掩码的 lane 保留旧值，从而“无效 token 不参与最大值”。
- **复制存储**：`vintlv(rmax,rmax)` + `PAT_VL8` 把每个 head 的最大值复制成 2 份。因为 `for r in 8` 每次覆盖 **4 个 head**（`r*4 .. r*4+3`），4 head × 2 份 = 8 lane，正好写满 `maxima[r*8 : r*8+8]`；8 次迭代共 32 head × 2 份 = 64 个槽位，与 `maxima/sums/scaling_max/...` 的长度 64 完全对上。这是**用空间换指令数**：不生成为每个 head 单独的广播指令，后续 64 lane 全宽读取即可直接拿到每行的标量。

### 3.8.3 条件重标定（lazy rescale）——本实现最重要的算法优化

```python
new_max = T.simd.vld(maxima[0])
factor  = T.simd.vdup(0.0, "float32")
chosen_max = new_max
if not first:
    diff        = T.simd.vsub(new_max, old_scale_max)
    greatest    = T.simd.vcmax(diff)                  # 标量：本轮最大增长量
    broadcast   = T.simd.vdupv(greatest)
    rescale     = T.simd.vcmps(broadcast, 6.0 / scale, op="gt")
    chosen_max  = T.simd.vsel(new_max, old_scale_max, rescale)
    factor      = T.simd.vexpdif(T.simd.vmuls(old_scale_max, scale),
                                 T.simd.vmuls(chosen_max, scale))
    T.simd.vsts(delta[0], greatest, one)              # 供 PV 阶段判断
T.simd.vsts(factors[0], factor)
T.simd.vsts(scaling_max[0], chosen_max)
```

语义：

- **只有当新的 block 最大值比旧运行最大值大出 `6/scale`（即缩放后差 6）时**，才把 `chosen_max` 更新为新值，并计算重标定系数 `factor = exp((m_old - m_new)·scale)`；
- 否则**沿用旧最大值**，`factor = exp(0) = 1`，**完全跳过累加器重标定**；
- `delta[0] = greatest` 通过 SS（scalar buffer）传给 PV 阶段的 `ss[sid]`（kernel.py#L684），PV 据此决定走 `scale_output_vf` 还是直接累加。

**【原理解释】** 这是对标准 online softmax 的量化友好改造：

- BF16 只有 8 位尾数，把“最大值波动小于 6（自然对数单位，相当于概率权重比 < e^6 ≈ 403）”的偏差留着不修，最终概率的归一化误差仍在可接受范围；
- 收益是**绝大多数 tile 不需要重标定**，从而避免“把 128 KiB 的 L0C 累加器搬出 → 乘系数 → 搬回”这条昂贵路径；
- 代价是数值上不再严格等价，所以验证方式只能是 `run_*` 与 FlashMLA 参考逐元素比对（`rtol=2.01/128`，`run_decode.py`）。

> 注意：`scale_output_vf` 里的乘法因子 `factors` 是**按 head 存的**（每个 head 一个 factor），所以 `vld(factors[r*2], "BRC_B32")` 用广播读一次即可复用于 64 个 lane。

### 3.8.4 exp、求和、转 BF16 概率

```python
for r in T.unroll(4, unroll_factor=1):
    for rr in T.unroll(2):
        rmax2[rr] = T.simd.vmuls(T.simd.vld(scaling_max[r*16 + rr*8], "E2B_B32"), scale)
    for pair in T.unroll(2):
        for cc in T.unroll(2):
            for rr in T.unroll(2):
                x    = T.simd.vld(p[r*8 + rr*4, (pair*2+cc)*16])
                prob = T.simd.vexpdif(T.simd.vmuls(x, scale), rmax2[rr], masks[pair*2+cc])
                rsum2[rr] = prob if first else T.simd.vadd(rsum2[rr], prob)
                packed2[rr, cc] = T.simd.vcvt(prob, "bfloat16", full, part=cc)
        merged0 = T.simd.vadd(packed2[0,0], packed2[0,1])
        merged1 = T.simd.vadd(packed2[1,0], packed2[1,1])
        col0, col1 = T.simd.vdintlv(merged0, merged1)
        T.simd.vsts(s[r*8, pair*32],     col0)
        T.simd.vsts(s[r*8, pair*32+16],  col1)
    for rr in T.unroll(2):
        reduced_sum = T.simd.vcpadd(T.simd.vcgadd(rsum2[rr]))
        repeated_sum, _ = T.simd.vintlv(reduced_sum, reduced_sum)
        T.simd.vsts(sums[r*16 + rr*8], repeated_sum, eight)
if not first:
    updated_sum = T.simd.vadd(T.simd.vmul(old_sum, factor), current_sum)
    T.simd.vsts(sums[0], updated_sum)
```

- **`vexpdif(a, b)`** = `exp(a - b)` 的融合指令：一条指令同时完成减法和指数（`simd.py` 文档明确 “Fused exp-sub”，仅支持 f32 同宽）。
- **`vcvt(..., part=0/1)`**：把 64 个 f32 分两次转成 bf16，再用 `vadd` **“拼”** 成 128 lane 的 bf16 向量（bf16 寄存器里两个半区独立），这是常见技巧：同一寄存器用 `part` 分别写低/高半区。
- **`s` 用 `compact_nz` 布局**：概率随后要 `T.copy(s[:32,:], s_l1[...])` 进 L1 给 Cube 用，直接按 NZ 生产可省一次重排（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L575)）。
- **`sums` 更新**：`ℓ_new = ℓ_old · factor + Σ exp(...)`，与 §1.1.4 的公式完全一致。

### 3.8.5 收尾：denorm / LSE / Max（`k == nb-1`）

```python
rmax, _ = T.simd.vdintlv(vld(maxima[0]), vld(maxima[0]))
smax, _ = T.simd.vdintlv(vld(scaling_max[0]), vld(scaling_max[0]))
rsum, _ = T.simd.vdintlv(vld(sums[0]), vld(sums[0]))
invalid  = T.simd.vcmps(rmax, -3.4e38, op="eq")           # 全无效 → -inf
maximum  = T.simd.vmuls(rmax, scale)
scaling  = T.simd.vmuls(smax, scale)
logsum   = T.simd.vadd(T.simd.vln(rsum), scaling)
denom    = rsum
if sink: denom = T.simd.vadd(denom, T.simd.vexpdif(T.simd.vld(attn_sink[0]), scaling))
reciprocal = T.simd.vdiv(1.0, denom)
T.simd.vsts(denorm[0], T.simd.vsel(0.0, reciprocal, invalid))
T.simd.vsts(maxima[0], T.simd.vsel(-inf, maximum, invalid))
T.simd.vsts(sums[0],   T.simd.vsel(+inf, logsum, invalid))
```

- **attention sink** 的实现：`denom += exp(sink - m·scale)`，即把 sink 当作一个“永远存在的额外 token”，其分数为 `sink`。这样即使用户的 top-k 全部无效，也不至于除零（`denorm=0` 时输出 0）。
- **无效行**约定：`Max = -inf`、`LSE = +inf`、`denorm = 0`（与测试期望一致，见 `test_flashmla.py:71-72`）。
- **LSE 输出**：`sums` 在结束前被覆写成 LSE，然后 `T.copy(sums[:32], LSE[qidx, sid*32:sid*32+32])`（kernel.py#L597）。

## 3.9 输出：重标定与最终归一化

### 3.9.1 `scale_output_vf`（中间重标定）

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L155-L164)）：

```python
for r in T.unroll(32, unroll_factor=1):
    factor5 = T.simd.vld(factors[r * 2], "BRC_B32")     # 每 head 一个标量，广播
    for j in T.unroll(2):
        cur = T.alloc_var("float32x64", init=T.simd.vld(out[r, j*64]))
        if add:
            old = T.simd.vld(accum[r, d*128 + j*64])
            cur = T.simd.vadd(old, cur)                 # accum*factor + new
        T.simd.vsts(accum[r, d*128 + j*64], T.simd.vmul(cur, factor5))
```

- `out` 是刚由 `dual_copy` 从 `cpv[d]` 落下的 128 维新块（32 head × 128）。
- `accum` 是“已经搬出 L0C、并且已经被 `factor` 归一化”的历史累加器。
- **注意乘法位置不同**：`add=True` 时是 `(old + new) * factor`；**这要求 old 也乘了 factor，等价于把历史的 factor 累积下去**。因此每次重标定都必须是“全量”的（`factor` 里已经含了相对 `chosen_max` 的比例）。

### 3.9.2 `final_output_vf`（最终归一化 + BF16 打包）

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L167-L189)）：

```python
for r in T.unroll(16, unroll_factor=1):
    for rr in T.unroll(2):
        norm = T.simd.vld(denorm[r*2 + rr], "BRC_B32")
        for cc in T.unroll(2):
            x = T.simd.vld(out[r*2+rr, cc*64])
            if add: x = T.simd.vadd(x, T.simd.vld(accum[r*2+rr, d*128+cc*64]), mask32)
            scaled = T.simd.vmul(x, norm, mask32)
            packed[rr, cc] = T.simd.vcvt(scaled, "bfloat16", mask32, part=rr)   # 实际代码按 rr==0/1 分支写 part=0/1
    merged0 = T.simd.vadd(packed[0,0], packed[1,0], mask16)
    merged1 = T.simd.vadd(packed[0,1], packed[1,1], mask16)
    row0, row1 = T.simd.vdintlv(merged0, merged1)
    T.simd.vsts(final[r*2,     d*128], row0, mask16)
    T.simd.vsts(final[r*2 + 1, d*128], row1, mask16)
```

**“打包进前半部分”的内存复用技巧**【原理解释】：

- `accum` 是 `(32,512)` f32（64 KiB）；`final = T.view(accum, (32,1024), "bfloat16")` 是同一块内存的 bf16 视图。
- 512 个 f32 的字节数 = 1024 个 bf16，所以**一行 f32 累加器的前 512 个 bf16 位置只能装下 512 个 bf16（=256 个 f32 的字节）**。
- 因为 `d` 从 0 到 3 顺序处理，`d` 的写入区（fp32 的 `[d*64, d*64+64)`）总是落在**已经消费过的更早 `d` 的读区**里，所以不会破坏尚未使用的数据。源码注释也明说：“Pack consumed FP32 chunks into the row's first 512 BF16 elements.”（kernel.py#L350-L352）。
- 结果是**不需要额外 64 KiB 的 BF16 输出缓冲**——在 UB 紧张的 prefill 路径上这是关键（§3.2 的 UB 预算）。

### 3.9.3 写回 GM

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L650-L663)）：

```python
if last_output:
    for d in T.Pipelined(4, num_stages=2):
        T.dual_copy(cpv[d], out, unit_flag_ctrl=3)
        final_output_vf(add=(emitted > 0), d, denorm, out, accum, final)
        if not decode:
            T.copy(final[:, d*128:(d+1)*128],
                   O[qidx, sid*32:sid*32+32, d*128:(d+1)*128])   # 每个 d 立即写出
    if decode:
        T.copy(final[:, :512], O[qidx, sid*32:sid*32+32, :])      # 一次性写整行
```

- **prefill**：4 个 d 各自独立写回（`d*128` 个 bf16 对应 128 个 V 维），可与下一个 d 的归一化重叠；因此需要给 `accum` 声明 4 个独立子区间的事件（`T.annotate_manual_multi_buffer({accum: 4})`，kernel.py#L394-L397）。
- **decode**：整行 `final[:, :512]` 一次拷出，因为 decode 的 UB 预算被 `raw8` 占满，无法做 4 路细粒度流水。

## 3.10 流水线组织：`T.Stage` 与显式版本

**【源码确认】** 外层 `T.Pipelined` 的每个 `T.Stage(n)` 指定该语句所属的**逻辑流水相位**：

| 代码位置 | Stage 表达式 | 语句 |
|---|---|---|
| kernel.py#L496 | `2 + q_lead_shift` | decode 反量化 / prefill ND→NZ + `nz → kv_l1_{sid}` |
| kernel.py#L523 | `4 + q_lead_shift` | `Q → aq`、`kv → bq`、MAD（QK）、`dual_copy`、softmax、`s → s_l1` |
| kernel.py#L599 | `q_lead_shift - (1 if extra_metadata_lead else 0)` | `load_metadata` |
| kernel.py#L616 | `5 + q_lead_shift` | PV：`s_l1 → aq`、`kv → bv`、MAD（PV）、重标定 |
| kernel.py#L665 | `q_lead_shift + (0 if extra_metadata_lead else 1)` | `gather_kv` |
| kernel.py#L681 | `4 + q_lead_shift` | `ss[sid] = delta[0] > 6/scale`（标量握手） |

配合 `num_stages = 6 + q_lead_shift`（kernel.py#L455），含义是：**流水线里最多有 `6 + q_lead_shift` 个迭代同时在飞**，各阶段按编号从小到大的顺序被“提前”发起。

**【原理解释】** 编号越小越早发起，因此：

- `load_metadata`（最小）最早，`gather_kv` 紧随其后；
- 反量化/ND→NZ 在 `2`，需要 gather 的结果；
- QK 在 `4`、PV 在 `5`，是最后的消费者；
- `q_lead_shift = nb - 4`：当 `nb` 较大（KV tile 多）时，把 QK/PV 整体后移，从而**加大 Q 预取与元数据预取的领先距离**，让 DMA 有更多时间提前跑。

`annotate_buffer_versions` 里的版本数与“生产者到消费者的迭代距离”基本对应（例如 `kv_l1_* = 4`、`aq/bq = 4`、`s_l1 = 2`、`out/factors/denorm = 2`、`smaller/larger = 5~6`），这样生产者可以写第 v+1 份，而消费者还在读第 v 份，互不干扰。

## 3.11 Q 预取与手动多缓冲

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L50-L54)、#L392-L393、#L459-L460）：

```python
q_prefetch = pipeline_stages and 4 <= nb <= 15      # 每 2*nb 次迭代（两个 query job）重复
q_slots = 2 if q_prefetch else 1
q_lead_shift = nb - 4 if q_prefetch else 0
...
if q_prefetch:
    T.annotate_manual_multi_buffer({q_l1: 2 * nb})   # 逻辑子区间，不增加物理副本
...
if q_prefetch and k == 0:
    T.copy(Q[qidx, :, :], q_l1[job % q_slots, :, :])
```

- 注释（kernel.py#L50-L51）："Explicit query slots repeat every 2*nb lexical KV iterations. The two AIC Q ownership directions need 2*(nb+1) mutex IDs, capped at 32." —— 也就是 **Q 的两个槽位配合 AIC 的两个“所有权方向”，需要的同步事件数是 `2*(nb+1)`，上限 32 个**。
- 因此 `q_prefetch` 只在 `nb ≤ 15`（即 `2*(15+1)=32`）时开启；`nb=16` 时退回单槽（测试 `test_query_prefetch_boundaries` 的 `nb` 参数正好覆盖 5 / 15 / 16 三个边界，见 [test_flashmla.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/test_flashmla.py#L117-L134)）。
- `annotate_manual_multi_buffer({q_l1: 2*nb})` 只声明“逻辑子区间”而不复制物理内存：`q_l1` 仍然是 2 个物理槽（128 KiB），但每个槽被切成 `nb` 份用于事件跟踪。

**【原理解释】** 这是一个非常“硬件感知”的设计：**同步事件（mutex/flag）是稀缺资源**（dav-3510 片内 8 个 flag、跨核 16 个，超限会被 `RewriteFlagToBuf` 溢出到共享 mutex 池）。Q 预取能带来的收益必须与事件开销权衡，于是用 `nb` 作为开关条件，把“收益/开销”的比值控制在阈值之上。

---

# 4. TileLang 编程模型

本章只解释**当前 FlashMLA 真正用到**的机制，并严格区分“TileLang 抽象”与“Ascend 硬件实体”。

## 4.1 Tile 与分块计算

### 4.1.1 Tile 是什么

**【原理解释】** 在 TileLang 里，**Tile 不是一个线程块，而是一个“缓冲区上的逻辑子区域”**：`buf[i0:i1, j0:j1]` 这样的 `BufferRegion`，再叠加一个 `Layout`（逻辑索引 → 物理索引的映射）。一个 Tile 可以有三种“身份”：

1. **搬运粒度**：`T.copy` 的源/目的区域；
2. **计算粒度**：`T.gemm` 的 A/B/C 操作数区域；
3. **并行粒度**：`T.MixedKernel` / `T.Pipelined` 划分出的任务单元。

TileLang 编译器负责把 Tile 落到具体硬件：搬运 → DMA 描述符；GEMM → Cube 的 MAD 指令；标量/向量 → AIV 的 SIMD 微指令。

### 4.1.2 本 Kernel 的分块方案

| 维度 | 切法 | 原因 |
|---|---|---|
| Query token (`nq`) | 每个 Block 以 32 为步长，**每次处理 1 个 query token** | 一个 token 的 Q 就有 64 head × 512 = 64 KiB，UB/L1 无法再装第二个 |
| Head (`H=64`) | **不切**（整体进 L0A）；AIV 侧按 32 切 | QK 的 M 维必须 ≥ 16 才有 Cube 效率，64 正好是 4 个 fractal 行块 |
| KV token（一个 tile） | **64 个**（由索引给出） | 64 = Softmax 掩码 4×16 / AIV 2×32 / L0B 的 N=64，且是 `topk` 的最小分块单位 |
| D / K 维 (`512`) | **4 × 128**（`for d in Pipelined(4)`） | L0A/L0B 各 64 KiB，128 维切片 = 16 KiB/版本 × 4 版本刚好填满 |
| V 输出维 (`512`) | **4 × 128**（4 个 L0C 累加器） | L0C 256 KiB，4×64×128×4B = 128 KiB 可常驻 |

**【源码确认】** 这些数字直接读自 kernel.py：`T.MixedKernel(min(nq,32))`（#329）、`d*128:(d+1)*128`（#529）、`cpv = T.alloc_l0c((4,64,128), ...)`、`s (32,64)`。

### 4.1.3 Tile 大小如何影响效率

**【原理解释】**

- **Cube 的 M/N 必须是 16 的倍数**（分形 16×16）。`M=64, N=64, K=128` 使一次 MAD 处理 64×64×128，即 128 条 16×16×16 的基本块运算，Cube 处于“吃饱”状态。
- **K=128 而不是 512**：K 越大，L0A/L0B 占得越多，多缓冲版本就越少 → 流水线更容易断流。128 是“够大以摊薄指令开销，够小以容纳 4 版本”的折中。
- **KV tile=64**：如果再大（128），`p` 就要 64 KiB → UB 放不下；如果再小（32），softmax 的 `vcgmax/vcgadd` 归约开销占比上升，且 KV 记录只有 528B，DMA 效率会下降。

## 4.2 Layout：数据布局

### 4.2.1 为什么需要 Layout

**【原理解释】** 同一个逻辑张量 `(M, N)`，在不同硬件单元眼里有不同的“最优物理排布”：

- **DMA（ND2NZ）** 与 **Cube**：要求 K 维按 32B（16 个 bf16）成块，块内连续、块间按 MN 跳 —— 即 “NZ / 分形”；
- **Fixpipe（L0C→UB）**：按 16×16 的 fractal 块输出；
- **向量单元**：希望 256B 一次读满，跨行不跨块。

TileLang 的做法是：**逻辑形状不变，注解一个 `Layout`，编译器据此改写所有地址计算**。所以 Kernel 里 `p` 仍然写作 `p[head, token]`，但物理上它是 `[token/16, head/16, head%16, token%16]`。

### 4.2.2 本 Kernel 使用的 Layout 与物理映射

**【源码确认】**（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L378-L391)）：

| Buffer | Layout | 物理索引公式 | 谁写 / 谁读 |
|---|---|---|---|
| `q_l1`, `kv_l1_*`, `s_l1` | `major_k` | `(a,b) → [b/16, a/16, a%16, b%16]` | DMA/UB 写；Cube 读 |
| `aq`, `bq` | `major_k` | 同上 | Cube 读写（L0A/L0B） |
| `bv`（`bq` 的视图） | `major_mn` | `(a,b) → [b/16, a/16, a%16, b%16]`（但语义是“输出轴连续”） | Cube 读，PV 的 B |
| `p` | `l0c` | `(m,n) → [n/16, m/16, m%16, n%16]` | Fixpipe 写；AIV 读 |
| `nz`, `s` | `compact_nz` | 32B 块连续、块间按行 | AIV 用 `vsstb` 写；DMA 读 |

**【原理解释】** 几个直接影响：

1. `major_k` 让 Cube 的“一次读 32B”永远连续，DMA 不需要做转置；
2. `p` 采用 L0C 布局后，`dual_copy` 可以纯粹按“块拷贝”实现，不做重排；
3. 但也带来代价：**AIV 读 `p` 时必须按 4 行 × 16 列的方式组织寄存器**（§3.8.2），这就是 softmax 代码看起来“奇怪”的根源 —— 它是在适配 Cube 的输出布局，从而换取零重排。

### 4.2.3 一个 Buffer 多个 Layout：`T.view`

**【源码确认】** `bv = T.view(bq, shape=(64,128))` 后给 `bv` 注解 `major_mn`：

- `bq`/`bv` 共享同一块 L0B 物理内存；
- `annotate_layout` 的文档明确规定“**视图共享存储、不共享布局**，注解不会搬运或转置已有数据，生产者必须按消费者所需的表示写入”（[annotations.py](file:///d:/Jimmy/workSpace/tilelang-asc/tilelang/ascend/language/annotations.py#L33-L47)）；
- 因此 `bq` 里的同一份 KV 数据，**同时满足**“QK 的 K 连续”和“PV 的 V 连续”——因为 MLA 里 K 与 V 是同一个 512 维向量，两种“连续”指的是同一个物理顺序。

## 4.3 Pipeline 与异步执行

### 4.3.1 朴素写法为什么慢

**【原理解释】** 一次迭代的天然依赖链是：

```
DMA 取索引 → DMA 取 KV → 向量反量化/重排 → DMA 送 L1 → Cube QK → Fixpipe 落 UB
→ 向量 softmax → DMA 送 L1 → Cube PV → Fixpipe 落 UB → 向量归一化 → DMA 写回
```

若顺序执行，每一段都在等上一段结束，DMA 与 Cube、Vector 完全串行，硬件利用率极低。

### 4.3.2 本 Kernel 的三层重叠

**（1）迭代间软件流水（`T.Pipelined` + `T.Stage`）**

```python
for step in T.Pipelined(..., num_stages=6 + q_lead_shift, annotations={"enable_offset": True}):
    with T.Stage(2 + q_lead_shift): ...   # 反量化 / ND→NZ
    with T.Stage(4 + q_lead_shift): ...   # QK + softmax
    with T.Stage(5 + q_lead_shift): ...   # PV
    with T.Stage(q_lead_shift + 1): ...   # gather
```

- `num_stages` 决定“同时在飞的迭代数”；
- `T.Stage(n)` 告诉编译器这条语句属于第 n 个逻辑相位，编译器的 `InsertSync` + `MaterializeMultiBuffer` 据此插入事件、分配缓冲版本；
- `annotations={"enable_offset": True}` 允许编译器用**偏移寻址**（同一块缓冲 + 版本偏移）代替多份独立缓冲。

**（2）段内流水**

- `for d in T.Pipelined(4, num_stages=4)`：QK 的 4 个 K 段全流水；
- `for d in T.Pipelined(4, num_stages=2)`：PV/输出 4 段两级流水。

**（3）硬件级异步单元**

- `unit_flag_ctrl`：MAD 完成信号直接驱动 Fixpipe，省掉“Cube 完成后发事件、Vector 等事件”的往返；
- `T.Task()`：把“两次 L1→L0 拷贝 + 一次 MAD”打包成一个任务单元，调度器把它们当作一个不可拆的原子段，减少同步点；
- `dual_copy`：一次 L0C→UB 拷贝由硬件分发给两个 AIV，避免 Cube 侧写两遍。

### 4.3.3 是否多级/双缓冲

**【源码确认】** 是，且是**显式声明**的多级多缓冲（[kernel.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/kernel.py#L398-L440)）：

| 缓冲 | 版本数 | 依据 |
|---|---|---|
| `kv`, `raw8`, `raw4`（UB） | 3 | gather（stage 0/1）→ 反量化（stage 2）→ UB→L1 |
| `nz` | 1 | 反量化后立刻被 DMA 取走（stage 2 内） |
| `kv_l1_0/1` | 4 | 生产（stage 2）→ Cube 消费（stage 4），跨度 2 + 抖动 |
| `q_l1` | 1（2 个显式槽） | 手动多缓冲 `2*nb` 子区间 |
| `aq`, `bq` | 4 | inner `Pipelined(4, num_stages=4)` |
| `s_l1` | 2 | softmax 写 → PV 读 |
| `out`, `factors`, `denorm` | 2 | 重标定/输出两级流水 |
| `smaller`, `larger` | 5 | 索引预取跨度大于 4 |
| `p`, `s`, `accum`, `cq`, `cpv` | 1 | 单消费者、或必须长期保活 |

**注意**：这些版本既可以是编译器自动推断的（`annotate_buffer_versions("auto")`），也可以是显式数字。**本 Kernel 全部显式**，因为在 L0A/L0B 已经“刚好塞满”的情况下，任何自动推断的偏差都会直接导致分配失败。

### 4.3.4 如何隐藏访存延迟

**【原理解释】** 三个层面同时生效：

1. **时间上**：6~21 级流水让第 i 次迭代的 DMA 与第 i-4 次迭代的 Cube 并行；
2. **空间上**：`kv_l1_0/_1` 用“两个 AIV 各自一份 L1”把一条 DMA 流拆成两条，带宽翻倍（每个 AIV 有自己的 MTE）；
3. **机制上**：`unit_flag` 与 `dual_copy` 消除 Cube→Vector 的显式等待。

## 4.4 并行计算模型

### 4.4.1 执行层次（与 CUDA 的关键差异）

| TileLang / Ascend 概念 | 对应实体 | 与 CUDA 的类比（**仅供理解，不等价**） |
|---|---|---|
| `T.MixedKernel(N)` 的 Block | 一个 AI Core 组（1 AIC + 2 AIV） | 一个“超级 block”，内部异构 |
| `bx` | AI Core 序号 | `blockIdx.x` |
| `sid` | 子块号（AIV0/AIV1） | 类似 `warp_id`，但**拥有独立 UB 与独立 DMA 引擎** |
| `T.Cube()` 区 | AIC 上执行（Cube 单元） | 类似 tensor core 专用 warp |
| `T.Vector()` / `T.SimdVF()` 区 | AIV 上执行（向量单元） | 类似 CUDA core warp，但寄存器是 2048-bit |
| 无“线程/线程束”概念 | AIV 内部是单指令流 + 向量化 | **不能**用 `threadIdx` 思维理解 |

**【源码确认】** `T.MixedKernel` 的实现里，`cthread`（子块维）就是 `sid`；`lower_scheduled_tir.cc:693-751` 会把一个 Kernel 拆成 `"CUBE"` 与 `"VECTOR"` 两个 SBlock，codegen 生成 `__mix__(1,2)` 入口。

### 4.4.2 任务如何划分

1. **核间**：`bx` 切 query token（步长 32）；
2. **AIC vs AIV**：GEMM 全在 AIC，softmax/反量化/归一化全在 AIV；
3. **AIV0 vs AIV1**：KV 各搬 32 个 token、softmax 各算 32 个 head、输出各写 32 行。

**【源码确认】** KV 的切分在 `gather_kv` 里由 `sid` 决定（`smaller[sid*16 + i]`，每 AIV 16 对 = 32 token），落到 `kv_l1_0` / `kv_l1_1`（kernel.py#L519-L522）；softmax 结果写 `s_l1[sid*32 : sid*32+32]`（kernel.py#L575）。

### 4.4.3 跨核同步与竞争规避

**【源码确认】** 三类同步，全部由编译器生成：

1. **片内事件**：`tl.ascend_set_flag/wait_flag`（`hard_event`, `event_id`）→ codegen `asc_sync_notify/asc_sync_wait(pipe_src, pipe_dst, event_t)`；
2. **跨核同步**（AIC↔AIV）：`tl.ascend_cross_core_set_flag/wait_flag(mode_id, pipe, flag_id)` → `asc_sync_<scope>_arrive/_wait`；
3. **标量握手**：`ss[sid]`（SS pool，3 KiB）——Cube 侧算出的“是否需要重标定”由 AIV 读取，属于**极小数据量的跨单元通信**，用片上 SRAM 而不是向量寄存器（kernel.py#L577、#L684）。

**避免资源竞争的三个设计**【源码确认】：

- **私有 L1**：`kv_l1_0` 与 `kv_l1_1` 物理分离，两个 AIV 的 DMA 互不重叠；
- **按行分割写**：两个 AIV 写 `s_l1` 的不同 32 行，无需原子操作；
- **快照式索引**：`smaller/larger` 在 tile 开始时快照（§3.4），避免索引组被下一组覆盖。

> 若把 CUDA 的 “shared memory + `__syncthreads()`” 套过来会完全误解本实现：这里**没有 barrier 语义的统一共享内存**，而是“按地址划分所有权 + 事件计数”的模型。

## 4.5 TileLang API 使用清单

| API / 语法 | 源码位置 | 功能 | 在算子中的作用 | 对性能的影响 |
|---|---|---|---|---|
| `T.MixedKernel(N)` | kernel.py#329 | 声明“1 AIC + 2 AIV”的混合核网格 | 整个并行骨架 | 决定并行度上限（≤32 核组） |
| `T.alloc_shared / alloc_l1 / alloc_l0a / alloc_l0b / alloc_l0c` | #331-#369 | 在指定物理池分配缓冲 | 所有片上数据驻留 | 直接决定多缓冲深度 |
| `T.alloc_var` | #L189 等 | 标量/向量临时变量（寄存器） | 行最大值、行和、`n_burst` 等 | 避免额外内存 |
| `T.Pipelined(n, num_stages=...)` | #455, #528, #630 | 软件流水循环 | 迭代间/段间重叠 | 决定延迟隐藏能力 |
| `T.Stage(n)` | #496, #523, #599, #616, #665, #681 | 标注逻辑流水相位 | 生成同步与版本 | 相位错位会直接串行化 |
| `T.SimdVF()` | #79, #156, #168, #207, #225, #446, #507, #536, #579 | 向量融合区（编译为 CCE MicroAPI） | softmax/反量化/归一化 | 融合后无中间 UB 往返 |
| `T.Task()` | #530, #624 等 | 把若干语句合成一个调度原子任务 | 两次 L1→L0 + 一次 MAD | 减少同步点、提高 Cube 占用 |
| `T.copy(src, dst, ...)` | 全篇 | 带布局/DMA 提示的搬运 | GM↔UB↔L1↔L0 | `l0_pitch`/`l2_cache_ctrl` 直接影响带宽 |
| `T.dual_copy(src, dst)` | #534, #636, #659 | L0C→UB 按 M/N 分发给两个 AIV | 分数/输出落盘 | 一次搬运服务两个核，省一半 Fixpipe |
| `T.gemm(a, b, c, transpose_B=..., clear_accum=..., unit_flag_ctrl=...)` | #533, #689 | Cube MAD | QK / PV 的全部算力 | `unit_flag` 决定是否需要显式同步 |
| `T.view(buf, shape, dtype)` | #337 | 同存储不同形状/布局的视图 | `bv` 复用 `bq`、`final` 复用 `accum` | 零拷贝复用，节省 64 KiB UB |
| `T.StridedTensor(shape, strides, dtype, data=...)` | #252, #311 | 对底层缓冲建带 stride 的视图 | 把 KV 字节流看成“token × 2 × 528” | 让随机 gather 变成一次 DMA |
| `T.assume(cond)` | #266-#267 | 给编译器的假设 | 抑制 burst 守卫分支 | codegen workaround，勿当真值 |
| `T.annotate_layout({...})` | #378 | 为每个视图指定物理布局 | NZ/fractal 布局 | 决定能否零重排 |
| `T.annotate_buffer_addresses({...})` | #370 | 固定缓冲基址 | L1 四块 128 KiB 对齐 | 常数偏移寻址、防碎片 |
| `T.annotate_buffer_versions({...})` | #398 | 显式多缓冲版本数 | 全 Kernel 的流水深度 | 版本不足 → 结构冒险 |
| `T.annotate_manual_multi_buffer({...})` | #393, #397, #442 | 逻辑子区间多缓冲（不复制物理） | Q 槽位、`accum` 的 4 段、索引组 | 用少量事件换流水，事件数有上限 |
| `T.set_mmad_direction("m"/"n")` | #527, #619 | 配置 MAD 的主方向 | QK 用 m，PV 用 n | 影响 L0C 的写回顺序 |
| `T.simd.*`（`vld/vsts/vsstb/vgather2/vcgmax/vcgadd/vcpadd/vexpdif/vcvt/vintlv/vdintlv/vsel/vci/...`） | 全篇 | CCE MicroAPI 微指令 | softmax、反量化、ND→NZ、打包 | 决定 Vector 侧指令数 |
| `T.reinterpret(dtype, vec)` | #199, #220 | 按位重解释 | int32↔uint32、f32→bf16 打包 | 避免数据搬运 |
| `T.if_then_else` / `T.Cast` | 多处 | 标量条件/类型转换 | burst 数、边界处理 | 标量开销可忽略 |

### 4.5.1 关键 API 示例解读

**（1）`T.copy`：一次搬运可以携带 4 类硬件提示**

```python
T.copy(kv_l1_0[:, d*128:(d+1)*128], bq[:32, :], l0_pitch=4)   # L1 → L0B
T.copy(main_pairs[safe_lo, :n_burst, :], raw8[i*2:i*2+n_burst, :528],
       l2_cache_ctrl=gather_cache_policy)                     # GM → UB（随机 gather）
```

- 第 1 行：`l0_pitch` 告诉代码生成“目的端 L0 的行 pitch”（以 16 元素块计），因为 L0B 的行宽（128）与源行宽（512 的一段）不同，必须显式指定；
- 第 2 行：`l2_cache_ctrl` 选择 L2 的分配策略（`"normal_lv"` 正常分配 / `"notalloc_clean"` 不占用 L2 并清理），直接影响**随机 gather 的 L2 命中率**。

**（2）`T.StridedTensor`：把“随机地址”变成“一次 DMA”**

```python
main_pairs = T.StridedTensor((kv_storage_bytes // 528, 2, 528),
                             (528, stride * 528, 1), "uint8", data=KV.data)
T.copy(main_pairs[safe_lo, :n_burst, :], raw8[i*2:i*2+n_burst, :528])
```

- 形状 `(token 数, 2 行, 528 字节)`，stride `(528, stride*528, 1)`；
- `stride` 是运行期标量（`hi - lo`），所以**每个 token 对的地址都是动态的**，但描述符模式固定为“2 行 × 528B”；
- 这一步把“64 个离散 token”变成 32 条规则 DMA，是稀疏 gather 能跑满带宽的前提。

**（3）`T.gemm` 的 `unit_flag_ctrl`**

```python
T.gemm(aq, bq, cq, transpose_B=True, clear_accum=d == 0,
       unit_flag_ctrl=T.if_then_else(d == 3, 3, 2))
```

- `clear_accum=True` → 本段先清零再累加（K 轴第 0 段）；
- `unit_flag_ctrl=2/3` → 让 MAD 的完成标志直接参与 Fixpipe 的事件链：`2` 表示“中间段，继续流水”，`3` 表示“最后段，触发下游消费”；
- 效果：**省掉每条 MAD 后的一次 `asc_sync_wait`**，在 4 段 × 每 tile 都执行的情况下，节省的同步指令非常可观。

---

# 5. 昇腾 A5（dav-3510）硬件架构

> **重要前提**：本仓库没有 Ascend 950 的完整公开规格表（`docs/` 与根 README 只声明“支持 Ascend 950”）。本章只写**代码中可验证**的部分，并用【未确认】显式标注无法从源码证实的内容。**不要**把 910B/310P 的参数直接套到 A5 上。

## 5.1 计算单元的组织

| 概念 | 说明 | 证据 |
|---|---|---|
| AI Core | 一个“AIC + 2×AIV”的异构组合，是调度与内存层次的基本单位 | 【源码确认】codegen 对 dav-3510 生成 `__global__ __mix__(1, 2)`，注释写明“物理 1:2 组”（`src/ascend/codegen/codegen_ascend.cc:355-369`） |
| AIC（AI Cube Core） | 负责矩阵乘（Cube/MAD）与 Fixpipe 搬出 | 【源码确认】`T.gemm` 全部落在 `"CUBE"` SBlock |
| AIV（AI Vector Core） | 负责向量运算（SIMD MicroAPI）、反量化、softmax、数据重排 | 【源码确认】`T.SimdVF()` / `T.Vector()` 落在 `"VECTOR"` SBlock |
| Vector 位宽 | **2048 bit / 256 B** 的向量寄存器；f32 = 64 lane、bf16 = 128 lane | 【源码确认】simd.py 的 lane 计算（`f32`→64、`bf16`→128）与 `tl_templates/ascend/simd_inst.h` 的 `vector_f32`；SKILL 文档写 “2048-bit vectors / CCE MicroAPI” |
| Cube 基本块 | 16×16×16 的 fractal 运算；L0 上按 16×16 组织 | 【原理解释】由 `major_k/l0c` 布局的 `%16` 分量与 `[16,16]` 尾维推得 |
| 一个 AIV 是否共享 AIC 的 L1 | **是**：`kv_l1_0/1` 就是同一块 L1 池的两个区间，被 AIC 读取 | 【源码确认】`T.alloc_l1` 属于 `shared.l1` 池，AIC 通过 `T.copy(l1→l0)` 消费 |

> 【未确认】整芯片有多少个 AI Core（Kernel 里 `T.MixedKernel(min(nq,32))` 的 32 是**代码里硬编码的上界**，很可能对应核数，但没有文档确认）；AIV 之间的物理互联方式；Cube 单周期 MAC 数。这些需要芯片手册或 `bisheng` 的 profile 才能确认。

## 5.2 存储层次

**【源码确认】** TileLang Ascend 后端在 `annotations.py:22-30` 里写死了六个物理池（注释直言“Physical pools on dav-3510”）：

```python
_BUFFER_PLACEMENT_SCOPES = {
    "shared.dyn": (32, 248 * 1024),      # UB（Unified Buffer），32B 对齐
    "shared.l1":  (512, 512 * 1024),     # L1，512B 对齐
    "shared.l0a": (512, 64 * 1024),      # L0A，64 KiB
    "shared.l0b": (512, 64 * 1024),      # L0B，64 KiB
    "shared.l0c": (1024, 256 * 1024),    # L0C，256 KiB
    "shared.ss":  (32, 3 * 1024),        # SS（Scalar/Status SRAM），3 KiB
}
```

由此得到的数据通路：

```mermaid
flowchart LR
    HBM["HBM / GM<br/>（KV cache、Q、Indices、输出）"]
    L2["L2 Cache<br/>（容量未确认）"]
    L1["L1 Buffer 512 KiB<br/>Cube 的输入暂存"]
    L0A["L0A 64 KiB<br/>A 操作数"]
    L0B["L0B 64 KiB<br/>B 操作数"]
    CUBE["Cube 单元<br/>16x16x16 MAD"]
    L0C["L0C 256 KiB<br/>FP32 累加器"]
    UB["UB 248 KiB<br/>AIV 工作区"]
    VEC["Vector 单元<br/>2048-bit SIMD"]
    SS["SS 3 KiB<br/>标量/状态"]
    HBM -->|"MTE2（DMA, gather）"| L2 -->|"MTE2"| UB
    UB -->|"MTE3（UB→L1）"| L1
    L1 -->|"MTE1（L1→L0A/L0B）"| L0A & L0B
    L0A & L0B --> CUBE --> L0C
    L0C -->|"Fixpipe（dual_copy）"| UB
    UB <--> VEC
    SS <--> VEC
    L2 -->|"MTE2（ND2NZ）"| L1
    UB -->|"MTE3"| HBM
```

> 【未确认】L2 的容量与延迟。代码只能证明“存在一个可被 `l2_cache_ctrl` 控制的缓存层”（`copy` 的 `l2_cache_ctrl` 参数与 `"normal_lv"`/`"notalloc_clean"` 两种策略），无法证明其大小。
> 【原理解释】以上层次是昇腾系列的通用设计：**GM/HBM → L2 → L1 → L0A/L0B → Cube → L0C →（Fixpipe）→ UB/GM**，其中 L1 是“Cube 的输入缓冲”，UB 是“Vector 的私有 SRAM”。A5 的差异主要体现在容量（L0C 256 KiB、UB 248 KiB）与 1 AIC : 2 AIV 的配比上。

## 5.3 数据搬运与流水线（Pipe）

**【源码确认】** 同步 Pass 生成的事件名直接暴露了硬件流水线的分类（`insert_sync.cc` → `codegen_ascend.cc:1377-1409`）：

| Pipe | 含义 | 本 Kernel 中的载体 |
|---|---|---|
| `PIPE_MTE1` | L1 → L0A/L0B | `T.copy(kv_l1→bq, l0_pitch=...)` |
| `PIPE_MTE2` | GM → L1 / GM → UB | gather（`main_pairs[...] → raw8`）、`Q → q_l1` |
| `PIPE_MTE3` | UB → GM / UB → L1 | `nz → kv_l1_*`、`final → O` |
| `PIPE_M` | Cube（MAD） | 两次 `T.gemm` |
| `PIPE_FIX` | L0C → UB/GM（Fixpipe） | `T.dual_copy` |
| `PIPE_V` | Vector（SIMD） | 全部 `T.SimdVF()` |
| `PIPE_S` | Scalar | 索引计算、burst 数、flag 操作 |

**【源码确认】** 同步机制：

- 片内：`asc_sync_notify/asc_sync_wait(pipe_src, pipe_dst, event_t)`，**片内只有 8 个 event**（`insert_sync.cc:2791` 报错文案 “dav-3510 limit of 8”）；
- 跨核（AIC↔AIV）：`asc_sync_<scope>_arrive/_wait(pipe, flag_id)`，**跨核 16 个 flag**；
- 超出上限时，`RewriteFlagToBuf` 把事件“溢出”到共享 mutex 池（`pipeline.py:200-203`）。

> 这解释了 Kernel 里那些“看起来为了省事件而写的”代码（§3.11 的 `2*(nb+1)` 上限、`unit_flag` 的 2/3 编码）：**事件是最稀缺的硬件资源**，甚至比内存更早成为约束。

## 5.4 计算与搬运如何并行

**【原理解释】** A5 的并行是“**流水线级并行 + 多引擎并行**”，不是 GPU 那种“大量线程按 warp 轮转”：

- 每个 AI Core 内，MTE1/MTE2/MTE3/M/FIX/V/S 是**独立的执行队列**，可以同时工作；
- 它们之间只有“事件 + 缓冲”的依赖，没有全局 barrier；
- 所以性能优化的本质是：**让每个队列都不空转，且队列之间的依赖尽可能少、尽可能晚**。

对应到本 Kernel（**【源码确认】** 的代码结构）：

| 队列 | 本 Kernel 里同时在做的事 |
|---|---|
| MTE2 | 取下一个 tile 的 KV（`gather_kv`）+ 取下一个 query 的 Q（`q_prefetch`） |
| V | 反量化/ND→NZ（tile i+2）+ softmax（tile i）+ 归一化（tile i-1） |
| MTE1 | QK 的 4 段 L1→L0 |
| M | QK（tile i）与 PV（tile i-1）交错 |
| FIX | `dual_copy` 落 `p`/`out` |
| MTE3 | `nz → L1`、`final → O` |

**【原理解释】** 这正是 `num_stages = 6 + q_lead_shift` 的含义：**要让 6 条队列同时忙，流水线里必须同时有 6 个“处于不同阶段”的迭代。**

---

# 6. 算子执行与硬件映射

## 6.1 核心映射表

| FlashMLA 源码位置 | TileLang 操作 | 对应硬件资源 | 执行机制 | 优化目的 |
|---|---|---|---|---|
| kernel.py#329 | `T.MixedKernel(min(nq,32))` | AI Core 组（AIC+2AIV） | 网格发射，`num_blocks = grid` | 持久化并行，避免重复启动 |
| kernel.py#440-#460 | `T.copy(Q[qidx], q_l1[...])` | HBM → L1（MTE2） | 128 KiB 连续大块 DMA | 摊薄启动开销，配合 2 槽预取 |
| kernel.py#234-#325 | `T.copy(main_pairs[...], raw8/kv)` | HBM/L2 → UB（MTE2） | 2 行 × 528B 的 strided burst | 把随机 top-k 变成规则 DMA |
| kernel.py#199-#221 | `T.simd.vld/vci/vcmps/vdintlv/vmins` | AIV Vector + Scalar | 2048-bit 向量比较/选择 | 索引配对与无效值处理 |
| kernel.py#506-#518 | `vsstb` 循环 | AIV Vector → UB | 32B 粒度的块散写 | 在向量单元内完成 ND→NZ，省一次 DMA |
| quantization.py | `vgather2/vcvt/vshrs/vor/vmul/vsstb` | AIV Vector | fp8/fp4 → bf16 + 乘 scale | 直接产出 NZ，省重排 |
| kernel.py#520-#522 | `T.copy(nz[:32], kv_l1_{sid})` | UB → L1（MTE3） | 一次 32 KiB | 两个 AIV 并行铺料 |
| kernel.py#529 | `T.copy(q_l1[...,d*128:...], aq)` | L1 → L0A（MTE1） | 16 KiB/段，4 版本 | 与 MAD 重叠 |
| kernel.py#531-#532 | `T.copy(kv_l1_*[...], bq[..], l0_pitch=4)` | L1 → L0B（MTE1，AIC 侧） | 两次 MTE1 把两个 L1 区拼成一个 64 行的 L0B tile | 让两个 AIV 的 gather 结果合流成一次 QK |
| kernel.py#533 | `T.gemm(aq, bq, cq, transpose_B=True)` | **Cube（PIPE_M）** | 64×64×128 MAD，4 段累加 | QKᵀ 的全部算力 |
| kernel.py#534 | `T.dual_copy(cq, p)` | **Fixpipe（PIPE_FIX）** | L0C→UB，M 切分到 2 个 AIV | 一次搬出服务两核 |
| kernel.py#79-#152 | `T.SimdVF()` + `vcgmax/vcgadd/vexpdif/vcvt` | **AIV Vector** | 行最大值、exp、求和、转 bf16 | 融合，不落中间内存 |
| kernel.py#575 | `T.copy(s[:32], s_l1[sid*32:...])` | UB → L1（MTE3） | 4 KiB/每 AIV | 为 PV 准备 A 操作数 |
| kernel.py#619-#649 | `T.gemm(aq[:, :64], bv, cpv[d])` | **Cube（PIPE_M）** | 64×128×64 MAD，4 个累加器 | PV 的全部算力 |
| kernel.py#636-#663 | `T.dual_copy(cpv[d], out)` + `final_output_vf` | Fixpipe + AIV | L0C→UB→（向量）→GM | 归一化与打包 |
| kernel.py#684 | `ss[sid] = delta > 6/scale` | **SS（3 KiB）** | 标量写 + 跨核读 | 用 4 字节通信代替一次大搬移 |
| kernel.py#597 | `T.copy(sums[:32], LSE[...])` | UB → HBM（MTE3） | 128B × 2 | 输出 LSE |

## 6.2 逐项回答关键问题

**Q1：哪些计算由 Cube 执行？**
只有两次 GEMM（QKᵀ 与 PV），以及它们的累加。【源码确认】kernel.py 中所有 `T.gemm` 都在 `T.MixedKernel` 的非 `SimdVF` 区，被 Lower 后进入 `"CUBE"` SBlock。

**Q2：哪些由 Vector 执行？**
索引配对、burst 数、掩码、反量化、ND→NZ、softmax（max/exp/sum/rescale）、输出归一化与 bf16 打包、【源码确认】全部在 `T.SimdVF()`/`T.Vector()` 内，由 `T.simd.*` 微指令构成。

**Q3：矩阵乘如何映射到 Cube？**
`T.gemm` → `tl.ascend_mad`/`ascend_gemm_l1<M,K,N,tile_k_sub,transpose,dtype>` 模板（`codegen_ascend.cc:1701-1717`）→ 按 16×16×16 fractal 分解为若干条 MAD。M/N/K 分别是 64/64/128（QK）与 64/128/64（PV），因此每次 GEMM 展开为 4×4×(128/16)=128 或 4×8×4=128 条基础运算。

**Q4：Softmax 如何执行？**
不是“逐元素标量循环”，而是**分四步的向量化**：①4 组 16 lane 掩码；②`vmax`（MERGING）+ `vcgmax` 分组归约得行最大值；③条件重标定（`vcmax` + `vsel` + `vexpdif`）；④`vexpdif` 求指数、`vcgadd`+`vcpadd` 求和、`vcvt` 转 bf16。全部在 `T.SimdVF()` 一个融合区内完成，**中间不写 UB**。

**Q5：Q/K/V 如何从 HBM 加载？**
- **Q**：`T.copy(Q[qidx,:,:], q_l1[job%q_slots])`，一次 128 KiB 连续 DMA（MTE2），2 个槽位轮转；
- **KV**：通过 `T.StridedTensor` 的“2 行 burst + 动态 stride”随机 gather 到 UB（MTE2），再由向量单元转 NZ、`MTE3` 送到 L1；
- **Indices/Lengths**：`T.simd.vld` 直接 `BLK` 模式读（标量侧发起的小 DMA）。

**Q6：数据如何经过各存储层次？**
见 §6.3 的数据流图。核心路径是 `HBM →(MTE2)→ UB →(V: 转换) → UB →(MTE3)→ L1 →(MTE1)→ L0B →(MAD)→ L0C →(FIX)→ UB →(V)→ UB →(MTE3)→ GM`。

**Q7：如何减少 GM/HBM 访问？**
**【源码确认】**
1. **Q 每 32 次迭代才读一次**（一个 query token 被 `nb` 个 tile 复用），且用 2 槽预取；
2. **K/V 是同一份数据**（MLA 特性），一次搬运服务两次 GEMM；
3. **L0C 累加器常驻 128 KiB**，跨 `nb` 个 tile 不落地；
4. **概率在 UB 内直接按 NZ 生产**，不产生额外往返；
5. **输出打包复用 `accum` 内存**（§3.9.2），省掉 64 KiB UB，也省掉一次“写 UB 再读”的流量。

**Q8：如何实现计算与搬运重叠？**
见 §4.3 与 §5.4：`T.Pipelined` + `T.Stage` 的相位错开、inner `Pipelined(4)` 的段内流水、`unit_flag`/`dual_copy` 的硬件级异步。

**Q9：是否存在布局转换与跨单元数据交换？**
**【源码确认】** 大量存在：

| 交换 | 形式 | 位置 |
|---|---|---|
| ND → NZ | 向量 `vsstb`（prefill）/ 反量化直写（decode） | kernel.py#506、quantization.py |
| L0C fractal → UB | `dual_copy`（硬件 dual-dst） | kernel.py#534, #636, #659 |
| Cube → AIV 的标量 | `ss[sid]`（3 KiB SS） | kernel.py#684 |
| AIV0/AIV1 → 共享 L1 | `s_l1` 分半写、`kv_l1_0/1` 各写一份 | kernel.py#520, #575 |

## 6.3 数据流图（一次 Kernel 执行）

```mermaid
flowchart TD
    subgraph GM["GM / HBM"]
        Q["Q[nq,64,512] bf16<br/>每 token 128 KiB"]
        KVC["KV cache（FP8 528B/FP4 288B 或 BF16 1024B）"]
        IDX["Indices / Lengths / Sink"]
        OUT["O[nq,64,512] + LSE/Max"]
    end

    subgraph UB["UB 248 KiB（每 AIV 私有）"]
        RAW["raw8/raw4/kv<br/>（3 版本，32 token 一批）"]
        NZ["nz 33x512 bf16<br/>（NZ 排布）"]
        P["p 32x64 f32<br/>（L0C 布局）"]
        S["s 32x64 bf16<br/>（compact NZ）"]
        ACC["accum 32x512 f32<br/>（= final 的 bf16 视图）"]
        OUTB["out 32x128 f32（2 版本）"]
    end

    subgraph L1["L1 512 KiB（AIC 视角）"]
        QL1["q_l1 2x64x512"]
        KVL1["kv_l1_0 / kv_l1_1 各 32x512x4 版本"]
        SL1["s_l1 64x64 x2"]
    end

    subgraph L0["L0"]
        AQ["aq 64x128（4 版本）"]
        BQ["bq/bv 64x128（4 版本）"]
        CQ["cq 64x64 f32"]
        CPV["cpv[4] 64x128 f32 = 128 KiB"]
    end

    Q -->|"MTE2 大块"| QL1
    IDX -->|"vld / 小 DMA"| UB
    KVC -->|"MTE2 strided gather（2 行 x 528B）"| RAW
    RAW -->|"V: 反量化(F8/F4) 或 ND→NZ"| NZ
    NZ -->|"MTE3"| KVL1
    QL1 -->|"MTE1"| AQ
    KVL1 -->|"MTE1（双 AIV 各半）"| BQ
    AQ -->|"MAD"| CQ
    BQ -->|"MAD"| CQ
    CQ -->|"双目标拷贝（M 切分）"| P
    P -->|"V: softmax"| S
    S -->|"MTE3"| SL1
    SL1 -->|"MTE1"| AQ
    BQ -->|"MAD（复用同一物理缓冲）"| CPV
    AQ -->|"MAD（P）"| CPV
    CPV -->|"Fixpipe（dual_copy）"| OUTB
    OUTB -->|"V: 重标定/归一化/打包"| ACC
    ACC -->|"MTE3（final 视图）"| OUT
    CPV -.->|"Softmax 经 SS 发出标量：是否需要重标定"| OUTB
```

**七个问题的答案**（对应任务要求）：

1. **输入最初在哪**：Q / KV cache / Indices / Sink 都在 GM（HBM）；KV cache 是常驻的、按 token 索引的打包字节流。
2. **如何加载**：Q 用连续大块 DMA 到 L1；KV 用 `StridedTensor` 的 2 行 burst 随机 gather 到 UB；索引/长度用向量 `vld` 直接读。
3. **如何分块**：query token 逐个处理；KV 按索引以 64 个为一 tile；D 维切 4×128；head 不切（AIV 侧分半）。
4. **在哪些层次间流动**：`HBM→UB→L1→L0A/L0B→(Cube)→L0C→UB→HBM`。
5. **在哪个单元计算**：GEMM 在 AIC 的 Cube；其余全部在 AIV 的 Vector。
6. **中间结果存哪**：分数块在 L0C（`cq`）→ UB（`p`）；概率在 UB（`s`）→ L1（`s_l1`）；PV 累加器在 L0C（`cpv`，常驻）；统计量在 UB（`maxima/sums/...`）与 SS（`ss`）。
7. **如何写回**：`cpv → out → accum（归一化 + bf16 打包）→ O`，最后 `MTE3` 写 GM。

## 6.4 软硬协同分析

| 维度 | 当前实现（【源码确认】） | 评价/瓶颈（【优化推导】） |
|---|---|---|
| **计算密度** | 每次 GEMM 64×64×128 / 64×128×64，各 128 条基础块运算；相邻 GEMM 之间只隔一次 Fixpipe + softmax | Cube 单条 MAD 的 K=128 已足够长；但 QK 与 PV 之间存在“softmax 串行段”，Cube 会有空窗 |
| **数据复用** | KV 一次搬运 → 2 次 GEMM；Q 一次搬运 → `nb` 个 tile；L0C 累加器跨 `nb` tile 常驻 | **复用已接近极致**；剩余空间在“相邻 query 之间共享 KV tile”（若索引相似） |
| **HBM 带宽** | decode 的 `528B × topk` 随机读；`notalloc_clean` 默认不占 L2 | 若 top-k 索引局部性好（同一序列共享），`cache_hint=1` 可显著提升命中（`testing.py` 的 `reuse_cache` 逻辑会自动开启） |
| **Cube 利用率** | 4 段 K 全流水 + `unit_flag`；QK/PV 交错 | 受 softmax 串行段与 `dual_copy` 影响；若 softmax 变慢，Cube 会等 `s_l1` |
| **Vector 利用率** | softmax 全向量化、无中间 UB 往返 | `vcgmax/vcgadd` 的归约链较长（8 组 → 2 组 → 1），是 Vector 侧的主要指令开销 |
| **Tile 大小** | 64×64 分数块 / 128 K 段 | `p` 只有 8 KiB，**UB 里最不占地的部分**；若 KV tile 提到 128，`p` 变 16 KiB 也仍可承受，但 softmax 的掩码与归约会翻倍 |
| **数据布局** | 全程 NZ，零额外转置 | `p` 的 L0C 布局把复杂度转移给了 softmax 的 lane 组织；若软硬件支持 L0C→UB 的“转置模式”，softmax 可简化 |
| **Pipeline 深度** | `6 + (nb-4)` 级，最大 21 级 | 深流水对 UB 版本数要求高；prefill 的 `kv` 已到 3 版本上限，UB 是硬约束 |
| **并行度** | ≤32 核组 × 2 AIV；每核处理 `nq/32` 个 query | `nq < 32` 时（如 decode 的小 batch）并行度不足，会被 `min(nq,32)` 截断 |
| **资源占用** | L1 400/512 KiB；L0A/B 64/64 KiB（满）；L0C 144/256 KiB；UB ≈222/248 KiB | **L0A/L0B 与 UB 都已接近上限**，任何“加大 tile”的想法都必须先释放这些占用 |
| **同步开销** | 片内事件 ≤8、跨核 flag ≤16；`unit_flag` 走快路径；`ss` 用 4B 传标量 | 事件数已接近上限（Q 预取 `2*(nb+1)≤32` 是跨核 flag 的 2 倍余量设计），进一步加深流水会触发溢出到 mutex 池 |

---

# 7. TileLang 编译执行流程

## 7.1 从 Python 到设备代码：七步

```mermaid
flowchart TD
    S1["① Python 表达式构建<br/>sparse_attention() 用 @T.macro / with T.<frame> 拼 IR"]
    S2["② 生成初始 TIR<br/>T.prim_func 包装；Block/For/BufferRegion + attrs"]
    S3["③ 前端合法化<br/>MaterializeKernelLaunch / RewriteDualCopy / AscendLayoutInference<br/>NormalizeAscendFractalStorage / InsertNd2Nz / OOB padding"]
    S4["④ 自动调度与同步<br/>MaterializeScheduleUnits → AssignCore → EstimateLatency<br/>→ AutoSchedule(Z3) → PrepareMultiBuffer → InsertSync<br/>→ MaterializeMultiBuffer → LowerScheduledTIR"]
    S5["⑤ 后端 Lowering<br/>NormalizeBufferVersion / AscendLowerTileOp / VectorizeLoop<br/>/ AscendThreadSync / MergeUBAllocations / RewriteFlagToBuf"]
    S6["⑥ Codegen（AscendC）<br/>__global__ __mix__(1,2) + AscendC 模板 + simd_inst.h"]
    S7["⑦ bisheng 编译 + ACL 加载 + 发射<br/>.asc → .o → CCE ELF(.aibin) → aclrtBinaryLoadFromData<br/>→ aclrtLaunchKernelWithHostArgs"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
```

### ① Python 表达式 → ② TIR

**【源码确认】** Kernel 用 Python 的 `with` 语句构建 IR（TVMScript 风格）：

- `with T.MixedKernel(N) as (bx, sid)` 创建**混合核 frame**，并注册 `cthread` 子块维；
- `with T.Cube()` / `with T.Vector()` / `with T.SimdVF()` 创建执行域 frame；
- `with T.Stage(n)` 给语句打上 `tl.ascend_stage` 属性；
- `with T.Task()` 打上任务边界标记；
- `@T.macro`（如 `pv_gemm`、`softmax_vf`、`dequantize`）是**语法内联**，展开后就是普通语句。

产物是标准 TIR：`PrimFunc` → `SeqStmt` → `For`/`AttrStmt`/`BufferStore`/`Call`，附加 `tl.*` 属性（`tl.ascend_stage`、`tl.ascend_task`、`tl.ascend_per_core_task`、`tl.buffer_versions_map`、`tl.manual_multi_buffer` 等）。

### ③ 前端合法化

| Pass | 作用 |
|---|---|
| `MaterializeKernelLaunch(launch_dim_tags=["cthread"])` | 把 `T.MixedKernel` 变成带 `cthread` 维的 launch 结构 |
| `RewriteDualCopy` | 把 `T.dual_copy` 规范化为硬件 dual-destination 形式（L0C→UB 仍是 AIC 上的硬件双目标拷贝） |
| `LegalizeSimdMerging` | 规范化 `MODE_MERGING` 等 SIMD 语义 |
| `AscendLayoutInference` | 按 `annotate_layout` 与算子需求推导每个 buffer 的布局 |
| `NormalizeAscendFractalStorage` | 把 fractal 布局的存储形状补齐到 16 的倍数 |
| `InsertNd2Nz` | 在需要的 GM→L1 路径上插入 ND2NZ |
| `AscendInsertOOBPadding` | 给越界的 tile 补零（保证 DMA 安全） |
| `VFChecker` | 校验向量融合区（VF）的合法性 |

### ④ 自动调度 + 同步（最核心的一段）

**【源码确认】** 顺序为（`tilelang/ascend/pipeline.py:113-126`）：

```
NormalizeControlFlowForSchedule → NormalizeConflictHints → MaterializeScheduleUnits
→ AssignCore → AnnotateMultiBufferEligible → EstimateLatency → AutoSchedule
→ PrepareMultiBuffer → ResolveCore → InsertSync → MaterializeMultiBuffer
→ LowerScheduledTIR → RestoreWhileLoops
```

| Pass | 关键点 |
|---|---|
| `MaterializeScheduleUnits` | 消费 `tl.ascend_stage`，把语句组织成**调度单元** |
| `AssignCore` | 用 `tl.ascend_per_core_task` / `tl.ascend_task` 决定每条语句属于 AIC 还是 AIV |
| `EstimateLatency` | 为每个任务估算 latency/II，喂给调度器 |
| `AutoSchedule` | 构造 `IRStructure`/`TaskNode` 依赖图，调用 Python 的 **Z3 求解器**（`tl.transform.z3_schedule_python`）求最优调度；手动 `T.Stage` 走 `manual_schedule` 分支 |
| `InsertSync` | 按调度结果插入片内事件（≤8）与跨核 flag（≤16） |
| `MaterializeMultiBuffer` | 把版本数变成**物理缓冲**，并转入 `manual_buffer_versions` |
| `LowerScheduledTIR` | 把统一 Kernel 拆成 `"CUBE"` 与 `"VECTOR"` 两个 SBlock（`lower_scheduled_tir.cc:693-751`） |

> **为什么需要 Z3**：调度要同时满足“依赖顺序 + 事件数上限 + 缓冲版本数 + 指令延迟”四类约束，是典型的约束满足问题，启发式容易陷入死锁（比如事件数超限）。这是本后端与 CUDA 路线最不同的地方。

### ⑤ 后端 Lowering

| Pass | 作用 |
|---|---|
| `NormalizeBufferVersion` | 规范化版本号计算 |
| `AscendSimdVFLowerParallel` | 把 VF 内的并行操作降到 SIMD 微指令序列 |
| `AscendLowerTileOp` | `T.gemm`/`T.copy`/`T.dual_copy` → `tl.ascend_*` 内部调用 |
| `LowerOpaqueBlock` / `VectorizeLoop` | 常规 TVM lowering |
| `RewriteAscendBufferVersionLayout` | 把版本偏移写进布局（偏移寻址） |
| `MergeUBAllocations` | 合并 UB 分配、降低碎片 |
| `RewriteFlagToBuf` | 事件超限时改用共享 mutex 池 |
| `SplitHostDevice` / `MakePackedAPI` / `LowerDeviceKernelLaunch` | 生成 host 侧 API 与设备侧发射代码 |

### ⑥ Codegen（AscendC）

**【源码确认】** 生成的设备代码形态（`codegen_ascend.cc`）：

```cpp
__global__ __mix__(1, 2) void main_kernel(...)        // 混合核入口（dav-3510 物理 1 AIC : 2 AIV）
// 内部按 SBlock 分成 CUBE / VECTOR 两段
// - GEMM:      ascend_gemm_l1<64, 128, 64, ..., true, bfloat16>(...)
// - GM→L1:     asc_set_gm2l1_nz_para(...); asc_copy_gm2l1_nd2nz(...)
// - L1→L0:     asc_copy_l12l0a / asc_copy_l12l0b
// - L0C→UB:    asc_set_l0c_copy_nz_para(...); asc_copy_l0c2ub(..., asc_dual_dst_mode, ...)
// - SIMD:      #include <tl_templates/ascend/simd_inst.h>
//              simd_inst::vld(...) / vsts(...) / vcgmax(...) / vexpdif(...)
// - 同步:      asc_sync_notify(pipe_src, pipe_dst, event_t) / asc_sync_cross_core_arrive(...)
```

### ⑦ 编译、加载、发射

**【源码确认】**

1. `tilelang_callback_ascend_compile`（`tilelang/ascend/backend.py:15-50`）→ `bisheng.compile_ascend`；
2. 两阶段编译（`tilelang/contrib/bisheng.py:210-231`）：
   - `bisheng --cce-aicore-only tl_kernel.asc -o rel.o`
   - `ld.lld` 链接成 **CCE ELF**（即 `.aibin`）；
3. `AscendBinaryCache` 按源码哈希缓存，避免重复编译；
4. 运行时（`src/ascend/runtime/ascend_module.cc`）：
   - `aclrtBinaryLoadFromData` 加载 `.aibin`，`aclrtBinaryGetFunction` 取 `main_kernel`；
   - `num_blocks = grid.x*grid.y*grid.z`；
   - `aclrtLaunchKernelWithHostArgs(function, num_blocks, stream, config, args, size, ...)` 发射；
   - 可选 `kAclLaunchKernelAttrDynUbufSize` 设置动态 UB 大小。

> 注意：**不是** `<<<>>>` 语法，也**不是** aclnn 算子。Kernel 是一个 `extern "C"` 全局函数，通过 ACL 的 binary 加载 + kernel launch 发射，网格被压平成 block 数（1-D）。

### 7.2 另一条路线：PTO

**【源码确认】** `target="pto"` 时走 `codegen_pto.cc`：

- `ImportPTOAllocMarkers` → `VerifyPTOCodegenLegality`；
- `BuildTileLangPTO` 返回 `CSourceModuleCreate(code, "py")`（注意源码语言是 `"py"`）；
- 执行后端为 `pto`，AOT 管线为 `ptodsl → ptoas → bisheng`（见 `execution_backend.py:9-28`）。

**本 example 用的是 AscendC 路线**（`target="ascend"` + `-Ofast`），不要与 PTO 混淆。

## 7.3 本 Kernel 中几个“编译期魔法”的结果

| 源码写法 | 编译后 |
|---|---|
| `T.MixedKernel(min(nq,32))` | 一个 `__mix__(1,2)` Kernel，网格 = `min(nq,32)`，内部 `cthread` extent=2 |
| `T.Cube()` / `T.SimdVF()` 混写 | 拆成 `"CUBE"` / `"VECTOR"` 两个 SBlock，各自生成独立控制流 |
| `T.Stage(4+q_lead_shift)` | 调度器把该语句排到相位 4，并据此产生版本与事件 |
| `annotate_buffer_versions({kv_l1_0: 4, ...})` | 物理上 4 块 32 KiB 缓冲（或 1 块 + 偏移轮转），代码里用 `version_id % 4` 选址 |
| `annotate_manual_multi_buffer({accum: 4})` | 只切“逻辑子区间”，事件数 +4，物理内存不变 |
| `T.assume(n_burst > 0)` | 生成无条件 DMA（无 `if`），burst 数由硬件描述符决定 |
| `T.simd.vexpdif(a, b)` | `simd_inst::vexpdif`（一条指令 = 减法 + exp） |

---

# 8. 性能分析与优化方向

## 8.1 测试覆盖

### 8.1.1 回归测试（`test_flashmla.py`）

**【源码确认】** 5 个测试，重点覆盖“容易被优化写坏”的边界：

| 测试 | 覆盖点 |
|---|---|
| `test_index_group_tail_and_query_state` | 索引组尾块（`topk` 非 640 整除）、跨 query 的 softmax 状态重置 |
| `test_versions_and_rescale` | 多版本流水 + 强制触发重标定（`k_amplifier`） |
| `test_pipeline_stages_and_sink` | `pipeline_stages=True/False` × `sink` 组合 |
| `test_query_prefetch_boundaries` | `nb = 5 / 15 / 16`（`q_prefetch` 的开关边界，对应 `2*(nb+1)=12/32/34`） |
| `test_invalid_indices` | 全无效索引（输出 0、LSE=+inf、Max=-inf） |

### 8.1.2 正确性用例（`run_prefill.py` / `run_decode.py`）

**【源码确认】** prefill 的正确性矩阵：`(nq, nk, topk) ∈ {(1,128,128), (62,95,128), (213,1521,512), (65,4096,640)}` × `(sink, lengths, amplify)` 3 种变体 + 全无效索引 + `(33,95,192)`（[run_prefill.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/run_prefill.py#L45-L63)）。覆盖：单 query、极短序列、非整块长度、`topk=640`、sink、变长、异常放大 K。

### 8.1.3 性能用例

| 平台 | 用例 |
|---|---|
| prefill bench | `nq=4096, topk=640`，`nk ∈ {4096, 8192, 32768}`（[run_prefill.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/run_prefill.py#L39-L41)） |
| decode bench | batch `b ∈ {64,128,256,512}`，`h=64`，`s_q=4`，主 cache topk=128（FP8，页 256），额外 cache topk=512（FP8 或 **FP4**，页 64），每 cache < 4 GiB（[run_decode.py](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/run_decode.py#L41-L61)） |
| decode 长序列 | `batch=1, s_q=4096`，验证“大 `nq`、小 batch”时的并行度行为 |

数据类型：prefill = BF16 KV + BF16 Q/O；decode = FP8 主 cache + FP8/FP4 额外 cache，Q/O 仍 BF16。

## 8.2 实测性能（来自仓库 README，未做二次测量）

| 场景 | 配置 | 实测吞吐 |
|---|---|---|
| BF16 prefill | 4096 q × 4096 kv × topk=640 | **≈405 TFLOPS** |
| FP8/FP4 decode | batch=512，4 q/seq，topk=128(FP8)+512(FP4) | **≈362 TFLOPS** |

**【源码确认】** 测试条件：Ascend 950DT + CANN 9.3.0；**kernel-only**（不含 host 侧开销）；每次发射前 flush L2；只统计 QK 与 PV 两次矩阵乘的 FLOPs（[README.md](file:///d:/Jimmy/workSpace/tilelang-asc/examples/ascend/flashmla/README.md#L21-L26)）。

> 报告不复述任何未在仓库中出现的数字。

## 8.3 由配置推导的关键指标（非实测，标注为推导）

**【优化推导】** 以 README 的 bench 配置计算：

| 指标 | prefill（nk=4096） | decode（b=512） |
|---|---|---|
| 有效 query 数 `nq` | 4096 | 2048（512×4） |
| 每个 query 的 FLOPs | `2 GEMM × 2 × 64 × 640 × 512 = 83.9 MFLOP` | `2 × 2 × 64 × 640 × 512 = 83.9 MFLOP` |
| 总 FLOPs | 343.6 GFLOP | 171.8 GFLOP |
| 由吞吐反推的延迟 | `343.6/405 ≈ 0.85 ms` | `171.8/362 ≈ 0.47 ms` |
| 每 query 的 KV 字节 | `640 × 1024 B = 640 KiB`（BF16） | `128×528 + 512×288 = 210 KiB` |
| KV 总流量 | `4096 × 640 KiB ≈ 2.68 GB` → 需 **≈3.2 TB/s** | `2048 × 210 KiB ≈ 440 MB` → 需 **≈0.93 TB/s** |
| Q 总流量 | `4096 × 64 KiB = 268 MB` → ≈316 GB/s | `2048 × 64 KiB = 134 MB` → ≈283 GB/s |
| 算术强度（按 KV 字节） | ≈ 128 FLOP/B | ≈ 390 FLOP/B |
| 单 query 计算/搬运比 | 83.9 MFLOP / 640 KiB | 83.9 MFLOP / 210 KiB |

**结论（推导）**：

1. **prefill 的 KV 流量（2.68 GB / 0.85 ms ≈ 3.2 TB/s）明显超过单卡 HBM 的合理带宽**，因此 405 TFLOPS 只可能在**高 L2 命中率**下成立：`nk=4096` 时整个 KV cache 只有 4 MiB，`nk=32768` 时才 32 MiB。bench 特意扫 `nk ∈ {4096, 8192, 32768}` 正是为了观察“L2 装得下 → 装不下”的性能拐点。这解释了为什么 prefill 路径**不需要（也不使用）L2 分配策略**，而 decode 需要 `cache_hint`。
2. **decode 的 0.93 TB/s 是 realistic 的 HBM 压力**，说明 decode 是“带宽主导、算力富余”的场景；而 prefill（`nk` 大时）会转为带宽主导。
3. **算术强度 131 / 390 FLOP/B** 说明：即使按 FP8 的两倍算力计，本算子也远未到“纯算力瓶颈”，**访存与同步才是主线**。

## 8.4 潜在优化方向

| 优化方向 | 当前实现 | 潜在瓶颈 | 优化思路 | 预期收益 | 验证方法 |
|---|---|---|---|---|---|
| KV tile 从 64 扩到 128 | `p (32,64)`、掩码 4×16、softmax 8 组 | 每个 tile 的固定开销（元数据、`dual_copy`、同步）摊在 64 token 上 | 若 UB 允许（`p` 16 KiB、`s` 8 KiB），把 tile 提到 128：MAD 的 N=128，元数据/同步开销减半 | 减少 ~10-20% 的非计算开销（推导） | 改 `topk//64→topk//128`，对比 `--mode bench` 的 tflops 与 `pipe_profile` |
| `nq < 32` 时并行度不足 | `T.MixedKernel(min(nq,32))`，`bx` 切 query | decode 小 batch（b=1）只有 4 个 query → 4 个核组 | ② 按 head 切（2 个核组算 32 head）；③ 按 KV tile 切 + LSE 归并（split-KV） | 小 batch 下线性提升（推导） | `run_decode.py` 的 `batch=1, s_q=4096` 与 `b=64` 对比 |
| gather 粒度 2 → 4 行 | `StridedTensor(..., 2, 528)` | 每次 DMA 只有 2×528B，小包 DMA 效率低 | 4 个索引一组做 4 行 burst（需 4 个地址的 min/max 链）；或把相邻索引合并成连续段 | DMA 启动次数减半（推导） | 比较 `pipe_profile` 中 MTE2 的 busy 率 |
| 反量化与 Cube 融合（跳过 BF16） | decode 先 dequant 成 BF16 再 GEMM | 反量化占 Vector 时间；BF16 GEMM 需要 2× 的 L0 带宽 | 用 `ascend_blockscaled_gemm_l1`/`mad_mx` 直接吃 FP8/FP4 + block scale（codegen 已支持） | 省掉 Vector 反量化 + L0 带宽减半（推导） | 另写一个 decode kernel 变体，比对精度（FP8 GEMM 误差）与 tflops |
| L2 策略自适应 | `cache_hint ∈ {0,1}` 由 `testing.py` 的启发式决定 | 索引局部性差时 `normal_lv` 反而污染 L2 | 运行期按 `nk`/`topk` 或前缀命中率动态选择；或对热点 token 区段做 `l2_cache_ctrl` 分区 | 带宽提升（幅度取决于 locality，推导） | 扫 `nk` 与 `cache_hint` 的组合表 |
| softmax 归约链优化 | `vcgmax → vdintlv → vmax`，`vcgadd → vcpadd` | 归约占 Vector 指令的主要部分 | 用单条分组归约 + 一次 `vcpadd` 完成；或把 max/sum 合并成一次遍历（在线求 sum 时用 max 上界） | Vector 时间减少（推导，需看指令级 profile） | `bisheng` 的指令统计 / `pipe_profile` |
| 更深流水 / 更多 Q 槽 | `nb ≤ 15` 才开 Q 预取 | 跨核 flag 上限 16、片内 event 上限 8 | 把 Q 的预取改为“按 `nb` 段循环”而不是“按 job”，减少事件需求 | 大 `nb` 时也能预取 Q（推导） | `test_query_prefetch_boundaries` 扩展到 `nb>16` |
| 输出写回合并 | prefill 4 段独立写；decode 整行写 | prefill 的 4 次 128 列小写 | 若 `O` 的行跨度允许，合并成一次 512 列的写（需 512 bf16 = 1 KiB 连续） | 写带宽/启动次数降低（推导） | 对比 prefill 的 MTE3 busy 率 |
| 索引预处理上移 | 运行期内 `vintlv/vcmps/vci` | 每 tile 都做一遍配对与掩码 | 由框架侧预处理成 `(lo, hi)` 数组，Kernel 直接 `vld` | 省掉索引组的向量运算（推导） | 对比 `pipe_profile` 的 V busy 率 |

> **提醒**：上表的“预期收益”全部是推导值，必须通过 `run_*.py --mode bench` 的 `tflops`/`pipe_profile` 实测确认；本报告不提供未经测量的性能数字。

## 8.5 性能测试的运行方式

**【源码确认】**

```bash
python examples/ascend/flashmla/run_prefill.py --mode bench --rounds 3 --repeat 10 --output result.json
python examples/ascend/flashmla/run_decode.py  --mode bench --rounds 3 --repeat 10
python -m pytest examples/ascend/flashmla/test_flashmla.py -q
```

- `--mode {correctness,bench,smoke}`、`--case N`、`--implementation {reference,tilelang,both}`；
- bench 会**先校验输出再计时**（避免拿错误结果跑分）；
- 每次计时按 `rounds × repeat` 取中位数，`flop` 用 FlashMLA 参考实现的计数器，`tflops = flop / latency / 1e6`；
- 结果含 `pipe_profile`（各 pipe 的忙闲比），是定位“哪个队列空转”的关键数据。

---

# 9. 技术总结

1. **算法层面**：本算子实现的是**稀疏 MLA + FlashAttention 式分块 online softmax**。MLA 把 KV 压成 512 维 latent，K 与 V 是同一份数据；稀疏 top-k 进一步把每个 query 的 KV 读取从 `nk` 降到 `topk`；`LSE/Max` 的语义与 FlashAttention 完全一致。

2. **实现架构**：`kernel.py` 一份参数化实现覆盖 prefill（BF16、ND→NZ）与 decode（FP8 528B / FP4 288B 打包、反量化直写 NZ），由 `prefill.py`/`decode.py` 两个薄封装编译成两个 JIT Kernel；`quantization.py` 提供反量化宏。

3. **TileLang 的作用**：它把“异构核（AIC+AIV）、多级存储（HBM/L2/L1/L0A/B/C/UB/SS）、多版本缓冲、事件同步、SIMD 微指令”统一到**一层可组合的抽象**上：`T.MixedKernel` 定骨架，`T.Pipelined`+`T.Stage` 定时间，`annotate_layout/versions/addresses` 定空间，`T.copy/T.gemm/T.dual_copy` 定数据流，`T.SimdVF`+`T.simd.*` 定向量细节。

4. **核心编程机制**：Tile 是“带布局的缓冲子区域”；Layout 决定“零重排”能否成立；Pipeline 是“相位错开 + 多版本 + 事件”；并行是“核组 × AIV × 队列”，**不是** CUDA 的线程束模型。

5. **A5 执行过程**：`HBM →(MTE2)→ UB →(V 转换)→ UB →(MTE3)→ L1 →(MTE1)→ L0A/L0B →(MAD)→ L0C →(Fixpipe/dual_copy)→ UB →(V)→ UB →(MTE3)→ HBM`。Cube 只做两次 GEMM；其余全在 AIV；标量握手走 3 KiB 的 SS。

6. **算法—编程模型—编译器—硬件的关系**：
   - 算法的“K=V 同源” → 一个物理缓冲两次 GEMM（`bq`/`bv` 视图）；
   - 算法的“online softmax” → `p/s` 两个小缓冲 + 统计量数组 + 条件重标定；
   - 硬件的“事件稀缺” → Z3 调度 + 版本数手工固定 + `unit_flag` 快路径；
   - 硬件的“1 AIC : 2 AIV” → `sid` 三重语义（KV 分半、softmax 分半、输出分半）。

7. **主要优化手段（已实现）**：持久化 Kernel、Q 双槽预取、KV 双 AIV gather、NZ 全程零重排、L0C 累加器常驻、lazy rescale（阈值 `6/scale`）、`unit_flag`/`dual_copy` 硬件异步、输出内存复用、`ss` 标量通信、按 `nb` 阈值控制同步事件数。

8. **仍未解决的张力**：UB（≈222/248 KiB）与 L0A/L0B（64/64 KiB 已满）几乎没有余量；`nq < 32` 时并行度不足；gather 的 2 行 burst 粒度偏小；softmax 的归约链仍是 Vector 侧的主要指令开销。

---

# 10. 后续学习路线与知识清单

## 10.1 建议的阅读/实验顺序

**阶段一：把算法与数学对齐（1-2 天）**
1. 读 `docs/deeplearning_operators/deepseek_mla.md`，对照本报告 §1.2 的公式；
2. 用 `run_prefill.py --mode correctness --case 0` 跑一遍最小用例，打印 `O/LSE/Max` 与参考实现的差值；
3. 手算一次 `nq=1, nk=128, topk=128` 的 FLOPs 与字节数，验证 §8.3 的公式。

**阶段二：读 Kernel 的“静态结构”（2-3 天）**
4. 只看 `attention_body` 的分配与注解（kernel.py#327-#452），画出自己的 buffer 表，与 §3.2 对照；
5. 只看 `T.Stage` 与 `T.Pipelined`（kernel.py#455-#684），画出流水相位图，与 §3.10 对照；
6. 读 `softmax_vf` 时先忽略 SIMD 细节，只确认“输入 `p`、输出 `s`、状态 `maxima/sums`”的语义。

**阶段三：搞懂“向量层”（3-5 天）**
7. 读 `tilelang/ascend/language/simd.py` 的 `vld/vsts/vsstb/vgather2/vcgmax/vcgadd/vcpadd/vexpdif` 文档字符串；
8. 读 `src/tl_templates/ascend/simd_inst.h`，弄清 `vector_f32` 与 2048-bit 寄存器的关系；
9. 用 `T.view` + `make_ascend_l0c_layout` 推一遍“为什么一个寄存器是 4 行 × 16 列”（§3.8.2）。

**阶段四：搞懂“编译与调度”（1 周）**
10. 读 `tilelang/ascend/pipeline.py`，把 §7.1 的 pass 顺序抄成清单，逐个在 `src/ascend/transform/` 找实现；
11. 读 `auto_schedule.cc` 的 `IRStructure`/`TaskNode` 与 `insert_sync.cc` 的事件分配，理解“为什么事件上限会反过来约束 Tile 大小”；
12. 读 `lower_scheduled_tir.cc:693-751`，确认“一个 Kernel 如何变成 CUBE/VECTOR 两段”。

**阶段五：动手改（1-2 周）**
13. 从 §8.4 里选一个低风险项（推荐“L2 策略自适应”或“索引预处理上移”），跑 bench 对比；
14. 再试“KV tile=128”，观察 UB 溢出点与 softmax 的变化；
15. 最后挑战“FP8 GEMM 直通”（需要 `mad_mx`/blockscaled 路径与精度评估）。

## 10.2 知识清单

| 知识点 | 重要程度 | 当前代码中的应用 | 建议深入程度 |
|---|---|---|---|
| 标准 Attention / softmax | ★★★★★ | 全部 | 必须（含 softmax 数值稳定性） |
| Online softmax / LSE | ★★★★★ | `maxima/sums/factors/denorm`、`LSE` 输出 | 必须（能手推公式） |
| MLA 的低秩吸收（absorb） | ★★★★★ | `Dqk=Dv=512`、K/V 共用一份 latent | 必须（能解释 `bq/bv` 复用） |
| 稀疏 top-k attention | ★★★★★ | `Indices`、`nb0`、64 token/tile | 必须 |
| 量化（FP8 E4M3 / FP4 / E8M0 block scale） | ★★★★☆ | `quantization.py`、528B/288B 记录 | 深入（能解释 528=512+16） |
| Fractal / NZ 布局 | ★★★★★ | `major_k`/`major_mn`/`l0c`/`compact_nz` | 必须（能画物理索引映射） |
| 多缓冲与版本轮转 | ★★★★★ | `annotate_buffer_versions` | 必须（含 `manual_multi_buffer` 的差别） |
| 事件/flag 同步与上限 | ★★★★★ | `T.Stage`、`unit_flag`、`ss` | 深入（8/16 上限的由来） |
| Cube 的 MAD 与 unit flag | ★★★★☆ | `T.gemm(..., unit_flag_ctrl=...)` | 深入（含 `clear_accum`） |
| Fixpipe / dual-destination | ★★★★☆ | `T.dual_copy` | 了解机制即可 |
| StridedTensor 与 DMA 描述符 | ★★★★☆ | gather（2 行 burst、动态 stride） | 深入（含 `T.assume` 的坑） |
| CCE MicroAPI SIMD | ★★★★☆ | `T.simd.*` 全篇 | 深入（重点 `vcgmax/vcpadd/vexpdif/vsstb`） |
| 谓词/mask 与 lane 语义 | ★★★☆☆ | 掩码、`MODE_MERGING`、`PAT_VL8` | 了解（难点在 L0C 布局） |
| TVM TIR / Pass / Lowering | ★★★★☆ | 编译流程 | 深入（能读懂 `AttrStmt`） |
| Z3 约束调度 | ★★★☆☆ | `AutoSchedule` | 了解（知道为何需要） |
| AscendC 代码生成 | ★★★★☆ | `codegen_ascend.cc` | 深入（能定位生成代码） |
| bisheng / aibin / ACL 发射 | ★★★☆☆ | `bisheng.py`、`ascend_module.cc` | 了解（能改编译参数） |
| Roofline 与带宽估算 | ★★★★☆ | §8.3 的推导 | 必须（能自己算一遍） |
| Persistent kernel 与尾块 | ★★★☆☆ | `bx` 步长 32、`ceildiv` | 了解 |

## 10.3 已知的“坑”与注意事项

**【源码确认】**

1. `T.assume(n_burst > 0)` **不是**输入不变量，而是抑制代码生成守卫的手段（README 明确警告）；改动 gather 逻辑时不要依赖它。
2. `q_prefetch` 受 `2*(nb+1) ≤ 32` 的**事件数**约束，而不是内存约束；把 `nb` 调大要同时检查同步资源。
3. `annotate_manual_multi_buffer({accum: 4})` 只增加事件、不增加内存；`final` 与 `accum` 是**同一块存储**，改动 `accum` 的形状会同时破坏输出打包逻辑。
4. `p` 的 `make_ascend_l0c_layout` 决定了 softmax 的 lane 组织，**不要**按行主序去理解 `p[r, c]` 的物理相邻。
5. decode 的 KV cache 必须 < 4 GiB（README 的 bench 约束）。**【推导】** 代码用 `kv_storage_bytes // 528` 作为 `StridedTensor` 的第一维、并用 `stride*528` 计算行偏移，超过 4 GiB 后索引/偏移的位宽语义需要另行确认；在现有约束内不要试图突破。

---

## 附录 A：术语表

| 术语 | 解释 |
|---|---|
| Tile | 缓冲区上的逻辑子区域（+ 布局），是 TileLang 的搬运/计算/并行单位 |
| NZ / Fractal | 昇腾 Cube 要求的分形排布：K 维按 32B 成块，块间按 MN 跳 |
| AIC / AIV | AI Cube Core（矩阵）/ AI Vector Core（向量），本硬件比例 1:2 |
| L0A/L0B/L0C | Cube 的 A/B 操作数缓存与 FP32 累加器，容量 64/64/256 KiB |
| UB | Unified Buffer，AIV 的 248 KiB 工作区 |
| SS | 3 KiB 标量/状态 SRAM，用于 AIC↔AIV 的极小数据通信 |
| MTE1/2/3 | 三类搬运队列：L1→L0 / GM→L1,UB / UB→GM,L1 |
| Fixpipe | L0C→UB/GM 的搬出通路 |
| unit flag | Cube MAD 完成标志，可直连 Fixpipe 省同步 |
| dual_copy | L0C→UB 的硬件双目标拷贝（一次搬出供给两个 AIV） |
| latent | MLA 压缩后的 KV 隐向量（本实现 512 维） |
| LSE | log-sum-exp，`ln(Σexp) = ln(ℓ) + m·scale` |
| lazy rescale | 只在 block 最大值增长超过 `6/scale` 时才重标定累加器 |
| PTO | 本仓库的可选后端路线（ptodsl → ptoas → bisheng） |
| dav-3510 | 本后端面向的硬件代号（Ascend 950 系列） |

## 附录 B：本报告引用的源码位置索引

| 主题 | 文件 | 关键位置 |
|---|---|---|
| 算子入口与参数 | `examples/ascend/flashmla/kernel.py` | L14-L59（签名/派生量）、L686-L716（prim_func） |
| 缓冲分配与注解 | 同上 | L327-L452 |
| 主流水循环 | 同上 | L453-L684 |
| QK / PV | 同上 | L523-L534、L619-L649 |
| softmax | 同上 | L78-L152 |
| gather | 同上 | L230-L325 |
| 索引 | 同上 | L191-L228 |
| 反量化 | `examples/ascend/flashmla/quantization.py` | `dequantize` 全文 |
| 编译入口 | `examples/ascend/flashmla/prefill.py` / `decode.py` | L8-L14 |
| 测试输入适配 | `examples/ascend/flashmla/testing.py` | `prepare_prefill`/`prepare_decode` |
| 语言层 | `tilelang/ascend/language/*.py` | `kernel.py`(frame)、`allocate.py`、`copy_op.py`、`gemm_op.py`、`simd.py`、`annotations.py`、`schedule_hint.py` |
| Pass 流水线 | `tilelang/ascend/pipeline.py` | L40-L219 |
| 后端注册 | `tilelang/ascend/backend.py` | L15-L67 |
| AIC/AIV 拆分 | `src/ascend/transform/lower_scheduled_tir.cc` | L693-L751 |
| 同步与事件上限 | `src/ascend/transform/insert_sync.cc` | L2715-L2792 |
| 自动调度 | `src/ascend/transform/auto_schedule.cc` | L681-L719、L1631-L1706 |
| Codegen | `src/ascend/codegen/codegen_ascend.cc` | L355-L369、L1377-L1409、L1463-L1546、L1701-L1753 |
| 设备函数库 | `src/tl_templates/ascend/simd_inst.h` | `simd_inst::*` |
| 编译驱动 | `tilelang/contrib/bisheng.py` | L210-L231 |
| 运行时 | `src/ascend/runtime/ascend_module.cc` | L515-L532、L640-L680 |
| 硬件池定义 | `tilelang/ascend/language/annotations.py` | L22-L30 |

---

*报告完。所有【源码确认】结论均给出文件与行号；【原理解释】与【优化推导】已显式标注；未在仓库中出现的硬件参数与性能数字一律标注为未确认，未做编造。*

