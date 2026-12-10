# AutoL2Cache Pass 补充算子实验报告

- 报告日期：2026-12-09
- 实验日期：2026-12-09
- 目标后端：Plain AscendC，`target="ascend"`，`dav-3510`
- 设备：Ascend950PR（NPU 5，`ASCEND_RT_VISIBLE_DEVICES=5`）
- 仓库：`/home/l00887844/tilelang-asc`，分支 `codex/auto-l2-cache-unverified`
- 实验脚本：`examples/ascend/auto_l2_cache/ops/`
- 原始数据：`auto_l2_cache_ops_out/`（本仓库根目录，已同步回本地工作区）

本报告只描述本轮实验实际测到的内容。所有结论都能对应到 `auto_l2_cache_ops_out/` 下的
`analysis/*.json`、`bench/*.json`、`ir/<case>/*.ir|*.asc` 或 `noise_floor.json`。

> **代码状态说明（2026-12-10 追加）**：本报告是历史实验记录，描述的是**精简前**的
> AutoL2Cache 实现。自 2026-12-10 起，代码已删除 experimental 模式（`tl.auto_l2_cache_experimental`）
> 以及 `kSharedAcrossBlocks`、`kWriteThenRead` 两个策略分类：跨 block 共享的 load 现在归为
> `kUnknown`，所有 GM store 归为 `kStoreDefault`（当天由 `kWriteOnce` 改名而来），两者都保持路径默认值。文中出现的
> `exp` 变体、`shared_across_blocks`、`write_then_read` 以及"实验规则"均对应已删除的代码路径，
> 实测数据本身未改动。当前实现见 `AutoL2Cache_Technical_Report.md`。
---

## 0. 摘要

1. **站点级差异化决策在真实算子上成立。** 融合 Add+RMSNorm（6 个 GM 站点）在 4096×4096 规模下，
   Pass 给 X、R 两条独立流写入 `NOTALLOC_KEEP(4)`，同时保持 gamma（跨 core 共享）和三条 store 为默认；
   Softmax 的广播 mask 变体同样只旁路输入流、保持共享 mask 为默认。这是本轮最重要的正向证据。
2. **容量阈值与设计一致。** 21 个用例中，kernel 流式字节 < 128 MiB 的 8 个用例 Pass 不写任何 mode；
   ≥ 128 MiB 的 13 个用例只对被证明为流式的 load 写 mode 4。没有出现误判。
3. **非连续访问被正确处理。** Transpose 的 2-D 跨步 GM 区域（stride 8192）被证明为流式并旁路，
   决策与同字节量的 1-D 连续对照完全一致，没有把跨步访问当成连续访问，也没有因此保守放弃优化。
4. **自动策略的性能影响很小。** 13 个发生策略变化的用例里，冷 L2 中位数变化在 −1.54% ~ +1.37% 之间；
   其中 7 个用例的样本区间不重叠，但幅度都在 1.5% 以内。**不能据此宣称普遍性能收益。**
5. **"不误优化"的价值是明确的。** 把所有 load 统一旁路（`manual_bypass`）在小工作集上退化
   +18.93%（add_rmsnorm_512）、+18.00%（layernorm_1024）、+7.17%（add_rmsnorm_2048），
   在跨 core 共享的 mask 上退化 **+82.34%**（冷）/ **+81.52%**（热）。Pass 保持默认避免了这些退化。
6. **热 L2 下旁路可能变慢，但旧方法的高估已被纠正（2026-12-09 专项）。** `softmax_maskrow_8192x4096` 用旧方法（`preload + kernel − preload`）测得 on 比 off 慢 +13.80%；改用 profiler 读取被测 kernel 自身的 `aiv_time` 后为 **+16.0%**（402.96 µs vs 346.62 µs）。`add_rmsnorm_4096x4096` 的热态实验**判定为无效**：相同二进制在热态下相差 10%~11.7%，冷态只差 0.2%~0.3%（其流式工作集恰好等于 128 MiB L2 容量）。完整分析见 `docs/auto_l2_cache/AutoL2Cache_Performance_Regression_Analysis.md`。
   `add_rmsnorm_4096x4096` 的热 L2 数据因样本离散度达 21%~27% 而**不可采信**。
7. **测量有效性有边界。** 在 20 µs 量级，字节完全相同的二进制在同一轮交替测量中相差可达 6%；
   4 份相同二进制的对照实验在 20 µs 量级离散 1.02%，在 38~141 µs 量级离散 0.03%~0.26%。
   因此小于 ~6% 的差异在 20 µs 量级不能归因于缓存模式。
8. **本轮算子只覆盖 7 类访问中的 3 类**（streaming、shared_across_blocks、write_once），
9. **硬件计数器可用（修正原结论）。** 之前"该机器 PMU 无法导出 L2 命中率/HBM 流量"的结论不成立：
10. **本报告的"收益很小"只针对真实算子。** 存在可证明读—读复用的 Mixed 场景是唯一被验证的收益场景：
    2026-12-10 重测（12 组 × 21 轮）确认 Auto 的 `[1,4,1]` 在 9 种 (A,B) 组合中最优（−2.45%），
    而旁路被复用集合会退化 +26%~+28%。详见 `docs/auto_l2_cache/AutoL2Cache_Performance_Regression_Analysis.md` 第 11 节。
   已有探针用的是 `AiCMetrics.PipeUtilization`（只导出 TLB）。改用 `AiCMetrics.L2Cache` 后，
   可以按 kernel launch 导出 L2 hit / miss / victim 计数并换算 HBM 读流量。详见第 15 节。
   未覆盖 `reuse_possible`、`unknown`、`write_then_read`、`explicit`，也没有未建模的普通 GM 访问。

---

## 1. 实验目标与当前覆盖缺口

已有实验覆盖 Vecadd（纯流式）、RMSNorm（默认）、GEMM（高复用）、FlashMLA（复杂真实算子）。
缺口在于：

- 没有**同一个 kernel 内不同站点需要不同策略**的真实算子；
- 没有**归约型**算子（Softmax / LayerNorm）的缓存行为数据；
- 没有**非连续 / 跨步** GM 访问的分析证据；
- 没有**跨 core 共享参数与独立流共存**时的对照数据。

本轮实验针对这四个缺口，**不修改任何生产代码**，只新增实验脚本与算子。

## 2. 新增与复用的算子

| 算子 | 优先级 | 来源 | 访问模式 |
|---|---|---|---|
| `add_rmsnorm` | P0 | 基于 `examples/ascend/example_rmsnorm.py` 改写（复用其 64 core、`T.Pipelined`、双缓冲 UB、`T.SimtVF` 归约结构） | X、R 两条独立流；gamma 跨 core 共享；Y/RES/RSTD 三条 store；`x+r` 在片上完成 |
| `softmax` | P0 | 新写（仓库无 Ascend Softmax 示例） | 输入流 + 输出 store；max/sum 归约在寄存器内 |
| `softmax_maskrow` / `softmax_maskshared` | P0 | 新写，Scale-Mask-Softmax 融合 | 额外一条 per-row mask 流 / 一条跨 core 共享 mask |
| `layernorm` | P1 | 新写 | 与 RMSNorm 对照：多一次均值/方差归约，多一个 beta 参数 |
| `transpose` | P1 | 新写（仓库无 Ascend Transpose 示例） | 2-D 跨步 GM 区域，load 与 store 都是跨步 |
| `copy_flat` | P1 | 新写 | 同字节量的 1-D 连续对照 |

共 21 个用例（算子 × 规模）。所有 kernel 都先在 `smoke.py` 中验证数值正确，再进入正式实验。

**没有做的事**：没有把两个独立 kernel 串联冒充融合；没有为了产生 mode 4 而人为改变访问方式；
`softmax_maskshared` 的广播 mask 和 `softmax_maskrow` 的 per-row mask 都是真实注意力中会出现的形态。

## 3. 实验环境与硬件配置

| 项目 | 实际值 |
|---|---|
| NPU | Ascend950PR（NPU 5，Serial 10265A283921，Health OK） |
| Target arch | `dav-3510` |
| CANN | `/data/shared/cann/cann93/ascend-toolkit/set_env.sh`（9.3.0-beta.1） |
| Python | 3.11.15（`~/venvs/tilelang-asc`） |
| Torch / torch_npu | 2.7.1+cpu / 2.7.1.post8 |
| bisheng | clang 15.0.5 |
| tilelang | 0.1.15+cuda.gitd3454ea5，`build/lib/libtilelang.so` 构建于 2026-12-08 22:19:04（晚于所有源文件） |
| 源码一致性 | 远程工作区与本地 HEAD `17b29721` 逐文件一致，唯一差异是 `src/ascend/op/copy.h` 中一处注释（`NOTALLOC_KEEP` vs `NOTALLOC_CLEAN`），无功能影响 |
| 计时后端 | 冷 L2 用 `msprof`；热 L2 用 NPU event（`msprof` 无法用于 pair 计时） |
| 机器状态 | 7 张 NPU 中多张被其他任务占用；NPU 3 在本轮开始时挂起不可用，故固定使用 NPU 5 |

## 4. 各算子的访问模式分析

完整站点表（每个站点的 buffer、方向、路由、区域 extents、执行域、类别、字节下界、mode、原因）
见 `auto_l2_cache_ops_out/SUMMARY.md` 第 2 节与 `analysis/<case>.json`。以下是要点。

### 4.1 融合 Add + RMSNorm（`add_rmsnorm_*`）

站点（6 个，按词法顺序）：

| # | 站点 | buffer | 方向 | 路由 | 区域 | 执行域 | 类别 |
|---|---|---|---|---|---|---|---|
| 0 | w | W | load | GM→UB | `[0]`，4096 | block `bx`=64 | shared_across_blocks |
| 1 | x | X | load | GM→UB | `[t*524288 + bx*8192]`，8192 | `bx`=64 × `t`=32 | streaming |
| 2 | r | R | load | GM→UB | 同上 | 同上 | streaming |
| 3 | y | Y | store | UB→GM | 同上 | 同上 | write_once |
| 4 | res | RES | store | UB→GM | 同上 | 同上 | write_once |
| 5 | rstd | RSTD | store | UB→GM | `[t*128 + bx*2]`，2 | 同上 | write_once |

- **未建模 GM 访问：0 处**；无动态下标、无别名、无 `unknown`。
- **中间结果留在片上**：`x + r` 在 `T.SimtVF` 内完成并写回 `r_ub`，再由 DMA 写出 RES，没有 GM 往返。
- **跨 Block 共享**：只有 gamma（W）被识别为 `shared_across_blocks`，其余站点 block-private。
- **读后复用**：无。X、R 各被读一次；RES 与 R 是不同 buffer，不构成读写复用。

### 4.2 Softmax / Scale-Mask-Softmax

| 用例 | 站点 | 判定 |
|---|---|---|
| `softmax_*` | x（GM→UB load）、y（UB→GM store） | x 在流式字节 ≥128 MiB 时 mode 4；y 保持默认 |
| `softmax_maskrow_8192x4096` | x、mask、y | x=4、mask=4（两条独立流，合计 256 MiB）、y 默认 |
| `softmax_maskshared_8192x4096` | x、mask、y | x=4、**mask 保持默认**（跨 core 共享）、y 默认 |

- Max、Sum 两次归约都在寄存器/fragment 内完成，**不产生额外 GM 访问**，因此归约型算子在本轮
  没有表现出特殊的缓存访问行为。
- 行长从 1024 到 8192（`softmax_32768x1024` / `softmax_4096x8192`，都是 128 MiB）不改变决策，
  说明分析依据的是逻辑字节与执行域，而不是 tile 形状。

### 4.3 LayerNorm

站点：W（shared）、B（shared）、X（streaming）、Y（write_once）。
与 RMSNorm 相比多了一次方差归约和一个 beta 参数，但**两次归约都在片上**，
因此 GM 访问模式与 RMSNorm 同构，决策也同构（X 在 ≥128 MiB 时 mode 4，W/B 保持默认）。

### 4.4 Transpose / 连续对照

`transpose_8192x8192_t64` 的 X 站点区域为 2-D：`indices=[t//2*64, t%2*4096 + bx*64]`，
`extents=[64,64]`，`strides=[8192,1]`——**物理上跨步 8192**。分析器证明其为 streaming
（各 (t, bx) 实例互不重叠），在 256 MiB 时写入 mode 4。
同字节量的 `copy_flat_8192x8192_t4096`（1-D 连续）得到完全相同的决策。
`transpose_8192x8192_t128`（更大的 tile）决策相同。**没有出现把非连续访问误判为连续流式访问的情况。**

## 5. AutoL2Cache 最终策略选择

| 用例 | 流式字节 | 自动改写站点 | 判定 |
|---|---|---|---|
| add_rmsnorm_512x4096 | 16 MiB | 0 | 全部默认 |
| add_rmsnorm_2048x4096 | 64 MiB | 0 | 全部默认 |
| add_rmsnorm_4096x4096 | 128 MiB | 2 | x=4, r=4 |
| add_rmsnorm_16384x4096 | 512 MiB | 2 | x=4, r=4 |
| softmax_512x4096 | 8 MiB | 0 | 全部默认 |
| softmax_4096x4096 | 64 MiB | 0 | 全部默认 |
| softmax_8192x4096 | 128 MiB | 1 | x=4 |
| softmax_16384x4096 | 256 MiB | 1 | x=4 |
| softmax_32768x1024 | 128 MiB | 1 | x=4 |
| softmax_4096x8192 | 128 MiB | 1 | x=4 |
| softmax_maskrow_8192x4096 | 256 MiB | 2 | x=4, mask=4 |
| softmax_maskshared_8192x4096 | 128 MiB | 1 | x=4（mask 保持默认） |
| layernorm_1024x4096 | 16 MiB | 0 | 全部默认 |
| layernorm_4096x4096 | 64 MiB | 0 | 全部默认 |
| layernorm_8192x4096 | 128 MiB | 1 | x=4 |
| layernorm_16384x4096 | 256 MiB | 1 | x=4 |
| transpose_4096x4096_t64 | 64 MiB | 0 | 全部默认 |
| transpose_8192x8192_t64 | 256 MiB | 1 | x=4 |
| transpose_8192x8192_t128 | 256 MiB | 1 | x=4 |
| copy_flat_4096x4096_t4096 | 64 MiB | 0 | 全部默认 |
| copy_flat_8192x8192_t4096 | 256 MiB | 1 | x=4 |

**区分用户 hint 与 Pass 写入**：`analysis/<case>.json` 中每个站点同时记录 `user_hint`（pass-off IR 上的值）
与 `auto_value`（pass-on IR 上新增的值）。本轮所有 kernel 都不写用户 hint，因此
`auto_site_count` 就是 Pass 自动插入的站点数；非空的 `l2_cache_ctrl` 数量没有被当作自动站点数使用。

**为什么选择这些 mode**：流式 load 的 `kernel_streaming_bytes + reused_working_set_bytes >= L2 容量(128 MiB)`
时写 4（`streaming load bypasses L2 because kernel footprint exceeds capacity`）。
**为什么其他站点不改**：gamma / beta / 广播 mask 被判为 `shared_across_blocks`（多个 block 可能传同一批字节），
store 被判为 `write_once`；两者在默认策略下都保持路径默认值。

## 6. 正确性

| 检查 | 结果 |
|---|---|
| 所有组与 `off` 逐位一致 | 21/21 用例全部通过（`on`、`exp`、`manual_default`、`manual_auto`、`manual_lv`、`manual_bypass`） |
| 与 PyTorch 参考值比较 | 全部通过 |
| Add+RMSNorm 最大绝对误差 | ≤ 3.815e-06 |
| Softmax 最大绝对误差 | ≤ 1.397e-09 |
| LayerNorm 最大绝对误差 | ≤ 2.861e-06 |
| Transpose / copy_flat | 逐位相等（误差 0） |

LayerNorm 的**最大相对误差**达到 1.5（`layernorm_4096x4096`），原因是参考值中 `x - mean` 存在接近 0 的元素，
相对误差被放大；对应的最大绝对误差只有 2.861e-06。报告中以绝对误差为准。

覆盖的数据规模：每个算子 3~4 个规模，覆盖小（16 MiB）、中（64 MiB）、阈值（128 MiB）、大（256~512 MiB），
以及 softmax 的三种行长（1024/4096/8192）和两种 mask 形态。

## 7. 性能对比

方法：每组 11 个样本；每个样本内对所有组**随机顺序**各测一次；每个样本 `_n_warmup=5`、`_n_repeat=10`，
`do_bench` 在每次重复前用 256 MiB 缓冲冲刷 L2；样本内取中位数。原始每轮数据在 `bench/<case>.json` 的
`samples_ms` 中。

### 7.1 冷 L2：中位数 ms（括号内为相对 off 的变化）

| 用例 | off | on | exp | manual_default | manual_auto | manual_lv | manual_bypass |
|---|---|---|---|---|---|---|---|
| add_rmsnorm_512x4096 | 0.0281 | 0.0281 (-0.00%) | 0.0281 (-0.13%) | 0.0282 (+0.36%) | — | 0.0281 (+0.07%) | 0.0334 (+18.93%) |
| add_rmsnorm_2048x4096 | 0.0982 | 0.0985 (+0.38%) | 0.0981 (-0.04%) | 0.0979 (-0.26%) | — | 0.0981 (-0.03%) | 0.1052 (+7.17%) |
| add_rmsnorm_4096x4096 | 0.2030 | 0.1999 (-1.54%) | 0.2003 (-1.34%) | 0.2027 (-0.15%) | 0.2002 (-1.39%) | 0.2028 (-0.12%) | 0.2048 (+0.88%) |
| add_rmsnorm_16384x4096 | 0.8481 | 0.8445 (-0.42%) | 0.8439 (-0.49%) | 0.8480 (-0.00%) | 0.8450 (-0.36%) | 0.8484 (+0.04%) | 0.8476 (-0.05%) |
| softmax_512x4096 | 0.0207 | 0.0207 (-0.07%) | 0.0219 (+5.46%) | 0.0221 (+6.50%) | — | 0.0209 (+0.62%) | 0.0206 (-0.47%) |
| softmax_4096x4096 | 0.1410 | 0.1413 (+0.20%) | 0.1414 (+0.30%) | 0.1413 (+0.19%) | — | 0.1411 (+0.05%) | 0.1419 (+0.65%) |
| softmax_8192x4096 | 0.2811 | 0.2828 (+0.61%) | 0.2822 (+0.38%) | 0.2809 (-0.06%) | 0.2827 (+0.55%) | 0.2813 (+0.07%) | — |
| softmax_16384x4096 | 0.5625 | 0.5653 (+0.50%) | 0.5645 (+0.35%) | 0.5623 (-0.03%) | 0.5672 (+0.83%) | 0.5630 (+0.08%) | — |
| softmax_32768x1024 | 0.4773 | 0.4732 (-0.85%) | 0.4731 (-0.87%) | 0.4773 (+0.00%) | 0.4731 (-0.86%) | 0.4773 (+0.00%) | — |
| softmax_4096x8192 | 0.2704 | 0.2695 (-0.31%) | 0.2695 (-0.33%) | 0.2703 (-0.01%) | 0.2694 (-0.36%) | 0.2710 (+0.22%) | — |
| softmax_maskrow_8192x4096 | 0.3478 | 0.3474 (-0.13%) | 0.3474 (-0.13%) | 0.3479 (+0.01%) | 0.3475 (-0.10%) | 0.3478 (-0.01%) | — |
| softmax_maskshared_8192x4096 | 0.2982 | 0.3016 (+1.14%) | 0.2990 (+0.25%) | 0.2980 (-0.07%) | 0.3017 (+1.16%) | 0.2992 (+0.34%) | 0.5438 (+82.34%) |
| layernorm_1024x4096 | 0.0378 | 0.0378 (-0.00%) | 0.0378 (-0.09%) | 0.0378 (-0.05%) | — | 0.0379 (+0.05%) | 0.0447 (+18.00%) |
| layernorm_4096x4096 | 0.1411 | 0.1411 (-0.06%) | 0.1410 (-0.09%) | 0.1411 (-0.02%) | — | 0.1357 (-3.85%) | 0.1494 (+5.86%) |
| layernorm_8192x4096 | 0.2778 | 0.2816 (+1.37%) | 0.2816 (+1.38%) | 0.2779 (+0.03%) | 0.2815 (+1.35%) | 0.2782 (+0.15%) | 0.2905 (+4.59%) |
| layernorm_16384x4096 | 0.5634 | 0.5624 (-0.18%) | 0.5625 (-0.16%) | 0.5632 (-0.03%) | 0.5623 (-0.20%) | 0.5640 (+0.10%) | 0.5710 (+1.36%) |
| transpose_4096x4096_t64 | 0.3815 | 0.3815 (-0.01%) | 0.3816 (+0.02%) | 0.3815 (-0.02%) | — | 0.3814 (-0.04%) | 0.3813 (-0.07%) |
| transpose_8192x8192_t64 | 1.5298 | 1.5257 (-0.27%) | 1.5263 (-0.23%) | 1.5297 (-0.01%) | 1.5264 (-0.23%) | 1.5299 (+0.01%) | — |
| transpose_8192x8192_t128 | 1.4205 | 1.4202 (-0.02%) | 1.4200 (-0.03%) | 1.4204 (-0.01%) | 1.4202 (-0.02%) | 1.4212 (+0.05%) | — |
| copy_flat_4096x4096_t4096 | 0.1101 | 0.1102 (+0.08%) | 0.1101 (-0.02%) | 0.1099 (-0.18%) | — | 0.1106 (+0.43%) | 0.1098 (-0.26%) |
| copy_flat_8192x8192_t4096 | 0.4429 | 0.4434 (+0.10%) | 0.4434 (+0.12%) | 0.4435 (+0.13%) | 0.4429 (+0.01%) | 0.4456 (+0.61%) | — |

`—` 表示该组与另一组配置完全相同，被去重后记录为别名（见 `bench/<case>.json` 的 `aliases`）。
例如 softmax 只有一个 load 站点时，`manual_bypass`（全部 load=4）与 `manual_auto` 相同。

### 7.2 off 与 on 的样本区间

| 用例 | off 中位数 [最小, 最大] | on 中位数 [最小, 最大] | Δ | 区间重叠 |
|---|---|---|---|---|
| add_rmsnorm_4096x4096 | 0.2030 [0.2019, 0.2043] | 0.1999 [0.1993, 0.2008] | -1.54% | 否 |
| add_rmsnorm_16384x4096 | 0.8481 [0.8469, 0.8492] | 0.8445 [0.8430, 0.8456] | -0.42% | 否 |
| softmax_32768x1024 | 0.4773 [0.4771, 0.4773] | 0.4732 [0.4730, 0.4733] | -0.85% | 否 |
| softmax_4096x8192 | 0.2704 [0.2701, 0.2706] | 0.2695 [0.2692, 0.2699] | -0.31% | 否 |
| softmax_maskshared_8192x4096 | 0.2982 [0.2975, 0.2987] | 0.3016 [0.3005, 0.3030] | +1.14% | 否 |
| layernorm_8192x4096 | 0.2778 [0.2776, 0.2789] | 0.2816 [0.2813, 0.2818] | +1.37% | 否 |
| transpose_8192x8192_t64 | 1.5298 [1.5287, 1.5312] | 1.5257 [1.5243, 1.5280] | -0.27% | 否 |

其余 14 个用例的 off/on 区间重叠（差异在测量分辨率内）。**7 个区间不重叠的用例里，5 个变快、2 个变慢，
幅度全部在 1.5% 以内。**

### 7.3 热 L2（近似）

> **2026-12-09 专项复核**：本节使用 `preload + kernel − preload` 的两次计时相减，该方法会放大系统漂移，且无法证明输入在 kernel 执行期间驻留 L2。专项报告改用 profiler 读取被测 kernel 自身的 `aiv_time` 与 L2 计数器，结论与本节方向一致但幅度不同（maskrow +16.0% vs 本节 +13.80%），并把 `add_rmsnorm_4096x4096` 的热态实验判定为无效。引用本节数字时必须同时说明测量方法。

构造方式：先用一个默认 mode 的 reader kernel 把同一批输入读一遍，再测目标 kernel，
报告 `time(preload + kernel) - time(preload)`；`do_bench` 在每次重复前仍会冲刷 L2，因此每一对测量都从冷态开始，
由 preload 把数据带回 L2。**这是近似值**：无法验证输入确实驻留在 L2，也无法排除前序 kernel 的影响；
当预读字节超过 L2 容量时，preload 根本无法"预热"，记录中用 `warm_meaningful=false` 标出。
本轮热 L2 使用与冷 L2 相同的交替采样（每样本内随机顺序）。

| 用例 | 预读字节 | 预读 ≤ L2 | off | on | manual_auto | manual_bypass |
|---|---|---|---|---|---|---|
| add_rmsnorm_4096x4096 | 128 MiB | 是 | 0.1874 | 0.2123 (+13.31%) | 0.2141 (+14.24%) | 0.1697 (-9.42%) |
| add_rmsnorm_16384x4096 | 512 MiB | 否 | 0.8454 | 0.7751 (-8.31%) | 0.7738 (-8.46%) | 0.7801 (-7.72%) |
| softmax_8192x4096 | 128 MiB | 是 | 0.2625 | 0.2692 (+2.55%) | 0.2670 (+1.72%) | — |
| softmax_16384x4096 | 256 MiB | 否 | 0.5247 | 0.5218 (-0.56%) | 0.5301 (+1.02%) | — |
| softmax_32768x1024 | 128 MiB | 是 | 0.4766 | 0.4753 (-0.27%) | 0.4752 (-0.28%) | — |
| softmax_4096x8192 | 128 MiB | 是 | 0.2494 | 0.2504 (+0.40%) | 0.2499 (+0.18%) | — |
| softmax_maskrow_8192x4096 | 256 MiB | 否 | 0.3463 | 0.3940 (+13.80%) | 0.3943 (+13.88%) | — |
| softmax_maskshared_8192x4096 | 128 MiB | 是 | 0.2908 | 0.2977 (+2.37%) | 0.2981 (+2.51%) | 0.5278 (+81.52%) |
| layernorm_8192x4096 | 128 MiB | 是 | 0.2644 | 0.2669 (+0.95%) | 0.2673 (+1.10%) | 0.2686 (+1.59%) |
| layernorm_16384x4096 | 256 MiB | 否 | 0.5290 | 0.5228 (-1.17%) | 0.5225 (-1.22%) | 0.5305 (+0.28%) |
| transpose_8192x8192_t64 | 256 MiB | 否 | 1.5263 | 1.5219 (-0.29%) | 1.5201 (-0.41%) | — |
| transpose_8192x8192_t128 | 256 MiB | 否 | 1.4202 | 1.4197 (-0.04%) | 1.4202 (-0.00%) | — |
| copy_flat_8192x8192_t4096 | 256 MiB | 否 | 0.4413 | 0.4514 (+2.30%) | 0.4507 (+2.13%) | — |

结论与限制：

- `softmax_maskrow_8192x4096` 的 +13.80% 区间不重叠（off [0.3453, 0.3482]，on [0.3893, 0.3985]），
  是本轮最明确的热态退化：**当工作集只有部分能驻留 L2 时，把两条流都旁路会损失可利用的命中**。
- `add_rmsnorm_4096x4096` 的热态数据**不可采信**：on 的 11 个样本离散度 21.7%、manual_auto 27.2%，
  而 off/manual_default/manual_bypass 只有 2.9%~8.6%；且 on 与 manual_bypass 只差一个 16 KiB 的 gamma load，
  却相差 22 个百分点，流量无法解释。预读字节恰好等于 L2 容量（128 MiB），是否驻留本身是临界状态。
- 预读字节 > L2 的用例（标记为"否"）不能称为热 L2 实验，只能说明"部分预热"下的表现。

## 8. 编译耗时

每个对比组单独编译（`tilelang.disable_cache()`，确保 pass-off/pass-on 都重新生成代码）。

| 算子 | 编译耗时范围（秒） | on 相对 off |
|---|---|---|
| add_rmsnorm | 2.47 ~ 2.74 | 无可测差异（±0.1 s） |
| softmax | 2.34 ~ 2.79 | 无可测差异 |
| layernorm | 2.39 ~ 2.70 | 无可测差异 |
| transpose / copy_flat | 2.16 ~ 2.52 | 无可测差异 |

Pass 只增加注解与一次静态分析；`analyze.py` 记录的 lowering 耗时（不含 bisheng）在 0.06~0.35 s 之间，
`on` 与 `off` 的差异在 0.05 s 以内。完整数据见 `bench/<case>.json` 的 `compile_seconds` 与
`analysis/<case>.json` 的 `lower_seconds`。

## 9. 测量有效性

### 9.1 相同二进制的离散度（`noise_floor.json`）

同一配置编译 4 份（内核缓存关闭），先确认生成的 AscendC 源码与设备 ELF 逐字节相同，再用同样的交替采样计时：

| 用例 | 二进制是否相同 | 4 份中位数（ms） | 离散度 |
|---|---|---|---|
| softmax_512x4096 | 是 | 0.0220 / 0.0221 / 0.0221 / 0.0219 | 1.02% |
| layernorm_1024x4096 | 是 | 0.0379 ×4 | 0.03% |
| add_rmsnorm_2048x4096 | 是 | 0.0980 / 0.0980 / 0.0982 / 0.0980 | 0.16% |
| softmax_4096x4096 | 是 | 0.1412 / 0.1415 / 0.1413 / 0.1416 | 0.26% |

### 9.2 一个必须记录的异常

在 `softmax_512x4096`（20 µs 量级）的主实验中，`off`、`on`、`exp`、`manual_default` 四组的
**源码与设备 ELF 完全相同**（已用 `C.device_binary` 复核 sha256 一致），但测得
off=0.0207、on=0.0207、exp=0.0219、manual_default=0.0221；而二进制**不同**的 `manual_lv`(0.0209)
与 `manual_bypass`(0.0206) 反而与 off 一致。也就是说，该差异与缓存模式**无关**，
与二进制内容也无关，更像是与编译/加载顺序或设备侧分配相关的系统性效应。

因此本报告规定：**在 20 µs 量级，小于 ~6% 的组间差异不能归因于缓存模式**；
在 ≥100 µs 量级，相同二进制的离散度为 0.03%~0.26%，此时 0.5% 以上的差异才有解释力。

### 9.3 Manual Auto 是否复现 On

21 个用例中，`manual_auto` 与 `on` 的 DMA 操作数**全部一致**（`manual_auto_matches_on=true`）；
在 13 个发生策略变化的用例中，两组的冷 L2 中位数差异在 0.00%~0.33% 之间（见 7.1 表）。
`manual_default` 与 `off` 的操作数也全部一致，差异在 ±0.36% 以内（除 9.2 所述的 20 µs 异常）。

## 10. 逐算子回答

### 10.1 融合 Add + RMSNorm

1. **实际站点**：W(load)、X(load)、R(load)、Y(store)、RES(store)、RSTD(store)，共 6 个。
2. **访问模式**：W 跨 core 共享；X、R 是两条 block-private 的独立流；三条 store 各写一次。
3. **修改了哪些站点**：仅 X、R（4096×4096 与 16384×4096 两个规模）。
4. **为什么**：两条流的合计流式字节达到/超过 128 MiB 容量。
5. **为什么其他站点不改**：W 是跨 core 共享（多个 block 可能传同一批字节），store 是 write-once，默认策略都保持路径默认。
6. **On 与 Off 是否有稳定差异**：4096×4096 为 −1.54%（区间不重叠，样本离散度 <0.6%）；16384×4096 为 −0.42%（区间不重叠）；512/2048 规模 Pass 未改动任何操作数，差异在噪声内。
7. **Manual Auto 是否复现**：是（−1.39% / −0.36%，操作数一致）。
8. **是否存在 mode 反而降低性能**：冷态下 `manual_bypass`（连 gamma 一起旁路）比 on 慢 2.4 个百分点；热态数据不可采信（见 7.3）。
9. **是否验证了新的分析能力**：是——这是本轮唯一同时包含"两条独立流 + 一个跨 core 共享参数 + 三条 store"的真实算子，Pass 给出了站点级差异化决策。
10. **误判/保守/盲区**：未发现误判。保守之处是 `manual_bypass` 在小规模上会退化 7%~19%，Pass 的阈值规则正好避开了它。

### 10.2 Softmax / Scale-Mask-Softmax

1. **站点**：plain 为 X、Y；融合变体多一个 MASK。
2. **访问模式**：X 是流式；MASK 在 per-row 变体中是第二条流，在广播变体中跨 core 共享；Y 是 write-once。
3. **修改了哪些站点**：X（≥128 MiB）；per-row 变体中 X 与 MASK 都改；广播变体中只改 X。
4. **为什么**：流式字节达到容量；两条流合计 256 MiB 更超容量。
5. **为什么其他站点不改**：广播 mask 被 64 个 core 重复读取，旁路会让每个 core 都从 HBM 取。
6. **On 与 Off 是否有稳定差异**：冷态 −0.85%~+1.14%，其中 `softmax_32768x1024`(−0.85%)、`softmax_4096x8192`(−0.31%)、`softmax_maskshared`(+1.14%) 区间不重叠；热态 `softmax_maskrow` +13.80%（区间不重叠）。
7. **Manual Auto 是否复现**：是。
8. **是否有 mode 降低性能**：广播 mask 上一律旁路会退化 +82.34%（冷）/ +81.52%（热）；per-row mask 在热态下旁路退化 +13.80%。
9. **是否验证了新能力**：是——归约型算子 + 共享参数与独立流共存。
10. **误判/保守/盲区**：未发现误判。归约（max/sum）不产生 GM 访问，因此本算子**没有**验证"归约型算子存在特殊缓存行为"这一假设。

### 10.3 LayerNorm

1. **站点**：W(load)、B(load)、X(load)、Y(store)。
2. **访问模式**：W、B 跨 core 共享；X 流式；Y write-once。
3. **修改了哪些站点**：仅 X（8192×4096 与 16384×4096）。
4. **为什么**：X 的流式字节达到 128 MiB / 256 MiB。
5. **为什么其他不改**：W、B 跨 core 共享；Y 是 store。
6. **On 与 Off 是否有稳定差异**：8192×4096 为 +1.37%（区间不重叠，变慢）；16384×4096 为 −0.18%（区间重叠）。
7. **Manual Auto 是否复现**：是（+1.35% / −0.20%）。
8. **是否有 mode 降低性能**：`manual_bypass` 在小规模退化 +18.00%/+5.86%，在 8192 规模退化 +4.59%。
9. **是否验证了新能力**：部分——与 RMSNorm 形成对照，结论是**均值/方差两次归约不改变 GM 访问模式**，
   因此两者的站点结构与策略选择同构，差异只体现在多一个共享参数（beta）。
10. **误判/保守/盲区**：无。

### 10.4 Transpose / Layout Transform

1. **站点**：X(load)、Y(store)，两者都是 2-D 跨步区域。
2. **访问模式**：X 是 block-private 流式（跨步 8192）；Y 是 write-once（跨步 8192）。
3. **修改了哪些站点**：仅 X（8192×8192 两个 tile 尺寸）。
4. **为什么**：256 MiB 流式字节超过容量，且分析器证明了各 (t, bx) 实例的物理位区间互不重叠。
5. **为什么其他不改**：Y 是 store。
6. **On 与 Off 是否有稳定差异**：t64 为 −0.27%（区间不重叠）；t128 为 −0.02%（区间重叠）。
7. **Manual Auto 是否复现**：是。
8. **是否有 mode 降低性能**：无（该用例只有一个 load 站点，`manual_bypass` 与 `manual_auto` 相同）。
9. **是否验证了新能力**：是——非连续访问被正确分析，**没有**被误判为连续流式访问，也没有因为跨步而保守放弃。
10. **误判/保守/盲区**：无。tile 尺寸（64 vs 128）不改变决策，只改变绝对耗时（1.53 ms vs 1.42 ms）。

## 11. 对 AutoL2Cache 分析能力的评价

**已验证的能力**

- 在真实算子上按站点给出不同策略（流式旁路 / 共享保持默认 / store 保持默认）。
- 容量阈值规则在 21 个用例上全部与设计一致，没有出现"小工作集被旁路"。
- 跨步 2-D 区域的流式证明成立，物理位区间比较没有把跨步访问误判为连续。
- 跨 core 共享（gamma、beta、广播 mask）被正确识别并保持默认；这一条在本轮有明确的负向对照价值
  （一律旁路退化 6%~82%）。
- 用户显式 hint 与 Pass 自动值可区分（`user_hint` / `auto_value` 分别记录）。

**本轮没有验证的能力（覆盖缺口）**

- 7 类访问中只出现 3 类：streaming、shared_across_blocks、write_once。
  `reuse_possible`（读—读正向复用）、`unknown`、`write_then_read`、`explicit` 在这些算子中没有出现，
  因此本轮**没有**验证读—读保活路径。
- 没有未建模的普通 GM Load/Store、没有动态下标、没有别名、没有 `while`/条件分支，
  因此这些保守回退路径本轮未被真实算子触发。
- 没有 GM→L1 / L0C→GM 站点（这些算子全部是 GM↔UB）。

**观察到的保守之处**

- store 一律保持默认（`write_once`），即使在 512 MiB 的写流量下也没有尝试任何 store 策略；
  `manual_bypass` 的 store 保持默认，因此本轮没有 store 侧的对照数据。

## 12. 当前策略的不足与后续优化方向

1. **收益幅度小**：自动策略在这些算子上的冷态影响在 ±1.5% 以内，且方向不一致（5 个变快、2 个变慢）。
   在没有硬件计数器（L2 命中率 / HBM 流量）的情况下，无法判断这些变化来自缓存还是来自代码布局。
2. **热态可能受损**：`softmax_maskrow` 在部分预热下退化 13.8%。当前策略只依据"逻辑字节是否达到容量"，
   没有考虑输入是否可能已经驻留 L2（IR 也无法证明）。可考虑在 `T.copy` 上提供显式的"输入已驻留"提示。
3. **阈值是单一容量值**：128 MiB 是硬件 profile 的容量，没有建模 cache line、DMA 粒度、
   并发 block 驻留和实际可用容量。`add_rmsnorm_4096`（恰好 128 MiB）的热态结果就显示出临界不稳定。
4. **store 侧完全保守**：写流量占总流量的一半以上（add_rmsnorm 写 3 条、流式 2 条），但没有任何 store 策略被评估。
5. **测量方法需要更强的对照**：本轮发现相同二进制在 20 µs 量级可相差 6%，说明需要更严格的
   二进制一致性检查（比较 ELF sha256）与更多的重复编译对照，才能把小差异归因到缓存模式。

## 13. 未完成的实验与原因

| 项目 | 状态 | 原因 |
|---|---|---|
| msprof 硬件性能指标（L2 命中率、外部内存流量） | 未做 | 已有报告记录该机器的 PMU 探针无法导出可用的 L2 命中率/流量指标；本轮未重复尝试，因此**不声称任何硬件计数器层面的收益** |
| ~~msprof 硬件性能指标~~ | **已完成（见第 15 节）** | 原结论不成立；改用 `AiCMetrics.L2Cache` 后可按 kernel 导出 L2 hit/miss/victim 并换算 HBM 读流量 |
| 真正可控的冷/热 L2 | **部分完成** | 2026-12-09 专项改为读取被测 kernel 自身的 `aiv_time` 与 L2 计数器，不再依赖两次计时相减；但工作集恰好等于 L2 容量的用例（Add+RMSNorm 4096）热态仍不稳定，已判定为无效 |
| 读—读复用型真实算子 | 未做 | 不在本轮 P0/P1 清单内；现有 Mixed 实验已覆盖该路径 |
| GM→L1 / L0C→GM 站点 | 未做 | 本轮算子全部是 GM↔UB；GEMM 已有实验覆盖 GM→L1 |
| 在多张 NPU 上交叉验证 | 未做 | NPU 3 挂起、NPU 0/1/2/4/6 被其他任务占用，只在 NPU 5 上测量 |

## 14. 产物路径

| 内容 | 路径 |
|---|---|
| 实验脚本 | `examples/ascend/auto_l2_cache/ops/{ops,registry,analyze,bench,summarize,noise_floor,smoke}.py`、`run_all.sh` |
| PMU 计数器探针 | `examples/ascend/auto_l2_cache/ops/{pmu_probe,sysmem_app}.py` |
| PMU 计数器结果 | `auto_l2_cache_ops_out/pmu/<case>/<group>_<mode>.json`、`pmu/<case>_summary.json`、`pmu/**/{op_summary,kernel_details,l2_cache,soc_pmu}*.csv` |
| 本报告 | `examples/ascend/auto_l2_cache/ops/REPORT.md` |
| 数据汇总（全部表格） | `auto_l2_cache_ops_out/SUMMARY.md` |
| 每用例访问模式分析 | `auto_l2_cache_ops_out/analysis/<case>.json`、`analysis.json` |
| 每用例性能与正确性（含每轮原始数据） | `auto_l2_cache_ops_out/bench/<case>.json`、`bench.json` |
| 测量有效性对照 | `auto_l2_cache_ops_out/noise_floor.json` |
| IR 与 AscendC 源码 | `auto_l2_cache_ops_out/ir/<case>/{after_pass_on.ir,lowered_*.ir,source_*.asc}` |
| 报告用宽表 | `auto_l2_cache_ops_out/REPORT_TABLES.md` |

---

## 15. 硬件计数器验证（2026-12-09 追加）

### 15.1 结论：原结论不成立

`AutoL2Cache_Technical_Report.md` 中"该机器 PMU 探针没有导出可用的 L2 命中率或外部内存流量"的结论**不成立**。
根因是已有探针（`/tmp/auto_l2_mixed_counters.py`）使用了
`torch_npu.profiler.AiCMetrics.PipeUtilization`，该指标组只导出 TLB 命中率。
改用 **`AiCMetrics.L2Cache`** 后，本机可以导出按 kernel launch 归因的 L2 计数器。

| 指标 | 来源 | 可用性 | 实测含义 |
|---|---|---|---|
| `aiv_read_local_l2_hit` | `op_summary.csv` / `kernel_details.csv` | 可用 | 命中的 L2 读访问，单位 128 B 行 |
| `aiv_read_local_l2_victim` | 同上 | 可用 | 未命中但**分配了 L2 行**的读访问（mode 0 默认路径），单位 128 B 行 |
| `aiv_read_local_l2_miss` | 同上 | 可用 | 未命中且**不分配 L2 行**的读访问（mode 4 `NOTALLOC_KEEP`），单位 256 B 的 HBM 请求 |
| `aiv_write_local_l2_hit/miss` | 同上 | 可用 | 写侧计数，单位 1 KiB；本轮各组相同（store 全部走路径默认值 4） |
| `aiv_total_cycles` / `aiv_time(us)` | 同上 | 可用 | AIV 侧周期与时间 |
| `l2_cache.csv` `Hit Rate` | `msprof --l2` | **N/A** | 该芯片不导出该标量；同表 `Victim Rate` 可用 |
| `soc_pmu.csv` `TLB Hit/Miss Rate` | `msprof --l2` | 可用 | 与缓存模式无关 |
| `hbm_*.csv` `Read/Write(MB/s)` | `msprof --sys-hardware-mem` | 可用但**不可按 kernel 归因** | 设备级采样 |
| `llc_*.csv` `Hit Rate(%)` | `msprof --llc-profiling` | 可用但**不可按 kernel 归因** | 设备级采样 |

### 15.2 计数器单位的验证

`victim × 128 B` 与 `miss × 256 B` 在 5 个独立配置上都精确等于逻辑读字节数，因此单位推断成立：

| 用例 | 逻辑读字节 | `off` 的 `victim × 128 B` | `on` 的 `miss × 256 B` |
|---|---|---|---|
| add_rmsnorm_4096x4096（X+R） | 128.0 MiB | 1,048,966 × 128 = 128.0 MiB | 524,295 × 256 = 128.0 MiB |
| add_rmsnorm_4096x4096（+gamma×64） | 129.0 MiB | — | 528,392 × 256 = 129.0 MiB（`manual_bypass`） |
| softmax_8192x4096（X） | 128.0 MiB | 1,048,610 × 128 = 128.0 MiB | 524,301 × 256 = 128.0 MiB |
| softmax_16384x4096（X） | 256.0 MiB | 2,097,184 × 128 = 256.0 MiB | 1,048,588 × 256 = 256.0 MiB |
| softmax_maskshared_8192x4096（X+mask×64×32） | 160.0 MiB | — | 655,380 × 256 = 160.0 MiB（`manual_bypass`） |

### 15.3 逐组计数（冷 L2，每次 launch 前用 256 MiB 归约冲刷）

| 用例 | 组 | read hit | read miss | read victim | HBM 读流量 | L2 行分配 | aiv_time(us) |
|---|---|---|---|---|---|---|---|
| add_rmsnorm_4096x4096 | off | 9,021 | 6 | 1,048,966 | ≈0 | 128.0 MiB | 202.85 |
| add_rmsnorm_4096x4096 | on | 9,167 | 524,295 | 277 | 128.0 MiB | 34.7 KB | 200.50 |
| add_rmsnorm_4096x4096 | manual_bypass | 1,238 | 528,392 | 21 | 129.0 MiB | 2.6 KB | 207.41 |
| softmax_8192x4096 | off | 49,893 | 10 | 1,048,610 | ≈0 | 128.0 MiB | 282.07 |
| softmax_8192x4096 | on | 49,921 | 524,301 | 29 | 128.0 MiB | 3.6 KB | 281.46 |
| softmax_16384x4096 | off | 99,047 | 9 | 2,097,184 | ≈0 | 256.0 MiB | 569.83 |
| softmax_16384x4096 | on | 99,075 | 1,048,588 | 31 | 256.0 MiB | 3.9 KB | 566.59 |
| softmax_maskshared_8192x4096 | off | 360,697 | 21 | 1,048,879 | ≈0 | 128.0 MiB | 301.61 |
| softmax_maskshared_8192x4096 | on | 364,844 | 524,310 | 304 | 128.0 MiB | 38 KB | 300.64 |
| softmax_maskshared_8192x4096 | manual_bypass | 98,772 | 655,380 | 42 | **160.0 MiB** | 5.3 KB | **543.84** |

热 L2（launch 之间不冲刷）：

| 用例 | 组 | read hit | read miss | read victim | aiv_time(us) |
|---|---|---|---|---|---|
| add_rmsnorm_4096x4096 | off | 91,294 | 1 | 965,538 | 196.90 |
| add_rmsnorm_4096x4096 | on | 8,254 | 524,289 | 0 | 199.16 |
| add_rmsnorm_4096x4096 | manual_bypass | 124 | 528,385 | 0 | 205.95 |

### 15.4 硬件层面的四点结论

1. **mode 4 的实际作用是"不分配 L2 行"，而不是"减少 HBM 流量"。**
   冷态下 `off` 与 `on` 的 HBM 读流量都是 128.0 MiB/launch；区别是 `off` 把这些行分配进 L2
   （`victim` 1,048,966），`on` 不分配（`miss` 524,295）。这与 `NOTALLOC_KEEP` 的语义一致，
   也说明**旁路流式读不会凭空省掉 HBM 带宽**，它省的是对 L2 的占用。
2. **共享参数保持默认在硬件上可见。** add_rmsnorm 的 gamma 被 64 个 core 重复读取，
   `on` 保留了 `hit ≈ 9,167`（≈ 64 × 16 KiB / 128 B = 8,192），而 `manual_bypass` 把它降到 1,238。
3. **`softmax_maskshared` 的 +82% 退化有了硬件解释。** `manual_bypass` 比 `on` 多 131,070 次 miss，
   即 **+32.0 MiB/launch** 的额外 HBM 读流量，恰好等于 16 KiB mask × 64 core × 32 次迭代；
   `aiv_time` 从 300.64 µs 升到 543.84 µs。这不再是推断，而是测到的字节数。
4. **冷热差异符合预期。** `off` 在热态下 `victim` 从 1,048,966 降到 965,538、`hit` 从 9,021 升到 91,294，
   说明上一轮 launch 留在 L2 的行被复用；`on` 的 `miss` 在冷热态几乎不变（524,295 / 524,289），
   因为 mode 4 永远不分配，也就永远不可能命中。

### 15.5 设备级采样：可用但不可用于定量结论

`msprof --sys-hardware-mem=on --llc-profiling=read` 可以导出 HBM 读写带宽与 LLC 命中率，
但它们是设备级采样，混合了冲刷 kernel、torch 算子和被测 kernel：

| 配置 | 循环时长 | HBM 读 (MB/s) | HBM 写 (MB/s) | LLC 读命中率 |
|---|---|---|---|---|
| off 冷 | 15 s | 118,422 | 103,870 | 22.09% |
| on 冷 | 15 s | 321,958 | 321,241 | 20.68% |
| off 冷 | 40 s | 115,623 | 112,232 | 22.40% |
| on 冷 | 40 s | 192,417 | 163,519 | 22.11% |
| off 热 | 15 s | 52,913 | 53,646 | 23.05% |
| on 热 | 15 s | 52,929 | 52,929 | 23.32% |

- 冷态下 off/on 的 HBM 读带宽比随采样窗口变化（15 s 时 1:2.7，40 s 时收敛到 1:1.66），
  与按 kernel 计数器得到的"两者 HBM 读流量相同"**不一致**。采样窗口包含编译与预热阶段，
  平均值的聚合方式未知，因此**本报告不使用设备级采样做定量结论**，将其记录为待查项。
- LLC 命中率在四种配置下都在 20.7%~23.3%，不随被测 kernel 的 mode 变化，进一步说明它不可按 kernel 归因。

### 15.6 复现方式

```bash
# 按 kernel 归因的 L2 计数器（冷/热）
python examples/ascend/auto_l2_cache/ops/pmu_probe.py \
    --case add_rmsnorm_4096x4096 --groups off,on,manual_bypass --modes cold,warm --steps 3

# 设备级 HBM / LLC 采样
msprof --sys-hardware-mem=on --sys-hardware-mem-freq=100 --llc-profiling=read --sys-period=20 \
    --output=/tmp/sm python examples/ascend/auto_l2_cache/ops/sysmem_app.py \
    --case softmax_8192x4096 --group on --seconds 15
```

关键配置是 `torch_npu.profiler._ExperimentalConfig(aic_metrics=AiCMetrics.L2Cache, l2_cache=True,
data_simplification=False)`；`data_simplification=True` 会丢掉这些列。

### 15.7 需要修正的既有结论

| 位置 | 原结论 | 修正 |
|---|---|---|
| `AutoL2Cache_Technical_Report.md` 第 0 节第 6 条、第 5.4 节 | PMU 探针没有导出可用的 L2 命中率或外部内存流量 | 使用 `AiCMetrics.L2Cache` 后可以导出按 kernel 归因的 L2 hit / miss / victim 计数，并可换算 HBM 读流量；`l2_cache.csv` 的 `Hit Rate` 标量在本芯片为 N/A，但可由计数器推导 |
| 同上，"没有可靠 L2 命中率/HBM 计数器" | 无法验证硬件流量 | 按 kernel 的 HBM 读流量可测；设备级带宽采样不可按 kernel 归因，不用于定量结论 |

### 15.8 本轮新增的硬件证据对前文结论的影响

- 第 7 节的性能结论**不变**：自动策略的冷态耗时影响仍在 ±1.5% 以内。
- 第 7.3 节"热 L2 下旁路可能变慢"现在有了机制解释：mode 4 永不分配 L2 行，
  因此当输入可能驻留时，旁路会放弃这部分命中（`off` 热态 `hit` 91,294 vs `on` 8,254）。
- 第 11 节"收益幅度小"的原因更清楚：mode 4 不减少 HBM 流量，只减少 L2 占用，
  因此只有在**同时存在需要驻留的复用数据**时才有收益，这与 Pass 自己的策略描述一致。
