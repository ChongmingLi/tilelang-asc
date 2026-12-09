# L2 Cache Hint 全链路与多核实验

本目录验证并测量 `T.copy(..., l2_cache_ctrl=...)`：

1. `example_l2_cache_full_chain.py` 检查 Python、TIR、Lower、AscendC/PTO Codegen 和设备正确性，并提供 reuse/stream 性能探针。
2. `example_l2_cache_multicore.py` 在此基础上比较不同 grid 大小、读策略和写策略，保存重复采样结果。

相关源码：

- Python 参数与名称映射：[`tilelang/ascend/language/copy_op.py`](../../../tilelang/ascend/language/copy_op.py)
- 路径默认值与 lowered builtin：[`src/ascend/op/copy.cc`](../../../src/ascend/op/copy.cc)
- 计时接口：[`tilelang/profiler/bench.py`](../../../tilelang/profiler/bench.py)、[`tilelang/profiler/msprof.py`](../../../tilelang/profiler/msprof.py)

目标环境为 Ascend 950（dav-3510）、源码构建的 TileLang Ascend 后端、torch_npu 和 msprof。不同芯片或工具链的合法枚举与默认值应重新核对，不能直接套用本文。

## 1. 快速开始

以下命令都从**仓库根目录**执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_NPU_ARCH=dav-3510

# 全链路 L0-L4：只做静态检查，不要求可用 NPU
python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py

# 全链路：静态检查 + 设备正确性 + 性能
python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py \
  --stage all --run-device --bench

# 多核 smoke run；quick 会覆盖 core、size、pass 和采样数等预设
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage all --quick

# 多核正式测量：每个 case 独立执行 5 次完整计时样本，报告中位数和范围
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage all --cores 1,4,8,16,32 --samples 5

# 当前 CANN/msprof 无法解析目标 kernel 时，显式使用 NPU event 后备
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage all --cores 1,4,8,16,32 --samples 5 --timing-backend event
```

`example_l2_cache_full_chain.py` 的 `build_probe()` 用 `T.Kernel(1)` 做链路/正确性检查，但其 `--stage perf` 默认已经使用 32 个 block，因此不能再把整套全链路脚本称为“单核性能实验”。

多核脚本中的 `--cores N` 是为兼容原 CLI 保留的名字，实际含义是编译期 `T.Kernel(N)` 的 **grid/block 数**。它不等价于已证明有 N 个物理核同时驻留；分析并发扩展性时还需结合设备属性和 profiler 信息。

## 2. 策略值与路径

Python 层会归一化名称、大小写和 `L2_CACHE_HINT_` 前缀，整数则原样通过。名称表是通用超集，**能被 Python 接受不代表在 dav-3510 上有定义**。多核脚本因此额外拒绝本实验合法集合之外的值。

| 值 | Load：GM→UB / GM→L1 | Store：UB→GM / L0C→GM |
|---|---|---|
| 0 | `NORMAL_FV` / FIRST_VICTIM | `NORMAL_FV` / FIRST_VICTIM |
| 1 | `NORMAL_LV` / LAST_VICTIM | `NORMAL_LV` / LAST_VICTIM |
| 2 | `NORMAL_PERS` / PERSISTENT | `NORMAL_PERS` / PERSISTENT |
| 4 | `NOTALLOC_KEEP` | `NOTALLOC_CI` |
| 5 | `NOTALLOC_CLEAN` | 本实验不使用 |
| 6 | `NOTALLOC_DROP` | 本实验不使用 |
| 12 | 本实验不使用 | `WTS_FV` |

各路径的实验集合与未标注时的默认值：

| 路径 | dav-3510 实验合法值 | 当前 lowering 默认值 |
|---|---|---|
| GM→UB (`gm2ub`) | 0, 1, 2, 4, 5, 6 | 0 / `normal_fv` |
| GM→L1 (`gm2l1`) | 0, 1, 2, 4 | 0 / `normal_fv` |
| UB→GM (`ub2gm`) | 0, 1, 2, 4, 12 | 4 / `notalloc_ci` |
| L0C→GM (`l0c2gm`) | 0, 1, 2, 4 | 0 / `normal_fv` |

注意：旧文档把 UB→GM 默认值 4 写成了 `NOTALLOC_CLEAN`；按当前 Python 映射，Load 的 5 才是 `notalloc_clean`，Store 的 4 是 `notalloc_ci`。二者不能仅凭相近名字互换。

未定义值和 `INVALID=16` 不属于设备正确性契约。`--include-illegal` 可能触发编译失败、运行时错误甚至设备异常，只应在外层超时和可恢复环境中使用。

## 3. 全链路脚本

### 3.1 四条 DMA 路径

链路探针让目标 `T.copy` 携带策略，另一条 copy 不传策略，以隔离目标路径并观察默认值。

| 路径 | 探针 | 主要生成调用 |
|---|---|---|
| `gm2ub` | GM→UB 带策略，UB→GM 不带 | `asc_copy_gm2ub_align` |
| `ub2gm` | GM→UB 不带，UB→GM 带策略 | `asc_copy_ub2gm_align` |
| `gm2l1` | GM→L1 带策略，随后执行 64³ GEMM | `asc_copy_gm2l1_nd2nz` |
| `l0c2gm` | 64³ GEMM 后，L0C→GM 带策略 | `asc_copy_l0c2gm` |

UB 正确性探针为 64×512 bf16（64 KiB）；GEMM 为 64×64×64，L0C 输出为 16 KiB。L1/L0C 通过 GEMM 形成生产者/消费者闭环。

### 3.2 阶段和判据

| 阶段 | 开关 | 检查内容 |
|---|---|---|
| L0 | `--stage env` | 后端、bisheng、msprof、torch_npu 和 NPU 可见性 |
| L1 | `--stage python` | 名称/前缀/大小写、int 直通、非法名称、annotations 优先级 |
| L2 | `--stage tir` | `tl.tileop.ascend_copy` 上的 annotation 是预期整数；未传时没有该 annotation |
| L3 | `--stage lower` | 四条 lowered builtin 的策略实参与默认值 |
| L4a | `--stage codegen` | AscendC 中 `static_cast<asc_*_l2_cache_mode>(N)` |
| L4b | 同上 | PTO 中立即数、`ctrl=(N,...)` 或 store 助记符 |
| L5 | `--stage device --run-device` | 合法值逐一执行；copy 逐元素一致，GEMM 对照 `A @ B.T` |
| L6 | `--stage perf --bench` | reuse/stream 的端到端时间差分，不是硬件计数器验证 |

常用命令：

```bash
# 只检查一条路径，并只扫描该路径的合法值
python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py \
  --paths gm2l1 --sweep legal

# 只跑性能，扫共享工作集；这里的 32 block 由 --bench-blocks 控制
python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py \
  --stage perf --bench --reuse-sizes 4,8,16,32,64,96,128,192 \
  --bench-blocks 32 --bench-passes 4
```

默认输出目录是 `l2_cache_full_chain_out/`：

| 产物 | 内容 |
|---|---|
| `report.json` | `stage / subject / expected / actual / status / note` |
| `lowered_<path>_default.ir` | 未显式传策略时的 lowered IR |
| `ascendc_<path>_<ctrl>.cce` | 指定路径和值的 AscendC 源码 |
| `ascendc_<path>_default.cce` | 默认值的独立 AscendC 证据 |
| `pto_<path>_<ctrl>.pto`、`pto_<path>_default.pto` | 对应 PTO 源码 |

文件名中的数字是显式输入值，不是自动推断出的默认值。`SKIP` 表示环境或可选后端缺失；失败状态使脚本退出码为 1。静态源码不匹配时，先打开对应 `.cce`/`.pto` 和 lowered IR，不必盲目重跑设备。

## 4. 多核脚本实验设计

脚本：[`example_l2_cache_multicore.py`](./example_l2_cache_multicore.py)。默认 `--stage all` 会执行下表全部阶段；没有 NPU/msprof 的设备阶段会记为 `SKIP`，静态阶段仍可单独运行。

| 阶段 | 内容 | 能与不能证明什么 |
|---|---|---|
| `env` | 记录设备名、vector/cube core 数、L2/总内存、msprof | 提供实验环境；属性能否读取取决于 torch_npu |
| `static` | 在**所选最大 grid** 的 reuse/store kernel 上检查 load/store `static_cast` | 证明策略进入生成源码；不证明硬件一定采用预期替换行为 |
| `correct` | 最大所选 grid 上逐 store policy 检查输出；reuse/stream 做 launch 检查 | store 必须逐位复制输入；只读性能探针没有输出，因此只证明 launch 完成，**不声称数值正确性** |
| `scaling` | 扫 grid；stream 固定总输入，reuse 固定共享工作集 | 观察聚合吞吐和相对首个所选 grid 的效率；若首项不是 1，效率也不是相对单核 |
| `matrix` | reuse/stream 的 policy × grid × size 矩阵 | 给策略比较提供原始数据，不把 H1/H2 预设成通过/失败 |
| `store` | 固定 load 策略，比较 store 策略，并有 read-only 基线 | 测的是读写合并 kernel；`time/base` 不是独立 store 延迟，也不能单独证明 eviction 机制 |

### 4.1 三种探针

设 grid 大小为 `C`，pass 数为 `P`，共享工作集为 `W` 字节：

- **reuse**：每个 block 都按相同顺序读取完整的同一个 `W`，重复 `P` 遍。逻辑读请求量为 `C × P × W`。它测共享访问下的策略差异，但并不直接给出 L2 hit rate。
- **stream**：每个 block 只读自己的不重叠切片一次。总 buffer 固定，不能整除时排除每个 block 末尾不足一个 tile 的部分，带宽严格使用探针返回的实际字节数。它是固定总工作量的 strong-scaling 观察。
- **store**：在 reuse 的每次 GM→UB 后，再把 UB 写到该 block 自己的 OUT 切片。每遍都重写同一切片；逻辑读和逻辑写请求量均为 `C × P × W`，合计为 `2 × C × P × W`。OUT 的**唯一地址容量**只有 `C × W`，不要与逻辑写请求量混淆。

reuse/stream 的性能 kernel 没有输出是有意避免额外写流量；数值闭环由 store 正确性探针负责。因此不能从只读探针的耗时单独推出“所有数据均已逐元素验证”。

### 4.2 运行示例

```bash
# 只验证多 block 生成代码中的 load/store 策略，不需要设备
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage static --cores 1,8,16,32

# 快速设备 smoke run；samples=1，不能用于评估波动
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage all --quick

# 共享工作集策略矩阵
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage matrix --patterns reuse --cores 1,8,16,32 \
  --policies normal_fv,normal_lv,normal_pers,notalloc_keep,notalloc_clean \
  --reuse-mb 8,32,64,96,128 --passes 4 --samples 5

# 固定 512 MiB 总输入，观察 stream grid 扩展
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage scaling --cores 1,2,4,8,16,32 \
  --stream-mb 512 --scaling-policy normal_fv --samples 5

# 独立控制 store 工作集；不再受 --reuse-mb 第一项隐式限制
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage store --cores 32 --store-mb 16 \
  --store-load-policy normal_pers \
  --store-policies normal_fv,notalloc_ci,wts_fv --samples 5
```

`--warmup` 和 `--repeat` 必须为正数。本实验不使用 `do_bench` 的自动次数，避免其通用 cache-flush 预热依赖的 NPU `ReduceSum`。`--timing-backend auto`（默认）先使用 msprof；若它没有解析到任何目标 kernel，则本次运行后续全部切换为 NPU event，避免同一张表混用两种后端。`--quick` 只用于发现编译/运行问题，不应用来支持小幅性能差异结论。

## 5. 计时、单位和结果文件

### 5.1 重复采样

多核脚本的每个 case 执行 `--samples` 次**完整计时样本**。每个样本依次执行一次初始 launch、`--warmup` 次 warmup 和 `--repeat` 次 profiled launch；不使用 early-stop：

- `ms`：这些完整样本的中位数，单位 ms。
- `min_ms` / `max_ms`：样本范围；不是 kernel 内每次 launch 的最值。
- `sample_count` / `samples_ms`：样本数及全部原始样本，`samples_ms` 在 CSV 中为 JSON 数组字符串。
- `timing_backend`：实际使用的 `msprof` 或 `event`；同一次运行不会混用。
- `read_gbps` / `write_gbps`：相应逻辑请求量 ÷ 中位延迟。
- `gbps`：合计逻辑请求量 ÷ 中位延迟；只读时等于 `read_gbps`，store 时等于读、写之和。

换算为 `GB/s = bytes / (ms × 10^6)`，采用十进制 GB。这里的字节数来自源码中的 DMA 请求，不是硬件计数器测得的实际 HBM/L2 流量；缓存命中会使二者不同，因此不应把该列直接命名为“HBM 带宽”或“L2 带宽”。

`msprof` 后端直接调用 `bench_with_msprof`，在一次样本内对 `--repeat` 次 profiled launch 汇总，并使用独立的 TileLang cache-flush kernel 刷缓存、过滤其时间。`event` 后端在每次 flush 后用 NPU Event 包住目标 kernel，再对 `--repeat` 个事件区间取平均；flush 与 start event 在同一 stream 上有序，因此不计入目标区间。两个后端都避开 `do_bench` 通用预热中的 NPU `sum()`；部分 CANN 安装缺少动态 shape 的 `aclnnReduceSum` tiling。msprof 与 event 的绝对值和系统开销不同，不应跨运行直接比较。需要注意：

- warmup 并没有逐次执行同样的 flush；`normal_pers` 等驻留策略也可能影响后续状态。
- flush 不保证所有策略下都严格等价于冷缓存，尤其不能把 persistent 行当作已被普通访问必然驱逐。
- 只有逻辑计时差分不足以确定命中率和驱逐原因；需要时应增加 `msprof_detail`、硬件计数器或专门对照实验。
- 相差几个百分点时先看完整样本范围；范围明显重叠时应报告“不确定”，而不是按单次最小值宣布某策略更快。

### 5.2 多核产物

默认目录为 `l2_cache_multicore_out/`：

| 文件 | 内容 |
|---|---|
| `report.json` | 环境、静态检查、正确性、测量摘要和观察行 |
| `results.csv` | 每个性能 case 的延迟样本、逻辑字节数、读/写/合计 GB/s |
| `src/*_<grid>b.cce` | 最大所选 grid 上各 load/store policy 的生成源码 |

`report.json` 中 `OK` 只表示该检查执行或其描述性记录成功，不表示 H1/H2/H3 已被证明。`stream >=90%` 观察按**相同 size + policy** 分组；如果峰值恰好位于最大 grid，脚本现在明确输出“峰值位于扫描上限，尚未建立平台”，不再把它描述成已饱和。

## 6. 多核实测（Ascend 950 PR，NPU Event）

本节记录 2026-12-08 在 `Ascend950PR_9579` 上的一组实测。环境：56 vector core、28 cube core、设备属性报告 L2 128 MiB；bf16、32 KiB tile、4 pass、256 MiB flush、warmup 20、repeat 30、samples 5，计时后端为 `event`。当前环境的 msprof 没有解析到目标 kernel，因此没有使用 msprof 数字。

数据来自终端输出的中位数；`results.csv` 位于实验机 `/home/l00887844/l2_cache_multicore_out/`，未随本工作区提交，因此本节无法核对每个 case 的 min/max 和原始样本范围。

### 6.1 scaling

命令：

```bash
python example_l2_cache_multicore.py \
  --stage scaling --cores 1,2,4,8,16,32,56 \
  --stream-mb 512 --reuse-mb 8,32,64,96,128 \
  --samples 5 --warmup 20 --repeat 30 --timing-backend event
```

| Grid | stream 512 MiB / normal_fv（µs / GB/s / eff） | reuse 128 MiB / normal_pers（µs / GB/s / eff） |
|---:|---|---|
| 1 | 9339.2 / 57 / 100.0% | 8892.6 / 60 / 100.0% |
| 2 | 4718.9 / 114 / 99.0% | 8805.2 / 122 / 101.0% |
| 4 | 2486.0 / 216 / 93.9% | 11161.2 / 192 / 79.7% |
| 8 | 1272.8 / 422 / 91.7% | 10013.0 / 429 / 88.8% |
| 16 | 669.6 / 802 / 87.2% | 9975.6 / 861 / 89.1% |
| 32 | 440.9 / 1218 / 66.2% | 9925.6 / 1731 / 89.6% |
| 56 | 345.0 / 1553 / 48.2% | 9950.6 / 3021 / 89.4% |

解读：

- stream 的总逻辑字节固定为 512 MiB。1→56 block 的延迟下降约 27.1 倍，但 32→56 只再下降约 1.28 倍，效率从 66.2% 降到 48.2%，说明高 grid 下已明显接近带宽限制。
- 56 已是设备 vector core 上限，stream 峰值也位于扫描终点，因此只能确认“继续增加 grid 的收益显著变小”，不能仅凭本扫描断言已经形成严格平台。
- reuse 的每个 block 都重复读取同一个 128 MiB 工作集，逻辑字节随 grid 增长。8 block 以后延迟基本稳定在约 10 ms，聚合逻辑带宽随 grid 近似线性增长，效率约 89%；4-block 点为 11.16 ms，是该趋势中的离群点。
- reuse 的 2-block 效率 101% 属于测量波动范围，不应解读为超线性；4-block 的 79.7% 是明显离群点，需要结合 `results.csv` 的样本范围确认。

### 6.2 reuse policy 矩阵（56 blocks）

格式为中位延迟 µs / 逻辑 GB/s：

| 工作集 | normal_fv | normal_lv | normal_pers | notalloc_keep | notalloc_clean |
|---|---|---|---|---|---|
| 8 MiB | 471.2 / 3988 | 471.2 / 3987 | 584.3 / 3216 | 1182.9 / 1589 | 1178.7 / 1594 |
| 32 MiB | 1873.4 / 4012 | 1873.1 / 4013 | 2468.3 / 3045 | 4726.8 / 1590 | 4719.4 / 1593 |
| 64 MiB | 3861.9 / 3893 | 4760.3 / 3158 | 4906.0 / 3064 | 9480.1 / 1586 | 9473.7 / 1587 |
| 96 MiB | 7603.4 / 2966 | 7332.5 / 3075 | 7365.3 / 3061 | 14218.3 / 1586 | 14210.1 / 1587 |
| 128 MiB | 10321.0 / 2913 | 10202.4 / 2947 | 9967.5 / 3016 | 18896.7 / 1591 | 18880.1 / 1592 |

解读：

- 56 block 下，最快的 normal 策略相对最快 notalloc 策略的时间比在 8/32/64/96/128 MiB 分别为 2.50×、2.52×、2.45×、1.94×、1.89×。共享、重复读取下，分配 L2 的策略具有明显优势。
- 8–32 MiB 时 `normal_fv`/`normal_lv` 的逻辑带宽约 4.0 TB/s；96–128 MiB 时下降到约 3.0 TB/s。64 MiB 已出现策略分化：`normal_fv` 为 3893 GB/s，`normal_lv`/`normal_pers` 约为 3.1 TB/s。
- `normal_pers` 在 8–64 MiB 并不优于 `normal_fv`/`normal_lv`，到 96–128 MiB 才与另外两种 normal 策略接近。当前探针每个 profiled launch 前都会 flush，不能据此判断跨 kernel 的 persistent 保留收益。
- `notalloc_keep` 与 `notalloc_clean` 在所有只读工作集上几乎相同，56 block 逻辑带宽稳定在约 1.59 TB/s。该只读探针无法区分二者对已有 cache line 的处理差异。
- 128 MiB 等于设备属性报告的 L2 容量，但仍观察到约 1.9× 收益并不矛盾：每个 block 会重复读取 4 遍，首遍 miss 后的后续访问仍可能命中；逻辑带宽也不能直接换算成硬件 L2 带宽。

### 6.3 stream policy 矩阵（512 MiB）

| Grid | normal_fv | normal_lv | normal_pers | notalloc_keep | notalloc_clean |
|---:|---|---|---|---|---|
| 1 | 9339.6 / 57 | 9374.4 / 57 | 9315.6 / 58 | 8525.0 / 63 | 8506.2 / 63 |
| 4 | 2483.2 / 216 | 2472.7 / 217 | 2465.6 / 218 | 2294.8 / 234 | 2294.6 / 234 |
| 16 | 670.7 / 800 | 670.2 / 801 | 663.8 / 809 | 624.4 / 860 | 625.2 / 859 |
| 32 | 449.9 / 1193 | 447.5 / 1200 | 444.8 / 1207 | 437.7 / 1227 | 436.8 / 1229 |
| 56 | 344.6 / 1555 | 344.5 / 1555 | 343.9 / 1558 | 339.9 / 1576 | 340.2 / 1575 |

解读：

- 每个 block 只读取自己的不重叠切片一次，没有源码层面的复用；`notalloc_*` 在所有 grid 上都不慢于 normal 策略。
- notalloc 相对 `normal_fv` 的优势在 1/4/16/32/56 block 时约为 10.5%/8.3%/7.5%/2.8%/1.3%。随着总带宽接近上限，分配/管理开销的相对占比下降。
- 56 block 时五种策略只相差约 1.3%，小于低 grid 时的差异；是否显著仍需查看 `results.csv` 中五个独立样本的范围。

### 6.4 store policy（56 blocks，32 MiB）

命令：

```bash
python example_l2_cache_multicore.py \
  --stage store --cores 56 --store-mb 32 \
  --store-load-policy normal_pers \
  --store-policies normal_fv,notalloc_ci,wts_fv \
  --samples 5 --warmup 20 --repeat 30 --timing-backend event
```

该探针固定 load 策略为 `normal_pers`。每个 block 在每遍中读取共享的 32 MiB 输入，再把 UB 写入自己的 OUT 切片，共 4 遍。

| 配置 | 中位延迟 | 读逻辑 GB/s | 写逻辑 GB/s | 合计逻辑 GB/s | 相对 read-only 时间 |
|---|---:|---:|---:|---:|---:|
| read-only baseline | 2467.0 µs | 3047 | 0 | 3047 | 1.00× |
| `normal_fv` store | 8668.4 µs | 867 | 867 | 1734 | 3.51× |
| `notalloc_ci` store | 5406.8 µs | 1390 | 1390 | 2780 | 2.19× |
| `wts_fv` store | 7137.9 µs | 1053 | 1053 | 2106 | 2.89× |

解读：

- read-only 基线与 §6.2 中同配置的 `normal_pers` 结果 2468.3 µs 只差约 0.05%，说明两次独立 Event 测量高度一致。
- `notalloc_ci` 是最快的 store 策略。`normal_fv` 的合并耗时是它的 **1.60×**，`wts_fv` 是 **1.32×**；即 notalloc 相对 `normal_fv` 的合并时间加速约 1.60×。
- 相对 read-only 基线，三种策略的合并时间增量分别为：`notalloc_ci` +2939.8 µs、`wts_fv` +4670.9 µs、`normal_fv` +6201.4 µs。
- 结果方向与 H3 一致：在并发共享读取期间，不分配 L2 的 store 策略对整体更有利；分配策略可能让大量 OUT 写入行进入 L2，并影响共享输入的重复命中。但当前只有端到端时间，**没有硬件计数器，不能把该差值直接归因为 eviction**。
- 读、写两列数值相同是因为探针的逻辑读请求和逻辑写请求字节数相等，不代表分别测得了真实读/写硬件带宽。
- 每遍逻辑读、逻辑写各为 `56 × 4 × 32 MiB = 7168 MiB`；OUT 的唯一地址容量只有 `56 × 32 MiB = 1792 MiB`，四遍会重复写相同切片。因此表中的 write GB/s 是重复逻辑写请求带宽。
- `time/base` 是“读+写合并 kernel”与“只读 kernel”的时间比，不是独立 store 延迟，也不是 store 加速比。
- 之前的 56-block correct 阶段已确认这三种 store 策略均逐位复制输入，性能差异不是由错误数据导致。

### 6.5 当前结论与未验证项

1. H1 得到逻辑计时支持：共享且重复读取时，normal 策略在 8–128 MiB 均快于 notalloc，收益在 64 MiB 后开始下降。
2. H2 得到方向性支持：一次性不重叠 stream 中 notalloc 更快，但高 grid 下差距只有约 1.3%。
3. H3 得到方向性支持：32 MiB 共享读加并发写时，`notalloc_ci` 的合并时间最短，`normal_fv` 最慢；具体缓存驱逐机制仍需计数器验证。
4. 不能从本数据精确给出有效 L2 容量。应在 64–128 MiB 间使用 72/80/88/96/104/112/120 MiB 等更密工作集，并结合硬件计数器。
5. Event 与 msprof 的绝对延迟不可直接混用。恢复 msprof 后应使用同一命令重跑整张表，而不是只替换个别 case。
6. 归档时应把实验机的 `report.json`、`results.csv` 和 `src/` 一并提交；当前 README 只记录了中位数，没有原始样本范围。

## 7. 全链路历史性能记录（未在本次修改中复测）

下面保留旧 README 的原始数据，便于与后续结果对照；它们**不是当前环境的新测量，也没有随附原始 report.json 供本次核验**。格式为 `µs / 逻辑 GB/s`。原条件：32 block、4 pass、bf16、32 KiB tile、msprof、warmup 5、repeat 10、flush 256 MiB。

### 7.1 reuse：所有 block 重读同一工作集

| 工作集 | normal_fv | normal_lv | normal_pers | notalloc_keep | notalloc_clean |
|---|---|---|---|---|---|
| 4 MiB | 232.7 / 2308 | 232.6 / 2308 | 232.4 / 2310 | 385.6 / 1392 | 378.6 / 1418 |
| 8 MiB | 463.8 / 2315 | 464.5 / 2312 | 463.9 / 2314 | 764.3 / 1405 | 757.8 / 1417 |
| 16 MiB | 926.4 / 2318 | 925.4 / 2321 | 926.4 / 2318 | 1544.0 / 1391 | 1526.3 / 1407 |
| 32 MiB | 1849.1 / 2323 | 1848.1 / 2324 | 1848.2 / 2324 | 3106.2 / 1383 | 3088.2 / 1391 |
| 64 MiB | 3693.9 / 2325 | 3694.8 / 2325 | 3693.9 / 2325 | 6227.8 / 1379 | 6187.5 / 1388 |
| 128 MiB | 10148.6 / 1693 | 10080.0 / 1704 | 9709.1 / 1769 | 12656.3 / 1357 | 12674.0 / 1356 |
| 192 MiB | 15281.3 / 1686 | 15329.0 / 1681 | 15259.5 / 1689 | 19236.1 / 1340 | 19666.6 / 1310 |

### 7.2 stream：每个 block 读取不重叠切片

| 工作集 | normal_fv | normal_lv | normal_pers | notalloc_keep | notalloc_clean |
|---|---|---|---|---|---|
| 256 MiB | 223.8 / 1199 | 224.1 / 1198 | 226.7 / 1184 | 219.9 / 1221 | 219.9 / 1221 |
| 512 MiB | 446.8 / 1202 | 442.3 / 1214 | 440.1 / 1220 | 433.7 / 1238 | 433.3 / 1239 |

### 7.3 可以怎样解读

- 这组历史数字中，64 MiB 到 128 MiB 的 normal 策略耗时增幅明显变大，说明性能行为发生了变化；但**不能仅凭这些点精确判定物理或有效 L2 容量**。需要在 64–128 MiB 间加密采样、重复独立测量，并结合设备属性或计数器。
- `normal_*` 与 `notalloc_*` 的差分与“hint 影响内存路径”一致，但不能写成“差异只能来自 L2”或把逻辑 GB/s 直接当作 L2/DRAM 实测带宽。
- 原记录中 stream 的策略差约为几个百分点，旧数据没有独立完整样本的范围，故只能作为待复现趋势，不能稳定断言 `notalloc_*` 必然更快。
- `normal_pers` 是否带来跨 launch 保留收益需要专门实验；在本 kernel 内差距小，不足以证明或否定跨 kernel 效果。
- `notalloc_keep` 与 `notalloc_clean` 的只读结果接近，不能由这个探针区分它们对已有 cache line 的处理。

建议用下面的命令重跑并保存当前环境的完整产物：

```bash
python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py \
  --stage perf --bench \
  --reuse-sizes 4,8,16,32,64,80,96,112,128,160,192 \
  --stream-sizes 256,512 --bench-blocks 32 --bench-passes 4 \
  --bench-policies normal_fv,normal_lv,normal_pers,notalloc_keep,notalloc_clean
```

全链路性能脚本同样直接调用 msprof，并保留初始 launch、warmup 和 TileLang cache flush，但目前每次配置只有一个样本，没有多核脚本的独立 `--samples` 统计。比较小差距时，应外部重复执行并保留每轮 `report.json`，或给该脚本增加同样的采样层。

## 8. 结果检查示例

```bash
# 查看全链路状态分布与失败行
python - <<'PY'
import collections
import json

rows = json.load(open("l2_cache_full_chain_out/report.json", encoding="utf-8"))
for key, count in sorted(collections.Counter((r["stage"], r["status"]) for r in rows).items()):
    print(key, count)
for row in rows:
    if row["status"] not in ("OK", "SKIP", "EXPECTED-REJECT", "SCOPED"):
        print("FAIL", row)
PY

# 多核结果可用标准 csv 模块按 pattern/size/policy/grid 分组
python - <<'PY'
import csv

with open("l2_cache_multicore_out/results.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    if row["pattern"] == "reuse":
        print(row["size_mb"], row["cores"], row["policy"], row["ms"], row["min_ms"], row["max_ms"])
PY
```

## 9. 实验边界

- 先保证正确性，再比较性能；只读性能探针的 launch 成功不能替代数值校验。
- 每个 case 使用相同输入大小、tile、pass、warmup/repeat 和 flush 条件，避免同时改变多个变量。
- 不在同一设备上并行跑多个 benchmark worker，以免把设备争用误判为策略收益。
- 记录失败、跳过和无效样本；不能只保留最快的策略或最快的单次结果。
- 工作集超过缓存后仍可能因部分命中、并发和调度而出现差异，不应预设曲线必然收敛。
- store 的时间差同时包含读、写和缓存交互；如需独立 store 成本或驱逐证明，必须增加单独探针和硬件侧证据。
