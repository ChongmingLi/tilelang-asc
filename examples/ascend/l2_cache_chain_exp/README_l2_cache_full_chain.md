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

# 多核正式测量：每个 case 独立执行 5 次完整 do_bench，报告中位数和范围
python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py \
  --stage all --cores 1,4,8,16,32 --samples 5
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

`--warmup 0` 或 `--repeat 0` 表示使用 `do_bench` 的自动次数；正式对比建议显式固定次数。`--quick` 只用于发现编译/运行问题，不应用来支持小幅性能差异结论。

## 5. 计时、单位和结果文件

### 5.1 重复采样

多核脚本的每个 case 执行 `--samples` 次**完整** `do_bench(backend="msprof")`，并显式关闭 early-stop：

- `ms`：这些完整样本的中位数，单位 ms。
- `min_ms` / `max_ms`：样本范围；不是 kernel 内每次 launch 的最值。
- `sample_count` / `samples_ms`：样本数及全部原始样本，`samples_ms` 在 CSV 中为 JSON 数组字符串。
- `read_gbps` / `write_gbps`：相应逻辑请求量 ÷ 中位延迟。
- `gbps`：合计逻辑请求量 ÷ 中位延迟；只读时等于 `read_gbps`，store 时等于读、写之和。

换算为 `GB/s = bytes / (ms × 10^6)`，采用十进制 GB。这里的字节数来自源码中的 DMA 请求，不是硬件计数器测得的实际 HBM/L2 流量；缓存命中会使二者不同，因此不应把该列直接命名为“HBM 带宽”或“L2 带宽”。

当前 `do_bench` 的 msprof 路径在一次调用内对 `--repeat` 次 profiled launch 汇总，并用独立的 cache-flush kernel 刷缓存、过滤其时间。需要注意：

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

`report.json` 中 `OK` 只表示该检查执行或其描述性记录成功，不表示 H1/H2/H3 已被证明。`stream >=90%` 观察按**相同 size + policy** 分组，只描述当前扫描范围内达到自身峰值 90% 的最小 grid，不再跨策略混算，也不等同于硬件已饱和。

当前目录没有附带可复核的多核 `report.json` 和 `results.csv`，所以本文不填多核性能数字。归档实测时至少保存这两个文件、生成源码、命令、设备/toolchain 版本和 Git 修订，再填写结论。

## 6. 全链路历史性能记录（未在本次修改中复测）

下面保留旧 README 的原始数据，便于与后续结果对照；它们**不是当前环境的新测量，也没有随附原始 report.json 供本次核验**。格式为 `µs / 逻辑 GB/s`。原条件：32 block、4 pass、bf16、32 KiB tile、msprof、warmup 5、repeat 10、flush 256 MiB。

### 6.1 reuse：所有 block 重读同一工作集

| 工作集 | normal_fv | normal_lv | normal_pers | notalloc_keep | notalloc_clean |
|---|---|---|---|---|---|
| 4 MiB | 232.7 / 2308 | 232.6 / 2308 | 232.4 / 2310 | 385.6 / 1392 | 378.6 / 1418 |
| 8 MiB | 463.8 / 2315 | 464.5 / 2312 | 463.9 / 2314 | 764.3 / 1405 | 757.8 / 1417 |
| 16 MiB | 926.4 / 2318 | 925.4 / 2321 | 926.4 / 2318 | 1544.0 / 1391 | 1526.3 / 1407 |
| 32 MiB | 1849.1 / 2323 | 1848.1 / 2324 | 1848.2 / 2324 | 3106.2 / 1383 | 3088.2 / 1391 |
| 64 MiB | 3693.9 / 2325 | 3694.8 / 2325 | 3693.9 / 2325 | 6227.8 / 1379 | 6187.5 / 1388 |
| 128 MiB | 10148.6 / 1693 | 10080.0 / 1704 | 9709.1 / 1769 | 12656.3 / 1357 | 12674.0 / 1356 |
| 192 MiB | 15281.3 / 1686 | 15329.0 / 1681 | 15259.5 / 1689 | 19236.1 / 1340 | 19666.6 / 1310 |

### 6.2 stream：每个 block 读取不重叠切片

| 工作集 | normal_fv | normal_lv | normal_pers | notalloc_keep | notalloc_clean |
|---|---|---|---|---|---|
| 256 MiB | 223.8 / 1199 | 224.1 / 1198 | 226.7 / 1184 | 219.9 / 1221 | 219.9 / 1221 |
| 512 MiB | 446.8 / 1202 | 442.3 / 1214 | 440.1 / 1220 | 433.7 / 1238 | 433.3 / 1239 |

### 6.3 可以怎样解读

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

全链路性能脚本目前每次配置调用一次 `do_bench`，没有多核脚本新增的独立 `--samples` 统计。比较小差距时，应外部重复执行并保留每轮 `report.json`，或给该脚本增加同样的采样层。

## 7. 结果检查示例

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

## 8. 实验边界

- 先保证正确性，再比较性能；只读性能探针的 launch 成功不能替代数值校验。
- 每个 case 使用相同输入大小、tile、pass、warmup/repeat 和 flush 条件，避免同时改变多个变量。
- 不在同一设备上并行跑多个 benchmark worker，以免把设备争用误判为策略收益。
- 记录失败、跳过和无效样本；不能只保留最快的策略或最快的单次结果。
- 工作集超过缓存后仍可能因部分命中、并发和调度而出现差异，不应预设曲线必然收敛。
- store 的时间差同时包含读、写和缓存交互；如需独立 store 成本或驱逐证明，必须增加单独探针和硬件侧证据。

