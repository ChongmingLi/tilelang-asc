# AutoL2Cache 端到端检查与性能对比实验

本目录是 AutoL2Cache pass 的一个紧凑实验：用一批手写 kernel 检查 pass 的判断是否一路传到生成的
DMA 指令，并在 NPU 上对比开启 pass 前后的耗时。更完整的分阶段验证（设备二进制、阈值扫描、
仓库自带算子）在 [`examples/ascend/l2_cache_pass_exp`](../l2_cache_pass_exp/README.md)。

> 下文的结果来自 2026-12-08 在 Ascend 950PR、CANN 9.3.0-beta.1 上的一次完整运行。

## 1. 输出在哪里

入口脚本 `run.sh` 把所有结果写到仓库根目录下的 `auto_l2_cache_out/`，可以用 `--out-dir` 改到别处。
单独运行 `e2e_check.py` 或 `bench.py` 时，默认写到当前目录下的 `auto_l2_cache_out/`。

| 路径 | 由哪一步生成 | 内容 |
|---|---|---|
| `pytest_auto_l2_cache.log`、`.xml` | `run.sh` 第 1 步 | pass 单元测试的输出 |
| `full_chain/`、`full_chain.log` | `run.sh` 第 2 步 | 手动指定 `l2_cache_ctrl` 取值的全链路探针（脚本在 `l2_cache_chain_exp/`） |
| `e2e/`、`e2e_static.log` | `e2e_check.py`（不开 `--device`） | 每个用例在 pass 之后的 IR、降低后的 IR、生成的 AscendC 源码（`.cce`）和 `report.json` |
| `e2e_device/`、`e2e_device.log` | `e2e_check.py --device` | 同上，外加设备正确性结果 |
| `bench/bench.json`、`bench.log` | `bench.py` | 每个配置的耗时和带宽 |

`report.json` 的每一行是一个用例，包含 `status`（OK 或 FAIL）、用例说明 `note` 和补充信息 `notes`
（例如 `device OK`）。`bench.json` 的每一行是一个配置，包含 `us`、`gbps` 和计时方式 `timing`。

## 2. 运行方式

需要能编译 tilelang 设备代码的 CANN（仓库 CI 使用 9.3.0）和一个 `torch`、`torch_npu` 能一起加载的
Python 环境。`run.sh` 会把 `CANN_SET_ENV` 指向的环境脚本加载进来，并在开始前打印和检查所用的解释器。

```bash
cd <repo>
CANN_SET_ENV=/path/to/cann/set_env.sh PYTHON=/path/to/python bash examples/ascend/auto_l2_cache/run.sh --device
```

| 选项 | 含义 |
|---|---|
| `--device` | 同时运行设备正确性检查（需要 NPU） |
| `--skip-bench` | 不运行性能对比 |
| `--skip-fullchain` | 不运行第 2 步的手动取值探针 |
| `--out-dir <目录>` | 修改输出目录 |

各部分也可以单独运行：

```bash
python examples/ascend/auto_l2_cache/e2e_check.py                  # 只做静态检查
python examples/ascend/auto_l2_cache/e2e_check.py --device         # 加上设备正确性
python examples/ascend/auto_l2_cache/bench.py --group stream       # 只做一组性能对比
```

## 3. 实验设计

### 3.1 端到端检查（`e2e_check.py`）

每个用例是一个 kernel 和对它的期望。脚本开启 pass 降低 kernel，取出 pass 刚结束时的 IR 和
lowering 之后的 IR，检查三件事：

1. pass 之后每个拷贝上的 `l2_cache_ctrl` 值是否与期望一致。pass 把结果写在这个注解里，
   用户通过 `T.copy(..., l2_cache_ctrl=...)` 写的也是它；
2. lowering 之后每条 DMA 指令的 L2 操作数是否与期望一致（GM→UB 是第 8 个参数，
   UB→GM 是第 5 个，GM→L1 是第 4 个，L0C→GM 是第 7 个）；
3. 开启 `--device` 时，kernel 在 NPU 上的输出是否与参考值一致（容差 1e-2）。

值 0 是 GM→UB、GM→L1 的默认模式，4 在读路径上是“不分配 L2 行”（`NOTALLOC_KEEP`），
在写路径上是 UB→GM 的默认模式，1 是 `NORMAL_LAST_VICTIM`。

| 用例 | 访问模式 | pass 之后的值 | 在设备上检查 |
|---|---|---|---|
| `stream_vecadd` | 两个输入各读一遍，结果写一次 | 读 4、4；写保持默认 | 是 |
| `stream_small` | 总量 256 KiB，低于旁路阈值 | 全部保持默认 | 否 |
| `reuse_loop` | 每个 block 反复读同一个工作集 | 保持默认 | 否 |
| `shared_blocks` | 所有 block 读同一个 tile | 保持默认 | 否 |
| `conditional` | 拷贝位于运行时 `if` 内 | 保持默认 | 否 |
| `local_var` | 下标来自标量变量 | 读 4；写保持默认 | 是 |
| `explicit_user` | 用户给第一个输入指定 1 | 第一个读保持 1，第二个读 4 | 是 |
| `non_gm_copy` | 含一条不经过 GM 的拷贝（UB→L1） | 保持默认 | 否 |
| `while_loop` | 拷贝位于 `while` 循环内 | 保持默认 | 否 |
| `opaque_index` | 下标依赖从 GM 读入的值 | 保持默认 | 否 |
| `store_only` | 只有写操作 | 写保持默认 | 否 |
| `gemm_gm2l1` | GEMM：每个 block 都读全部的 X 和 W | 全部保持默认 | 是 |

`stream_vecadd`、`local_var`、`explicit_user` 的单个输入数据量只有 4 MiB，低于默认 L2 容量（128 MiB）。
为了让“旁路”的结果可以观察到，这三个用例把 L2 容量设成了 1 MiB。

另有 4 项不依赖具体用例的检查：开关关闭或为 False 时 pass 不运行；没有硬件 profile 的架构不做任何改动；
verbose 模式会写入判断原因；pass 连续运行两次的结果相同。

### 3.2 性能对比（`bench.py`）

三组测量，每组编译几个只有 L2 模式不同的 kernel，每次计时前都冲刷 L2。

| 组 | kernel | 对比的配置 | 想回答的问题 |
|---|---|---|---|
| stream | 每个张量 4 GiB 的向量加，数据只读一遍 | 关闭 pass、开启 pass、手写 0、手写 1、手写 4 | 开启 pass 是否等于手写 4，是否快于默认 |
| reuse | 32 个 block 各读 4 遍同一个 4 MiB 工作集 | 同上 | 对有复用的数据，pass 是否保持默认 |
| threshold | 总量 256 KiB 的向量加 | 关闭 pass、开启 pass | 低于阈值时 pass 是否不做改动 |

手写 0 是默认模式，手写 4 是对所有拷贝都旁路 L2，手写 1 是 `NORMAL_LAST_VICTIM`。

## 4. 实验结果

运行环境：Ascend 950PR，CANN 9.3.0-beta.1，`torch` 2.7.1、`torch_npu` 2.7.1.post8。

| 部分 | 结果 |
|---|---|
| 单元测试 | 60 个全部通过（含别名、VF、动态下标、while、证明预算和安全回退） |
| 手动取值探针 | 161 项检查全部通过 |
| 端到端检查（静态） | 17 项全部通过 |
| 端到端检查（设备） | 17 项全部通过，4 个设备用例的输出与参考值一致 |

### 4.1 性能数据

这台机器上的 msprof 采不到 kernel 耗时，所以计时用的是 NPU 事件计时，每个样本包含几微秒的启动开销。

| 组 | 关闭 pass | 开启 pass | 手写 0 | 手写 1 | 手写 4 |
|---|---|---|---|---|---|
| stream（µs） | 12034 | 12061 | 12045 | 12009 | 11993 |
| reuse（µs） | 234.9 | 235.0 | 235.2 | 233.7 | 392.3 |
| threshold（µs） | 3.33 | 3.25 | 未测 | 未测 | 未测 |

对应的带宽：stream 约 1070 GB/s，reuse 在默认模式下约 2285 GB/s，手写 4 时降到 1368 GB/s。

### 4.2 分析

**对有复用的数据保持默认是必要的。** reuse 组里，把所有拷贝都改成旁路（手写 4）后，耗时从约 235 µs
增加到 392 µs，慢了 67%。这个工作集只有 4 MiB，能放进 L2，第二次及以后的读取可以直接命中；
旁路 L2 之后每次都要重新从内存读取。开启 pass 的耗时与关闭时相同（235.0 µs 对 234.9 µs），
说明 pass 识别出了复用，没有对这些读取做旁路。

**低于阈值时 pass 没有副作用。** threshold 组里开启和关闭 pass 的耗时相差 2.4%，在噪声范围内。

**在超大规模的冷数据上，旁路没有带来可测量的收益。** stream 组的五个配置耗时都在 12.0 ms 左右，
最大差距 0.6%。开启 pass 与手写 4 相差 0.6%，与关闭 pass 相差 0.2%，方向上也不一致，
都在噪声范围内。也就是说，对于远大于 L2、且只读一遍的数据，默认模式和旁路模式的带宽基本相同。
`l2_cache_pass_exp` 的历史阈值扫描显示，小规模热 L2 输入上默认模式明显更快；128 MiB 冷态样本波动较大，
不足以支持稳定的百分比收益结论。新的 Mixed 实验需要单独判断旁路是否能减少复用工作集的缓存污染。

## 5. 结论

- pass 的判断在 13 个用例上全部与设计一致，并且一路传到了 lowering 之后的 DMA 指令；
- 用户手写的 `l2_cache_ctrl` 不会被 pass 覆盖；
- 开启 pass 后，4 个设备用例的输出与参考值一致；
- pass 最大的价值在于区分“只读一遍”和“有复用”的数据：有复用时保持默认，避免了统一旁路带来的 67% 性能下降；
- 在这台机器上，对超大规模的冷数据开启 pass 没有可测量的性能变化。

## 6. 局限

- 性能数据是事件计时，不是 msprof 的 kernel 纯耗时；
- 运行时这台机器被多个任务共用，部分 NPU 处于告警状态，数据只代表当时的情况；
- 每个配置只取了 10 次重复的中位数，没有做多次采样；
- 设备正确性只覆盖 4 个用例，完整的两种变体逐位对比在 `l2_cache_pass_exp` 的 S4 阶段。

## 7. 补充算子实验（2026-12-09）

ops/ 子目录补充了一组真实算子实验（融合 Add+RMSNorm、Softmax / Scale-Mask-Softmax、LayerNorm、
Transpose 与连续对照，共 21 个用例），用来验证 Pass 在同一 kernel 内不同 GM 访问站点上的差异化决策。
实验脚本见 [ops/README.md](ops/README.md)，完整报告见 [ops/REPORT.md](ops/REPORT.md)，
原始数据在仓库根目录的 `auto_l2_cache_ops_out/`。
