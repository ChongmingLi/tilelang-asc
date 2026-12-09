# AutoL2Cache 全链路验证实验

本目录验证工作区里的 AutoL2Cache pass：从 `T.copy` 写出的 kernel，经 pass 决策、lowering、
AscendC 代码生成、bisheng 编译，直到 NPU 上运行出的结果和耗时。

> **状态**：脚本只在没有 NPU、没有 tilelang 构建产物的 Windows 机器上做过语法检查、
> 编排流程干跑和"替身模块"逻辑测试，**没有在 Ascend 环境运行过**。
> 各用例的期望值来自阅读 pass 源码（`Classify` 与 `DecideL2CachePolicy`）。
> 如果实际结果与期望不符，先看 `SUMMARY.md` 里失败项的"实际"一列和 S2 落盘的 IR，
> 再判断是 pass 的问题还是期望写错了。

## 1. 实验回答的问题

| 编号 | 问题 | 由哪个阶段回答 |
|---|---|---|
| Q1 | 开关打开后，流水线是否在正确位置插入了 pass | S0、S2 |
| Q2 | pass 对每种访问模式的判断是否正确（流式、共享、复用、无法分析等） | S2 |
| Q3 | 用户显式写的 `l2_cache_ctrl` 是否始终优先 | S2 |
| Q4 | bypass 是否由 kernel 级缓存压力与 L2 容量决定，是否可由 `tl.l2_cache_size_bytes` 调整 | S2 扫描 |
| Q5 | pass 写的值是否一路传到 lowering 后的 IR、AscendC 源码和设备 ELF | S2、S3 |
| Q6 | pass 是否只改了 L2 注解，没有动别的 IR | S2 |
| Q7 | 生成的代码在 NPU 上结果是否正确，且与关闭 pass 时逐位相同 | S4 |
| Q8 | 开启 pass 后性能如何；kernel 级容量压力规则是否合理 | S5 |

## 2. 链路与各阶段证明的内容

```
T.copy(...)                        kernel 作者写下的语义拷贝
  │  tilelang/ascend/pipeline.py   开关打开时插入 tl.AutoL2Cache
  ▼
tl.tileop.ascend_copy + l2_cache_ctrl          ── S2 第 1 层：pass 的决策
  │  tl.AscendLowerTileOp
  ▼
tl.ascend_copy_gm_to_ubuf(..., l2_cache_ctrl)  ── S2 第 2 层：降低后的 DMA 操作数
  │  codegen_ascend.cc
  ▼
static_cast<asc_load_l2_cache_mode>(N)         ── S2 第 3 层：AscendC 源码
  │  bisheng --cce-aicore-only + ld.lld
  ▼
设备 ELF (aibin)                               ── S3：二进制指纹
  │  tilelang.compile / JITKernel
  ▼
NPU 上的结果与耗时                              ── S4 / S5
```

相邻两层之间都有检查，所以任何一层出错都能定位到具体的位置。

| 阶段 | 脚本 | 需要 | 内容 |
|---|---|---|---|
| S0 | `s0_env.py` | tilelang 已构建（设备编译自检另需 bisheng） | 环境自检：导入的是本仓库的 tilelang、Ascend 后端与 pass 已编入、流水线按开关插入 pass |
| S1 | pytest | tilelang 已构建 | 运行 `testing/ascend/transform/test_ascend_auto_l2_cache.py` |
| S2 | `s2_static_chain.py` | tilelang 已构建 | 每个用例降低三种变体，逐层核对 L2 操作数；verbose 原因；阈值扫描 |
| S3 | `s3_binary.py` | S2 + bisheng | 用 JIT 相同的方式把 S2 的源码编成设备 ELF，比较指纹 |
| S4 | `s4_device.py` | S2 + NPU | 三种变体在 NPU 上运行，输出逐位一致并与参考值相符 |
| S5 | `s5_perf.py` | NPU | A/B、阈值扫描（冷/热两种 L2 状态）、仓库自带算子的性能 |

三种变体的含义：

| 变体 | PassContext 配置 |
|---|---|
| `off` | 不设置开关（pass 不运行） |
| `on` | `tl.enable_auto_l2_cache=True` |
| `exp` | 在 `on` 的基础上加 `tl.auto_l2_cache_experimental=True` |

## 3. 如何区分"用户写的值"和"pass 写的值"

pass 把结果写进 `l2_cache_ctrl`，和用户通过 `T.copy(..., l2_cache_ctrl=...)` 写的是同一个注解，
IR 里无法直接区分。本实验的做法是：同一个 kernel 分别以 `off` 和 `on` 降低一次，
取两者在流水线同一位置的 IR，逐个拷贝对比。

- `off` 的 IR 上有值、`on` 的 IR 上是同一个值：这是用户提示，pass 必须原样保留；
- `off` 没有、`on` 有：这是 pass 写的值；
- 去掉 L2 相关注解后，两份 IR 必须完全相同，否则说明 pass 改动了别的东西。

`off` 的流水线里没有这个 pass，所以它的 IR 取自 `on` 流水线中紧随 pass 之后的那个 pass 结束时。

## 4. 搬运与运行

### 4.1 需要搬运的内容

pass 本身尚未提交，`git status` 中所有改动和新文件都要带走：

- 已修改：`src/ascend/op/builtin.cc`、`src/ascend/op/builtin.h`、`tilelang/ascend/pipeline.py`、
  `tilelang/ascend/transform/__init__.py`、`tilelang/transform/pass_config.py`
- 新增：`src/ascend/transform/` 下的 `auto_l2_cache_pass.cc`、`l2_cache_access_analysis.{h,cc}`、
  `l2_cache_policy.{h,cc}`，以及 `testing/ascend/transform/test_ascend_auto_l2_cache.py`
- 本目录 `examples/ascend/l2_cache_pass_exp/`

最省事的做法是打包整个工作区（不含 `build/`、`.git/`、`__pycache__/`）。

### 4.2 工具链版本

设备代码的编译需要与仓库 CI 相同的 CANN 版本。CI 镜像是
`tilelang-asc:cann9.3.0-weekly...-ubuntu22.04-py3.12`。在只有 CANN 9.1.0 的容器里，
tilelang 自带的 Ascend 模板头文件会报 `use of undeclared identifier 'asc_pack_to_high'` 等错误，
任何 kernel 都无法完成设备编译，这与 pass 无关。

### 4.3 编译

`src/ascend/transform/*.cc` 由 CMake 的 `file(GLOB ...)` 收集。服务器上如果是增量编译，
必须重新 configure，否则新增的 `.cc` 不会被发现：

```bash
cd <repo>
python -m pip install -v .            # 或者：删除 build/ 后重新 cmake -S . -B build && cmake --build build -j
export PYTHONPATH="$PWD:$PYTHONPATH"
python -c "from tilelang.ascend import transform; print(transform.AutoL2Cache('dav-3510'))"   # 应输出 tl.AutoL2Cache
```

### 4.4 运行

```bash
# 一键：S0–S5，结果写到 l2_cache_pass_exp_out/
bash examples/ascend/l2_cache_pass_exp/run_all.sh

# 第一次建议分阶段跑，前面的阶段不需要 NPU
STAGES=0,1,2 bash examples/ascend/l2_cache_pass_exp/run_all.sh   # 环境单测 + 静态链路
STAGES=3     bash examples/ascend/l2_cache_pass_exp/run_all.sh   # 设备二进制
STAGES=4     bash examples/ascend/l2_cache_pass_exp/run_all.sh   # 设备正确性
STAGES=5     bash examples/ascend/l2_cache_pass_exp/run_all.sh   # 性能
```

常用环境变量：

| 变量 | 含义 |
|---|---|
| `STAGES` | 要跑的阶段，默认 `0,1,2,3,4,5` |
| `L2EXP_OUT` | 输出目录，默认 `<repo>/l2_cache_pass_exp_out` |
| `L2EXP_IGNORE_STATIC=1` | 即使 S2/S3 失败也继续跑设备阶段（默认会跳过） |
| `L2EXP_PERF_ARGS` | 传给 `s5_perf.py` 的额外参数，例如 `"--samples 5 --group ab"` |
| `STAGE_TIMEOUT` | 单个阶段的超时秒数，默认 5400 |
| `PYTHON` | 运行各阶段的 Python 解释器，默认 `python3` |
| `CANN_SET_ENV` | 某个 CANN 版本的 `set_env.sh` 路径，设置后脚本会先 source 它 |

单个阶段也可以直接运行，例如：

```bash
python examples/ascend/l2_cache_pass_exp/s2_static_chain.py --out-dir l2_cache_pass_exp_out --only stream_load,copy_out
python examples/ascend/l2_cache_pass_exp/s5_perf.py --out-dir l2_cache_pass_exp_out --group threshold --sizes 4,16,32,64
```

## 5. 各阶段的检查项

### S0 环境自检

| 检查项 | 通过标准 |
|---|---|
| Python 版本 | ≥ 3.10 |
| tilelang 的导入路径 | 位于本仓库内，而不是 site-packages 里的旧版本 |
| `ascend_backend_compiled()` | 为 True |
| 四个 PassContext 键 | 均已注册 |
| 策略函数 | 64 MiB 流式读对 128 MiB L2 返回 4；无法分析的读返回 -1 |
| `target="ascend"` 解析出的架构 | `dav-3510`（其他架构只会得到警告） |
| 流水线 | 开关打开时插入了 `tl.AutoL2Cache` 并写入 4；开关关闭或为 False 时不插入 |
| bisheng | 能找到（找不到时 S3 无法运行） |
| 设备代码可编译 | 用 bisheng 编译一个关闭 pass 的最简 kernel。失败时 S0 以状态 3 退出，`run_all.sh` 跳过 S3–S5 |
| NPU | 设备名包含 950（其他型号只会得到警告） |

### S2 静态链路

对每个用例、每种变体：

1. **pass 的决策**：按第 3 节的方法逐个拷贝对比，必须与用例期望一致；
2. **只改注解**：去掉 L2 注解后，`on` 与 `off` 在同一位置的 IR 必须相同；
3. **verbose 原因**：开启 `tl.auto_l2_cache_verbose` 后，每个拷贝的 `l2_cache_policy_reason`
   必须包含期望的关键词，且 verbose 不能改变写入的模式；不开 verbose 时不能出现原因注解；
4. **开关为 False**：行为必须与不设置开关完全相同；
5. **未适配的架构**：用 `arch=dav-c220` 降低，pass 不得改动任何拷贝（只在第一个用例上做）；
6. **降低后的 IR**：四条 DMA 内建函数的 L2 操作数（参数位置 8/5/4/7）必须与期望一致；
   `off` 时每个操作数必须是路径默认值（`gm2ub=0`、`ub2gm=4`、`gm2l1=0`、`l0c2gm=0`）或用户提示；
7. **AscendC 源码**：降低后 IR 里的每个操作数都必须在源码中以
   `static_cast<asc_(load|store)_l2_cache_mode>(N)` 的形式出现，反之源码里不能多出 IR 里没有的值；
8. **源码是否变化**：`on`/`exp` 的源码是否与 `off` 不同，必须与期望一致。

最后在真实的 128 MiB profile 上扫描阈值：

| 扫描 | 取值 | 通过标准 |
|---|---|---|
| A1：固定 L2=128 MiB，改变流式读总量 | 1、32、64、127、128、129、256 MiB | 独立流式总量 ≥ 128 MiB 时写入 4，否则不写 |
| A2：固定总量 64 MiB，改变 `tl.l2_cache_size_bytes` | 4 KiB、1、16、64、128、256、512 MiB | 总量 ≥ L2 容量时写入 4，即 L2 大于 64 MiB 时不写 |

每个用例的三种变体 IR 和源码都落盘在 `<out>/ir/<用例>/` 和 `<out>/sources/<用例>/`，可以单独复核。

### S3 设备二进制

JIT 适配器用 `tilelang.contrib.bisheng.compile_ascend(source, "aibin")` 生成设备代码，本阶段对
S2 的每份源码做同样的编译并记录 SHA-256：

- 源码与 `off` 不同时，ELF 的哈希必须不同，否则说明操作数在"源码到指令"之间丢失；
- 源码与 `off` 相同时，ELF 哈希应当相同，不同则给出警告；
- 对照项：同一份源码编译两次，哈希必须相同，否则上面的比较没有意义。

ELF 保存在 `<out>/bin/<用例>.<变体>.aibin`，需要在指令层面确认时可以在服务器上反汇编。

### S4 设备正确性

每个用例通过 `tilelang.compile` 编译三种变体，用同一组随机输入运行：

1. JIT 实际编译的设备源码中的 L2 操作数，必须与 S2 为该变体记录的一致；
2. `on`、`exp` 的每个输出必须与 `off` **逐位相同**（pass 只改变 DMA 使用 L2 的方式）；
3. 输出必须与参考值相符：拷贝类逐位相等，GEMM 允许 `rtol=atol=2e-2`。
   如果 `off` 本身就与参考值不符，记为警告（kernel 或参考值的问题，与 pass 无关）。

### S5 性能

所有计时都让各变体交替进行（每个采样轮内每个变体测一次，取中位数），使机器状态漂移对各变体影响相同。`timing_samples` 保存每轮原始耗时以及有效样本的中位数、最小值和最大值。

| 组 | 内容 | 用途 |
|---|---|---|
| A/B | 256 MiB/张量的向量加：`off`、`on`、`exp`，以及把同样的模式写成用户提示的 `manual_0`、`manual_4` | 确认 pass 选出的代码与手写提示的代码操作数相同、耗时相当 |
| 阈值 | 每个输入张量 1–128 MiB，模式 0、模式 4、`on` 三种；冷 L2 和热 L2 两种条件 | 小流式输入为何不能盲目旁路 |
| Mixed | 先读 112 MiB A，再流式读 16 MiB B，最后重读 A | 验证旁路 B 能否减少 A 的缓存污染 |
| 算子 | 仓库自带的 `example_vecadd`、`example_rmsnorm`、`example_gemm` | 真实算子上是否变慢 |
| FlashMLA（显式 `--group flashmla`） | 小规模 prefill 逐位一致性；4096×4096、topk=640 的 off/on | 复杂真实算子的分析能力和性能影响 |

**冷 L2**：`do_bench(backend="msprof")`，每次重复前用一个 256 MiB 的缓冲区冲刷 L2。如果这台机器上的 msprof 采不到 kernel 耗时，S5 会给出警告并改用 NPU 事件计时；事件计时的每个样本都包含几微秒的启动开销，比较相对快慢仍然有效。

**热 L2**：先用一个模式 0 的 kernel 把同样的输入读一遍，紧接着运行被测 kernel，
用事件计时测"两者 together"的时间再减去前者单独的时间。这模拟了"输入刚被上一个 kernel 读过、
还留在 L2 里"的情况，也正是阈值存在的理由。

硬性判据只有两条：开启 pass 后不得比关闭时慢超过 `--tol`（默认 5%）；计时必须是正数。
其余数据只记录，按下面的方式判读。

## 6. 用例矩阵

除特别说明外，用例都把 L2 容量设为 4 KiB，这样很小的输入就能构造 kernel 级缓存压力并看出分类结果。
"写入"一列是 pass 写入的 `l2_cache_ctrl` 值，"无"表示 pass 不写入、保持路径默认值。

| 用例 | 访问模式 | `on` 写入 | `exp` 写入 | verbose 原因关键词 |
|---|---|---|---|---|
| `stream_load` | 每个 block 读自己的切片一次 | 4 | 4 | bypasses L2 |
| `stream_small` | 512 字节的流式读，低于阈值 | 无 | 无 | below the bypass threshold |
| `shared_across_blocks` | 所有 block 读同一个 tile | 无 | 1 | shared across blocks |
| `reuse_within_block` | 同一个 block 反复读自己的 tile | 无 | 无 | reuse possible |
| `scalar_index_inlined` | 下标来自值已知的标量单元 | 4 | 4 | bypasses L2 |
| `scalar_index_loop_carried` | 包住拷贝的循环改写了下标单元 | 无 | 无 | unresolved state |
| `conditional_copy` | 拷贝位于运行时 `if` 内 | 无 | 无 | unknown footprint |
| `copy_out` | 流式读 + 只写一次的 store | 读 4，写 无 | 同 `on` | bypasses L2、write-once store |
| `store_then_read` | store 之后再把输出读回来 | 读 4，写 无 | 读 4，写 1 | bypasses L2、write then read |
| `user_hint_wins` | 用户指定 `l2_cache_ctrl=2` | 保留用户的 2 | 同 `on` | explicit |
| `two_disjoint_loads` | 两条语句读不相交的区间 | 4、4 | 4、4 | bypasses L2 |
| `same_bytes_twice` | 两条语句读同一区间 | 无、无 | 无、无 | another site may touch the same bytes |
| `while_copy` | 拷贝位于 `while` 循环内 | 无 | 无 | inside a while loop |
| `opaque_index` | 下标依赖从 GM 读入的值 | 无 | 无 | unresolved state |
| `symbolic_trips` | 循环次数是 kernel 参数 | 无 | 无 | unknown footprint |
| `block_private_gemm` | GM→L1：X 为各 block 私有，W 被所有 block 读取；L0C→GM store | X 4，W 无，C 无 | X 4，W 1，C 无 | bypasses L2、shared across blocks、write-once store |

对应降低后的操作数（`on`）：`stream_load` 等向量用例为 `gm2ub=[4]`；`copy_out` 为
`gm2ub=[4]`、`ub2gm=[4]`；`block_private_gemm` 为 `gm2l1=[0, 4]`、`l0c2gm=[0]`。

`block_private_gemm` 的期望最不确定：它依赖 Z3 能证明 X 的各次读取互不重叠，
也依赖真实算子的 lowering 结构。如果只有它失败，看它的 verbose 原因再判断。

## 7. 结果判读

| 现象 | 可能原因与处理 |
|---|---|
| S0 报 tilelang 不在本仓库内 | 从仓库根目录运行，或设置 `PYTHONPATH=$PWD` |
| 一启动就退出，提示解释器无法导入 tilelang | 当前 Python 环境里的 `torch` 与 `torch_npu` 无法一起加载（单独执行 `python -c "import torch_npu"` 也会崩溃）。用 `PYTHON=` 指定一个可用的解释器，例如 `PYTHON=$HOME/venvs/tilelang-asc/bin/python` |
| S0 报“设备代码不可编译”，S3–S5 被跳过 | 容器里的 CANN 版本过旧，换用 CI 同版本的镜像后重新运行 |
| `Cannot find ... tl.transform.AutoL2Cache` | 新增的 `.cc` 没有编入：删除 `build/` 后重新 configure 并编译 |
| S2 某个用例的决策与期望不符，但其他用例正常 | 打开该用例的 verbose 原因，对照 `Classify` 的判定顺序看它被分到了哪一类 |
| "只改注解"失败 | pass 改动了 L2 注解以外的 IR，属于需要修复的问题 |
| "降低后的操作数"与期望不符，但第 1 层正确 | 问题在 lowering 读注解的环节（`copy.cc` 的 `DecodeAscendCopyAnnotations`） |
| "源码"一栏与降低后 IR 不一致 | 问题在代码生成环节 |
| S3：源码不同但 ELF 相同 | 操作数没有进入最终指令，或编译不是确定性的（看对照项） |
| S4：`on` 与 `off` 的输出不逐位相同 | 严重问题：pass 改变了数据通路。对照 S3 的操作数是否是该路径上的合法值 |
| S4：`off` 本身就与参考值不符 | kernel 或参考值的问题，与 pass 无关，记为警告 |
| S5 警告冷计时方式改用事件计时 | 这台机器的 profiler 不支持仓库 msprof 计时工具需要的指标（日志里有 `Do not support feature: AICORE_SHAPE`）。结果仍然可用，但小规模用例的绝对值偏大 |
| 某个阶段整体 ERROR | 看该阶段的日志 `<out>/logs/S*.log` 里的异常；单个用例出错不影响其他用例 |

**阈值判读**（S5 阈值组的热 L2 数据）：

- 总量不超过 L2 容量时，模式 0 应明显快于模式 4，因为数据已经在 L2 里，旁路反而更慢；
- 总量超过 L2 容量后，两者接近；
- 独立流式输入只有在达到 L2 容量后才默认旁路；存在可证明复用工作集时，按两者合计的缓存压力判断；
- 小输入上的热缓存退化不能作为扩大旁路范围的依据，Mixed 组用于验证有针对性的旁路是否真正减少污染。

## 8. 需要从服务器带回的内容

整个 `l2_cache_pass_exp_out/` 目录，重点是：

1. `SUMMARY.md`：各阶段的 OK / WARN / FAIL / ERROR / SKIP 数量和失败明细；
2. `stage_status.txt`：每个阶段的退出码和耗时；
3. `s2.json`：每个用例每种变体的决策、原因、操作数，以及阈值扫描的完整数据；
4. `s5.json`：A/B、阈值扫描（冷/热）和真实算子的耗时；
5. `logs/`：各阶段的完整输出。

把目录带回后，可以在本地重新生成汇总：

```bash
python examples/ascend/l2_cache_pass_exp/summarize.py --out-dir l2_cache_pass_exp_out
```

## 9. 已知局限

- 所有期望值都没有在 Ascend 环境确认过，以第一次在服务器上的运行结果为准；
- S3 只比较设备 ELF 的哈希，不解析指令。需要在指令层面确认时，
  用服务器上的工具反汇编 `bin/*.aibin`；
- S5 的热 L2 计时依赖 `torch.npu.Event`，不可用时该部分记为 SKIP，不影响其他结果；
- S5 的算子组只覆盖三个仓库示例，没有覆盖 FlashAttention、DeepGEMM 等复杂算子；
- PTO 执行后端的源码格式不同（`pto.mte_gm_ub(...)`），本实验的源码检查只适用于 AscendC 路径。

## 10. 可选的补充实验

如果工作区里存在 `examples/ascend/l2_cache_chain_exp/`，它验证的是另一件事：
用户**手动**指定每个 `l2_cache_ctrl` 取值时，取值能否正确传到 lowering 和代码生成。
它和本实验互补（本实验验证 pass 自动选出的取值），可以一并运行：

```bash
python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py --stage env,python,tir,lower,codegen
```
