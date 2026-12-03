# AutoL2Cache Pass 服务器实验手册（Ascend 950 / A5）

本文档给出在 A5 服务器上完整验证 `AutoL2Cache` pass 的步骤和脚本。脚本在
[`examples/ascend/l2_cache_pass_exp/`](.)，结果写到仓库根目录的
`l2_cache_pass_exp_out/`。

> 本地的 Windows 机器没有 NPU、bisheng 和 bash；这些脚本**只做过 Python 语法检查、汇总辅助测试和静态复审，没有在 Ascend 环境运行过**。
> 各阶段的"预期"来自阅读源码（`l2_cache_policy.cc`、`l2_cache_access_analysis.cc`、
> `auto_l2_cache_pass.cc`）。表中标注【推断】的预期依赖 Z3 证明或真实算子的结构，
> 如果实际结果不同，先看 verbose 输出再判断是 pass 的问题还是预期写错了。

---

## 0. 被测功能与实验的对应关系

| # | pass 的行为 | 代码位置 | 验证阶段 |
|---|---|---|---|
| F1 | 默认关闭；`tl.enable_auto_l2_cache=True` 才运行 | `auto_l2_cache_pass.cc` | S2, S3 |
| F2 | 只支持 dav-3510，其他架构不做任何改动 | `L2HwProfile::Get` | S2, S3 |
| F3 | 只读一次且总量达到阈值的 GM 加载写入模式 4（`NOTALLOC_KEEP`） | `DecideL2CachePolicy` | S2, S3, S4, S5, S6 |
| F4 | 总量低于阈值时保持默认 | 同上 | S2, S3, S5, S6 |
| F5 | 阈值 = `tl.l2_cache_size_bytes / 4`，默认 32 MiB | `auto_l2_cache_pass.cc` | S6-A |
| F6 | 用户的 `l2_cache_ctrl` 优先，不写自动标注 | `Classify` / `DecodeAscendCopyAnnotations` | S2, S3 |
| F7 | 格式错误的用户标注保持默认值，不回退到自动值 | `copy.cc` | S1（单元测试） |
| F8 | 复用 / 共享 / 无法分析的加载保持默认 | `Classify` | S2, S5 |
| F9 | 写操作保持默认（`kWriteOnce`、`kWriteThenRead`） | `DecideL2CachePolicy` | S2, S3, S5 |
| F10 | 实验模式：跨 block 共享的加载、写后读的写操作写模式 1 | `DecideL2CachePolicy` | S2, S3, S4, S7 |
| F11 | verbose：打印每个站点的结论并写入原因标注 | `auto_l2_cache_pass.cc` | S2, S5 |
| F12 | 重复运行结果不变 | pass 末尾的 `continue` | S1, S2 |
| F13 | 标量下标被代入；循环携带的标量不信任 | `GMAccessCollector` | S1, S2 |
| F14 | Lower 只在没有用户标注时读取自动标注 | `DecodeAscendCopyAnnotations` | S1（四条路径）, S3 |
| F15 | 接入流水线，位于 `AscendInsertOOBPadding` 之后 | `pipeline.py` | S0, S3 |
| F16 | 在真实算子上精度正确、性能不下降 | — | S4, S7 |
| F17 | 阈值 1/4 的比例是否合理（progress.md O1） | — | S6-B |
| F18 | 写操作使用不同模式的表现（progress.md O2/O3） | — | S4, S7（实验模式） |

---

## 1. 需要搬到服务器的文件

pass 的实现还没有提交。在仓库根目录执行 `git status --short`，需要搬运的是：

**已修改（6 个）**

```
docs/index.md
src/ascend/op/copy.cc
src/ascend/op/copy.h
tilelang/ascend/pipeline.py
tilelang/ascend/transform/__init__.py
tilelang/transform/pass_config.py
```

**新增（pass 相关）**

```
src/ascend/transform/auto_l2_cache_pass.cc
src/ascend/transform/l2_cache_access_analysis.cc
src/ascend/transform/l2_cache_access_analysis.h
src/ascend/transform/l2_cache_policy.cc
src/ascend/transform/l2_cache_policy.h
testing/ascend/transform/test_ascend_auto_l2_cache.py
examples/ascend/l2_cache_pass_exp/            # 本实验的脚本和手册
```

**新增（文档和已有探针，可选）**

```
docs/l2-cache-auto-tuning/
docs/l2_cache_ctrl_full_chain.md
docs/developer_guide/tir_pass_guide.md
docs/flashmla_ascend_deep_analysis.md
docs/flashmla_l2_cache_analysis.md
examples/ascend/example_l2_cache_full_chain.py
examples/ascend/example_l2_cache_multicore.py
examples/ascend/example_l2_cache_policy.py
examples/ascend/README_l2_cache_full_chain.md
```

最省事的做法是把整个工作区打包（排除 `build/`、`.git/`、`__pycache__/`），
或者先在本地提交到一个分支再在服务器上拉取。`src/ascend/transform/*.cc` 由
CMake 的 `file(GLOB ...)` 自动收集，不需要改 `CMakeLists.txt`；因为用的是 GLOB，
服务器上必须**重新 configure**（删除旧的 `build/` 或重新 `pip install .`），新增的
`.cc` 才会被编进去。

---

## 2. 环境准备与编译

以下命令都在仓库根目录执行。A5 的 CI 配置（`.github/workflows/ascend950-ci.yml`）
使用 CANN 9.3.0、Ubuntu 22.04、Python 3.12，下面的步骤与它保持一致。

### 2.0 Python 版本

建议使用 Python 3.12，与 CI 镜像一致。Python 3.14 起，形参标注是延迟求值的，只在标注里
出现、函数体里没有用到的外层变量不会再出现在函数的自由变量表里，前端会报
`NameError: name '...' is not defined`。仓库里的 `example_vecadd.py`、`example_rmsnorm.py`、
`example_gemm.py` 都是这种写法，S4 和 S7 会用到它们。`tilelang/language/eager/utils.py` 的
`get_func_nonlocals` 已经补上了这类变量，但这个修复还没有在 3.14 上实际运行过；如果这三个
算子仍然构建失败，请换用 3.12。S0 会记录当前的 Python 版本。

### 2.1 加载 CANN

```bash
for f in "${ASCEND_HOME_PATH:-}/set_env.sh" "${ASCEND_TOOLKIT_HOME:-}/set_env.sh" \
         /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann-*/set_env.sh; do
  [[ -f "$f" ]] && source "$f" && break
done
export LD_LIBRARY_PATH="/usr/local/Ascend/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver_libs:${LD_LIBRARY_PATH:-}"
export USE_ASCEND=ON USE_CUDA=OFF
export ASCEND_NPU_ARCH=dav-3510
export TILELANG_DEFAULT_TARGET=ascend      # AscendC 后端；PTO 后端不在本次范围
```

### 2.2 确认硬件

```bash
npu-smi info | grep -E "950|NPU|Memory"
python -c "import torch, torch_npu; print(torch.__version__, torch.npu.is_available(), torch.npu.get_device_name(0))"
```

预期：`True`，设备名包含 `950`。如果是 910B（dav-c220）之类的其他型号，
pass 会按设计不做任何改动，S4 之后的阶段只能验证"关闭时行为不变"。

### 2.3 编译

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-test.txt pybind11==2.12.0
python -m pip install -v . 2>&1 | tee build.log
```

已经编译过的服务器可以只做增量编译：

```bash
cmake -S . -B build && cmake --build build -j"$(nproc)"
export PYTHONPATH="$PWD:$PYTHONPATH"        # 使用 build/ 下的动态库
```

### 2.4 确认新代码已编入

```bash
grep -c "AutoL2Cache" build.log            # 预期 > 0，能看到 auto_l2_cache_pass.cc
python -c "from tilelang.ascend import transform; print(transform.AutoL2Cache('dav-3510'))"
```

预期：输出 `tl.AutoL2Cache`。如果报 `Cannot find ... tl.transform.AutoL2Cache`，
说明编译时没有带上新文件，回到 2.3 并删除 `build/` 重来。

---

## 3. 一键运行

```bash
bash examples/ascend/l2_cache_pass_exp/run_all.sh                 # S0–S7
STAGES=0,1,2 bash examples/ascend/l2_cache_pass_exp/run_all.sh   # 只跑部分阶段
L2EXP_FULL_REGRESSION=1 bash examples/ascend/l2_cache_pass_exp/run_all.sh   # 追加 S8 全量回归
```

每个阶段都有日志（`l2_cache_pass_exp_out/logs/<阶段>.log`）；S0、S2–S7 另外写
JSON（`l2_cache_pass_exp_out/<阶段>.json`），pytest 阶段看日志和 `stage_status.txt`。结束后查看
`l2_cache_pass_exp_out/SUMMARY.md`，任何 FAIL / ERROR 都会让脚本以非 0 退出。
入口会清理同目录上一轮的阶段 JSON，避免把旧结果混入本次汇总；需要保留历史时请
通过 `L2EXP_OUT` 使用新目录。静态阶段失败时会跳过设备正确性和性能阶段，防止在
环境、IR 或 codegen 已经不匹配的情况下解释性能数据。

建议第一次按 S0 → S1 → S2 → S3 → S5 → S4 → S6 → S7 的顺序逐个跑，
前面的阶段不需要 NPU，出了问题能更早定位。下面逐个说明。

---

## 4. S0 环境自检

```bash
python examples/ascend/l2_cache_pass_exp/s0_env.py --out-dir l2_cache_pass_exp_out
```

| 检查项 | 通过标准 |
|---|---|
| `tilelang` 的导入路径 | 位于本仓库内，不是 site-packages 里的旧版本 |
| `ascend_backend_compiled()` | `True` |
| `PassConfigKey.TL_ENABLE_AUTO_L2_CACHE` 等键 | 已注册 |
| `AutoL2Cache('dav-3510').info.name` | `tl.AutoL2Cache` |
| bisheng | 能找到，并输出版本 |
| 解析到的架构 | `dav-3510` |
| 探针 kernel 编译 | 生成的源码里有 `static_cast<asc_load_l2_cache_mode>(N)` |
| 阈值下的小 kernel | pass 开关前后生成的源码完全相同 |
| GEMM 探针 | 源码里同时有 load 和 store 两类 L2 操作数 |
| NPU | `torch.npu.is_available()` 为 `True`，设备名含 `950` |

脚本还会打印驱动报告的 L2 大小。它和参数表里的 128 MiB 不一致也没有关系，
只记录下来，供 progress.md 的 O4 参考。

---

## 5. S1 单元测试

```bash
python -m pytest -v testing/ascend/transform/test_ascend_auto_l2_cache.py
python -m pytest -q -n 8 testing/ascend/transform        # 相关的 transform 测试
```

通过标准：13 个测试函数展开后的 18 个 collected cases 全部通过。这一组覆盖了 F1、F2、F6、F7、F12、F13、F14，
其中 F7（格式错误的用户标注）和 F14（四条 DMA 路径的 Lower 行为）只在这里覆盖，
因为前端无法写出格式错误的标注。

`testing/ascend/transform` 整个目录也要通过，因为 `copy.cc` 的解码逻辑改过，
其他拷贝测试会受影响。

---

## 6. S2 TIR 功能矩阵（不需要 NPU）

```bash
python examples/ascend/l2_cache_pass_exp/s2_ir_matrix.py --out-dir l2_cache_pass_exp_out
python examples/ascend/l2_cache_pass_exp/s2_ir_matrix.py --only stream_load,store_then_read
```

每个用例先跑与 `tilelang/ascend/pipeline.py` 相同的流水线前缀，再单独运行 pass，
然后读取每个 `tl.tileop.ascend_copy` 上的 `l2_cache_ctrl_auto`。"预期"一列写的是
收到模式的站点及模式值，其余站点必须没有标注。

小 kernel 使用 4 KiB 的 L2（阈值 1 KiB），这样分类结果不会被阈值掩盖；
"默认"的用例使用真实的 128 MiB / 32 MiB。

| 用例 | 访问模式 | L2 | 预期（默认） | 预期（实验模式） |
|---|---|---|---|---|
| `stream_load` | 每个核读自己的切片一次 | 4 KiB | 4×1 | 4×1 |
| `stream_load_below_threshold` | 512 B 的流式加载 | 4 KiB | 无 | — |
| `stream_load_at_default_threshold` | 32 MiB 流式加载 | 默认 | 4×1 | — |
| `stream_load_just_below_default_threshold` | 31 MiB 流式加载 | 默认 | 无 | — |
| `shared_across_blocks` | 所有核读同一个 tile | 4 KiB | 无 | 1×1 |
| `reuse_within_block` | 同一个核重复读自己的 tile | 4 KiB | 无 | 无 |
| `scalar_index_inlined` | 下标来自值为 `bx*tile` 的标量单元 | 4 KiB | 4×1 | — |
| `scalar_index_loop_carried` | 下标在循环里被更新 | 4 KiB | 无 | — |
| `conditional_copy` | 拷贝位于运行时 `if` 内 | 4 KiB | 无 | — |
| `load_then_store` | 流式加载 + 只写一次的 store | 4 KiB | 4×1 | 4×1 |
| `store_then_read` | 写 C 之后再把 C 读回来 | 4 KiB | 4×1 | 4×1, 1×1 |
| `user_hint_wins` | `T.copy(..., l2_cache_ctrl=2)` | 4 KiB | 无（用户标注保留为 2） | — |
| `small_gemm_default_profile` | 单核 64³ GEMM | 默认 | 无 | 无 |
| `block_private_gemm`【推断】 | A 的行归各核私有，B 被所有核读取 | 默认 | 4×1（A，GM→L1） | 4×1, 1×1（B） |
| `block_shared_gemm` | 所有核计算同一个 X@W.T | 默认 | 无 | 1×2 |
| `dynamic_shape_stream` | 循环次数是符号量 | 默认 | 无（无法得到正的字节数下界，`total_bytes=-1`） | — |
| `vecadd_256MiB_inputs`【推断】 | A、B 各读一次 | 默认 | 4×2 | 4×2 |
| `rmsnorm_128MiB_input`【推断】 | X 读一次，W 被所有核读取 | 默认 | 4×1 | 4×1, 1×1 |
| `persistent_gemm_4096`【推断】 | X、W 的 tile 跨核共享 | 默认 | 无 | 1×2 |

每个用例还会检查：

- 不开 verbose 时，IR 里没有 `l2_cache_policy_reason` 标注；
- 开 verbose 时，每个站点都有原因标注，且模式与不开 verbose 时相同。

对 `stream_load`、`block_private_gemm`、`vecadd_256MiB_inputs` 额外检查：

- 再运行一次 pass，IR 结构不变（F12）；
- `tl.enable_auto_l2_cache=False` 以及完全不传该键时，IR 都不变（F1）；
- 架构传 `dav-c220` 时 IR 不变（F2）。

**判读**：`block_private_gemm` 的 A 和 `vecadd`、`rmsnorm`、`gemm` 的预期依赖 Z3
能证明区域互不重叠。如果这几项失败而 `stream_load` 通过，运行 S5 查看这些站点
被判成了什么类别，再对照 `l2_cache_access_analysis.cc` 的 `Classify` 判断。

---

## 7. S3 Lower 与代码生成（需要 bisheng，不需要 NPU）

```bash
python examples/ascend/l2_cache_pass_exp/s3_codegen.py --out-dir l2_cache_pass_exp_out
```

每个 kernel 通过真实的 `tilelang.compile` 编译三个版本（关闭、开启、开启 + 实验模式），
从两处读取每条 DMA 的 L2 操作数：

- Lower 之后的设备 TIR：`tl.ascend_copy_gm_to_ubuf` 的第 8 个参数、
  `tl.ascend_copy_ubuf_to_gm` 的第 5 个、`tl.ascend_copy_gm_to_cbuf` 的第 4 个、
  `tl.ascend_copy_matrix_cc_to_gm` 的第 7 个；
- 生成的 AscendC 源码：`static_cast<asc_load_l2_cache_mode>(N)` 和
  `static_cast<asc_store_l2_cache_mode>(N)`。

pass 关闭且没有用户标注时，普通 `T.copy` 的操作数必须等于路径默认值：`gm2ub=0`、`ub2gm=4`、`gm2l1=0`、`l0c2gm=0`。两个例外单独检查：`user_hint_2` 的 off/on 都必须是 2；persistent GEMM 使用 `T.dual_copy`，其 UB→GM 前端显式默认值为 0，不能误按普通 `T.copy` 的 4 判定。

| kernel | 开启后的预期（路径: 模式×数量） | 实验模式 | 源码是否应与关闭时相同 |
|---|---|---|---|
| `stream_64MiB` | gm2ub: 4×1 | — | 不同 |
| `stream_16MiB_below_threshold` | gm2ub: 0×1 | — | 相同 |
| `shared_64MiB` | gm2ub: 0×1 | gm2ub: 1×1 | 相同 |
| `copy_out_64MiB` | gm2ub: 4×1，ub2gm: 4×1 | — | 不同 |
| `store_then_read_64MiB` | gm2ub: 0×1、4×1；ub2gm: 4×1 | ub2gm: 1×1 | 不同 |
| `block_private_gemm` | gm2l1: 0×1、4×1；l0c2gm: 0×1 | gm2l1: 1×1、4×1 | 不同 |
| `block_shared_gemm` | gm2l1: 0×2；l0c2gm: 0×1 | gm2l1: 1×2 | 相同 |
| `user_hint_2` | gm2ub: 2×1 | — | 相同（off 本来就是用户模式 2） |
| `vecadd_256MiB` | gm2ub: 4×2；ub2gm: 4×1 | — | 不同 |
| `persistent_gemm_2048` | 与关闭时相同 | — | 相同 |

另外两项：

- `stream_64MiB` 在 `tl.enable_auto_l2_cache=False` 以及完全不传该键时，源码都与基准相同；
- 用显式 target `{"kind": "ascend", "arch": "dav-c220"}` 只跑 Lower，设备 TIR
  操作数必须与基准相同。这一项不调用 bisheng 生成 dav-c220 二进制，避免要求 A5
  工具链支持另一款设备。

Lower 后的 IR 是逐条调用精确比较的；生成的源码只比较操作数的集合，因为代码生成
可能把多条 TIR 调用合并成一个辅助函数。每个用例的 off/on/experimental 设备 TIR
和 AscendC 源码分别落盘到 `l2_cache_pass_exp_out/ir/<用例>/` 与
`l2_cache_pass_exp_out/sources/<用例>/`，可脱离 JSON 独立复核。

所有 `tilelang.compile` 调用都把同一份配置同时传给 `pass_configs` 和外层
`PassContext`：前者进入 JIT 缓存键，防止 off/on/experimental 错用同一缓存产物。

---

## 8. S4 设备正确性（需要 NPU）

```bash
python examples/ascend/l2_cache_pass_exp/s4_device_correctness.py --out-dir l2_cache_pass_exp_out
```

每个 kernel 编译关闭、开启、开启 + 实验模式三个版本，用同一组输入运行，然后检查：

1. 三个版本的输出**逐位相同**。pass 只改 DMA 的 L2 操作数，不应改变任何一个比特；
2. 每个版本的输出与参考值一致（拷贝类要求逐位相等，GEMM 和 RMSNorm 用容差）。

| kernel | 输入规模 | 参考与容差 |
|---|---|---|
| `copy_out_64MiB` | 64 MiB bf16 读 + 写 | 输出 == 输入，逐位 |
| `store_then_read_64MiB` | 同上，写后再读回 | 输出 == 输入，逐位 |
| `vecadd_2^26` | 两个 256 MiB 的 fp32 输入 | `a + b`，rtol=atol=1e-5 |
| `rmsnorm_8192x4096` | 128 MiB fp32 输入 | PyTorch 公式，rtol=atol=1e-3 |
| `block_private_gemm` | 32 核 × 128×128×4096 | `einsum`，rtol=atol=2e-2 |
| `block_shared_gemm` | 同上，输入共享 | 同上 |
| `persistent_gemm_2048` | 2048³ | `a @ b.T`，rtol=atol=1e-2 |
| `stream_load_64MiB_no_output` | 只有加载 | 启动成功，无设备错误 |

**判读**：逐位比较失败说明 pass 改变了数据通路，属于严重问题；与参考不一致但三个
版本彼此相同，说明是 kernel 自身的精度问题，与 pass 无关。启动失败或设备报错，
优先怀疑自动选择的模式在该路径上不合法，对照 S3 的操作数和 README 中的合法值表。

---

## 9. S5 verbose 结论（需要 bisheng，不需要 NPU）

```bash
python examples/ascend/l2_cache_pass_exp/s5_verbose.py --out-dir l2_cache_pass_exp_out
```

pass 的日志由 C++ 直接写到 stderr，Python 无法在进程内截获，所以脚本对每个 kernel
启动一个子进程并解析下面这种行：

```
[AutoL2Cache] X load: streaming load bypasses L2 (bypass from 33554432 bytes; footprint >= 67108864)
```

这一步对应 experiments.md 的 V2：确认 pass 在真实算子上的判断符合预期。

| kernel | 必须出现的（方向: 原因） |
|---|---|
| `stream_load_64MiB` | load: `streaming load bypasses L2` |
| `stream_load_16MiB` | load: `streaming load below the bypass threshold` |
| `shared_load` | load: `shared across blocks` |
| `reuse_load` | load: `reuse possible` |
| `scalar_index_loop_carried` | load: `index reads unresolved state` |
| `conditional_load` | load: `streaming load with unknown footprint` |
| `copy_out_64MiB` | load: `bypasses L2`；store: `write-once store keeps the path default` |
| `store_then_read_64MiB` | load: `bypasses L2`；store: `write then read`；load: `reuse possible` |
| `user_hint` | load: `explicit l2_cache_ctrl` |
| `vecadd_2^26` | load: `bypasses L2`；store: `write-once store` |
| `rmsnorm_8192x4096` | load: `bypasses L2`；load: `shared across blocks`；store: `write-once store` |
| `persistent_gemm_2048` | load: `shared across blocks` |
| `block_private_gemm` | load: `bypasses L2`；load: `shared across blocks`；store: `write-once store` |
| `dynamic_shape_stream` | 只要求有 X 的记录（同时记录 footprint 的实际值） |

所有站点的 `bypass from` 必须是 33554432（32 MiB）。完整的站点表保存在
`s5_verbose_sites.json`，汇总到 `SUMMARY.md`。

---

## 10. S6 阈值实验

```bash
python examples/ascend/l2_cache_pass_exp/s6_threshold.py --out-dir l2_cache_pass_exp_out
python examples/ascend/l2_cache_pass_exp/s6_threshold.py --no-device      # 只做 A 部分
```

### A 部分（IR，不需要 NPU）

| 检查 | 取值 | 通过标准 |
|---|---|---|
| A1 固定默认参数，改变流式加载的总量 | 1、8、16、31、32、33、64、128 MiB | 总量 ≥ 32 MiB 时得到模式 4，否则无标注 |
| A2 固定 64 MiB 总量，改变 `tl.l2_cache_size_bytes` | 4 KiB、1、16、64、128、256、512 MiB | 总量 ≥ 容量/4 时得到模式 4，否则无标注 |

A2 中只有 512 MiB（阈值 128 MiB）不应得到模式 4，其余都应得到。

### B 部分（设备）

流式加载 1、4、16、32、64、128、256 MiB，每个规模编译三个 kernel：显式模式 0、
显式模式 4、不带标注并开启 pass。两种计时条件：

- **cold**：`do_bench(backend="msprof")`，每次重复前都把 L2 刷掉；
- **warm**：用事件计时测"先运行模式 0 的读 kernel，再运行被测 kernel"的总时间，
  减去读 kernel 单独的时间。这模拟"输入刚被上一个 kernel 读入、仍在 L2 里"的情况，
  也是阈值存在的理由。

每个规模还会检查：开启 pass 后生成的源码与哪个显式版本相同（< 32 MiB 应与模式 0
相同，≥ 32 MiB 应与模式 4 相同），并确认 GM→UB DMA 确实出现在源码中、计时为正且
记录 GB/s。静态操作数不匹配时该规模直接跳过计时。

**判读**（回答 O1：1/4 的比例是否合理）：

- cold 条件下，两种模式在各个规模上应当接近，模式 4 略快（已有数据是 1.7%–3%）；
- warm 条件下，总量不超过 L2 容量时模式 0 应明显快于模式 4，总量超过 L2 后两者接近；
- 如果 warm 条件下模式 0 的优势在远小于 32 MiB 时就已消失，说明阈值可以调低，
  动态形状的算子（`dynamic_shape_stream`）就能受益；如果在 32 MiB 附近仍有明显优势，
  当前的比例是合适的。

warm 部分依赖 `torch.npu.Event` 计时，不可用时会标为 SKIP，不影响其他结果。

---

## 11. S7 真实算子性能（需要 NPU）

```bash
python examples/ascend/l2_cache_pass_exp/s7_perf.py --out-dir l2_cache_pass_exp_out --samples 5
```

每个算子编译三个版本，先确认输出逐位相同，再按交替顺序采样（默认每个版本 5 次
`do_bench`，取中位数），使机器状态漂移对三个版本的影响相同。源码变化不符合预期或
输出不逐位相同时跳过该算子的性能采样。

| 算子 | 规模 | pass 是否应改变源码 | 通过标准 |
|---|---|---|---|
| `vecadd_2^26` | 两个 256 MiB 的 fp32 输入 | 是 | 开启后不慢于关闭（允许 3% 噪声） |
| `rmsnorm_8192x4096` | 128 MiB fp32 输入 | 是 | 同上 |
| `copy_out_64MiB` | 64 MiB 读 + 写 | 是 | 同上 |
| `persistent_gemm_4096` | 4096³ | 否（源码应逐字节相同） | 同上 |

输出里有 `on vs off` 和 `experimental vs off` 两列相对变化。

**判读**：

- 流式算子开启 pass 后预期快 0–3%。慢于 3% 属于 FAIL，需要用 S6-B 的 cold 数据
  核对同一规模下单条 DMA 的表现；
- 实验模式在流式算子上应与普通模式相同，因为它只影响共享加载和写后读的写操作；
- GEMM 的源码必须与关闭时相同。如果不同，说明某个站点被错误地判为流式，回到 S5 查看。

---

## 12. S8 全量回归（可选）

```bash
L2EXP_FULL_REGRESSION=1 bash examples/ascend/l2_cache_pass_exp/run_all.sh
```

与 CI 相同的两条命令：`pytest -n 4 examples/ascend` 和
`pytest -n 32 -m "not pto" testing/ascend`。耗时较长，建议在前面的阶段都通过后再跑。

---

## 13. 需要带回来的结果

整个 `l2_cache_pass_exp_out/` 目录，重点看：

1. `SUMMARY.md`：各阶段的 OK / FAIL / ERROR / SKIP 计数，以及失败明细；
2. `stage_status.txt`：每个阶段的退出码和耗时；
3. `s5_verbose_sites.json`：每个算子的每个 GM 站点的分类和原因；
4. `s6_threshold.json` 的 `extra.device_table`：阈值实验的 cold / warm 数据；
5. `s7_perf.json` 的 `extra.table`：各算子的延迟样本。

---

## 14. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `Cannot find ... tl.transform.AutoL2Cache` | 新的 `.cc` 没有编入。删除 `build/` 后重新 `pip install .`，或重新执行 `cmake -S . -B build` |
| 导入的 `tilelang` 不在仓库目录内 | 从仓库根目录运行，或设置 `PYTHONPATH=$PWD`。`run_all.sh` 已经设置 |
| S0 报设备不是 950 | 该机器的架构不是 dav-3510。pass 按设计不运行，S4 之后只能验证关闭时的行为 |
| msprof 没有返回有效数据 | 检查 `logs/` 里是否有 profiling 启动失败的输出；没有有效记录时延迟结论无效 |
| L2 大于 256 MiB 的机器 | 给 S6、S7 加 `--flush-mb 512` 或更大，否则 cold 条件不成立 |
| 子进程超时 | 某个 kernel 在 Lower 阶段卡住（Z3 的上限是 50000）。用 `--only <用例名>` 单独运行 |
| 个别用例 ERROR | 该用例会被记录并跳过，其他用例继续。先看日志里的异常，再判断是脚本还是 pass 的问题 |
