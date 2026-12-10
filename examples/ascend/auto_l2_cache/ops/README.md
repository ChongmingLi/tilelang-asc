# AutoL2Cache 补充算子实验

本目录在 `examples/ascend/auto_l2_cache`（端到端检查与性能对比）和
`examples/ascend/l2_cache_pass_exp`（全链路验证）之外，补充一组**真实算子**实验，
用来评估 AutoL2Cache Pass 在不同 GM 访问模式下的识别能力、策略选择合理性和实际性能影响。

实验只读 Pass 的行为，**不修改任何生产代码**。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `ops.py` | 算子 kernel：融合 Add+RMSNorm、Softmax（含 Scale-Mask-Softmax 融合变体）、LayerNorm、Transpose、连续拷贝对照、warm-L2 预读 kernel |
| `registry.py` | 用例表（算子 × 规模）、输入/输出/参考值构造 |
| `analyze.py` | 静态访问模式分析：GM 访问站点、路由、方向、区域、执行域、Pass 判定与原因、未建模 GM 访问、降低后与 AscendC 源码中的 L2 操作数 |
| `bench.py` | 设备正确性与性能：对比组编译、逐位/参考值校验、冷 L2 与热 L2 计时 |
| `smoke.py` | 小规模冒烟测试：确认每个 kernel 能编译、数值正确 |
| `run_all.sh` | 依次运行 `analyze.py` 和 `bench.py` |
| `pmu_probe.py` | 硬件计数器探针：用 `AiCMetrics.L2Cache` 导出按 kernel launch 归因的 L2 hit/miss/victim 计数（冷/热两种缓存状态） |
| `sysmem_app.py` | 配合 `msprof --sys-hardware-mem --llc-profiling` 的长时间循环程序，用于设备级 HBM/LLC 采样 |
| `regression.py` | 专项退化分析：单站点策略矩阵、工作集扫描、多站点组合、按 kernel 归因的冷/热计数器验证 |

## 2. 算子选择

| 算子 | 优先级 | 访问模式 | 想验证什么 |
|---|---|---|---|
| `add_rmsnorm` | P0 | X、R 两条独立流；gamma 被所有 core 共享；Y/RES/RSTD 三条写 | 同一个 kernel 内不同站点能否得到不同决策；中间结果是否留在片上 |
| `softmax` / `softmax_maskrow` / `softmax_maskshared` | P0 | 归约型；输入流 + 输出写；mask 可以是第二条流或跨 core 共享 | 归约是否引入特殊缓存行为；共享参数是否保持默认 |
| `layernorm` | P1 | 与 RMSNorm 对照：多一次均值/方差归约，多一个 beta 参数 | 两次归约是否改变访问模式与策略 |
| `transpose` / `copy_flat` | P1 | 2-D 跨步区域 vs 1-D 连续区域 | 非连续访问是否被正确证明为流式；是否被误判为连续 |

`add_rmsnorm` 基于仓库已有的 `examples/ascend/example_rmsnorm.py` 改写：保留 64 core、
`T.Pipelined` 行分块、双缓冲 UB 和 `T.SimtVF` 寄存器内归约的结构，增加 residual 流，
并把 `x + r` 放在片上完成（不回写 GM 再读回）。仓库中没有 Ascend 的 Softmax、
LayerNorm、Transpose 示例，因此这三个 kernel 按同样的结构新写。

## 3. 对比组

| 组别 | 含义 |
|---|---|
| `off` | 关闭 Pass，无 hint（基线） |
| `on` | 开启 Pass，无 hint（自动策略） |
| `exp` | 开启 Pass + experimental 规则（探索性，不属于默认策略） |
| `manual_default` | 每个站点显式写成该 DMA 路径的默认值（load 0、UB→GM store 4） |
| `manual_auto` | 每个站点显式写成 `on` 组最终选择的 mode |
| `manual_lv` | 所有 load 显式写 1（`NORMAL_LAST_VICTIM`），store 保持默认 |
| `manual_bypass` | 所有 load 显式写 4（`NOTALLOC_KEEP`），store 保持默认 |

配置完全相同的组只编译一次，并在 `aliases` 中记录别名（例如没有自动改写的用例里
`manual_auto` 就是 `manual_default`）。

## 4. 计时方法

- 冷 L2：每个样本内对所有组随机顺序各测一次；`do_bench` 在每次重复前用 256 MiB
  缓冲冲刷 L2；每组 11 个样本，每个样本 `_n_warmup=5`、`_n_repeat=10`，取样本内中位数。
- 热 L2：先用默认 mode 的 reader kernel 把同一批输入读进 L2，再测目标 kernel，
  报告 `time(preload + kernel) - time(preload)`。这是**近似**的热缓存估计：
  无法验证输入确实驻留在 L2 中，也不能排除前序 kernel 的影响。
- 后端：优先 `msprof`，取不到 kernel 时间时回退到 NPU event。
- 只对 Pass 实际改变了 DMA 操作数的用例做热 L2 测量。

## 5. 运行

```bash
cd <repo>
CANN_SET_ENV=/data/shared/cann/cann93/ascend-toolkit/set_env.sh \
PYTHON=$HOME/venvs/tilelang-asc/bin/python \
bash examples/ascend/auto_l2_cache/ops/run_all.sh
```

单独运行某一阶段或某个用例：

```bash
python examples/ascend/auto_l2_cache/ops/analyze.py --only add_rmsnorm_4096x4096
python examples/ascend/auto_l2_cache/ops/bench.py --only add_rmsnorm_4096x4096 --samples 11
```

## 6. 产物

默认写到仓库根目录的 `auto_l2_cache_ops_out/`：

| 路径 | 内容 |
|---|---|
| `analysis/<case>.json` | 单个用例的完整访问模式分析与 Pass 判定 |
| `analysis.json` | 全部用例的分析汇总 |
| `ir/<case>/after_pass_on.ir` | Pass 结束时的语义 IR |
| `ir/<case>/lowered_{off,on,exp}.ir` | 降低后的 IR |
| `ir/<case>/source_{off,on,exp}.asc` | 生成的 AscendC 源码 |
| `bench/<case>.json` | 对比组、编译耗时、正确性、每轮原始耗时、冷/热统计 |
| `bench.json` | 全部用例的性能汇总 |

实验报告见 [`REPORT.md`](REPORT.md)。
