# L2 Cache Hint 全链路实验

验证 `T.copy(l2_cache_ctrl=...)` 的取值从 Python 到硬件是否原样传递，并在设备上确认硬件行为。

- 脚本：[`example_l2_cache_full_chain.py`](./example_l2_cache_full_chain.py)
- 证据与分析：[`docs/l2_cache_ctrl_full_chain.md`](../../docs/l2_cache_ctrl_full_chain.md)
- 环境：Ascend 950（dav-3510）+ 源码构建的 tilelang ascend 后端

## 1. 被测算子

单次 launch 只让一条 DMA 携带策略，另一次 `T.copy` 不带策略作默认值对照。

| 路径 | 探针 | 被测指令 |
|---|---|---|
| `gm2ub` | `T.copy(KV, ub, l2_cache_ctrl=ctrl)` + `T.copy(ub, OUT)` | `asc_copy_gm2ub_align` |
| `ub2gm` | `T.copy(KV, ub)` + `T.copy(ub, OUT, l2_cache_ctrl=ctrl)` | `asc_copy_ub2gm_align` |
| `gm2l1` | `T.copy(A, a_l1, l2_cache_ctrl=ctrl)` + GEMM 64³ | `asc_copy_gm2l1_nd2nz` |
| `l0c2gm` | GEMM 64³ + `T.copy(c_l0c, C, l2_cache_ctrl=ctrl)` | `asc_copy_l0c2gm` |

UB 探针 64×512 bf16（64KB）；GEMM 探针 64×64×64（L0C 16KB，保证一次搬运）。L1/L0C 必须经 GEMM 才能闭环，否则数据无消费者。

性能探针：`_reuse_probe`（32 block × 4 遍读同一工作集，逻辑放大 128 倍）、`_stream_probe`（每 block 读独立切片，字节数固定）。

## 2. 枚举值

dav-3510 权威枚举（`c_api/defs/enum.h`，有定义的只有 11 个）：

| 值 | LD（GM→UB / GM→L1） | ST（UB→GM / L0C→GM） |
|---|---|---|
| 0 | NORMAL_FIRST_VICTIM | NORMAL_FIRST_VICTIM |
| 1 | NORMAL_LAST_VICTIM | NORMAL_LAST_VICTIM |
| 2 | NORMAL_PERSISTENT | NORMAL_PERSISTENT |
| 4 | NOTALLOC_KEEP | NOTALLOC_CLEAN |
| 5 | NOTALLOC_CLEAN | — |
| 6 | NOTALLOC_DROP | — |
| 12 | — | WT_SHARE_FIRST_VICTIM |

各路径合法子集：

| 路径 | 合法值 | 默认 |
|---|---|---|
| GM→UB | 0,1,2,4,5,6 | 0 |
| GM→L1 | 0,1,2,4 | 0 |
| UB→GM | 0,1,2,4,12 | 4（ST NOTALLOC_CLEAN） |
| L0C→GM | 0,1,2,4 | 0 |

tilelang 名字表是超集（LD/ST 各 0–16）：3、7、8–11（IDS_/WBH_）、13–15（EXCLUSIV_/WTS_）在 dav-3510 无定义，16 为 INVALID 哨兵。这些值能编过（`static_cast` 不校验），但无契约。

## 3. 实验分层

| 阶段 | 开关 | 检查内容 | 判据 |
|---|---|---|---|
| L0 环境 | `--stage env` | 后端、bisheng、msprof、NPU | `ascend_backend_compiled()` 为 True |
| L1 Python | `--stage python` | 名称/后缀/大小写归一化、int 直通、非法串抛错、annotations 优先级 | 17 个名字 × 拼写全部命中 |
| L2 TIR | `--stage tir` | `tl.tileop.ascend_copy` 上 annotation 为 int | 与输入一致；`None` 时无注解 |
| L3 Lower | `--stage lower` | 内建参数位（8/5/4/7）与默认值 | `gm2ub=0`、`gm2l1=0`、`ub2gm=4`、`l0c2gm=0` |
| L4 Codegen | `--stage codegen` | AscendC `static_cast<asc_*_l2_cache_mode>(N)`；PTO 立即数/`ctrl=(N,…)`/助记符 | 与输入一致；16 记 `SCOPED`/`EXPECTED-REJECT` |
| L5 设备 | `--stage device --run-device` | 合法子集逐个跑数据正确性 | 搬运逐元素相等；GEMM 对 `A@Bᵀ` |
| L6 硬件 | `--stage perf --bench` | reuse / stream 计时差分 | `normal_*` 在工作集 < L2 时显著快于 `notalloc_*` |

## 4. 运行

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_NPU_ARCH=dav-3510

# L0–L4（无需 NPU）
python examples/ascend/example_l2_cache_full_chain.py

# 全量 + 设备 + 性能
python examples/ascend/example_l2_cache_full_chain.py --stage all --run-device --bench

# 单路径 / 只跑合法值 / 扫 L2 容量
python examples/ascend/example_l2_cache_full_chain.py --paths gm2l1 --sweep legal
python examples/ascend/example_l2_cache_full_chain.py --stage perf --bench --reuse-sizes 4,8,16,32,64,128,192
```

产出：`--out-dir`（默认 `l2_cache_full_chain_out/`）下 `report.json` 与逐值源码 `ascendc_*.cce` / `pto_*.pto`；任一失败退出码 1。

## 5. 结果文件与查看方法

所有结果在 `--out-dir`（默认 `l2_cache_full_chain_out/`）下：

| 文件 | 内容 | 对应阶段 |
|---|---|---|
| `report.json` | 全部检查行：`stage / subject / expected / actual / status / note` | L0–L6 |
| `ascendc_<path>_<ctrl>.cce` | 每个（路径, 取值）的 AscendC 源码 | L4a |
| `pto_<path>_<ctrl>.pto` | 同上，PTO 源码 | L4b |
| `ascendc_<path>_default.cce` | **不带 annotation** 的构建，路径默认值直接体现在 `static_cast` 里 | L4a |
| `lowered_<path>_default.ir` | 同一默认构建 lower 后的 TileLangIR，默认值在 builtin 实参上可见 | L3 |
| `pto_<path>_default.pto` | 默认构建的 PTO 源码（助记符/整数） | L4b |

注意：`ascendc_<path>_<ctrl>.cce` 文件名中的 `<ctrl>` 是显式传入的值，**不是**默认值；要看默认值只能看 `ascendc_<path>_default.cce`（L4）或 `lowered_<path>_default.ir`（L3）。

`status` 取值：`OK`、`SKIP`（环境缺失）、`EXPECTED-REJECT`、`SCOPED`（未定义值/哨兵，不算失败），其余视为失败并导致退出码 1。

各阶段看哪里：

- **L0–L2、L5**：只有 `report.json`，没有额外产物。
- **L3**：`lowered_<path>_default.ir` 里 grep `ascend_copy_*` 的实参，与 `report.json` 的 `ub2gm/default` 行交叉验证。
- **L4**：先看 `.cce` / `.pto` 文件里的策略实参（`static_cast`、`ctrl=(N,…)`、助记符），再看 `report.json` 的 `actual` 是否与 `expected` 一致；`*_default.*` 是默认值的独立证据。
- **L6**：终端打印 A/B 两张表（只有 µs）；`GB/s` 只在 `report.json` 的 `actual` 字段（`"232.7us 2308GB/s"`），`subject` 为 `reuse/<MiB>MiB/<policy>` 或 `stream/<MiB>MiB/<policy>`。

```bash
# 每阶段通过数量 + 失败明细
python - <<'PY'
import json, collections
rows = json.load(open("l2_cache_full_chain_out/report.json"))
for (stage, status), n in sorted(collections.Counter((r["stage"], r["status"]) for r in rows).items()):
    print(f"{stage:<4} {status:<16} {n}")
bad = [r for r in rows if r["status"] not in ("OK", "SKIP", "EXPECTED-REJECT", "SCOPED")]
print("failures:", len(bad)); [print(r) for r in bad]
PY

# L4 某一阶段的具体取值
jq -r '.[] | select(.stage=="L4a") | "\(.subject)  expected=\(.expected)  status=\(.status)"' l2_cache_full_chain_out/report.json
# L6 某工作集的计时
jq -r '.[] | select(.stage=="L6" and (.subject|startswith("reuse/64MiB"))) | "\(.subject)  \(.actual)"' l2_cache_full_chain_out/report.json
```

设备与工具链版本记录在 `report.json` 的 L0 行，归档时连同 `report.json` 一起保存。

## 6. 实验结果（Ascend 950 DP，dav-3510）

复现命令：

```bash
python examples/ascend/example_l2_cache_full_chain.py --stage perf --bench \
  --reuse-sizes 4,8,16,32,64,128,192 --stream-sizes 256,512 \
  --bench-blocks 32 --bench-passes 4 \
  --bench-policies normal_fv,normal_lv,normal_pers,notalloc_keep,notalloc_clean
```

测量条件：32 block × 4 pass、bf16、32KB tile、msprof、warmup 5 / repeat 10、每轮 256MB 刷 L2。表内格式为 `µs / GB/s`，GB/s 按**逻辑搬运量**换算。

### 6.1 L0–L5 链路验证

这一段没有独立产物，判读全部来自 `report.json`（§5 的汇总命令会按 `L0 x ok / y bad` 打印）。归档时把 summary 输出贴在此处即可：

| 阶段 | 覆盖内容 | 判据 |
|---|---|---|
| L0 | 后端 / bisheng / msprof / NPU | `ascend_backend_compiled()` 为 True |
| L1 | 名称、后缀、大小写、int 直通、非法串、annotations 优先级 | 全部命中 |
| L2 | tile op 上 annotation 的数值与类型 | 与输入一致 |
| L3 | 内建参数位与四条路径默认值 | `0 / 0 / 4 / 0` |
| L4a/L4b | AscendC 与 PTO 两条后端的编码 | 与输入一致，16 记 `SCOPED`/`EXPECTED-REJECT` |
| L5 | 合法子集逐值真跑 | 数据一致 |

若 L4 出现 `MISMATCH`，直接打开对应的 `ascendc_<path>_<ctrl>.cce` / `pto_<path>_<ctrl>.pto` 对照实参，不必重跑。

### 6.2 A. reuse（32 block × 4 pass 反复读同一工作集）

| 工作集 | normal_fv | normal_lv | normal_pers | notalloc_keep | notalloc_clean | normal 快多少 |
|---|---|---|---|---|---|---|
| 4 MiB | 232.7 / 2308 | 232.6 / 2308 | 232.4 / 2310 | 385.6 / 1392 | 378.6 / 1418 | 1.66× |
| 8 MiB | 463.8 / 2315 | 464.5 / 2312 | 463.9 / 2314 | 764.3 / 1405 | 757.8 / 1417 | 1.65× |
| 16 MiB | 926.4 / 2318 | 925.4 / 2321 | 926.4 / 2318 | 1544.0 / 1391 | 1526.3 / 1407 | 1.67× |
| 32 MiB | 1849.1 / 2323 | 1848.1 / 2324 | 1848.2 / 2324 | 3106.2 / 1383 | 3088.2 / 1391 | 1.68× |
| 64 MiB | 3693.9 / 2325 | 3694.8 / 2325 | 3693.9 / 2325 | 6227.8 / 1379 | 6187.5 / 1388 | 1.69× |
| 128 MiB | 10148.6 / 1693 | 10080.0 / 1704 | 9709.1 / 1769 | 12656.3 / 1357 | 12674.0 / 1356 | 1.25× |
| 192 MiB | 15281.3 / 1686 | 15329.0 / 1681 | 15259.5 / 1689 | 19236.1 / 1340 | 19666.6 / 1310 | 1.26× |

结论：

- **4–64 MiB**：`normal_*` 稳定在 2.31–2.33 TB/s，`notalloc_*` 稳定在 1.38–1.42 TB/s，前者快 **1.65–1.69×**。差异只能来自 L2 策略，说明 hint 在硬件上确实生效。
- **拐点在 64–128 MiB 之间**：`normal_fv` 从 2325 GB/s 跌到 1693 GB/s（-27%），倍率降到 1.25×；到 192 MiB 仍维持 1.26×。可判定 950DP 的**有效 L2 容量介于 64–128 MiB**，超出后 `normal_*` 仅剩部分命中收益。
- **0/1/2 在 ≤64 MiB 内差异 <0.3%**：单 kernel 内反复访问不区分替换优先级。128/192 MiB 时 `normal_pers` 比 `normal_fv` 快约 4%/0.1%，属噪声量级——PERS 的驻留收益应体现在**跨 kernel 保留**，而不是单 kernel 内。
- **`notalloc_keep` ≈ `notalloc_clean`（±1%）**：两者都完全绕过 L2；本探针只读不写，无法区分它们对“已有行”的处理差异，需另设写后读探针才能区分。
- 旁证带宽：L2 ≈ 2.3 TB/s，DRAM ≈ 1.34–1.42 TB/s（reuse 中 32 block 共享同一区域，略高于 stream 的 1.2 TB/s）。

### 6.3 B. stream（每个 block 读自己的不重叠切片）

| 工作集 | normal_fv | normal_lv | normal_pers | notalloc_keep | notalloc_clean |
|---|---|---|---|---|---|
| 256 MiB | 223.8 / 1199 | 224.1 / 1198 | 226.7 / 1184 | 219.9 / 1221 | 219.9 / 1221 |
| 512 MiB | 446.8 / 1202 | 442.3 / 1214 | 440.1 / 1220 | 433.7 / 1238 | 433.3 / 1239 |

结论：

- 所有策略落在 1.18–1.24 TB/s，最大差异仅 **3%**：字节数相同，差异即 L2 分配/管理开销。
- `notalloc_*` 最快（比 `normal_fv` 快 1.7–3%），`normal_pers` 最慢（比 `normal_fv` 慢 1.3%）——一次性数据分配 L2 是净开销，驻留标记还额外增加管理成本。
- 单次收益虽小，但流式场景下每个 kernel 都会付出这笔开销，叠加后与 asc-devkit 最佳实践 README（`examples/02_simd_c_api/02_features/00_data_movement/00_set_l2_cache_mode/README.md`，双缓冲 Add 的 MTE2 耗时 233.869μs、其中 97.8% 为 L2 写入开销）的结论方向一致；该数据同样转述在 [l2_cache_ctrl_full_chain.md](../../docs/l2_cache_ctrl_full_chain.md) §9。

### 6.4 综合

1. `l2_cache_ctrl` 全链路可用：同一 kernel 只改该字段即产生 1.7× 时间差。
2. 选型建议：复用且工作集 < L2 → `0/1`（`2` 无额外单 kernel 收益）；跨 kernel 复用 → `2`；流式/一次性 → `4/5`；普通写回保持默认 `4`。
3. 大工作集（>L2）下提示收益衰减到 ~25%，不要指望它替代 tiling。

## 7. 注意

- `--include-illegal` 会压未定义值，可能挂死设备，需外层 `timeout`。
- 本机有效 L2 < 128 MiB，`--flush-mb` 默认 256 足够；换更大 L2 的机器需调大，否则出现假命中。
- `normal_pers` 的行能抵抗普通刷缓存，其结果视为跨 launch 命中的上界。
- README 快速开始把 `NOTALLOC_PW`(5) 用在 UB→GM，但 ST 无 5：以 L5 实测结果为准。
