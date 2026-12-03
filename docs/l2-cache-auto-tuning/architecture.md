# 架构与技术链路

## 1. `l2_cache_ctrl` 的传递链路

以下内容来自 `docs/l2_cache_ctrl_full_chain.md` 的考证。

```text
T.copy(..., l2_cache_ctrl=...)                  Python 关键字
  │ copy_op.py 归一化为整数
  ▼
tl.tileop.ascend_copy 调用上的 annotations["l2_cache_ctrl"]   （IntImm）
  │
  ▼ DecodeAscendCopyAnnotations()              src/ascend/op/copy.cc
  │ 只接受 IntImm，非整数静默丢弃
  ▼
AscendCopyNode::l2_cache_ctrl，按 DMA 路径取默认值
  │ L2CacheCtrlOr(默认值)                       src/ascend/op/copy.h
  ▼
LowerDMACopy 把整数写入 builtin 调用的固定参数位   src/ascend/op/copy.cc
  │   GM→UB   arg[8]   默认 0
  │   UB→GM   arg[5]   默认 4
  │   GM→L1   arg[4]   默认 0
  │   L0C→GM  arg[7]   默认 0
  ▼
codegen：static_cast<asc_load_l2_cache_mode>(N)   src/ascend/codegen/codegen_ascend.cc
        或 PTO 路线                              src/ascend/codegen/codegen_pto.cc
  ▼
DMA 指令中的控制字段
```

AutoL2Cache pass 接在第一条箭头之后：它直接在调用上写标注，后面各层不需要为它修改读取逻辑，唯一的变化是解码时多读一个键（见第 3 节）。

## 2. pass 在流水线中的位置【源码确认】

`tilelang/ascend/pipeline.py` 的 `AscendPassPipelineBody` 中，顺序为：

```text
InsertNd2Nz
VFChecker
AscendInsertOOBPadding
if allow_auto_l2_cache(pass_ctx):
    AutoL2Cache(bisheng.get_target_npu_arch(target))
if auto_schedule_enabled:
    NormalizeControlFlowForSchedule
    ...
```

约在第 124 到 132 行。放在这里的原因：

- `AscendInsertOOBPadding` 已经把越界的拷贝区域裁剪完，区域是最终值；
- 自动调度还没有把拷贝降级成 DMA 内建调用，拷贝仍是 `tl.tileop.ascend_copy`；
- 自动调度和手动调度两条路径都会经过这里。

## 3. 两个标注键【源码确认】

| 键 | 谁写入 | 谁读取 |
|---|---|---|
| `l2_cache_ctrl` | 用户，通过 `T.copy(..., l2_cache_ctrl=...)` | 解码时优先读取 |
| `l2_cache_ctrl_auto` | AutoL2Cache pass | 只在调用没有 `l2_cache_ctrl` 时读取 |
| `l2_cache_policy_reason` | AutoL2Cache pass，仅在 verbose 模式 | 仅供人阅读 |

常量定义在 `src/ascend/op/copy.h`（`kL2CacheCtrlAnnotation`、`kL2CacheCtrlAutoAnnotation`），解码逻辑在 `copy.cc` 的 `DecodeAscendCopyAnnotations`。

用户的标注如果存在但不是整数，保持路径默认值，不会退回到自动选择的结果。

## 4. 分析器的结构【源码确认】

分析器在 `src/ascend/transform/l2_cache_access_analysis.cc` 中，入口是 `L2AccessAnalysis::Analyze`。

```text
L2AccessAnalysis::Analyze(func)
  │
  ├─ LoopCarriedStoreCollector     记录每个循环体内被写入的标量单元
  │
  └─ GMAccessCollector             继承 ConstrVisitor，遍历函数体
       ├─ VisitCopyCall            收集每个跨 GM 的拷贝，记录区域和循环上下文
       ├─ Resolve / ScalarResolver 把标量单元的当前值代入区域下标
       ├─ ComputeFootprints        计算每个站点的字节总量下界
       └─ Classify                 判断复用情况
```

## 5. 判定流程【源码确认】

`Classify` 对每个站点按下面的顺序判断：

| 步骤 | 条件 | 结果 |
|---|---|---|
| 1 | 调用带有用户的 `l2_cache_ctrl` | `kExplicit`，不改写 |
| 2 | 位于 while 循环内，或下标依赖无法解析的状态 | `kUnknown` |
| 3 | 无法证明同一站点的两次执行访问的区域互不重叠 | 按是否跨 block 分为 `kReusePossible` 或 `kSharedAcrossBlocks` |
| 4 | 是写操作 | 按是否有其他访问分为 `kWriteOnce` 或 `kWriteThenRead` |
| 5 | 同一存储上有 DMA 之外的访问 | 保持 `kUnknown` |
| 6 | 与同一存储上的其他站点无法证明互不重叠 | `kReusePossible` |
| 7 | 以上都不成立 | `kStreaming` |

"证明"由 `ProveRegionsDisjoint` 完成：把两组区域和循环约束放进同一个 `arith::Analyzer`，先化简，再交给 Z3。只有证明成功才算数。

## 6. L2 模式编码【源码确认】

数值来自 dav-3510 的 c_api 枚举，定义在 asc-devkit 的 `include/c_api/defs/enum.h`。

| 值 | 读（GM→UB、GM→L1） | 写（UB→GM、L0C→GM） |
|---|---|---|
| 0 | NORMAL_FIRST_VICTIM | NORMAL_FIRST_VICTIM |
| 1 | NORMAL_LAST_VICTIM | NORMAL_LAST_VICTIM |
| 2 | NORMAL_PERSISTENT | NORMAL_PERSISTENT |
| 4 | NOTALLOC_KEEP | NOTALLOC_CLEAN |
| 5 | NOTALLOC_CLEAN | 无 |
| 6 | NOTALLOC_DROP | 无 |
| 12 | 无 | WT_SHARE_FIRST_VICTIM |

各路径的合法值：

| 路径 | 合法值 | Lower 的默认值 |
|---|---|---|
| GM→UB | 0、1、2、4、5、6 | 0 |
| GM→L1 | 0、1、2、4 | 0 |
| UB→GM | 0、1、2、4、12 | 4 |
| L0C→GM | 0、1、2、4 | 0 |
