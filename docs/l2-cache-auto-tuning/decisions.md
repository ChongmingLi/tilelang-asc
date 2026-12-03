# 技术决策与原因

## D1. 分析放在 TIR 层，不放在编译后的 IR 上

**决策**：在 `tl.tileop.ascend_copy` 调用仍然保留循环结构和访问区域时做分析。

**原因**：跨 block 的复用只有在 TIR 层才看得见。例如单 K 块的 GEMM，A 的某个分块会被同一行的多个 block 读取。在编译后的 IR 中，kernel 的启动维度已经变成读取块下标的指令，这个拷贝看起来既不在循环里，函数里又只有一个访问点，会被误判为"只访问一次"。

**依据来源**：这个错误在另一个仓库 tilelang-mlir-ascend 的 MLIR 版本中实际发生过，见 D9。

## D2. 分析、策略、pass 分成三个文件

**决策**：`l2_cache_access_analysis.*` 负责分析，`l2_cache_policy.*` 负责决策，`auto_l2_cache_pass.cc` 负责编排。

**原因**：策略是纯函数，不接触 IR，可以单独测试，也可以直接用仓库里的探针程序标定参数。

## D3. 只有被证明的情况才改变生成的代码

**决策**：所有判定都以证明为准，证明失败就归入"未证明"的类别，保持路径默认值。默认情况下只有 `kStreaming` 的读取会写入模式。

**原因**：两种错误的代价不对称。把可复用的数据标成"不分配 L2"会失去 L2 命中收益，实测约慢 1.65 倍；漏掉一次流式优化的损失很小，实测差距只有 1.7% 到 3%。

## D4. 自动结果使用单独的标注键

**决策**：pass 写入 `l2_cache_ctrl_auto`，不写入 `l2_cache_ctrl`。

**原因**：用户的显式指定必须优先。如果 pass 直接写 `l2_cache_ctrl`，会覆盖用户的选择；使用单独的键后，解码时先看用户的键，没有时才看自动的键。另外，用户给出非法值时保持默认值，而不是改用自动结果。

## D5. 默认关闭，并按架构限制

**决策**：`tl.enable_auto_l2_cache` 默认为 `False`；只有 dav-3510 有硬件参数表，其他架构不改动 IR。

**原因**：pass 会改变生成的 DMA 指令。整数编码和实测数据目前只覆盖 dav-3510。

## D6. 写操作和其他实验类别默认只报告

**决策**：`kSharedAcrossBlocks`、`kReusePossible`、`kWriteOnce`、`kWriteThenRead` 默认不写入模式，只有打开 `tl.auto_l2_cache_experimental` 时才对其中两类写入 `NORMAL_LAST_VICTIM`。

**原因**：现有实测只覆盖读取。两种探针都是只读的，原文写明"本探针只读不写"，写操作没有对照数据。单个 kernel 内模式 0、1、2 的差异不到 0.3%，所以提升为 `NORMAL_LAST_VICTIM` 的收益目前没有依据。

**状态**：【未验证】实验模式的两个规则都没有性能数据。

## D7. 使用整数编码

**决策**：标注的值是整数。

**原因**：链路中 IR 及以下各层都使用整数。读和写的数值含义不同，4 在读时是 `NOTALLOC_KEEP`，在写时是 `NOTALLOC_CLEAN`，名称只存在于 Python 层。

## D8. 绕过阈值设为 L2 容量的四分之一

**决策**：`kStreaming` 的读取只有在字节总量下界达到 32 MiB 时才使用 `NOTALLOC_KEEP`。

**原因**：代码注释给出的理由是，总量的下界较小时，数据可能仍驻留在 L2 中（例如上一个 kernel 刚写入的结果），此时绕过 L2 反而变慢。

**状态**：【未验证】四分之一这个比例没有实测依据。流式实验只测了 256 MiB 和 512 MiB 两档，阈值附近的行为没有数据。见 `progress.md` 的可优化点。

## D9. 不在 tilelang-mlir-ascend（npuir 后端）中实现

**决策**：L2 Cache 自动调优只在 tilelang-asc 中实现。

**原因**：

- 两个仓库共用 TileLang 前端，但后端不同。tilelang-asc 生成 Ascend C 或 PTO 源码，由昇腾编译器编译；npuir 后端生成 hivm MLIR，由 `bishengir-compile` 编译，TileLang 不生成最终代码。
- Ascend C 的搬运函数把 L2 模式作为参数直接暴露，TileLang 填上数值即可。npuir 路线上没有找到对应的入口。
- dav-3510 的整数编码来自 Ascend C 的头文件，只适用于 Ascend C 路线。

**教训**：曾有一个版本把 pass 写到了 tilelang-mlir-ascend，并使用了这里的整数编码。那个版本写入的属性没有任何证据表明会被下游读取，写操作也缺少依据，最终全部撤回。`l2_cache_ctrl` 的实现在 tilelang-mlir-ascend 中没有任何命中。

## D10. 不需要修改 TVM 或 TIRX 的公共代码

**决策**：只使用 `Call` 上已有的 `annotations` 字段。

**原因**：标注随调用在 IR 中传递，是这条链路已有的持久编码方式。
