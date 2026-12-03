# L2 Cache 自动调优：项目知识索引

本目录是 AutoL2Cache 专题的长期知识库。最后一次更新：2026-12-03。

## 当前状态（一句话）

`AutoL2Cache` pass 已在 tilelang-asc 中实现并接入编译流水线，默认关闭，只支持 dav-3510；编写本文档的会话只阅读了代码，**没有编译，也没有运行测试**。

## 文档索引

| 文档 | 内容 | 什么时候读 |
|---|---|---|
| [architecture.md](architecture.md) | `l2_cache_ctrl` 的传递链路、pass 的位置、分析器的结构 | 需要理解链路或改 pass 位置时 |
| [implementation.md](implementation.md) | 文件、类、函数、配置项、测试 | 需要改代码时 |
| [decisions.md](decisions.md) | 技术决策及原因，包括被否决的方案 | 想改设计，或想重新提出旧方案时 |
| [experiments.md](experiments.md) | 已有的实测数据、尚未测过的问题、验证计划 | 需要判断某条结论能否直接使用时 |
| [progress.md](progress.md) | 当前进度、可优化点、下一阶段计划 | 每次开始工作时 |
| [服务器实验手册](../../examples/ascend/l2_cache_pass_exp/EXPERIMENT.md) | 在 Ascend 950 上验证 pass 全部功能的步骤、脚本和判据 | 要在服务器上跑实验时 |

## 结论可信度标注

| 标注 | 含义 |
|---|---|
| 【源码确认】 | 在本仓库源码中直接读到的内容，给出文件和行号 |
| 【实验验证】 | 在目标环境实际编译或运行得到的结论 |
| 【源码推断】 | 由源码结构合理推断，没有直接文本证明 |
| 【未验证】 | 目前没有证据，需要进一步调查 |

## 最容易踩的三个坑

1. **`l2_cache_ctrl` 只在 tilelang-asc 中有完整实现。** 另一个仓库 tilelang-mlir-ascend（npuir 后端）没有这条链路，不能把这里的整数编码搬到那边使用。详见 `decisions.md` 的 D9。
2. **默认关闭。** 需要 `tl.enable_auto_l2_cache=True` 才会运行，且只有 dav-3510 有硬件参数表。
3. **只有一种情况会改变生成的代码。** 能证明只读一次、且总量达到阈值的 GM 加载会使用 `NOTALLOC_KEEP`。其余情况只记录结论，不改动。

## 相关文档

- `docs/l2_cache_ctrl_full_chain.md`：`l2_cache_ctrl` 从 Python 到硬件的完整链路考证。
- `examples/ascend/README_l2_cache_full_chain.md`：全链路实验说明和实测数据。
- `docs/flashmla_l2_cache_analysis.md`：FlashMLA 算子中的 L2 缓存分析。
- `docs/developer_guide/tir_pass_guide.md`：TIR pass 编写指南。
