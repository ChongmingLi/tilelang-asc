# 实现与源码位置

行号以 2026-12-03 的 tilelang-asc 工作区为准。这些文件当时都还没有提交。

## 1. 文件清单

| 文件 | 内容 |
|---|---|
| `src/ascend/transform/auto_l2_cache_pass.cc` | pass 的入口和改写器 |
| `src/ascend/transform/l2_cache_access_analysis.h` / `.cc` | 访存分析 |
| `src/ascend/transform/l2_cache_policy.h` / `.cc` | 硬件参数表和策略 |
| `src/ascend/op/copy.h`、`copy.cc` | 新增两个标注键常量，解码时读取 `l2_cache_ctrl_auto` |
| `tilelang/ascend/pipeline.py` | `allow_auto_l2_cache` 和流水线中的调用 |
| `tilelang/ascend/transform/__init__.py` | Python 包装 `AutoL2Cache(arch)` |
| `tilelang/transform/pass_config.py` | 四个配置项 |
| `testing/ascend/transform/test_ascend_auto_l2_cache.py` | 测试 |

## 2. 策略：l2_cache_policy.h / .cc

### 2.1 访问类别 `L2AccessClass`

| 类别 | 含义 | 是否改变生成的代码 |
|---|---|---|
| `kExplicit` | 带有用户的 `l2_cache_ctrl` | 否，不改写 |
| `kUnknown` | 下标、总量或复用情况无法分析 | 否 |
| `kStreaming` | 每次启动中每个字节只传输一次 | 读取且总量达到阈值时使用 `NOTALLOC_KEEP` |
| `kSharedAcrossBlocks` | 不同的 block 可能传输相同的字节 | 否；实验模式下读取使用 `NORMAL_LAST_VICTIM` |
| `kReusePossible` | 同一个 block 可能两次传输相同的字节 | 否 |
| `kWriteOnce` | 写操作，且没有其他访问触及同一存储 | 否 |
| `kWriteThenRead` | 写操作，且有其他访问触及同一存储 | 否；实验模式下写入使用 `NORMAL_LAST_VICTIM` |

### 2.2 主要函数

| 位置 | 作用 |
|---|---|
| `l2_cache_policy.cc:24` `MakeDav3510Profile` | 构造 dav-3510 的硬件参数表 |
| `l2_cache_policy.cc:64` `L2PathDefault` | 各 DMA 路径的默认模式，与 Lower 的行为一致 |
| `l2_cache_policy.cc:79` `DecideL2CachePolicy` | 对单个站点做决定 |

`DecideL2CachePolicy` 最后还有两步检查：模式必须在路径的合法集合内，否则触发断言；如果模式与路径默认值相同，就不记录。

### 2.3 dav-3510 参数表

| 字段 | 值 | 依据 |
|---|---|---|
| `l2_capacity_bytes` | 128 MiB | 实测有效容量在 64 到 128 MiB 之间，取上界 |
| `min_bypass_bytes` | 32 MiB，即容量的四分之一 | 没有实测依据，是人为设定的阈值 |

## 3. 分析：l2_cache_access_analysis.h / .cc

### 3.1 数据结构

`GMAccessSite` 记录一个跨 GM 的拷贝：

| 字段 | 含义 |
|---|---|
| `call`、`buffer`、`storage` | 调用、GM 一侧的 buffer 及其底层存储 |
| `path`、`is_load`、`is_store` | DMA 路径和方向 |
| `explicit_ctrl`、`atomic` | 是否带有用户标注，是否处于原子写状态 |
| `region` | GM 一侧的区域，标量单元已代入 |
| `index_kind` | 下标是常量、可分析，还是无法解析 |
| `loop_vars`、`block_vars` 及对应的范围 | 站点所在的循环和 kernel 启动维度 |
| `bytes_per_exec`、`total_bytes` | 每次执行的字节数、每次启动的字节总量，都是下界，未知时为 -1 |
| `ctx` | 到达站点路径上的循环范围和条件约束 |
| `cls`、`note` | 分类结果和说明 |

`L2AccessAnalysis` 保存全部站点，以及被 DMA 之外的方式访问过的存储 `unmodeled_storages`。

### 3.2 主要函数

| 位置 | 作用 |
|---|---|
| `l2_cache_access_analysis.cc:39` `IsScalarBuffer` | 判断 buffer 是否是单个元素的标量单元 |
| `:61` `HasFloatNode` | 表达式是否含浮点节点。Z3 遇到浮点会中止进程，必须先排除 |
| `:73` `LowerBound` | 表达式的正整数下界，没有则为 -1 |
| `:121` `ProveRegionsDisjoint` | 证明两组区域实例互不重叠 |
| `:179` `ProveSelfDisjoint` | 证明同一站点在不同实例变量取值下互不重叠 |
| `:200` `ProveSitesDisjoint` | 证明两个站点在任何迭代组合下互不重叠 |
| `:217` `LoopCarriedStoreCollector` | 记录每个循环体内被写入的标量单元 |
| `:276` `GMAccessCollector` | 分析器主体 |
| `:712` `L2AccessAnalysis::Analyze` | 入口 |

### 3.3 标量下标的处理

区域下标如果读取了 `T.alloc_var` 分配的标量单元，分析器会沿着词法路径代入它最近的赋值。只有能说明该值在每次到达站点的迭代中都相同时才信任它；否则把下标标记为无法解析，站点保持默认值。

## 4. pass：auto_l2_cache_pass.cc

| 位置 | 作用 |
|---|---|
| `:44` `AutoL2CacheRewriter` | 用带新标注的调用替换原调用，其余部分原样返回 |
| `:93` `AutoL2Cache(const String &arch)` | 创建 pass |

pass 的执行顺序：读取配置，取得硬件参数表，运行分析器，对每个站点调用策略，最后改写调用。调用上已有 `l2_cache_ctrl_auto` 时跳过，因此重复运行结果不变。

## 5. 配置项

| 配置项 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `tl.enable_auto_l2_cache` | 布尔 | `False` | 是否运行 pass |
| `tl.auto_l2_cache_verbose` | 布尔 | `False` | 打印每个站点的结论，并写入原因标注 |
| `tl.auto_l2_cache_experimental` | 布尔 | `False` | 对实验类别也写入模式 |
| `tl.l2_cache_size_bytes` | 整数 | 128 MiB | L2 容量，阈值取其四分之一 |

流水线通过 `tilelang/ascend/pipeline.py` 中的 `allow_auto_l2_cache` 决定是否运行 pass，它读取的是 PassContext 配置中的 `PassConfigKey.TL_ENABLE_AUTO_L2_CACHE`。目标架构取自 `bisheng.get_target_npu_arch(target)`。

## 6. 测试

`testing/ascend/transform/test_ascend_auto_l2_cache.py` 共有 13 个测试函数，覆盖：

- Lower 只在没有用户标注时读取自动标注，用户的非整数标注保持默认值；
- 只读一次的加载得到 `NOTALLOC_KEEP`，并出现在 builtin 参数中；
- 总量低于阈值时保持默认；
- 标量下标被代入，以及循环携带的标量不被信任；
- 用户标注优先；
- 复用或无法证明的加载保持默认，包括读取两次的情况；
- 实验模式和 verbose 模式的行为；
- 写操作和非 GM 拷贝保持默认；
- 默认关闭、架构不匹配时不运行；
- 重复运行结果不变。

编写本文档的会话没有运行这些测试。
