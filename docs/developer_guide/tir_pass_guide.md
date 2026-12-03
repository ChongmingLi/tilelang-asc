# TIR Pass 编写指南

本指南帮助第一次接触 TileLang 编译器的同事独立完成一个 TIR Pass：从理解 IR 与 Pass 框架，到设计、编码、接入流水线、测试、调试，再到提交前检查。文中出现的 API、文件路径和流程都以当前仓库源码为准，并给出出处，方便对照阅读。

## 导读

### 适用范围

- **仓库**：`tilelang-asc`。本仓库的 TIR 方言是 `tirx`（C++ 命名空间 `tvm::tirx`，Python 模块 `tvm.tirx`）。下文说 "TIR" 均指 `tirx`。
- **覆盖**：C++ Pass（主线）、Python Pass、FFI 注册、PassContext 配置、后端流水线接入、测试、调试、提交。
- **不覆盖**：新增目标后端（见 `tilelang/backend/README.md`）、代码生成（codegen）、tile op 自身的定义与下降实现。
- **不适用于** `tilelang-mlir-ascend` 仓库的 npuir 路线，那是基于 MLIR 的另一套 Pass 体系。

### 读者与前置条件

- 会写基础 TileLang kernel：`T.prim_func`、`T.Kernel`、`T.copy`、`T.Parallel`。
- 能阅读 C++，了解引用计数智能指针的概念。
- 本地或远端机器上已经能编译并运行本仓库。

### 怎么用这份指南

| 你的情况 | 读哪里 |
| --- | --- |
| 第一次写 Pass | 按第 1 → 2 → 3 → 4 章顺序读完并跟做一遍，最后完成 11.4 的练习 |
| 写过，忘了某个细节 | 第 6 章速查表 |
| Pass 结果不对或崩溃 | 第 8 章调试、第 9 章陷阱 |
| 准备提 PR | 第 7 章测试、第 10 章清单 |

### 术语表

| 术语 | 含义 |
| --- | --- |
| TIR / tirx | TileLang 的中间表示。C++ 命名空间 `tvm::tirx`，Python 模块 `tvm.tirx` |
| PrimFunc | 一个 kernel（或 host 函数）对应的 IR 函数：参数、函数体 `body`、`buffer_map`、属性 `attrs` |
| IRModule | 若干函数的集合（`functions`：全局变量 → 函数）。Pass 的输入输出单位 |
| Stmt / PrimExpr | 语句节点 / 表达式节点 |
| 句柄（handle） | `ObjectRef` 子类，如 `For`、`Buffer`、`Var`、`Stmt`，带引用计数 |
| 节点（node） | `*Node` 裸指针，如 `ForNode`。只在 visitor 回调、模式匹配、改写点局部使用 |
| Pass | 一次 `IRModule → IRModule` 的变换或检查 |
| 流水线（pipeline） | 某个后端按顺序执行的一串 Pass，位于 `tilelang/<backend>/pipeline.py` |
| PassContext | Pass 运行时的配置来源：`opt_level`、`config`、`disabled_pass`、`instruments` |
| tile op | 前端产生的语义级算子调用，如 `tl.tileop.ascend_copy`。在下降 Pass 中才变成硬件内建调用 |
| 注解（annotation） | 挂在 `Call`、`For`、`SBlock` 等节点上的 `Map<String, Any>`，是跨 Pass 传递提示信息的通道 |
| COW | 写时复制（copy-on-write）：修改不可变对象时先复制再改 |
| FFI | C++ 与 Python 之间的函数接口。C++ Pass 通过 `refl::GlobalDef().def("tl.transform.X", ...)` 暴露给 Python |
| span | IR 节点上的源码位置，用于报错定位和 `#line` 生成 |

## 1. 背景知识

写 Pass 之前要先建立四个模型：编译流程、IR 长什么样、对象怎么持有和修改、Pass 框架怎么工作。这一章的每个知识点后面都会用到。

### 1.1 一个 kernel 是怎么被编译的

```text
Python kernel（T.prim_func）
   │  解析
   ▼
IRModule { "main": PrimFunc }        前端 IR：语句 + tile op 调用
   │  tilelang.lower(func, target="ascend")
   ▼
BackendContext                       选定后端与执行方式（只解析一次）
   │
   ▼
PassPipeline.lower(mod, target)      tilelang/backend/pass_pipeline/pipeline.py
   │   依次执行 tilelang/ascend/pipeline.py 里写的 Pass
   │   每个 Pass：IRModule → IRModule
   ▼
host/device 拆分 → 代码生成（C、Ascend C、PTO …）
   │
   ▼
CompiledArtifact（device_mod、kernel_source …）
```

四个要点：

1. **入口是 `tilelang.lower(func, target)`**（`tilelang/engine/lower.py`）。它解析出唯一的后端上下文，再把模块交给该后端的流水线。返回的 `CompiledArtifact` 里，`device_mod` 是跑完整条流水线后的设备 IRModule，`kernel_source` 是生成的源码。
2. **流水线是后端私有的一个普通 Python 函数**。`PassPipeline(name, lower)` 只是对 `lower(mod, target) -> IRModule` 的薄封装。没有装饰器，也没有注册表，**Pass 的执行顺序就是函数体里的书写顺序**。
3. **后端通过 `register_backend(BackendModule(..., pipelines={...}))` 登记**（`tilelang/backend/module.py`）。现有后端：ascend、cuda、hip、metal、c、llvm、webgpu。
4. **通用 Pass 与后端专属 Pass 的落点不同**：

| | 通用（与后端无关） | 后端专属（以 ascend 为例） |
| --- | --- | --- |
| C++ 实现 | `src/transform/*.cc`、`src/transform/common/*.cc` | `src/ascend/transform/*.cc` |
| Python 包装 | `tilelang/transform/__init__.py` | `tilelang/ascend/transform/__init__.py` |
| 调用位置 | 各后端 `pipeline.py` 中显式调用 | `tilelang/ascend/pipeline.py` |

### 1.2 IR 长什么样

#### 语句节点

| 节点 | 主要字段 | 常见来源 |
| --- | --- | --- |
| `SeqStmt` | `seq` | 语句序列 |
| `Bind` | `var`、`value` | Python 中间变量（标量 let） |
| `AttrStmt` | `node`、`attr_key`、`value`、`body` | `T.Kernel` 产生 `thread_extent`；线程作用域；各类编译器提示 |
| `AssertStmt` | `condition`、`error_kind`、`message_parts` | 断言。没有 body，平铺在语句序列里 |
| `AllocBuffer` / `DeclBuffer` | `buffer`（`AllocBuffer` 另有 `annotations`） | 缓冲区分配、声明 |
| `BufferStore` | `buffer`、`value`、`indices`、`predicate` | `A[i, j] = v` |
| `Evaluate` | `value` | 作为语句执行的表达式。tile op 调用都包在这里 |
| `For` | `loop_var`、`min`、`extent`、`step`、`kind`、`body`、`annotations` | `T.serial`、`T.Parallel`、`T.unroll`、`T.Pipelined` |
| `While` | `condition`、`body` | while 循环 |
| `IfThenElse` | `condition`、`then_case`、`else_case` | kernel 里的 `if` 语句 |
| `SBlock` | `iter_vars`、`reads`、`writes`、`name_hint`、`alloc_buffers`、`match_buffers`、`annotations`、`init`、`body` | 命名块；kernel 根块名固定为 `"tilelang_root"` |
| `SBlockRealize` | `iter_values`、`predicate`、`block` | 块的实例化，总是包着一个 `SBlock` |

#### 表达式节点

| 节点 | 说明 |
| --- | --- |
| `Var` | 变量：循环变量、函数参数、缓冲区指针等 |
| `IntImm`、`FloatImm`、`StringImm` | 常量 |
| `Cast` | 类型转换 |
| `Add`、`Sub`、`Mul`、`Div`、`Mod`、`FloorDiv`、`FloorMod`、`Min`、`Max` | 算术 |
| `EQ`、`NE`、`LT`、`LE`、`GT`、`GE`、`And`、`Or`、`Not` | 比较与逻辑 |
| `Select` | 表达式级的条件选择 |
| `BufferLoad` | `buffer`、`indices`、`predicate` |
| `Call` | `dtype`、`op`、`args`、`annotations`。调用内建函数、tile op 或其它函数 |
| `Let` | 表达式级 let |
| `Ramp`、`Broadcast`、`Shuffle`、`Reduce` | 向量化与归约相关节点 |

#### TileLang 特有的三个形态

**第一，tile op 是带注解的 `Call`。** 在下降 Pass 之前，`T.copy(A, B)` 在 IR 里是这样（取自 `testing/ascend/_ir.py` 的构造方式）：

```text
Evaluate(
  Call("handle", tl.tileop.ascend_copy,
       [ Call(tl.region, [A[i0, i1], 1, e0, e1]),    // 源区域，掩码 1 = 读
         Call(tl.region, [B[0, 0],   2, e0, e1]) ],  // 目标区域，掩码 2 = 写
       annotations={...}))
```

掩码值定义在 `src/op/operator.h`：`kAccessRead = 1`、`kAccessWrite = 2`。用户通过 DSL 参数传入的提示（例如 `l2_cache_ctrl`、`transpose`）都在 `annotations` 里。

**第二，kernel 有固定的根结构。** `T.Kernel(N)` 变成 `AttrStmt(IterVar, "thread_extent", N, body)`；函数体是 `SBlockRealize([], True, SBlock("tilelang_root", alloc_buffers=[...], body))`。块名常量 `DeviceMainBlockName` 定义在 `src/transform/common/attr.h`。早期阶段缓冲区分配挂在 `SBlock.alloc_buffers` 上，到 `LowerOpaqueBlock` 才变成函数体里的 `AllocBuffer` 语句。

**第三，标量变量有两种形态。** 一种是 `Bind` 语句（来自 Python 中间变量），`Simplify` 默认会把它们内联成表达式。另一种是 `T.alloc_var`，它是 scope 为 `local.var` 的单元素 buffer，读写表现为 `BufferStore` 和 `BufferLoad`。写依赖标量值的分析时两种都要处理。

#### 一条铁律：先看 IR，再写分析

同一个 kernel 在流水线不同阶段的 IR 形态差别很大：tile op 是否已下降、缓冲区是否已展平、标量是否已内联。**动手前先用 8.1 或 8.2 的方法打印出插入点前后的 IR**，按实际形态写代码，不要凭想象。

### 1.3 对象模型：句柄、节点、写时复制

#### 句柄与节点

IR 对象有两种访问方式，用途严格区分：

```cpp
// visitor 回调里拿到的是裸节点指针
Stmt VisitStmt_(const ForNode* op) final {
  For loop = GetRef<For>(op);                   // 需要保存或传给别的函数：转成句柄
  Optional<For> candidate = FindPipelineLoop(loop->body);
  if (candidate.defined() && candidate.value().same_as(loop)) {
    ...
  }
  return StmtMutator::VisitStmt_(op);
}
```

（示例取自 `docs/developer_guide/cpp_style.md`。）规则如下：

| 场景 | 做法 |
| --- | --- |
| 函数参数、返回值、类成员、容器键 | 用句柄：`For`、`Buffer`、`Var`、`Stmt`、`PrimExpr` |
| 可空值 | `Optional<T>`；用 `.defined()` 判断，`.value()` 取值 |
| 模式匹配 | `if (const auto* call = expr.as<CallNode>())` |
| 类型转换 | `Downcast<IterVar>(op->node)`；`GetRef<T>(node_ptr)` |
| 身份比较 | `a.same_as(b)`；不要写 `a.get() == b.get()` |
| 结构比较 | `StructuralEqual`、`ExprDeepEqual` |
| 以 IR 对象为键的哈希容器 | `std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>` |
| 读字段 | 句柄 `loop->body`，节点 `op->body`，写法相同 |

#### 不可变与写时复制

IR 节点创建后不可变，"修改"就是新建一个节点。Pass 框架和下游 Pass 都依赖这一点：如果输入没有被改动，应该原样返回同一个对象，这样写时复制（COW）才能让后续所有节点共享、零拷贝。

```cpp
// 改写 PrimFunc 的函数体（取自 src/ascend/transform/merge_ub_allocations.cc）
PrimFuncNode *writer = func.CopyOnWrite();      // 引用计数为 1 时原地改，否则先复制
writer->body = tl::MergeUBAllocations(std::move(writer->body), ...);
```

`Map`、`Array` 也是带 COW 的句柄。改注解的正确姿势是先拷贝、再 `Set`、最后重建节点（取自 `src/cuda/transform/annotate_device_bound_tma_copies.cc`）：

```cpp
Map<String, ObjectRef> annotations = call->annotations;   // 拷贝后 Set 不影响原对象
annotations.Set(attr::kTmaDescriptorBaseIsDeviceBound, IntImm(DataType::Int(32), 1));
return Call(call->dtype, call->op, call->args, annotations, call->span);
```

#### span

节点带有 `span`（源码位置）。`StmtMutator` 的 COW 会保留它，只有手工重建节点时才可能丢失，所以重建时要把原 span 传回去（上面的 `call->span`）。Python 侧对应 `func.with_body(new_body, span=func.span)` 和 `stamp_stmt_spans(new_stmt, get_stmt_span(old_stmt))`。`testing/python/transform/test_tilelang_transform_span_preservation.py` 会在整条流水线上监控 span 覆盖率。

### 1.4 Pass 框架

#### 三种 Pass

| 类型 | 创建方式 | 函数签名 | 适用场景 |
| --- | --- | --- | --- |
| PrimFunc Pass | `tirx::transform::CreatePrimFuncPass` | `PrimFunc(PrimFunc, IRModule, PassContext)` | 绝大多数情况：逐函数分析、改写 |
| Module Pass | `tvm::transform::CreateModulePass` | `IRModule(IRModule, PassContext)` | 跨函数：增删函数、全局分析、host/device 拆分 |
| Sequential | `Sequential({pass1, pass2}, "name")` | 无 | 把多个 Pass 打包成一个 |

两种 Pass 的创建函数参数相同：`(pass_func, opt_level, name, required, traceable=false)`。

#### PrimFunc Pass 的执行方式

框架（`3rdparty/tvm/src/tirx/ir/transform.cc` 的 `PrimFuncPassNode::operator()`）先对模块做 COW，再对其中每个 `tirx::PrimFunc` 调用一次 pass 函数，其它函数原样保留。因此 **pass 函数只应返回新的 PrimFunc，不要在函数体里改写传进来的 `mod`**。

#### 什么时候会被执行

`PassContext::PassEnabled` 的判定顺序：

1. Pass 名在 `disabled_pass` 里：跳过。
2. Pass 名在 `required_pass` 里：执行。
3. 否则 `PassContext.opt_level >= Pass.opt_level` 才执行。

仓库约定：流水线里的 Pass 一律用 `opt_level=0`（`PassContext` 默认 `opt_level` 为 2），保证无条件执行。**行为开关用 `PassContext` 的 `config`，不要用 `opt_level`。**

#### 命名约定

下面几处名字必须互相对应：

| 位置 | 形式 | 示例 |
| --- | --- | --- |
| C++ Pass 函数 | `PascalCase` | `MarkScalarDcacheBypass()` |
| PassInfo 名字 | `"tl."` + 函数名 | `"tl.MarkScalarDcacheBypass"` |
| FFI 注册名 | `"tl.transform."` + 函数名 | `"tl.transform.MarkScalarDcacheBypass"` |
| Python 包装函数 | 与 C++ 函数同名，内部调用 `_ffi_api.<函数名>` | `MarkScalarDcacheBypass()` |
| 文件名 | `lower_snake_case` | `mark_scalar_dcache_bypass.cc` |

PassInfo 名字会出现在 lower trace 和 instrument 的 `info.name` 里，调试时靠它定位。

#### PassContext：配置从哪来

Python 侧用 `with` 作用域设置，C++ 侧通过 pass 函数的第三个参数读取：

```python
with tvm.transform.PassContext(config={"tl.enable_auto_schedule": False}):
    mod = tilelang.lower(main, target="ascend")
```

```cpp
// 布尔配置（取自 src/ascend/transform/merge_ub_allocations.cc）
bool verbose = context
                   ->GetConfig<Bool>(kDebugMergeSharedMemoryAllocations, Bool(false))
                   .value();
// 整数配置（取自 src/cpu/transform/materialize_cpu_parallel_grid.cc）
int64_t min_trip = ctx->GetConfig<IntImm>(kCPUParallelMinTrip,
                                          IntImm(DataType::Int(64), 0))
                       .value()
                       ->value;
```

配置键在 Python 侧是 `tilelang.transform.pass_config.PassConfigKey` 里的字符串枚举，在 C++ 侧是 `constexpr const char *` 常量，两边的字面量必须一致。拿不到 `ctx` 的辅助函数里可以用 `PassContext::Current()`；Python 侧对应 `tilelang.transform.get_pass_context()`。

## 2. 动手之前：先想清楚五件事

好 Pass 和坏 Pass 的差别多半在编码之前就决定了。开始写代码前，把下面五件事写成几句话，和导师或评审者对齐。

### 2.1 目标与不变式

用三句话描述：

1. 这个 Pass 做什么变换？
2. 什么条件下必须原样返回？
3. 怎么证明它没有改变程序语义？

"原样返回"指返回输入对象本身（`return func;`）。不要为了"保险"做深拷贝或重建整棵树，那会破坏 COW，让下游所有 Pass 失去零拷贝的机会。

### 2.2 插在流水线的哪个位置

方法是：读 `tilelang/<backend>/pipeline.py`，再用 lower trace 看 IR。判断依据有三条：

- **依赖的信息还在不在。** 需要按 tile op 的语义做判断，就必须在下降 Pass 之前；需要看最终的 DMA 参数，就必须在下降之后。
- **产出的东西谁来消费。** 写进注解的信息，要确认下游 Pass 会读；新插入的语句，要确认后面的调度 Pass 能处理。
- **是否受调度影响。** 自动调度会重排、多缓冲化、插同步，许多优化在调度前后结果不同。

以 Ascend 流水线为例，可以粗分成五个阶段（以 `tilelang/ascend/pipeline.py` 和 lower trace 的实际输出为准）：

| 阶段 | 起止 Pass | IR 特征 | 适合放什么 |
| --- | --- | --- | --- |
| 前端收尾 | `MaterializeKernelLaunch` 到 `AscendInsertOOBPadding` | tile op 仍是带注解的 `Call`；分配挂在 `SBlock.alloc_buffers`；已做 layout 推断 | 基于 tile op 语义的优化、注解分析、越界处理 |
| 自动调度 | `NormalizeControlFlowForSchedule` 到 `RestoreWhileLoops`（仅在开启自动调度时） | 引入调度单元、同步、多缓冲版本 | 与调度协同的变换，一般不在这里新增 |
| 算子下降 | `AscendSimdVFLowerParallel` 或 `VectorizeParallelToPTO`，再到 `AscendLowerTileOp` | tile op 变成 DMA 与向量内建调用；缓冲区区域变成 `access_ptr` 调用和指针参数 | 需要看到硬件指令的 Pass |
| 存储与地址 | `LowerAccessPtr`、`LowerOpaqueBlock`、`FlattenBuffer` 前后 | `SBlock` 展开为分配语句；访问以一维指针为主 | 存储合并、地址重写 |
| 收尾 | `VerifyMemory` 到 `LowerDeviceKernelLaunch` | 最终设备 IR | 合法性校验、host/device 拆分 |

### 2.3 Pass 的类型与粒度

默认用 PrimFunc Pass。只有在需要增删函数或跨函数信息时才用 Module Pass。一个 Pass 只做一件事：如果发现自己在同一个 Pass 里既做复杂的复用分析又做策略选择，把它们拆成独立的类或文件（第 4 章的案例就是"收集"和"改写"两个类）。

### 2.4 信息从哪来，谁优先

信息来源的可信度从高到低：

1. **用户显式写的信息**：DSL 参数、注解。永远不要覆盖。
2. **IR 中可以证明的事实**：用 `arith::Analyzer`、Z3 等证明出来的结论。
3. **PassContext 配置**：用户或流水线给的开关和阈值。
4. **硬件画像里的默认值**：经验值，要能被上面三层覆盖。

证不出来的时候一律按"不知道"处理，原样返回。**只做能证明的事**，这是优化类 Pass 不引入错误的最重要原则。

### 2.5 先复用，再新写

动手前按顺序查一遍：

- `src/transform/common/*.h`：仓库自带的通用工具（见 6.5）。
- `src/transform/*.cc` 与 `src/ascend/transform/*.cc`：有没有做了类似事情的 Pass。
- `3rdparty/tvm/src/tirx/transform/`：TVM 自带的 Pass，如 `Simplify`、`UnrollLoop`、`RemoveNoOp`。

## 3. 十一步完成一个 C++ PrimFunc Pass

这一章用一个通用模板走完整个流程。每一步都给出做法、代码和自检点。完整的真实案例在第 4 章逐段精读。

| 步骤 | 产出 |
| --- | --- |
| 0 | 能构建、能跑通一个现有 Pass 的测试 |
| 1 | 插入点前后的 IR |
| 2 | 新建 `.cc` 文件，重新 configure |
| 3 | 收集器（visitor） |
| 4 | 改写器（mutator） |
| 5 | Pass 函数 |
| 6 | FFI 注册 |
| 7 | Python 包装函数 |
| 8 | `PassConfigKey`（如需配置） |
| 9 | 接入流水线 |
| 10 | 测试通过 |
| 11 | 格式化通过 |

### 步骤 0：环境与基线

先构建一次，再跑通一个现有 Pass 的测试，确认环境没问题：

```bash
pip install -e . -v --no-build-isolation
# 或者：cmake -S . -B build && cmake --build build -j
python3 -m pytest testing/ascend/transform/test_ascend_mark_scalar_dcache_bypass.py -x -q
```

Ascend 相关的代码和测试需要 CMake 选项 `USE_ASCEND=ON`（例如 `cmake -S . -B build -DUSE_ASCEND=ON`）。编译成功后，`testing/ascend/` 下的 IR 级测试不需要 NPU 就能跑；只有标了 `@tilelang.testing.requires_ascend` 的用例才需要设备。

**自检**：上面的测试命令能跑通。

### 步骤 1：看清插入点的 IR

写一个最小的 kernel，打开 lower trace：

```bash
TL_LOWER_TRACE=terminal python3 my_kernel.py   # 终端里逐个 Pass 打印 diff
TL_LOWER_TRACE=1 python3 my_kernel.py          # 生成 HTML 报告，默认在 ./tmp/lower_trace_dir
```

找到打算插入的位置，记下三个问题的答案：我要匹配的模式在这个阶段长什么样？我依赖的注解还在不在？我打算新增或修改的东西，下一个 Pass 认不认识？

**自检**：能指着 trace 说"我的 Pass 应该放在 X 之后、Y 之前，因为……"。

### 步骤 2：新建文件并重新 configure

| Pass 类型 | 文件位置 | 被哪个 CMake 规则收集 |
| --- | --- | --- |
| 通用 | `src/transform/my_pass.cc` | `CMakeLists.txt` 的 `file(GLOB TILE_LANG_SRCS ...)` |
| 后端专属 | `src/ascend/transform/my_pass.cc` | `src/ascend/CMakeLists.txt` 的 `file(GLOB ...)` |

这些 glob 只在 configure 时求值。**新增文件后必须重新 configure**（重跑 `pip install -e .`，或 `cmake -S . -B build`），只执行 `cmake --build build` 不会发现新文件。

文件头的写法：

```cpp
/*! \file tl/ascend/transform/my_pass.cc
 *  \brief <一句话：做什么、什么条件下不生效>
 */
```

头文件的保护宏形如 `TVM_TL_<路径>_<文件名>_H_`，例如 `TVM_TL_ASCEND_TRANSFORM_ATTR_H_`。

**自检**：重新 configure 并构建后，构建日志里能看到新文件被编译。

### 步骤 3：写收集器

收集器只读不改，把 Pass 需要的事实整理成简单的数据结构。按需要选三种方式之一：

| 需要 | 方式 |
| --- | --- |
| 不带上下文地扫一遍函数体 | `PostOrderVisit(f->body, [&](const ObjectRef &n) { ... })` |
| 需要循环深度、作用域栈等上下文 | 继承 `tirx::StmtExprVisitor`，覆写 `VisitStmt_(const XNode *)`，并调用基类实现继续递归 |
| 需要某条语句所在路径上的约束（循环范围、分支条件） | 继承 `ConstrVisitor`（见 6.4） |

通用模板：

```cpp
class MyPassCollector : public StmtExprVisitor {
public:
  static MyPassInfo Collect(const PrimFunc &func) {
    MyPassCollector collector;
    collector(func->body);
    return std::move(collector.info_);
  }

private:
  void VisitStmt_(const ForNode *op) override {
    loop_depth_++;
    StmtExprVisitor::VisitStmt_(op);   // 必须调用基类实现，否则循环体被丢掉
    loop_depth_--;
  }

  void VisitExpr_(const CallNode *op) override {
    if (op->op.same_as(some_intrin())) {
      info_.calls.push_back(GetRef<Call>(op));   // 要保存就用句柄
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  int loop_depth_{0};
  MyPassInfo info_;
};
```

**自检**：用一个最小的 kernel 跑收集器，把收集结果用 `LOG(INFO)` 打出来核对。

### 步骤 4：写改写器

改写器继承 `tirx::StmtExprMutator`，提供静态入口 `Rewrite(PrimFunc)`，在入口里做"无事可做就原样返回"：

```cpp
class MyPassRewriter : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func, const MyPassInfo &info) {
    if (info.NothingToDo()) {
      return func;                          // 不需要改：原样返回
    }
    MyPassRewriter rewriter(info);
    func.CopyOnWrite()->body = rewriter(func->body);
    return func;
  }

private:
  explicit MyPassRewriter(const MyPassInfo &info) : info_(info) {}

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    if (!ShouldRewrite(op)) {
      return StmtExprMutator::VisitStmt_(op);   // 不改：交给基类递归
    }
    // 只重建受影响的节点，并把原 span 传给新节点
    return Evaluate(MakeReplacement(op, op->span));
  }

  const MyPassInfo &info_;
};
```

三条规则：

- 没有改动的分支一定要调用基类的 `VisitStmt_` / `VisitExpr_`，由它递归处理子节点并做 COW。
- 新节点带上原节点的 `span`。
- 需要改写表达式内部时覆写 `VisitExpr_`，返回新的 `PrimExpr`。

**自检**：对一个应当被改写和一个不应当被改写的输入，分别核对输出 IR。

### 步骤 5：写 Pass 函数

```cpp
tvm::transform::Pass MyPass() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const PassContext &ctx) -> PrimFunc {
    // (a) 读配置
    const bool enabled =
        ctx->GetConfig<Bool>(kEnableMyPass, Bool(false)).value();
    if (!enabled) {
      return func;
    }
    // (b) 需要限定目标时才检查 target（取自 src/cpu/transform/materialize_cpu_parallel_grid.cc）
    // auto opt_target = func->GetAttr<Target>(tvm::attr::kTarget);
    // if (!opt_target) return func;
    // std::string kind = opt_target.value()->kind->name;

    // (c) 先分析，后改写
    MyPassInfo info = MyPassCollector::Collect(func);
    return MyPassRewriter::Rewrite(func, info);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.MyPass", {});
}
```

说明：

- `pass_func` 按值捕获用到的参数（有参数时写 `[align_bytes, disable_reuse]` 这样的显式捕获列表）。
- 第二个参数是正在被框架改写的模块，只读，不要修改。
- `CreatePrimFuncPass` 的四个参数：pass 函数、`opt_level`（仓库约定为 0）、名字（`"tl."` + 函数名）、依赖的 Pass 列表（一般为空）。

编译器内部不变量被破坏时用 `ICHECK`；问题可能由用户的 TileLang 程序引起时，抛出面向用户的错误（两行均取自 `src/ascend/op/copy.cc`，条件略有精简）：

```cpp
ICHECK_GE(ranges.size(), 2U) << description << " requires a rank >= 2 L0 region";

TVM_FFI_CHECK(op->l0_pitch.value().dtype().is_scalar(), ValueError)
    << "Ascend copy l0_pitch must be a scalar integer";
```

错误信息要能行动：带上 Pass 名、相关的缓冲区或布局、不满足的条件。

### 步骤 6：注册 FFI

```cpp
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.MyPass", MyPass);
}
```

名字必须是 `"tl.transform."` 加上 Python 侧要调用的函数名。需要包含头文件 `<tvm/ffi/reflection/registry.h>`。

### 步骤 7：写 Python 包装函数

C++ Pass 的 Python 包装都极薄，只负责调用 `_ffi_api`：

```python
# tilelang/ascend/transform/__init__.py（通用 Pass 放在 tilelang/transform/__init__.py）
def MarkScalarDcacheBypass():
    """Rewrite scalar global buffer accesses to use dcache bypass intrinsics
    for buffers that have writes (scalar BufferStore or MTE copy). Pure-read
    buffers keep normal BufferLoad (dcache path).
    """
    return _ffi_api.MarkScalarDcacheBypass()  # type: ignore
```

带参数时把参数原样传下去：`return _ffi_api.MergeUBAllocations(align_bytes, disable_reuse)`。

- `_ffi_api` 来自 `tilelang/transform/_ffi_api.py`，它用 `tvm_ffi.init_ffi_api("tl.transform", __name__)` 按名字把 C++ 函数变成 Python 属性，所以两边名字必须一致。
- `tilelang/ascend/transform/__init__.py` 定义了 `__all__`，新函数要加进去。`tilelang/transform/__init__.py` 没有 `__all__`，Python 实现的 Pass 用 `from .x import Y  # noqa: F401` 的形式导出。

### 步骤 8：增加 PassConfigKey（如需配置）

在 `tilelang/transform/pass_config.py` 的 `PassConfigKey` 里加一项，键名字面量与 C++ 常量一致，并在 docstring 里写清默认值和含义：

```python
    TL_DISABLE_BUFFER_INIT_CHECK = "tl.disable_buffer_init_check"
    """Disable the buffer-initialization check. Default: False

    The check warns when a non-global-scope buffer is read before anything
    writes it. It is enabled by default; set this config to True to silence
    it.
    """
```

C++ 侧对应的常量一般和 Pass 放在一起（如 `src/op/builtin.h` 或 Pass 的 `.cc` 文件里）。

### 步骤 9：接入流水线

在后端的 `pipeline.py` 里加一行调用。需要按配置决定是否执行时，写一个小 helper 读配置：

```python
def allow_autoschedule(pass_ctx=None) -> bool:
    """Whether the Ascend auto-scheduler should run for this pass context.

    Ascend-owned: TL_ENABLE_AUTO_SCHEDULE only exists when the Ascend backend is
    compiled in, so this does not belong on the backend-neutral
    pipeline_utils surface. AutoSchedule schedules Ascend per-core tasks, so
    disabling it leaves the kernel unscheduled rather than handing it to another
    scheduler.
    """
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    return pass_ctx.config.get(tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE, True)
```

```python
    pass_ctx = tilelang.transform.get_pass_context()
    auto_schedule_enabled = allow_autoschedule(pass_ctx=pass_ctx)
    ...
    if auto_schedule_enabled:
        mod = ascend_transform.NormalizeControlFlowForSchedule()(mod)
```

四条边界要守住（出自 `tilelang/backend/README.md` 与 `.agents/skills/tilelang-backend/SKILL.md`）：

- 完整的 Pass 顺序只写在 `tilelang/<backend>/pipeline.py` 里。
- 不要在 `tilelang/engine/lower.py` 里写后端分支。
- 后端专属的配置 helper 留在后端的 `pipeline.py`，不要放进后端中立的 `pipeline_utils.py`。
- 通用工具只有在确实被多个后端需要时才提取到公共位置。

### 步骤 10：构建、测试、调试

按第 7 章写测试，按第 8 章调试。最小验证顺序是：单个 Pass 的 IR 级测试 → 整条流水线的端到端结果 → 需要时的设备数值测试。

### 步骤 11：格式化

```bash
bash format.sh --files <改动的文件>...
```

pre-commit 包含四项检查：clang-format（`.clang-format`：LLVM 风格、2 空格缩进、80 列）、ruff-check 与 ruff-format（Python，行宽 140）、codespell（拼写）。风格细节见 `docs/developer_guide/cpp_style.md`。

## 4. 案例精读：MarkScalarDcacheBypass

这个 Pass 很小，但把"收集 → 改写 → 注册 → 接入 → 测试"的完整链路都走了一遍。下面按真实代码逐段读，文件是 `src/ascend/transform/mark_scalar_dcache_bypass.cc`。

### 4.1 需求与设计

**需求**：对"会被写"的 global 缓冲区，把标量读写改成绕过 dcache 的 Ascend 内建调用；纯读缓冲区保持普通 `BufferLoad`。

**设计决策**（对照第 2 章的五件事）：

| 问题 | 决策 |
| --- | --- |
| 什么条件下原样返回 | 函数里没有任何"会被写"的 global 缓冲区；或访问位于向量区域（`SIMT_VF`、`SIMD_VF` 块）内 |
| 信息来源 | 完全由 IR 推导，不需要配置，也不需要用户提示 |
| 插入位置 | `AnnotateDeviceRegions` 之后、`SplitHostDevice` 之前。此时 DMA 已是内建调用，可以按 op 身份识别 |
| Pass 类型 | PrimFunc Pass，收集和改写拆成两个阶段 |
| 改动范围 | 只重建受影响的读写语句，其余交给 `StmtExprMutator` 的 COW |

### 4.2 收集：哪些缓冲区会被写

"会被写"是整个函数的性质，和读写语句的先后顺序无关，所以必须先全量收集，再改写：

```cpp
std::unordered_set<const VarNode *>
CollectGlobalWriteBufferVars(const PrimFunc &f) {
  std::unordered_set<const VarNode *> write_vars;
  PostOrderVisit(f->body, [&](const ObjectRef &n) {
    if (const auto *store = n.as<BufferStoreNode>()) {
      if (IsGlobalBufferVar(store->buffer->data)) {
        write_vars.insert(store->buffer->data.get());
      }
    }
    if (const auto *call = n.as<CallNode>()) {
      if (!call->op.same_as(ascend_copy_ubuf_to_gm()) &&
          !call->op.same_as(ascend_copy_matrix_cc_to_gm())) {
        return;
      }
      // First arg is tvm_access_ptr(TypeAnnotation, data_var, offset, ...)
      if (call->args.empty())
        return;
      const auto *access_ptr = call->args[0].as<CallNode>();
      if (!access_ptr || !access_ptr->op.same_as(builtin::tvm_access_ptr())) {
        return;
      }
      if (access_ptr->args.size() < 2)
        return;
      const auto *data_var = access_ptr->args[1].as<VarNode>();
      if (!data_var)
        return;
      if (IsGlobalBufferVar(GetRef<Var>(data_var))) {
        write_vars.insert(data_var);
      }
    }
  });

  return write_vars;
}
```

读点：

- 写入有两种形态：标量 `BufferStore`，以及 DMA 写出（`ascend_copy_ubuf_to_gm`、`ascend_copy_matrix_cc_to_gm`）。两种都要认。
- DMA 调用的第一个参数是 `tvm_access_ptr` 调用，缓冲区的指针变量在它的第二个参数上。
- op 身份用 `call->op.same_as(...)` 比较。
- 这里用 `const VarNode *` 做集合键是旧写法。新代码请用句柄键：`std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>`（见 1.3）。

### 4.3 改写：只动需要动的语句

```cpp
class ScalarDcacheBypassRewriter : public StmtExprMutator {
public:
  explicit ScalarDcacheBypassRewriter(
      std::unordered_set<const VarNode *> bypass_vars)
      : bypass_vars_(std::move(bypass_vars)) {}

  static PrimFunc Rewrite(PrimFunc f) {
    auto write_vars = CollectGlobalWriteBufferVars(f);
    if (write_vars.empty()) {
      // No global buffers have writes → nothing to do.
      return f;
    }
    ScalarDcacheBypassRewriter rewriter(std::move(write_vars));
    f.CopyOnWrite()->body = rewriter(f->body);
    return f;
  }

private:
  std::unordered_set<const VarNode *> bypass_vars_;
  bool inside_vf_{false};

  bool ShouldBypass(const Buffer &buffer) const {
    if (inside_vf_)
      return false;
    if (!IsGlobalBufferVar(buffer->data))
      return false;
    return bypass_vars_.count(buffer->data.get()) > 0;
  }

  PrimExpr MakeAddressOf(PrimExpr load) const {
    return Call(DataType::Handle(), tirx::builtin::address_of(), {load});
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    bool is_vf = (op->name_hint == "SIMT_VF" || op->name_hint == "SIMD_VF");
    if (is_vf)
      inside_vf_ = true;
    Stmt ret = StmtExprMutator::VisitStmt_(op);
    if (is_vf)
      inside_vf_ = false;
    return ret;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    if (op->indices.size() == 1 && op->dtype.is_scalar() &&
        ShouldBypass(op->buffer)) {
      ICHECK(!op->predicate.defined())
          << "ScalarDcacheBypass: predicated buffer load not implemented";
      // Replace with: ascend_read_gm_bypass_dcache(address_of(BufferLoad))
      return Call(op->dtype, ascend_read_gm_bypass_dcache(),
                  {MakeAddressOf(GetRef<PrimExpr>(op))});
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    if (op->indices.size() == 1 && op->buffer->dtype.is_scalar() &&
        ShouldBypass(op->buffer)) {
      ICHECK(!op->predicate.defined())
          << "ScalarDcacheBypass: predicated buffer store not implemented";
      ICHECK(op->value.dtype().is_scalar())
          << "ScalarDcacheBypass: vector-valued buffer store not implemented";
      // Replace with:
      //   Evaluate(ascend_write_gm_bypass_dcache(address_of(BufferLoad),
      //                                           value))
      auto addr =
          MakeAddressOf(BufferLoad(op->buffer, op->indices, op->predicate));
      auto call = Call(DataType::Void(), ascend_write_gm_bypass_dcache(),
                       {addr, VisitExpr(op->value)});
      return Evaluate(call);
    }
    return StmtExprMutator::VisitStmt_(op);
  }
};
```

读点：

- **无事可做就原样返回**：`write_vars.empty()` 时直接 `return f`。
- **作用域状态用成对的进出维护**：进入向量区域时置 `inside_vf_`，递归完后复位。
- **改读用 `VisitExpr_`，改写用 `VisitStmt_`**。不满足条件的分支都交给基类。
- **意外形态用 `ICHECK` 报清楚**：带谓词的访问、向量类型的写，都是这个 Pass 没实现的形态，直接报错比静默跳过安全。
- 改写后的值仍然要递归处理：`VisitExpr(op->value)`。

### 4.4 Pass 函数与注册

```cpp
using namespace tirx::transform;

tvm::transform::Pass MarkScalarDcacheBypass() {
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    return ScalarDcacheBypassRewriter::Rewrite(f);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.MarkScalarDcacheBypass", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.MarkScalarDcacheBypass",
                        MarkScalarDcacheBypass);
}
```

对应的 Python 包装在 `tilelang/ascend/transform/__init__.py`（步骤 7 已给出），流水线调用在 `tilelang/ascend/pipeline.py`：

```python
    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = ascend_transform.MarkScalarDcacheBypass()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
```

### 4.5 测试

测试文件是 `testing/ascend/transform/test_ascend_mark_scalar_dcache_bypass.py`：

```python
"""Writable GM uses scalar dcache bypass; read-only GM and VF accesses do not."""

import pytest
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx
from testing.ascend._ir import calls, nodes


@pytest.mark.parametrize("writer", ["scalar", "mte3", "fixpipe"])
def test_only_writable_global_storage_bypasses_dcache(writer):
    writable = tirx.decl_buffer((64,), "float32", name="writable")
    readonly = tirx.decl_buffer((64,), "float32", name="readonly")
    local = tirx.decl_buffer((64,), "float32", name="local", scope="shared.dyn")
    read = tirx.BufferStore(local, writable[0] + readonly[0], [0])
    if writer == "scalar":
        write = tirx.BufferStore(writable, local[0], [0])
    else:
        op = "tl.ascend_copy_ubuf_to_gm" if writer == "mte3" else "tl.ascend_copy_matrix_cc_to_gm"
        # The pass runs on lowered DMA intrinsics. The destination access_ptr
        # is the write footprint; transfer geometry is irrelevant here.
        write = tirx.Evaluate(tirx.Call("void", tvm.ir.Op.get(op), [writable.access_ptr("w"), local.access_ptr("r")]))
    # Put the read first: writability is a property of the entire function.
    before = tvm.IRModule({"main": tirx.PrimFunc([writable.data, readonly.data], tirx.SeqStmt([read, write]))})
    after = transform.MarkScalarDcacheBypass()(before)
    (bypass,) = calls(after, "tl.ascend_read_gm_bypass_dcache")
    assert bypass.args[0].args[0].buffer.same_as(writable)
    writes = calls(after, "tl.ascend_write_gm_bypass_dcache")
    assert len(writes) == (1 if writer == "scalar" else 0)
    if writes:
        assert writes[0].args[0].args[0].buffer.same_as(writable)
    assert any(load.buffer.same_as(readonly) for load in nodes(after, tirx.BufferLoad))
    assert any(store.buffer.same_as(local) for store in nodes(after, tirx.BufferStore))


@pytest.mark.parametrize("kind", ["SIMT_VF", "SIMD_VF"])
def test_vf_memory_operations_keep_their_own_access_path(kind):
    buffer = tirx.decl_buffer((64,), "float32", name="buffer")
    body = tirx.BufferStore(buffer, buffer[0] + tirx.const(1, "float32"), [0])
    before = tvm.IRModule({"main": tirx.PrimFunc([buffer.data], tirx.SBlock([], [], [], kind, body))})
    after = transform.MarkScalarDcacheBypass()(before)
    tvm.ir.assert_structural_equal(after, before)
```

这个测试覆盖了第 7 章要求的主要用例类型：

- **正例**：会被写的缓冲区，读被改写；`writer` 参数化覆盖三种写入形态。
- **不生效的部分**：只读缓冲区的 `BufferLoad` 保持不变，局部缓冲区的 `BufferStore` 保持不变。
- **整体不生效**：访问在向量区域内时，输出与输入结构相等。
- **顺序无关**：读语句放在写语句之前，验证"会被写"是整函数性质。

## 5. 另外三种情形

### 5.1 Module Pass

需要增删函数或做跨函数分析时用 Module Pass。函数签名是 `IRModule(IRModule, PassContext)`，创建函数换成 `CreateModulePass`：

```cpp
tvm::transform::Pass MyModulePass() {
  auto pass_func = [](IRModule mod, const PassContext &ctx) -> IRModule {
    tirx::VisitPrimFuncs(mod, [](const PrimFuncNode *func) {
      // 跨函数分析 ...
    });
    return mod;
  };
  return tvm::transform::CreateModulePass(pass_func, 0, "tl.MyModulePass", {});
}
```

仓库里的例子：`src/transform/make_packed_api.cc`、`src/transform/split_host_device.cc`、`src/transform/lower_device_kernel_launch.cc`。更新模块中某个函数的具体写法以这些文件为准。

### 5.2 Python Pass

逻辑简单、性能不敏感，或者还在原型阶段时，可以直接用 Python 写。仓库里已有三个：`tilelang/transform/add_bufstore_wrapper.py`、`decouple_type_cast.py`、`hoist_broadcast_values.py`。结构固定：

```python
from tvm.tirx import PrimFunc
from tvm.tirx.stmt_functor import ir_transform
from tvm.tirx.transform import prim_func_pass


def MyPythonPass():
    """<一句话说明>"""
    def pass_fn(func: PrimFunc, mod, ctx) -> PrimFunc:
        def pre_visit(stmt):
            # 进入语句之前：维护上下文
            pass

        def post_visit(stmt):
            # 离开语句时：返回新语句表示替换，返回原语句表示不改
            return stmt

        new_body = ir_transform(func.body, pre_visit, post_visit)
        return func.with_body(new_body, span=func.span)

    return prim_func_pass(pass_fn, opt_level=0, name="tl.MyPythonPass")
```

可用的 Python 侧工具（都在 `tvm.tirx.stmt_functor`）：`ir_transform(stmt, preorder, postorder)`、`post_order_visit(stmt, fvisit)`、`pre_order_visit(stmt, fvisit)`、`substitute(node, vmap)`。

什么时候仍然要用 C++：需要 `arith::Analyzer`、Z3 证明等 C++ 才有的分析能力；在流水线热路径上对大量函数执行；需要定义新的内建 op。

### 5.3 Pass 需要引入新的内建调用

TileLang 的内部内建函数用注册的 `Op` 加 `call_intrin` 表示，不要用 `call_extern`。步骤：

1. 在 C++ 声明：`src/op/builtin.h`（后端专属的在后端自己的 `builtin.h`）里加 `TVM_DLL const Op& my_intrin();`。
2. 在 `src/op/builtin.cc` 里注册：`TIR_DEFINE_TL_BUILTIN(my_intrin)...`，需要时设置输入个数和 `TCallEffectKind`。
3. C++ Pass 里构造调用：`Call(dtype, tl::my_intrin(), args)`。Python 侧用 `tirx.call_intrin(...)`。
4. 在后端 codegen 里按 op 身份处理：`op->op.same_as(tl::my_intrin())`，并在这个分支里设置需要的模板头文件。

带副作用的调用要设置 `TCallEffectKind::kOpaque`，否则可能被优化掉。

## 6. 常用 API 速查

### 6.1 遍历、改写与表达式工具

| 需要 | 用什么 | 头文件 |
| --- | --- | --- |
| 不带上下文扫一遍子树 | `PostOrderVisit(node, fvisit)` | `<tvm/tirx/stmt_functor.h>` |
| 只读遍历（带上下文） | 继承 `tirx::StmtExprVisitor` | 同上 |
| 改写 | 继承 `tirx::StmtExprMutator`、`tirx::ExprMutator` 或 `tirx::StmtMutator` | 同上 |
| 替换变量 | `tirx::Substitute(expr, Map<Var, PrimExpr>)` | 同上 |
| 表达式里的自由变量 | `tirx::UndefinedVars(expr)`、`UndefinedVars(expr, defs)` | `<tvm/tirx/analysis.h>` |
| 表达式或语句是否用到某变量 | `tirx::UsesVar(expr, pred)` | 同上 |
| 遍历模块内所有 PrimFunc | `tirx::VisitPrimFuncs(mod, fvisit)` | 同上 |
| 结构相等 | `ExprDeepEqual()(a, b)` | 同上 |

### 6.2 缓冲区与作用域谓词

| 函数 | 位置 | 判断对象 |
| --- | --- | --- |
| `IsGlobalBuffer`、`IsSharedBuffer`、`IsLocalBuffer`、`IsLocalVarBuffer`、`IsFragmentBuffer` | `src/op/utils.h` | 通用 scope |
| `IsL1Buffer`、`IsL0ABuffer`、`IsL0BBuffer`、`IsL0CBuffer`、`IsL0SFBuffer` | `src/ascend/op/utils.h` | Ascend 片上存储 |
| `GetDMAPath(src, dst)` | `src/ascend/op/oob_padding.h` | 两个缓冲区之间的 DMA 路径 |
| `IsAscendCopyCall(call)` | `src/ascend/op/copy.h` | 调用是不是 tile copy |

### 6.3 算术分析与证明

`arith::Analyzer` 是最常用的推理工具：

```cpp
arith::Analyzer analyzer;
// 把循环变量、分支条件告诉分析器
analyzer.Bind(loop->loop_var, Range::FromMinExtent(loop->min, loop->extent));
{
  With<arith::ConstraintContext> scope(&analyzer, cond);   // 作用域内 cond 成立
  if (analyzer.CanProve(a_min + a_extent <= b_min,
                        arith::ProofStrength::kSymbolicBound)) {
    // 两个区间不相交
  }
}
analyzer.Simplify(expr);                    // 化简
analyzer.CanProveEqual(a, b);               // 相等
analyzer.const_int_bound(expr)->max_value;  // 常量区间，上界可能是 arith::ConstIntBound::kPosInf
```

常用成员：`Bind`、`EnterConstraint`、`CanProve`、`CanProveEqual`、`Simplify`、`const_int_bound`。自由函数 `arith::DetectIterMap` 接收一个分析器指针，用来判断下标是否是循环变量的仿射映射。约束一定要放在 `With<arith::ConstraintContext>` 这类有作用域的写法里，否则会泄漏到后续所有查询。

### 6.4 带约束的遍历：ConstrVisitor

需要知道"这条语句执行时哪些条件成立"时，继承 `ConstrVisitor`（`src/transform/common/constr_visitor.h`）。它已经处理了 `For` 的范围与 `extent > 0`、`IfThenElse` 与 `Select` 的分支条件、平铺的 `Bind`、`AssertStmt`、`thread_extent`、`tl.assume` 和 `While`：

```cpp
class MyVisitor : public ConstrVisitor {
public:
  void VisitExpr_(const tirx::CallNode *op) override {
    if (IsTargetCall(op)) {
      ConstrSet ctx = GetConstrSet();       // 到这里为止路径上的全部约束
      arith::Analyzer ana;
      ctx.Populate(ana);
      // 在 ana 上做证明
    }
    ConstrVisitor::VisitExpr_(op);
  }
};
```

`ConstrSet` 的常用操作：`Populate(analyzer)` 把约束灌进分析器；`Substitute(subs)`；`RenameFrom(suffix, subs)` 把一组约束里的变量改名，用于在同一个分析器里比较两次不同的执行；`Merge(other)` 合并两组约束；`AddConstr(expr)`。

比较两个缓冲区区域是否可能重叠，仓库里有现成模板：`RegionsMayConflict`（`src/ascend/transform/auto_schedule/dependency_analysis.cc`）。核心写法：

```cpp
arith::Analyzer ana;
ana.z3_prover.SetRLimit(50000);
Map<Var, PrimExpr> a_sub, b_sub;
ConstrSet a_local_ctx = a_ctx.RenameFrom("_p", a_sub);
ConstrSet b_local_ctx = b_ctx.RenameFrom("_c", b_sub);
loop_ctx.Merge(a_local_ctx).Merge(b_local_ctx).Populate(ana);
// 索引先提升到 int64 再组合，避免 int32 截断隐藏上下界
Int64Promoter promoter;
auto widen_index = [&](const PrimExpr &value) {
  return cast(DataType::Int(64), promoter(value));
};
...
any_dim_disjoint = ana.Simplify(any_dim_disjoint);
// 只有证明了才算数；证不出来一律当作可能重叠
return !(ana.CanProve(any_dim_disjoint) ||
         ana.z3_prover.CanProve(any_dim_disjoint));
```

相关的两个工具同在 `src/transform/common/`：`Int64Promoter`（`int64_promoter.h`）把整数表达式提升到 int64；`FreshenMutableReads`（`constr_visitor.h`）把带副作用的读取换成自由变量。

### 6.5 `src/transform/common/` 里有什么

写新工具之前先看这个目录：

| 文件 | 内容 |
| --- | --- |
| `attr.h` | 块名常量（`"tilelang_root"`）、通用属性键 |
| `constr_visitor.h` | `ConstrVisitor`、`ConstrSet`、`FreshenMutableReads` |
| `int64_promoter.h` | 整数表达式提升到 int64 的改写器 |
| `access_ptr_utils.h`、`bind_utils.h`、`assume.h`、`collector.h`、`storage_size.h` | 访问指针、绑定、假设、收集、存储大小等辅助函数 |

### 6.6 Python 侧速查

| 需要 | 用什么 |
| --- | --- |
| 构造 PrimFunc Pass | `tvm.tirx.transform.prim_func_pass(pass_fn, opt_level=0, name="tl.X")` |
| 遍历与替换 | `tvm.tirx.stmt_functor` 的 `ir_transform`、`post_order_visit`、`substitute` |
| 自由变量 | `tvm.tirx.analysis.undefined_vars(expr, defs)` |
| 改函数体并保留 span | `func.with_body(new_body, span=func.span)` |
| span 工具 | `tilelang.ir.get_stmt_span`、`stamp_stmt_spans` |
| 结构相等断言 | `tvm.ir.assert_structural_equal(a, b)` |
| 表达式等价断言 | `tvm.arith.Analyzer().can_prove_equal(a, b)` |
| 测试辅助 | `tilelang.testing.ir`：`collect_nodes`、`collect_calls`、`assert_call_count` |

### 6.7 日志与报错

| 用途 | 做法 |
| --- | --- |
| 面向用户或默认可见的诊断 | `LOG(INFO) << ...`、`LOG(WARNING) << ...` |
| 只在调试时需要的信息 | `DLOG(INFO)`、`VLOG(n)`，开关见 `docs/tutorials/logging.md` |
| 编译器内部不变量 | `ICHECK(cond) << ...` |
| 由用户程序引起的错误 | `TVM_FFI_CHECK(cond, ValueError) << ...` |
| 打印 IR | IR 对象可以直接 `<<`：`LOG(INFO) << "after my pass:\n" << func->body;` |

## 7. 测试

### 7.1 测试放在哪、怎么跑

| Pass 类型 | 测试文件 | 运行命令 |
| --- | --- | --- |
| 通用 | `testing/python/transform/test_tilelang_transform_<pass>.py` | `python3 -m pytest <文件> -x -q` |
| Ascend 专属 | `testing/ascend/transform/test_ascend_<pass>.py` | 同上 |

整个 `testing/ascend/` 目录在没编译 Ascend 后端的构建里会自动跳过（`testing/ascend/conftest.py`）。IR 级测试不需要设备；需要跑真机的用例加 `@tilelang.testing.requires_ascend`。

### 7.2 两种写法

**第一种，用 DSL 写"改写前"和"改写后"两个函数**（`testing/python/transform/test_tilelang_transform_let_inline.py`）：

```python
def _check(original, transformed):
    func = original
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tl.transform.LetInline()(mod)
    tvm.ir.assert_structural_equal(mod["main"], transformed.with_attr("global_symbol", "main"), True)


def test_let_binding():
    @T.prim_func
    def before(A: T.Tensor((128, 128), T.float32), B: T.Tensor((128, 128), T.float32)):
        for i in range(128):
            for j in range(128):
                with T.sblock("compute"):
                    factor = T.float32(2.0)
                    value = A[i, j] * factor
                    B[i, j] = value

    @T.prim_func
    def expected(A: T.Tensor((128, 128), T.float32), B: T.Tensor((128, 128), T.float32)):
        for i in range(128):
            for j in range(128):
                with T.sblock("compute"):
                    B[i, j] = A[i, j] * T.float32(2.0)

    _check(before, expected)
```

优点是可读；缺点是依赖前端产生的 IR 形态，注解和控制流不好精确控制。

**第二种，手工构造 IR。** 需要精确控制时用这种方式。Ascend 的测试有一组现成构造函数（`testing/ascend/_ir.py`）：

| 函数 | 用途 |
| --- | --- |
| `kernel(body, buffers=, params=, annotations=)` | 把语句包成带 `"tilelang_root"` 根块的 PrimFunc 和 IRModule |
| `region(buffer, mask, indices, shape)` | 构造 `tl.region` 调用 |
| `copy(src, dst, src_indices=, dst_indices=, src_shape=, dst_shape=, annotations=)` | 构造 `tl.tileop.ascend_copy` 调用 |
| `calls(ir, name)` | 按名字取出所有 `Call`，可传 IRModule 或 PrimFunc |
| `nodes(ir, kind)` | 取出某种类型的所有节点 |
| `schedule(program, through=...)` | 只跑流水线前缀到指定 Pass 为止，取出中间 IR |

第二种写法的完整例子见 4.5。

### 7.3 一个 Pass 至少要有哪些用例

| 用例类型 | 验证什么 |
| --- | --- |
| 正例 | 应当被改写的最小输入，断言改写结果 |
| 不生效 | 每一个"原样返回"条件各一个，断言输出与输入结构相等 |
| 幂等 | `pass(pass(x))` 与 `pass(x)` 结构相等 |
| 配置开关 | 关闭时输出与输入结构相等 |
| 端到端 | 接入流水线后，断言最终产物（例如下降后 DMA 调用的参数），或用 instrument 抓取中间 IR |
| 语义 | 影响数值或性能的 Pass，在有设备的环境里与参考实现对比 |

断言要针对行为，不要针对实现细节。用例要小：用能触发问题的最小输入，不要堆无关的形状和 dtype 组合。更多要求见 `docs/developer_guide/testing_style.md`。

## 8. 调试

### 8.1 三分钟看清 IR

```python
import tilelang
import tilelang.language as T

@T.prim_func
def main(A: T.Tensor((1024,), "float32"), B: T.Tensor((1024,), "float32")):
    with T.Kernel(8) as bx:
        for i in T.Parallel(128):
            B[bx * 128 + i] = A[bx * 128 + i] + 1.0

lowered = tilelang.lower(main, target="ascend")
print(lowered.device_mod.script())   # 整条流水线跑完后的设备 IR
print(lowered.kernel_source)         # 生成的源码
```

单独运行一个 Pass 时，直接对模块调用：`after = tilelang.ascend.transform.MyPass()(mod)`，然后 `print(after["main"].script())`。需要先绑定目标时先跑 `tvm.tirx.transform.BindTarget(target)(mod)`。

### 8.2 IR Lower Trace：看每个 Pass 前后的变化

```bash
TL_LOWER_TRACE=terminal python3 my_kernel.py   # 终端打印逐 Pass 的 diff
TL_LOWER_TRACE=1 python3 my_kernel.py          # HTML 报告
TL_LOWER_TRACE=both python3 my_kernel.py       # 两者都要
```

每个 Pass 前后的原始 IR 会落盘在 `TL_LOWER_TRACE_DIR`（默认 `./tmp/lower_trace_dir`）下，文件名形如 `NN_<Pass>_before.tir` 和 `NN_<Pass>_after.tir`。这是确定插入点和检查自己 Pass 输出的首选工具，详见 `docs/tools/lower_trace.md`。旧工具 Pass Diff（`TILELANG_PASS_DIFF`）仍然可用。

### 8.3 抓取某个 Pass 前后的 IR

用 instrument 按名字截获：

```python
from tvm.ir.instrument import pass_instrument

@pass_instrument
class CapturePassIR:
    def __init__(self):
        self.snapshots = {}

    def run_after_pass(self, mod, info):
        if info.name == "tl.AscendLowerTileOp":
            self.snapshots[info.name] = mod

capture = CapturePassIR()
with tvm.transform.PassContext(instruments=[capture]):
    tilelang.lower(main, target="ascend")

mod_after_lower_tile_op = capture.snapshots["tl.AscendLowerTileOp"]
```

测试里也用同样的办法拿到中间 IR，再对自己的 Pass 做输入。

### 8.4 全量落盘与耗时

| 配置 | 作用 |
| --- | --- |
| `"tl.enable_dump_ir": True` | JIT 与自动调优的编译路径会给每个 Pass 之后的内容安装 `DumpIR`，把 IR 写成脚本文件；目录由 `"tl.dump_ir_path"` 指定（默认 `./dump_ir`） |
| `"tl.pass_profile": True` | 输出每个 Pass 的耗时，`"tl.pass_profile_threshold_ms"` 设置只显示超过多少毫秒的 Pass |

用法：`tvm.transform.PassContext(config={"tl.enable_dump_ir": True})`。

### 8.5 C++ 侧调试

- 临时打印：`LOG(INFO) << "[MyPass] loop:\n" << loop;`。
- 检查 Pass 是否原地修改了输入模块：`PassContext(config={"testing.immutable_module": True})`。框架会比较 Pass 前后输入模块的结构哈希，被改过就报 `Immutable module has been modified in pass: ...`。这个检查默认关闭。
- 逐步定位：把改写器里只读的部分先跑通并打印，再开放改写。

### 8.6 常见报错对照

| 现象 | 多半是 |
| --- | --- |
| 链接时报 `undefined symbol`，或 Python 报 `_ffi_api` 没有这个属性 | 新增 `.cc` 后没有重新 configure；FFI 名和 Python 名不一致；改了 C++ 没重新构建 |
| `AttributeError` 找不到 Pass 函数 | Python 包装没写，或 `__all__`、导入漏了 |
| `Immutable module has been modified in pass` | 在 Pass 里原地改了输入 |
| Pass 没有被执行 | 名字在 `disabled_pass` 里；`opt_level` 大于上下文的 `opt_level`；流水线里没调用 |
| 自己写的 `ICHECK` 触发 | IR 形态和预想不同，回到步骤 1 重新看 IR |

## 9. 常见陷阱

每条按"现象、原因、做法"给出。

**新增源文件后找不到符号。** 原因：CMake 的 glob 只在 configure 时求值。做法：重新 configure（步骤 2）。

**FFI 名、PassInfo 名、Python 函数名不一致。** 原因：三处名字要手工保持对应。做法：按 1.4 的表逐项核对。

**子树丢失。** 原因：覆写 `VisitStmt_` 后没有调用基类实现。做法：不改写的分支一律 `return StmtExprMutator::VisitStmt_(op)`。

**悬垂指针或身份比较出错。** 原因：在 visitor 回调之外保存了 `const *Node*`，或用 `.get()` 做比较。做法：用句柄、`Optional<T>`、`same_as`。

**改注解影响了原 IR。** 原因：直接在原节点的 `Map` 上 `Set`。做法：先拷贝 `Map` 再 `Set`，然后重建节点（1.3）。

**源码位置错乱。** 原因：重建节点时没传 `span`。做法：新节点带上原节点的 `span`。

**在 PrimFunc Pass 里改模块。** 原因：误以为传入的 `mod` 可以修改。做法：只返回新的 PrimFunc；要改模块就用 Module Pass。

**用了 `opt_level` 当开关。** 原因：不清楚 `PassEnabled` 的规则。做法：`opt_level` 固定为 0，开关走 `config`。

**后端判断放错了位置。** 原因：图方便写进了 `tilelang/engine/lower.py` 或通用工具。做法：判断写在 Pass 内部（读 `target` 属性）或后端的 `pipeline.py`。

**覆盖了用户显式写的信息。** 原因：没有区分"用户给的"和"编译器推的"。做法：用户信息存在时原样保留；编译器的结论放在独立的键或数据结构里。

**Pass 不幂等。** 原因：第二次运行时又改了一遍。做法：开头检查"是否已经处理过"，是则原样返回；并写幂等测试。

**Z3 导致进程直接退出。** 原因：Z3 只支持整数表达式，遇到浮点节点会 `LOG(FATAL)`，而不是返回"证不出来"。做法：调用 `z3_prover.CanProve` 之前确认表达式里没有浮点节点。

**分析结论被后续约束污染。** 原因：`Bind`、`EnterConstraint` 没有配对撤销。做法：用 `With<arith::ConstraintContext>` 的作用域写法。

**只测了正例。** 原因：忽略了"不生效"的分支。做法：每个原样返回条件都要有一个结构相等的用例。

**凭想象假设 IR 形态。** 原因：没有先 dump IR。做法：回到步骤 1。

## 10. 提交前检查清单

**设计**

- [ ] 插入点及其理由写在了 PR 描述里
- [ ] 所有不生效的条件都原样返回，并且各有一个测试
- [ ] 用户显式写的信息没有被覆盖
- [ ] Pass 是幂等的，并有测试

**代码**

- [ ] 文件名 `lower_snake_case`；函数 `PascalCase`；私有成员带尾下划线；常量 `kPascalCase`
- [ ] 跨函数边界只用句柄类型，可空值用 `Optional<T>`
- [ ] 没有原地修改输入；没有丢失 `span`
- [ ] C++ Pass 名、FFI 名、Python 函数名三处一致
- [ ] `opt_level` 为 0；配置键在 `PassConfigKey` 和 C++ 里字面量一致
- [ ] Pass 顺序只写在 `tilelang/<backend>/pipeline.py`
- [ ] 错误信息包含 Pass 名、相关对象和不满足的条件

**验证**

- [ ] IR 级测试通过：正例、不生效、幂等、开关
- [ ] 整条流水线端到端通过
- [ ] `bash format.sh --files <改动文件>` 通过
- [ ] `python3 maint/scripts/audit_cpp_api_style.py` 没有新增告警
- [ ] PR 描述里写清了实际跑了什么、哪些没跑（设备、工具链）

**文档**

- [ ] 复杂的 Pass 在 `docs/compiler_internals/` 留一页说明（可参考 `inject_fence_proxy.md`）
- [ ] 新增配置键有 docstring

PR 的写法与测试策略见 `CONTRIBUTING.md`：Pass 属于编译器行为变更，描述里要说明它为什么放在这一层。

## 11. 附录

### 11.1 C++ PrimFunc Pass 模板

```cpp
/*! \file tl/ascend/transform/my_pass.cc
 *  \brief <一句话：做什么、什么条件下不生效>
 */
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

// 本 Pass 用到的内建 op 头文件
#include "ascend/op/builtin.h"

namespace tvm {
namespace tl {
using namespace tirx;

namespace {

// PassContext 配置键，与 tilelang.transform.pass_config.PassConfigKey 一致
constexpr const char *kEnableMyPass = "tl.enable_my_pass";

// 1) 只读分析：不改 IR，只收集事实
class MyPassCollector : public StmtExprVisitor {
public:
  static MyPassInfo Collect(const PrimFunc &func) {
    MyPassCollector collector;
    collector(func->body);
    return std::move(collector.info_);
  }

private:
  void VisitStmt_(const ForNode *op) override {
    // 记录循环上下文 ...
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitExpr_(const CallNode *op) override {
    // 匹配目标调用 ...
    StmtExprVisitor::VisitExpr_(op);
  }
  MyPassInfo info_;
};

// 2) 改写：只重建必须改的节点
class MyPassRewriter : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func, const MyPassInfo &info) {
    if (info.NothingToDo()) {
      return func;
    }
    MyPassRewriter rewriter(info);
    func.CopyOnWrite()->body = rewriter(func->body);
    return func;
  }

private:
  explicit MyPassRewriter(const MyPassInfo &info) : info_(info) {}

  const MyPassInfo &info_;
};

}  // namespace

using namespace tirx::transform;

// 3) Pass 函数：opt_level 固定为 0，名字是 "tl." + 函数名
tvm::transform::Pass MyPass() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const PassContext &ctx) -> PrimFunc {
    const bool enabled =
        ctx->GetConfig<Bool>(kEnableMyPass, Bool(false)).value();
    if (!enabled) {
      return func;
    }
    MyPassInfo info = MyPassCollector::Collect(func);
    return MyPassRewriter::Rewrite(func, info);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.MyPass", {});
}

// 4) FFI：名字是 "tl.transform." + Python 侧调用的函数名
TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.MyPass", MyPass);
}

}  // namespace tl
}  // namespace tvm
```

### 11.2 Python 包装模板

```python
def MyPass():
    """<一句话说明。>

    Returns
    -------
    fpass : tvm.transform.Pass
        The result pass
    """
    return _ffi_api.MyPass()  # type: ignore
```

```python
# tilelang/transform/pass_config.py
    TL_ENABLE_MY_PASS = "tl.enable_my_pass"
    """<含义与默认值>"""
```

```python
# tilelang/ascend/pipeline.py
    if allow_my_pass(pass_ctx=pass_ctx):
        mod = ascend_transform.MyPass()(mod)
```

### 11.3 参考文件索引

| 文件 | 用途 |
| --- | --- |
| `tilelang/engine/lower.py` | `tilelang.lower` 入口 |
| `tilelang/backend/module.py` | 后端与流水线登记 |
| `tilelang/backend/pass_pipeline/pipeline.py` | `PassPipeline` 定义 |
| `tilelang/backend/README.md` | 后端架构与职责边界 |
| `tilelang/ascend/pipeline.py` | Ascend 流水线（Pass 顺序） |
| `tilelang/transform/__init__.py`、`tilelang/ascend/transform/__init__.py` | Pass 的 Python 包装 |
| `tilelang/transform/pass_config.py` | `PassConfigKey` |
| `3rdparty/tvm/include/tvm/ir/transform.h` | Pass、PassContext、`CreateModulePass` |
| `3rdparty/tvm/include/tvm/tirx/transform.h` | `CreatePrimFuncPass` |
| `3rdparty/tvm/src/tirx/ir/transform.cc` | PrimFunc Pass 的执行方式、`PassEnabled` |
| `3rdparty/tvm/include/tvm/tirx/stmt.h`、`expr.h` | IR 节点定义 |
| `3rdparty/tvm/include/tvm/tirx/stmt_functor.h` | visitor、mutator、`Substitute`、`PostOrderVisit` |
| `src/transform/common/` | 通用工具头 |
| `src/ascend/transform/mark_scalar_dcache_bypass.cc` | 第 4 章的案例 |
| `src/ascend/transform/merge_ub_allocations.cc` | 带参数、读配置的 Pass 写法 |
| `src/ascend/transform/auto_schedule/dependency_analysis.cc` | 区域重叠证明模板 |
| `src/cuda/transform/annotate_device_bound_tma_copies.cc` | 重建 Call 并修改注解的写法 |
| `testing/ascend/_ir.py`、`tilelang/testing/ir.py` | 测试辅助 |
| `docs/developer_guide/cpp_style.md`、`testing_style.md` | 代码风格与测试风格 |
| `docs/tools/lower_trace.md` | IR Lower Trace |
| `docs/tutorials/debug_tools_for_tilelang.md`、`logging.md` | 调试工具与日志 |
| `CONTRIBUTING.md` | PR 流程、测试策略、lint |

### 11.4 练习

1. **读 trace。** 用 `TL_LOWER_TRACE=terminal` 跑一个带 `T.copy` 的 kernel，找出 `tl.tileop.ascend_copy` 在哪个 Pass 之后变成了 `tl.ascend_copy_gm_to_ubuf`。
2. **写一个改写 Pass。** 给所有 `extent` 为常量 1 的 `For` 循环加一条注解（例如 `"tl.single_trip"`），其它情况原样返回。
3. **给练习 2 补测试。** 至少覆盖：被注解的正例、`extent` 不为 1 时不生效、幂等。
4. **加开关。** 为练习 2 增加 `PassConfigKey` 开关，默认关闭，并接入流水线。

完成后对照第 10 章的清单自查一遍。
