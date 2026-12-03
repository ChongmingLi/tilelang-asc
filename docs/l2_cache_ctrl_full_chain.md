# `l2_cache_ctrl` 从 Python 关键字到昇腾 L2 控制器字段的完整链路

> 基于 `tilelang-asc` 仓库与 `asc-devkit`（CANN 9.2 c_api/tensor_api 源码库）的联合源码考证。
> 分析对象：FlashMLA Ascend 算子（`examples/ascend/flashmla/`，目标硬件 dav-3510 / 昇腾 A5）。

## 0. 阅读指南

### 0.1 证据等级标注

| 标注 | 含义 |
|---|---|
| 【源码确认】 | 由 tilelang-asc 仓库源码直接证明 |
| 【源码确认·工具链】 | 由 asc-devkit 仓库（CANN 工具链源码/文档）直接证明 |
| 【基于代码的推断】 | 由代码结构合理推断，但无直接源码文本证明 |
| 【未验证】 | 现有两仓库无法证明，需硬件实验或芯片团队确认 |

### 0.2 链路总览

```mermaid
flowchart LR
    A["Python API<br/>T.copy(..., l2_cache_ctrl=)"] --> B["字符串归一化为 int<br/>_L2_CACHE_CTRL_MAP"]
    B --> C["TIR annotations<br/>call 上持久的 int 编码"]
    C --> D["C++ TileOp 解码<br/>DecodeAscendCopyAnnotations"]
    D --> E["Lower 按 DMAPath 注入<br/>builtin call 参数 + 路径默认值"]
    E --> F["Codegen<br/>static_cast&lt;asc_load/store_l2_cache_mode&gt;"]
    F --> G["AscendC / PTO 指令<br/>bisheng 编码进 DMA 描述符"]
    G --> H["L2 控制器硬件行为<br/>分配/驱逐策略"]
```

核心设计：**命名只在 Python 边界存在，IR 及以下全部是整数**；C++ 端不做字符串解析，最终值作为编译期常量直接编进设备指令的控制字段。

### 0.3 一个必须先澄清的命名问题

FlashMLA 算子里没有 `l2_cache_hint` 这个参数名。`l2_cache_hint` 是 CUDA/cutedsl 路径的参数（`tilelang/contrib/cutedsl/cpasync.py:218`）。Ascend 后端对应的参数叫 **`l2_cache_ctrl`**，而 FlashMLA kernel 对外暴露的是更上层的编译期开关 **`cache_hint`**。

完整传递关系：`cache_hint` → `gather_cache_policy` → `T.copy(..., l2_cache_ctrl=...)`。

---

## 1. 第 1 层：Python API —— 命名空间与归一化

### 1.1 两个入口

- `T.copy`：`tilelang/ascend/language/copy_op.py:237`，`l2_cache_ctrl: int | str | None = None`，作用于 GM↔L1 与 UB↔GM 的 DMA 路径（docstring 见 `copy_op.py:286-289`）
- `T.dual_copy`：`tilelang/ascend/language/copy_op.py:58`，`l2_cache_ctrl: int | str = 0`，**只作用于 UB→GM store 段**（FlashMLA 的 dual_copy 全是 L0C→UB 片上搬运，因此没用到该参数）

### 1.2 LD/ST 两套命名空间（tilelang 侧表）

【源码确认】`tilelang/ascend/language/copy_op.py:169-197`：

| 语境 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8-11 | 12-15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LD**（GM→UB / GM→L1） | NORMAL_FV | NORMAL_LV | NORMAL_PERS | NORMAL_PREF | NOTALLOC_KEEP | NOTALLOC_CLEAN | NOTALLOC_DROP | —（空洞） | IDS_* | EXCLUSIV_* | INVALID |
| **ST**（UB→GM / L0C→GM） | NORMAL_FV | NORMAL_LV | NORMAL_PERS | NORMAL_RED | NOTALLOC_CI | NOTALLOC_PW | NOTALLOC_PI | NOTALLOC_RED | WBH_* | WTS_* | — |

**同一个整数在 load/store 语境下含义不同**——例如 4 在 LD 叫 `NOTALLOC_KEEP`，在 ST 叫 `NOTALLOC_CI`。此双表结构由 Python 表与 C++ `kNames` 表（见 §5.2）独立印证。

> 注意：§6 将证明 tilelang 这张 ST 表的部分命名与 dav-3510 权威定义存在偏差，且部分值在该硬件上不存在。

### 1.3 归一化函数

【源码确认】`copy_op.py:202-227`：

```python
key = value.upper()                    # 大小写不敏感
if key in _L2_CACHE_CTRL_MAP:          # 精确匹配
    return _L2_CACHE_CTRL_MAP[key]
for map_key, map_val in ...:           # 后缀匹配
    if key.endswith(map_key): ...
```

三个细节：

1. **后缀匹配**让 `"L2_CACHE_HINT_NORMAL_FV"`（CUDA 风格拼写）也能命中 `NORMAL_FV`——这是 Ascend 侧 API 对其他后端习惯拼写的吸收
2. 归一化发生在 `copy_op.py:352-356`，且**两条传参路径都会被处理**：keyword 写入 `ann`，`annotations` dict 里的值优先（353 行 `not in ann` 检查），随后统一过 `_normalize_l2_cache_ctrl`
3. `testing/ascend/language/test_tilelang_ascend_copy.py:7-26` 专门锁定这个契约：keyword 路径与 annotations 路径到达 tile op 时必须是同一个 int（`"NORMAL_FV"` → 0）

### 1.4 校验缺口（Python 层）

【源码确认】`copy_op.py:215-219` 中 `if isinstance(value, int): return value`——**裸 int 直通，无范围校验**。`l2_cache_ctrl=99` 不会被 Python 层拦截。

---

## 2. 第 2 层：TIR 编码

`T.copy` trace 成 `tl.tileop.ascend_copy` call，`l2_cache_ctrl` 作为 annotations 项挂在 call 上。

【源码确认】`src/ascend/op/copy.cc:1196-1199` 的注释明确设计意图：

> *The annotations map on the Call stays the durable encoding; both AscendCopy constructors funnel through here so the two parse paths cannot diverge.*

即：**annotations dict 是持久编码**，Python 已归一化的 int 在整个 IR 阶段不再变化。后续所有 pass（调度、同步、版本化）都不需要理解策略语义，只是搬运这个整数。

---

## 3. 第 3 层：C++ TileOp 解码

### 3.1 唯一解码入口

【源码确认】`DecodeAscendCopyAnnotations`，`src/ascend/op/copy.cc:1200-1219`：

```cpp
node->l2_cache_ctrl = std::nullopt;
if (auto val = node->annotations.Get("l2_cache_ctrl")) {
  if (const auto *int_val = val->as<IntImmNode>()) {
    node->l2_cache_ctrl = Integer(int_val->value);   // 只接受 IntImm
  }
}
```

`as<IntImmNode>()`：**非整数一律静默丢弃**（变 nullopt 走默认值）。Python 边界已保证归一化，这里只查 int 是安全且高效的。

### 3.2 取值器与路径默认值

【源码确认】`src/ascend/op/copy.h:29-54`：

```cpp
Optional<Integer> l2_cache_ctrl; // "l2_cache_ctrl"; defaults differ per path

int L2CacheCtrlOr(int default_value) const {
  if (l2_cache_ctrl.defined()) {
    return static_cast<int>(l2_cache_ctrl.value()->value);
  }
  return default_value;
}
```

注释写明默认值语义（`copy.h:45-48`）：*GM loads default to 0, UB->GM stores to NOTALLOC_KEEP*。

> ⚠️ **此处注释有命名错误**【源码确认·工具链佐证】：ST 侧数值 4 的权威名是 `NOTALLOC_CLEAN`（asc-devkit `include/c_api/defs/enum.h:30`），`NOTALLOC_KEEP` 是 LD 侧 4 的名字。详见 §7.2。

---

## 4. 第 4 层：Lower —— 按 DMAPath 注入 builtin 参数

【源码确认】`LowerDMACopy`（`src/ascend/op/copy.cc:407` 起）按 `GetDMAPath(src, dst)` 分派，`l2_cache_ctrl` 注入位置因路径而异：

| DMA 路径 | builtin 签名位置 | 注入点（IR arg 下标） | **默认值** | 源码 |
|---|---|---|---|---|
| GM→UB | `builtin.h:276-278` | arg[8] | **0** | `copy.cc:452, 528-531` |
| UB→GM | `builtin.h:279-283` | arg[5] | **4**（`kStoreDefaultL2CacheCtrl`） | `copy.cc:533-536` |
| GM→L1 | `builtin.h:296-302` | arg[4] | **0** | `copy.cc:636` |
| L0C→GM | `builtin.h:307-310` | arg[7] | **0** | `copy.cc:916-932` |

UB→GM 默认值的定义（`copy.cc:533-536`）：

```cpp
constexpr int kStoreDefaultL2CacheCtrl = 4;
PrimExpr store_l2_cache_ctrl = I(op.L2CacheCtrlOr(kStoreDefaultL2CacheCtrl));
```

两个关键结论：

1. **L2 控制只存在于"跨 GM 边界"的路径**。片上搬运——L1→L0A/L0B（MTE1）、L0C→UB（Fixpipe）、UB→L1（MTE3）——的 builtin 根本不带这个参数。物理上 L2 只位于 GM 与片上 SRAM 之间，这是硬件拓扑在 API 形状上的直接反映。
2. **路径默认值不对称**：load 默认 0（正常分配），UB→GM store 默认 4（不分配 L2），L0C→GM 默认 0。tilelang 的默认立场是：读入按正常缓存语义，UB→GM 写出默认绕开 L2 分配（写出数据通常不会再被本核读到）。§8 证明 FlashMLA 直接继承了这个立场。

### 4.1 非 DMA 路径

【源码确认】`copy.cc:1180-1186`：`IsInsideSimtVF` 或 local buffer 的 copy 走 `LowerAscendNormalCopy`（普通标量/向量 load-store），**没有 L2 策略**——只有真 DMA 才有 cache 控制。

---

## 5. 第 5 层：Codegen 双路线

### 5.1 AscendC 路线（默认）

【源码确认】`src/ascend/codegen/codegen_ascend.cc` 共 4 处生成，全部是 `static_cast` 到 AscendC 运行时枚举：

| 生成调用 | cast 类型 | 行号 |
|---|---|---|
| `asc_copy_gm2ub_align(..., static_cast<asc_load_l2_cache_mode>(N), ...)` | load | `codegen_ascend.cc:1443` |
| `asc_copy_ub2gm_align(..., static_cast<asc_store_l2_cache_mode>(N), ...)` | store | `codegen_ascend.cc:1458` |
| `asc_copy_gm2l1_nd2nz/dn2nz(..., static_cast<asc_load_l2_cache_mode>(N), ...)` | load | `codegen_ascend.cc:1495` |
| `asc_copy_l0c2gm(..., static_cast<asc_store_l2_cache_mode>(N), ...)` | store | `codegen_ascend.cc:1539` |

**这条路线不做任何范围校验**，`static_cast` 原样透传。结合 §1.4 的 Python int 直通，`l2_cache_ctrl=99` 会一路走到 `static_cast<asc_load_l2_cache_mode>(99)`。

### 5.2 PTO 路线（可选）

【源码确认】`src/ascend/codegen/codegen_pto.cc`：

| 路径 | 生成形式 | 校验 | 行号 |
|---|---|---|---|
| GM→UB | `pto.mte_gm_ub(src, dst, N, ...)` —— 裸十进制 | `ICHECK 0≤N<16` | `3076-3106` |
| GM→L1 | `..., ctrl=(N, ...)` —— 裸十进制 | `ICHECK 0≤N<16` | `4036-4064` |
| UB→GM | `pto.mte_ub_gm(..., l2_cache="...")` —— **助记符字符串** | `kNames[N]` 查表 + 区间检查 | `3170`，表在 `351-366` |
| L0C→GM | `pto.mte_l0c_gm(..., N, ...)` —— 裸十进制 | **无** | `4731-4732, 4767-4769` |

ST 侧的 C++ 名称表（`codegen_pto.cc:351-366`）恰好 16 项、索引 0..15：

```cpp
static const char *const kNames[] = {
    "nmfv",  "nmlv",  "nmprs",  "nmred",  "naci",   "napw",
    "napi",  "nared", "wbhfv",  "wbhlv",  "wbhprs", "wbhred",
    "wtsfv", "wtslv", "wtsprs", "wtsred",
};
```

这是 tilelang 仓库内最强的"编码域为 4-bit"结构性证据：表长度与 `ICHECK_LT(value, 16)` 共同锁定域宽。

同一个整数在 PTO 下有三种表达（整数、助记符、无校验整数），说明 PTOAS 接口本身接受多种编码形式；四条路径共用同一份 `[0,15]` 语义域（除 L0C→GM 缺少断言）。

---

## 6. 第 6 层：工具链权威定义（asc-devkit 证据）

> 本节全部证据来自 `d:\Jimmy\workSpace\asc-devkit`（CANN 9.2 c_api/tensor_api 源码库）。此前仅有 tilelang-asc 仓库时，本层各项均为【未验证】；引入 devkit 后全部升级为【源码确认·工具链】。

### 6.1 枚举权威定义

【源码确认·工具链】`asc-devkit/include/c_api/defs/enum.h:17-32`，全仓库唯一定义，无 arch 宏分叉：

```cpp
enum class asc_load_l2_cache_mode : uint8_t {
    NORMAL_FIRST_VICTIM = 0,
    NORMAL_LAST_VICTIM  = 1,
    NORMAL_PERSISTENT   = 2,
    NOTALLOC_KEEP       = 4,
    NOTALLOC_CLEAN      = 5,
    NOTALLOC_DROP       = 6
};

enum class asc_store_l2_cache_mode : uint8_t {
    NORMAL_FIRST_VICTIM   = 0,
    NORMAL_LAST_VICTIM    = 1,
    NORMAL_PERSISTENT     = 2,
    NOTALLOC_CLEAN        = 4,
    WT_SHARE_FIRST_VICTIM = 12
};
```

tensor_api 侧还有一份带 `__NPU_ARCH__ == 3510` 守卫的镜像定义（`asc-devkit/include/tensor_api/arch/cache_control/cache_control.h:32-46`，守卫在 `:24`），数值完全一致——**直接锁定 dav-3510（昇腾 A5，FlashMLA 的目标 arch）适用性**。

**关键结论：dav-3510 硬件只支持这 6+5 个值。** LD 侧值 3、7 是空洞；ST 侧 8-11、13-15 除 12 外不存在。

### 6.2 include 链（tilelang → 工具链的衔接）

【源码确认】tilelang 生成的每个 kernel 前导头固定为 `#include <tl_templates/ascend/common.h>`（`codegen_ascend.cc:351`）；`src/tl_templates/ascend/common.h:6` → `#include "c_api/asc_simd.h"`。bisheng 调用不传任何 `-I`，只传 `-O2 -fPIC -std=c++20 -mllvm -cce-aicore-dcpreload-args=false --npu-arch=dav-3510`（`tilelang/contrib/bisheng.py:133-136`），因此 `c_api/asc_simd.h` 从 bisheng 自带 include 搜索路径解析，枚举定义即来自 §6.1 的头文件。

### 6.3 函数签名逐参数对齐

【源码确认·工具链】`asc-devkit/include/c_api/vector_datamove/vector_datamove.h:1202-1205`（标注 `@archs 3510`）：

```cpp
__aicore__ inline void asc_copy_gm2ub_align(
    __ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t burst_count, uint32_t burst_len,
    uint8_t left_padding_num, uint8_t right_padding_num, bool enable_constant_pad,
    asc_load_l2_cache_mode l2_cache_mode, uint64_t src_stride, uint32_t dst_stride);
```

与 tilelang codegen 生成的调用逐参数对齐。它是编译器内建（`__aicore__ inline`），由 bisheng/cce 直接下沉为硬件搬运指令；tensor_api 实现层（`asc-devkit/impl/tensor_api/arch/vector/gm_to_ub/copy_impl/instruction.h:50-53`）也只是原样转发 cache_mode。

### 6.4 指令级证据：uint8_t 立即数操作数

【源码确认·工具链】三份证据：

1. **stub 捕获**：`asc-devkit/tests/api/c_api/stub/cce_stub.h:1313-1328`（GM→UB）与 `:1374-1389`（UB→GM），以 **`uint8_t` 指令操作数**记录 l2_cache_mode
2. **指令级单测**：`asc-devkit/tests/api/c_api/npu_arch_9201/vector_datamove/test_copy_gm_to_ub_align_instr.cpp:40, 65` 断言 `l2_cache_mode == 0U`
3. **API 文档**：`vector_datamove.h:1194-1195` 注明参数为 `asc_load_l2_cache_mode enumerator that selects the L2 Cache management policy`

结论：**枚举值就是指令操作数的立即数，编译期定死，无运行时语义**。

【基于代码的推断】位域宽度 4-bit（PTO `<16` 检查 + 最大合法值 12 佐证）；具体 bit 偏移属于专有 ISA 编码，两仓库不可见。

### 6.5 每条 DMA 路径的合法值子集（3510 函数文档约束）

【源码确认·工具链】：

| 路径 | dav-3510 支持值 | 文档证据 | FlashMLA 取值 |
|---|---|---|---|
| GM→UB (`asc_copy_gm2ub_align`) | 全部 6 个 LD 值（0,1,2,4,5,6） | `docs/zh/api/SIMD-API/c_api/vector_datamove/asc_copy_gm2ub_align/asc_copy_gm2ub_align_arch_3510.md:156` | KV gather：1 或 5 ✓ |
| GM→L1 (`asc_copy_gm2l1_nd2nz/dn2nz`) | **仅 0,1,2,4**（NOTALLOC_KEEP 是唯一 NOTALLOC） | `docs/zh/api/SIMD-API/c_api/cube_datamove/cube_compute_load/asc_copy_gm2l1_nd2nz_arch_3510.md:101` | Q 加载默认 0 ✓ |
| UB→GM (`asc_copy_ub2gm_align`) | 5 个 ST 值（0,1,2,4,12） | `docs/zh/api/SIMD-API/c_api/vector_datamove/asc_copy_ub2gm_align/asc_copy_ub2gm_align_arch_3510.md:173` | 输出默认 4 ✓ |
| L0C→GM (`asc_copy_l0c2gm`) | **仅 0,1,2,4** | `docs/zh/api/SIMD-API/c_api/cube_datamove/cube_compute_store/asc_copy_l0c2gm_arch_3510.md:182` | （未用此路径） |

注意 GM→L1 的约束：如果给 Q 加载传 5（NOTALLOC_CLEAN），就超出合法子集——tilelang 不做此校验。

---

## 7. 第 7 层：硬件语义（官方文档逐值定义）

### 7.1 枚举值语义表

【源码确认·工具链】来自 `asc-devkit/docs/zh/api/SIMD-API/c_api/defs/enum/asc_load_l2_cache_mode.md:63-75` 与 `asc_store_l2_cache_mode.md:48-59`：

| 值 | LD 名 | ST 名 | 官方语义 |
|---|---|---|---|
| 0 | NORMAL_FIRST_VICTIM | 同名 | 启用 L2，新行标记**高替换优先级**（替换时最先淘汰） |
| 1 | NORMAL_LAST_VICTIM | 同名 | 启用 L2，新行标记**低替换优先级**（尽量保留） |
| 2 | NORMAL_PERSISTENT | 同名 | 启用 L2，**驻留模式**：只能被其他驻留行替换 |
| 4 | NOTALLOC_KEEP | **NOTALLOC_CLEAN** | LD：不分配 L2，直读 GM，已有行状态不变。ST：不分配 L2，已有同地址行保留并标 Clean（淘汰时直接丢弃不回写） |
| 5 | NOTALLOC_CLEAN | —（LD 独有） | 不分配 L2，已有同地址行保留并标 Clean |
| 6 | NOTALLOC_DROP | —（LD 独有） | 不分配 L2，已有同地址行**直接丢弃** |
| 12 | — | WT_SHARE_FIRST_VICTIM | 直写（write-through）+ Shared 状态 + 高替换优先级 |

Clean/Dirty 概念（两份枚举文档末尾均给出定义）：

- **Clean（干净）**：该 Cache Line 未被标记为需要回写，被替换时可直接丢弃，无需回写 GM
- **Dirty（脏）**：该 Cache Line 包含尚未回写 GM 的修改数据，被替换时需要先回写

### 7.2 与 tilelang 映射表的对照结论（三处偏差）

【源码确认】+【源码确认·工具链】交叉对照：

1. **LD 侧 0/1/2/4/5/6 完全吻合**（NORMAL_FV/LV/PERS、NOTALLOC_KEEP/CLEAN/DROP 数值与名字都对）
2. **ST 侧数值 4 的名字偏差**：tilelang 叫 `NOTALLOC_CI`（`copy_op.py:190`），dav-3510 权威名是 `NOTALLOC_CLEAN`（`enum.h:30`）。数值 4 本身无误，PTO 助记符 `kNames[4]="naci"` 中的 "ci" 来源可疑
3. **tilelang 表是超集**：LD 的 3（NORMAL_PREF）/7/8-11（IDS_*）/12-15（EXCLUSIV_*）、ST 的 3/5/6/7/8-11（WBH_*）/13-15 在 dav-3510 c_api 枚举中**不存在**。配合 §1.4/§5.1 的"int 直通 + AscendC 路线无范围校验"，写入这些值会 `static_cast` 出无名枚举值——属于真实可触发的错误配置路径

### 7.3 两个默认值的最终核实

| 默认值 | 数值 | 权威语义 | 证据 |
|---|---|---|---|
| UB→GM 默认（`copy.cc:534`） | 4 | ST **NOTALLOC_CLEAN**：写出不占 L2，已有同地址行标 Clean 免回写 | `enum.h:30` |
| L0C→GM 默认（`copy.cc:924`） | 0 | ST NORMAL_FIRST_VICTIM，合法子集 {0,1,2,4} 内 | `l0c2gm_arch_3510.md:182` |

- `copy.h:47` 注释"UB->GM stores to NOTALLOC_KEEP"可下定论：**名字错误**（KEEP 是 LD 侧 4 的名字；ST 侧 4 是 NOTALLOC_CLEAN）
- 两个默认的不对称（MTE3 写出绕 L2、Fixpipe 写出正常分配）在 tilelang 仓库内无任何解释文字，是否有意为之属【未验证】；但对 FlashMLA 无影响（见 §8.3）

---

## 8. FlashMLA 算子的实际使用

### 8.1 参数入口与策略决策

【源码确认】`examples/ascend/flashmla/kernel.py:31`（参数 `cache_hint=0`）与 `:57`（唯一决策点）：

```python
gather_cache_policy = "normal_lv" if not decode or cache_hint else "notalloc_clean"
```

| 场景 | cache_hint | 策略 | 数值 |
|---|---|---|---|
| prefill（bf16） | 任意 | `normal_lv` | 1 |
| decode | 0（默认） | `notalloc_clean` | 5 |
| decode | 1 | `normal_lv` | 1 |

策略取值由 `testing.py:68-73` 的 `reuse_cache` 启发式自动决定（`testing.py:89` 传入 `cache_hint=int(reuse_cache)`）：

```python
reuse_cache = (
    nbytes <= 8 * 1024**2                                  # KV 总量 ≤ 8 MiB，L2 装得下
    and nq * (param.topk + etopk) >= 4 * ntokens           # 平均每个 token 被访问 ≥ 4 次
    and main.topk_length is None                            # 无变长序列
    and (extra is None or extra.topk_length is None)
)
```

三个条件合起来："**L2 装得下 + 复用次数够多 + 访问模式规则**"——只有满足时把 KV 留在 L2 才是净收益。

### 8.2 逐条 T.copy 归位

kernel 内共 28 处 `T.copy`/`T.dual_copy`，l2_cache_ctrl 的实际分布：

| 调用点 | 路径 | 策略来源 | 最终值 |
|---|---|---|---|
| **KV gather × 5**（`kernel.py:257/272/289/305/321`，集中在 `gather_kv` macro） | GM→UB | 显式 `gather_cache_policy` | prefill→1，decode→5（cache_hint=1 时→1） |
| Q 加载（`kernel.py:460, 526`） | GM→L1 | 未传 → `L2CacheCtrlOr(0)` | 0 |
| Sink（`kernel.py:444`）、Indices（`:200-203`） | GM→UB | 未传 → 0 | 0 |
| **输出 O 写回**（`kernel.py:663`）、Max/LSE（`:596-597`） | UB→GM | 未传 → **store 默认 4** | 4（ST NOTALLOC_CLEAN） |
| nz→kv_l1（`:520-522`）、s→s_l1（`:575`） | UB→L1 | 片上 | 无此参数 |
| kv_l1→bq/bv（`:531-532, 641-648`） | L1→L0B | 片上 | 无此参数 |
| dual_copy cq→p / cpv→out（`:534, 652`） | L0C→UB | 片上 | 无此参数 |

为什么只有 `gather_cache_policy` 一个变量：**全算子只有 KV gather 需要策略决策**——它是唯一"既跨 GM 边界、又存在复用收益不确定性"的搬运。Q/Indices 是确定性流式读（默认 0 足够），输出是单向写出（store 默认 4 已是最优），片上搬运根本不过 L2。

### 8.3 FlashMLA 不经过 L0C→GM

【源码确认】所有 L0C 结果都走 `T.dual_copy` → UB（`kernel.py:534, 652`），最终由 UB→GM 写 O/Max/LSE。且 L0C→UB 的 builtin 有 28 个参数、**不含任何 l2 字段**（`copy.cc:790-816`）。因此 §7.3 中 L0C→GM 默认值 0 的问题对 FlashMLA 无实际影响。

FlashMLA 里实际生效的只有两个值：KV gather 的 **1 或 5**（LD），输出写回的 **4**（ST 默认）。

### 8.4 取值的语义学解释

【源码确认·工具链】（语义）+【源码确认】（取值）：

| FlashMLA 调用点 | 值 | dav-3510 权威语义 | 设计意图 |
|---|---|---|---|
| prefill KV gather | 1 | NORMAL_LAST_VICTIM：KV 进 L2 且**尽量保留到最后** | 服务 reuse_cache 判定的"重复读"场景 |
| decode KV gather 默认 | 5 | NOTALLOC_CLEAN：随机 gather **不污染 L2**，已有同地址行标 Clean | decode 随机 528B/288B 记录取数，填 L2 会污染其他核热数据 |
| decode + cache_hint=1 | 1 | 同 prefill | KV 驻留 L2 供跨 query 复用 |
| Q/Indices/Sink 加载 | 0 | NORMAL_FIRST_VICTIM：流式读入但**最先被淘汰** | 不赶走 L2 里的热数据 |
| 输出 O/Max/LSE 写回 | 4 | ST NOTALLOC_CLEAN：写出不占 L2，已有行标 Clean 免回写 | 输出不再被本核读，占 L2 是净损失 |

---

## 9. 性能证据（官方最佳实践）

【源码确认·工具链】`asc-devkit/examples/02_simd_c_api/02_features/00_data_movement/00_set_l2_cache_mode/README.md` 实测数据：

- **重复读场景**：301.99MB 工作集 N 方向切 4 份后用 NORMAL_FIRST_VICTIM，L2 命中率从 **8.2% → 74.8%**（接近理论极限 75%）
- **流式场景**：双缓冲 Add 的输入用 NORMAL_FIRST_VICTIM 时，MTE2 耗时 233.869μs、**占 97.8%**——纯浪费的 L2 写入；改 NOTALLOC_KEEP 后这部分管理带宽开销消失

【原理解释】`asc-devkit/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_mode_config.md` 给出 MTE2 搬入 / MTE3+Fixpipe 搬出经过 L2 的完整流程图，并明确写入动机：**一次性数据设为不进 L2，避免替换有效数据**——这正是 FlashMLA decode 默认 NOTALLOC_CLEAN(5)、输出默认 NOTALLOC_CLEAN(4) 的理论依据。

该文档还给出了 Basic API 侧的对应接口（`GlobalTensor::SetL2CacheHint(CACHE_MODE_DISABLE)`）与量化对比方法（msopprof 的 `aiv_gm_to_ub_bw` / `aiv_main_mem_write_bw` 指标）。

---

## 10. 发现的问题与校验缺口汇总

| # | 问题 | 等级 | 证据 |
|---|---|---|---|
| 1 | `copy.h:47` 注释把 ST 默认值 4 写成 `NOTALLOC_KEEP`（应为 NOTALLOC_CLEAN） | 源码确认（注释错误，不影响生成代码） | `copy.h:45-48` + `enum.h:30` |
| 2 | tilelang ST 表中数值 4 命名为 `NOTALLOC_CI`，与权威名 `NOTALLOC_CLEAN` 不一致 | 源码确认（命名偏差，数值正确） | `copy_op.py:190` + `enum.h:30` |
| 3 | tilelang 表含 dav-3510 不存在的值（LD 3/7/8-15、ST 3/5-11/13-15） | 源码确认（超集） | `copy_op.py:169-197` + `enum.h:17-32` |
| 4 | Python 裸 int 直通无范围校验 | 源码确认 | `copy_op.py:215-219` |
| 5 | AscendC 路线 `static_cast` 无范围校验 | 源码确认 | `codegen_ascend.cc:1443` 等 |
| 6 | PTO L0C→GM 路径无 `ICHECK` 区间断言 | 源码确认 | `codegen_pto.cc:4731-4732` |
| 7 | GM→L1 合法子集仅 {0,1,2,4}，传 5 越界且无校验拦截 | 源码确认·工具链（子集）+ 源码确认（无校验） | `nd2nz_arch_3510.md:101` |

---

## 11. 证据等级总表

| 结论 | 等级 | 依据 |
|---|---|---|
| 枚举定义位置（c_api/defs/enum.h）与全部数值 | 源码确认·工具链 | `enum.h:17-32` |
| dav-3510 适用性（tensor_api 镜像 + `__NPU_ARCH__==3510` 守卫） | 源码确认·工具链 | `cache_control.h:24, 32-46` |
| NORMAL/NOTALLOC/WT_SHARE 全部枚举语义 | 源码确认·工具链 | 两份枚举文档逐值表 |
| Clean/Dirty 概念定义 | 源码确认·工具链 | 枚举文档末尾 |
| LD/ST 同值不同义（3、4、5、6、7 起分叉） | 源码确认 + 源码确认·工具链 | Python 双表 + C++ `kNames` + 权威枚举三方印证 |
| 编码域为 4-bit `[0,15]`，16 为不可编码哨兵 | 源码确认（域宽）| PTO 三处 `ICHECK_LT 16` + ST 表恰 16 项 |
| 整数即指令 uint8_t 立即数操作数，编译期定死 | 源码确认·工具链 | `cce_stub.h:1313-1328` + 指令级单测 |
| 具体指令 bit 偏移（ISA 编码细节） | 未验证 | 专有编码，两仓库不可见 |
| UB→GM 默认 4 = ST NOTALLOC_CLEAN（非 KEEP，也非 tilelang 命名的 CI） | 源码确认（数值）+ 源码确认·工具链（语义） | `copy.cc:534` + `enum.h:30` |
| L0C→GM 默认 0 = ST NORMAL_FV，合法子集 {0,1,2,4} | 源码确认·工具链 | `l0c2gm_arch_3510.md:182` |
| L0C→GM 与 UB→GM 默认不对称的原因 | 未验证 | 仓库内无解释文字 |
| FlashMLA 各 T.copy 的取值分布（KV gather 1/5、输出 4、其余 0/无参数） | 源码确认 | `kernel.py` 各行（§8.2 表） |
| reuse_cache 启发式三条件 | 源码确认 | `testing.py:68-73` |
| L2 命中率 8.2%→74.8%、MTE2 占比 97.8% 等量化收益 | 源码确认·工具链（官方实测） | 最佳实践 README |
| NOTALLOC_CLEAN 标 Clean 的行若原为 Dirty，字面语义"直接丢弃"是否丢数据 | 未验证 | 文档字面与一致性要求存在张力，需硬件行为确认 |

---

## 12. 源码位置索引

### tilelang-asc（`d:\Jimmy\workSpace\tilelang-asc`）

| 文件 | 行号 | 内容 |
|---|---|---|
| `tilelang/ascend/language/copy_op.py` | 58 | dual_copy 的 l2_cache_ctrl 参数（仅 UB→GM 段） |
| | 169-197 | LD/ST 名称→整数表 |
| | 202-227 | `_normalize_l2_cache_ctrl` 归一化 |
| | 215-219 | 裸 int 直通（校验缺口） |
| | 237, 286-289 | T.copy 签名与 docstring |
| | 352-356 | 两条传参路径的归一化入口 |
| `src/ascend/op/copy.h` | 29-54 | 字段声明、`L2CacheCtrlOr`、默认值注释（含命名错误） |
| `src/ascend/op/copy.cc` | 407 | LowerDMACopy 入口 |
| | 452, 528-531 | GM→UB 注入（默认 0） |
| | 533-536 | UB→GM 注入（`kStoreDefaultL2CacheCtrl = 4`） |
| | 636 | GM→L1 注入（默认 0） |
| | 790-816 | L0C→UB builtin（28 参数，无 l2 字段） |
| | 916-932 | L0C→GM 注入（默认 0） |
| | 1165-1219 | DecodeAscendCopyAnnotations |
| | 1180-1186 | SIMT/local 路径无 L2 策略 |
| | 1196-1199 | annotations 持久编码注释 |
| `src/ascend/op/builtin.h` | 276-302, 307-310 | 4 个 copy builtin 签名 |
| `src/ascend/codegen/codegen_ascend.cc` | 351 | common.h 前导 include |
| | 1443 / 1458 / 1495 / 1539 | 4 处 static_cast 生成点 |
| `src/ascend/codegen/codegen_pto.cc` | 351-366 | ST 助记符表 kNames（16 项） |
| | 3076-3106 | PTO GM→UB（ICHECK <16） |
| | 3170 | PTO UB→GM（助记符） |
| | 4036-4064 | PTO GM→L1（ICHECK <16） |
| | 4721-4769 | PTO L0C→GM（无校验） |
| `src/tl_templates/ascend/common.h` | 6 | `#include "c_api/asc_simd.h"` |
| `tilelang/contrib/bisheng.py` | 133-136 | bisheng 编译选项（无 -I） |
| `examples/ascend/flashmla/kernel.py` | 31 | cache_hint 参数 |
| | 57 | gather_cache_policy 决策 |
| | 257/272/289/305/321 | 5 处 KV gather T.copy |
| | 444, 460, 526 | Sink / Q 加载 |
| | 534, 652 | dual_copy（L0C→UB） |
| | 575, 596-597, 663 | s→L1 / Max/LSE/O 写回 |
| `examples/ascend/flashmla/testing.py` | 68-73 | reuse_cache 启发式 |
| | 89 | cache_hint 传入 |
| `testing/ascend/language/test_tilelang_ascend_copy.py` | 7-26 | 归一化契约测试 |

### asc-devkit（`d:\Jimmy\workSpace\asc-devkit`）

| 文件 | 行号 | 内容 |
|---|---|---|
| `include/c_api/defs/enum.h` | 17-32 | **两个枚举的权威定义** |
| `include/tensor_api/arch/cache_control/cache_control.h` | 24, 32-46 | dav-3510 守卫 + tensor_api 镜像定义 |
| `include/c_api/vector_datamove/vector_datamove.h` | 1194-1205 | asc_copy_gm2ub_align 声明（@archs 3510） |
| `impl/tensor_api/arch/vector/gm_to_ub/copy_impl/instruction.h` | 50-53 | tensor_api → c_api 转发 |
| `tests/api/c_api/stub/cce_stub.h` | 1313-1328, 1374-1389 | uint8_t 指令操作数捕获 |
| `tests/api/c_api/npu_arch_9201/vector_datamove/test_copy_gm_to_ub_align_instr.cpp` | 40, 65 | 指令级断言 |
| `docs/zh/api/SIMD-API/c_api/defs/enum/asc_load_l2_cache_mode.md` | 49-75 | LD 枚举定义与逐值语义 |
| `docs/zh/api/SIMD-API/c_api/defs/enum/asc_store_l2_cache_mode.md` | 35-59 | ST 枚举定义与逐值语义 |
| `docs/zh/api/SIMD-API/c_api/vector_datamove/asc_copy_gm2ub_align/asc_copy_gm2ub_align_arch_3510.md` | 156 | GM→UB 参数说明 |
| `docs/zh/api/SIMD-API/c_api/vector_datamove/asc_copy_ub2gm_align/asc_copy_ub2gm_align_arch_3510.md` | 173 | UB→GM 参数说明 |
| `docs/zh/api/SIMD-API/c_api/cube_datamove/cube_compute_load/asc_copy_gm2l1_nd2nz_arch_3510.md` | 101 | GM→L1 合法子集 {0,1,2,4} |
| `docs/zh/api/SIMD-API/c_api/cube_datamove/cube_compute_store/asc_copy_l0c2gm_arch_3510.md` | 182 | L0C→GM 合法子集 {0,1,2,4} |
| `docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_mode_config.md` | 全文 | L2 CacheMode 优化原理与流程图 |
| `examples/02_simd_c_api/02_features/00_data_movement/00_set_l2_cache_mode/README.md` | 148-211 | 量化性能证据 |

---

## 13. 设计要点总结

1. **单一权威编码**：annotations dict 是 IR 持久编码，Python 归一化 → C++ 只读 int，两层契约由专门测试锁定
2. **命名空间隔离**：LD/ST 同值不同名（权威定义中 4 分叉：LD=NOTALLOC_KEEP，ST=NOTALLOC_CLEAN），归一化只发生在最外层
3. **路径默认值内建于 Lower**：`L2CacheCtrlOr` 让绝大多数 copy 不需要显式传参，且默认立场（store 不分配）本身就是合理的通用策略
4. **物理边界即 API 边界**：只有跨 GM 的 4 条 DMA 路径有此参数，片上路径没有
5. **编译期常量贯穿到底**：Python 参数 → IR IntImm → builtin arg → `static_cast` 或 pto 立即数，全程静态，最终成为 DMA 指令的 uint8_t 操作数
6. **工具链是语义权威**：tilelang 的名称表是超集且个别命名有偏差，实际可用值以 dav-3510 枚举与各函数文档的合法子集为准
