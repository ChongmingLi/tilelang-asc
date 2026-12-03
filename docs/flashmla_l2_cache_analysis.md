# FlashMLA L2 Cache 优化分析

分析对象：`examples/ascend/flashmla/kernel.py`（Ascend 950DT / dav-3510）。
相关背景：[l2_cache_ctrl_full_chain.md](l2_cache_ctrl_full_chain.md)（策略值语义与全链路）、[README_l2_cache_full_chain.md](../examples/ascend/README_l2_cache_full_chain.md)（950DP 实测数据）。

## 结论速览

1. 全算子只有 **一个** L2 决策变量 `gather_cache_policy`，只作用于 **KV gather**；源码 5 处 `T.copy`，编译期按配置只保留 1 处生效。
2. prefill 恒用 `normal_lv`(1)；decode 默认 `notalloc_clean`(5)，仅当 `reuse_cache` 判定成立时切回 1。
3. 其余搬运全部依赖默认值：Q/Indices/Sink 载入 → 0，O/Max/LSE 写回 → 4（ST 默认，已是最优）。
4. 与 950DP 实测吻合：容量内驻留收益 1.66–1.69×，无复用时各策略差 ≤3%；但 `reuse_cache` 的 8 MiB 阈值相对实测 L2（64–128 MiB）偏保守。
5. 主要可改进点：阈值/分段策略，而不是换枚举值。

## 1. 决策点源码

```python
# kernel.py:42,57
decode = kv_format != "bf16"
gather_cache_policy = "normal_lv" if not decode or cache_hint else "notalloc_clean"
```

该变量被传入 KV gather 的每次 DMA（每 64 个 token 一个 chunk，`nb0 = topk // 64`）：

```python
# kernel.py:305-308（decode 主 KV 分支）
T.copy(
    main_pairs[safe_lo, :n_burst, :],
    raw8[i * 2 : i * 2 + n_burst, :528],
    l2_cache_ctrl=gather_cache_policy,
)
```

5 处出现位置：`kernel.py:260 / 275 / 292 / 308 / 324`，分属四个互斥分支（fp4-extra、fp4-main、fp8-extra、fp8-main、prefill），**每个编译变体只有 1 处真正下发**。

## 2. 策略分布

| 调用点 | 路径 | 值 | 依据 |
|---|---|---|---|
| KV gather（唯一显式） | GM→UB | prefill 1；decode 5（`cache_hint=1` → 1） | `kernel.py:57` |
| Q 加载 `kernel.py:460` | GM→L1 | 0（未传） | 每 block 只读一次，无复用 |
| Indices / Sink | GM→UB | 0（未传） | 确定性小流式读 |
| O `kernel.py:663`、LSE `:597`、Max `:596` | UB→GM | 4（store 默认） | 写一次不再读，`NOTALLOC_CLEAN` 免回写 |
| L0C 结果 `dual_copy` `:534/:652` | L0C→UB | 无此参数 | 不过 L2；故 L0C→GM 默认值问题与本算子无关 |

## 3. 取值理由

| 值 | 语义 | 用在 | 为什么是它 |
|---|---|---|---|
| 1 `NORMAL_LAST_VICTIM` | 分配 L2，低替换优先级 | prefill、decode 高复用 | 全命中区（KV 4–32 MiB ≪ 实测 L2），保留有净收益；不选 2 是因为容量内 0/1/2 实测差 <1–4%，PERS 只多出“挤不走、需清理”的风险 |
| 5 `NOTALLOC_CLEAN` | 不分配，已有同地址行标 Clean | decode 默认 | 528B 随机 gather 命中率不可控，分配会挤掉 Q/O 热数据；比 4 多“把命中行标 Clean”，正好匹配只读语义 |
| 0 `NORMAL_FV` | 分配 + 优先淘汰 | Q/Indices/Sink | 仍要付 L2 分配开销；这些数据一次用完，默认值足够 |
| 4（ST 默认） | 不分配，免回写 | O/Max/LSE | 输出单向写、之后不读，`NOTALLOC_CLEAN` 已是最优，无需显式指定 |

被排除的取值：`6 DROP`（主动作废他人数据）、`2 PERS`（无回收手段）、`12 WT_SHARE_FV`（本场景无核间写后即读）。

## 4. 复用判定

```python
# testing.py:68-73
reuse_cache = (
    nbytes <= 8 * 1024**2                                  # KV 总量装得下
    and nq * (param.topk + etopk) >= 4 * ntokens           # 平均复用 ≥ 4 次
    and main.topk_length is None                           # 无变长序列
    and (extra is None or extra.topk_length is None)
)
```

`cache_hint=int(reuse_cache)` → `kernel.py:57`。本质是“**装得下 + 复用够多 + 地址规则**”三条同时成立，才把 KV 留在 L2。

## 5. 与 950DP 实测的对齐

| 观察 | 实测 | 对 FlashMLA 的含义 |
|---|---|---|
| 容量内驻留收益 | 4–64 MiB 时 `normal_*` 比 `notalloc_*` 快 1.66–1.69×（1.66 ≈ 2.31 TB/s L2 ÷ 1.39 TB/s HBM） | prefill 的 `normal_lv` 有充分依据 |
| 容量拐点 | 64–128 MiB 之间，收益降到 1.25× | 8 MiB 阈值只用到容量的 ~1/8，偏保守 |
| 无复用开销 | stream 场景各策略差 1.7–3%，`notalloc_*` 最快 | decode 默认 5 的方向正确 |
| 0/1/2 差异 | 容量内 <1–4% | 选 1 而非 2 不损失收益 |

## 6. 可改进点

1. **阈值保守**：`nbytes <= 8 MiB` 约等于 15.9K token；中等规模 KV（8–64 MiB）一律放弃驻留。是否放开取决于 topk 索引局部性，需按 `ntokens` 扫描实测，不能用容量直接外推。
2. **二值开关**：只有全局 1 / 全局 5，没有“仅保留高频前缀”的分段能力。若索引呈“固定前缀 + 随机尾部”，可按 `lo` 区间在同一 macro 内分两段取策略。
3. **`cache_hint` 无反馈**：未利用 profiler 的 L2 命中率做自适应。
4. **风险未验证**：5 的“已有行标 Clean”若该行原为 Dirty（他核刚写），是否丢数据无仓库内证据（[§11](l2_cache_ctrl_full_chain.md#L431)）；decode 多核并发 gather 会踩到该场景，需硬件确认。

## 7. 验证建议

- 固定 `nq/topk`，扫 `ntokens`（或 `nk`）穿过 8 MiB、32 MiB、64 MiB、128 MiB 四个点，比较 `cache_hint=0/1` 的 kernel 时间与 msprof `aiv_gm_to_ub_bw`，找出真实衰减点。
- 同一组数据同时跑 prefill，确认其 1 的收益与 decode 1 的收益量级差异（前者顺序读，后者随机 gather）。
- 关注 `notalloc_clean` 在多核并发下是否出现异常（数据错误或性能反常），对应第 6 节第 4 条。
