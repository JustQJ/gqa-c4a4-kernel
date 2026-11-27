# quant_flash_attn C4A4 三种 KV 缓存布局性能瓶颈分析报告

- 日期：2026-11-27
- 对象：`PA_BBND` / `PA_BNBD` / `PA_NZ` 三种 paged KV 缓存布局
- 仓库：`gqa-c4a4-kernel2`（HEAD `54a208a35` + 本轮节奏优化）
- 数据来源：
  - 实测 bench16k Graph+Event 中位数（容器 k831，NPU7/NPU5，D256/Nq16/Nkv2/page128/schema2）
  - `docs/kernel-optimized.md` 中 `dual_prefill_1` 的 msprof PipeUtilization 与 msprof op Roofline 采集（主分支 `2e4ad3565` 按 Q 行派发版本，eager 诊断口径）
  - 布局结构定义：[quant_flash_attn_golden.py convert_bbnd_tensor](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/tests/pytest/qfa_mxfp4_test/common/quant_flash_attn_golden.py#L153-L180)

> 口径说明：msprof 数据为 `dual_prefill_1`（B2、Q[4096,3988]、KV[4096,12056]、D256、DN prefill）单例采集，反映 **prefill 重负载**的流水瓶颈；decode 短尾瓶颈另由本轮节奏优化实测分析。msprof 来自主分支历史验证，与 kernel2 HEAD 略有版本差异，但布局级瓶颈结构具代表性。

## 1. 三种布局的内存格式与访问模式

| 布局 | payload 形状 | 主序 | 按 KV 头访问特征 |
| --- | --- | --- | --- |
| PA_BBND | `[Bn, Bs, N, D]` | token 主序 | 固定头取连续 token 需跨步 `N×D`，**跨步访问** |
| PA_BNBD | `[Bn, N, Bs, D]` | 头主序 | 固定头内 page 个 token **连续**，行主序 |
| PA_NZ | `[Bn, N, D/32, Bs, 32]`（分形重排） | 32 字节 fractal 外置 | 按 cube 分形直载，**免/少格式转换** |

- BBND 是推理框架常见的原始 paged 格式（token 维在外），kernel 按头算 attention 时必须跨步 gather，GM→L1 搬运局部性最差。
- BNBD 把 KV 头维提到 block 内层，按头连续，搬运局部性改善，但仍是行主序，进 cube 前需 L1→L0 分形转换。
- NZ 在 BNBD 基础上做 32 字节分形重排（K/V scale 也按 16 对齐分形），匹配 cube 的 L0 分形加载，搬运与格式转换开销最低。

## 2. 实测性能差异（bench16k 基线 C4，µs）

| case | PA_BBND | PA_BNBD | PA_NZ | NZ 相对 BBND |
| --- | ---: | ---: | ---: | ---: |
| decode_1 | 276.763 | 187.142 | 167.742 | −39.4% |
| decode_2 | 789.263 | 475.497 | 426.032 | −46.0% |
| decode_3 | 31.574 | 30.740 | 31.035 | −1.7% |
| decode_4 | 47.109 | 45.814 | 45.175 | −4.1% |
| single_prefill_3 | 1387.676 | 1298.490 | 1297.255 | −6.5% |
| dual_prefill_3 | 2332.316 | 2184.643 | 2200.064 | −5.7% |
| mixed_2 | 3770.525 | 3190.365 | 3108.831 | −17.5% |

C8/C4 耗时比几何平均（>1 表示 C4 更快）：

| 布局 | all（12） | decode（4） |
| --- | ---: | ---: |
| PA_BBND | 1.1029 | 1.1388 |
| PA_BNBD | 1.2221 | 1.4220 |
| PA_NZ | 1.2279 | 1.4785 |

**规律**：KV 体量越大（长 decode、重 prefill/mixed），NZ/BNBD 相对 BBND 优势越明显；短 decode（decode_3/4，KV 短）三布局接近。这说明差异主要来自 **KV 搬运（MTE2）**，而非计算。

## 3. 流水级瓶颈（msprof dual_prefill_1，C4）

### 3.1 PipeUtilization（各流水耗时 µs，可重叠）

| 布局 | 整算子 | AIC MAC | AIC Scalar | AIC MTE1 | AIC MTE2 | AIC Fixpipe | AIV Vector | AIV Scalar | 最长流水 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PA_NZ | 1229.70 | 812.97 | 740.86 | 518.12 | 595.87 | 697.43 | 993.00 | 591.22 | **AIV Vector** |
| PA_BNBD | 1226.47 | 811.58 | 747.33 | 466.07 | 702.97 | 696.47 | 992.22 | 592.43 | **AIV Vector** |
| PA_BBND | 1228.44 | 812.75 | 746.52 | 490.69 | **1043.56** | 697.56 | 992.99 | 591.68 | **AIC MTE2** |

### 3.2 Roofline 分类与带宽

| 布局 | 分类 | Cube 性能比 | AIC MAC 占比 | AIV Vector 占比 | AIC MTE2 占比 | MTE2 活跃带宽 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PA_NZ | latency bound: compute caused | 45.88% | 49.57% | 80.79% | 49.27% | 105.10 GB/s |
| PA_BNBD | latency bound: compute caused | 45.92% | 49.50% | 80.83% | 57.70% | **89.66 GB/s** |
| PA_BBND | latency bound: compute caused | 45.77% | 49.51% | 80.58% | **84.72%** | 119.27 GB/s |

三布局 Roofline 均判 `latency bound: compute caused`，Cube 性能比仅 ~46%（未达 Compute Bound），AIV Vector 占比均 ~80%。

## 4. 逐布局瓶颈归因

### 4.1 PA_BBND —— prefill 受 MTE2 搬运量限制

- AIC MTE2 耗时 **1043.56 µs**，是唯一超过 AIV Vector（993 µs）的流水，PipeUtilization 最长流水为 MTE2；MTE2 占比 **84.72%** 三布局最高。
- MTE2 活跃带宽 119.27 GB/s 虽最高，但耗时最长 → **搬运体量最大**（带宽×时间）。token 主序按头跨步 gather，局部性差、有效复用低，导致 GM→L1 读量偏大。
- 瓶颈本质：**内存搬运量/局部性**，而非带宽不足。重 prefill/mixed（KV 体量大）被 MTE2 拖住，解释了 BBND 在 mixed_2/single_prefill_3 上慢于 NZ/BNBD。
- decode 长尾同样受 MTE2 跨步访问影响（decode_1/2 BBND 比 NZ 慢 39%~46%）。

### 4.2 PA_BNBD —— MTE2 带宽效率不足 + 向量计算

- 头主序使 MTE2 耗时降到 702.97 µs（优于 BBND），但活跃带宽仅 **89.66 GB/s**，是三布局中唯一低于 100 GB/s 目标的（差 10.34 GB/s）。
- 行主序进 cube 需 L1→L0 分形转换（MTE1 466 µs），搬运突发效率不如 NZ 分形直载。
- 最长流水为 AIV Vector（992 µs），MTE2 退居次席 → 瓶颈从 BBND 的"搬运量"转为"**带宽效率 + 向量计算**"双重。
- 相对 NZ 的差距（decode_2 BNBD 476 vs NZ 426）主要来自 MTE2 带宽效率与分形转换开销。

### 4.3 PA_NZ —— 纯计算（AIV Vector）受限，搬运已最优

- MTE2 耗时最低 **595.87 µs**、占比 49.27%，带宽 105.10 GB/s 达标；分形直载使搬运与格式转换开销最小。
- 最长流水 AIV Vector（993 µs），MTE2 不再是约束 → 瓶颈**完全落在向量计算**（softmax/VF）。
- NZ 已是三布局中搬运最优者，进一步收益只能来自计算侧（AIV Vector）或 cube 利用率。

### 4.4 共性瓶颈

- **AIV Vector ~80% 占比、三布局最长流水（NZ/BNBD）**：softmax 的 VF 指令链是共同计算瓶颈。Cube 性能比仅 ~46%，MAC 占比 ~49%，说明 cube 未吃饱，整体 `latency bound: compute caused`。
- **AIC Scalar ~60%**：标量调度/循环开销仍显著（按 Q 行派发后已从 ~87% 降到 ~60%）。
- 三布局整算子耗时接近（1226~1234 µs），因为 prefill 该例最终都被 AIV Vector ~993 µs 兜底；布局差异主要体现在 MTE2 是否超过该兜底（BBND 超过 → 更慢）。

## 5. decode 段瓶颈（与 prefill 不同）

decode 短尾（decode_3/4，单核 task 数 20~39）瓶颈不在搬运/计算吞吐，而在**流水排空段**：总 tick ≈ task 数 + PRELOAD_N，PRELOAD_N=20 时排空段占比过半。

- 本轮节奏优化（AICPU 按 maxCoreBlock 下发 groupN/preloadN）缩短排空段：decode_3（FD 关）8/11 收益 6%~9%；decode_4（FD 开）需深流水隐藏延迟，缩 preload 反而回退，FD 感知 12/15 使 NZ decode_4 转负。
- decode 长尾（decode_1/2，task ≥40）保持默认深流水，瓶颈回到 MTE2 搬运（布局差异显著，见 §2）。

## 6. 瓶颈汇总矩阵

| 布局 | prefill 主瓶颈 | decode 长尾主瓶颈 | decode 短尾主瓶颈 | MTE2 带宽 | 关键特征 |
| --- | --- | --- | --- | --- | --- |
| PA_BBND | **MTE2 搬运量**（跨步 gather） | MTE2 跨步搬运 | 排空段 | 119 GB/s（量最大） | 局部性最差 |
| PA_BNBD | AIV Vector + **MTE2 带宽效率** | MTE2 带宽 + 分形转换 | 排空段 | **89.7 GB/s（不足）** | 行主序需转换 |
| PA_NZ | **AIV Vector 计算** | AIV Vector 计算 | 排空段 | 105 GB/s（最优） | 分形直载 |

共性：AIV Vector ~80% 为计算兜底，Cube 性能比 ~46% 未饱和，整体 latency bound。

## 7. 按布局的优化方向

| 布局 | 方向 | 预期作用面 |
| --- | --- | --- |
| PA_BBND | 改善按头 gather 局部性 / 减少 MTE2 读量（如块内重排、预取合并） | 重 prefill/mixed、长 decode |
| PA_BNBD | 提升 MTE2 突发带宽至 ≥100 GB/s（访问对齐/突发长度）、减少 L1→L0 分形转换 | prefill、长 decode |
| PA_NZ | AIV Vector VF 指令优化（softmax 融合/削指令）、提升 cube 利用率 | 全用例（搬运已最优） |
| 三者共性 | 削 AIC Scalar（循环/调度）、VF 融合提升 AIV Vector 吞吐 | 全用例 |
| 三者 decode 短尾 | 节奏分档精调（按布局 + FD 细分 groupN/preloadN） | decode_3/4 |

优先级建议：NZ/BNBD 的 decode 短尾节奏精调（本轮已验证 NZ 1.66%/BNBD 1.73%）投入小、收益确定；BBND/BNBD 的 MTE2 搬运优化收益面大但工程量大；AIV Vector VF 优化是三者共同的计算侧上限突破点。

## 附：数据位置

- 实测 bench16k：容器 `results/k2base-PA_*`（基线）、`results/dec3-k2{base,fd}-PA_*`（节奏优化 A/B）
- msprof 原始：`docs/kernel-optimized.md` §「按 Q 行派发 AIC/AIV 任务后的主分支验证」（`2e4ad3565`）
- 布局定义：[quant_flash_attn_golden.py](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/tests/pytest/qfa_mxfp4_test/common/quant_flash_attn_golden.py#L153-L190)