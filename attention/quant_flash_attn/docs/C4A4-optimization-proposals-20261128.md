# quant_flash_attn C4A4 三布局性能优化方案与 BBND 修复验证

- 日期：2026-11-28
- 合并自：C4A4-optimization-proposals-20261127.md（可行方案）+ C4A4-bbnd-nd2nz-fix-20261127.md（BBND 修复验证）
- 瓶颈依据：三布局瓶颈分析（BBND MTE2 搬运量 / BNBD MTE2 带宽效率 / NZ AIV Vector 计算）
- 代码锚点：[quant_flash_attn_block_cube_mxfp4.h](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h)、[vf_softmax_fp32_mxfp4.h](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/vf/vf_softmax_fp32_mxfp4.h)

---

# 第一部分　三布局性能优化可行方案

## 0. 已耗尽 / 已做的方向（避免重复投入）

| 方向 | 状态 |
| --- | --- |
| softmax Sub→ExpSub 融合 | 已做（VF 中大量 `Reg::ExpSub`），单独再收益薄 |
| 输出归一化倒数复用 | 已做（`98e3d8d1a`） |
| InitPaddingL0 补列紧凑化 | 已做（`bc68af786`，L1 常数区 17KiB→1~2KiB） |
| KV 预取四拍→一拍 | 已做（`8e0989914`，NZ −7.7%），一拍当前最优 |
| D256 QK Chunk128 + PV 复用 | 已做（`00e1713d7`） |
| decode 短尾节奏下发 | 已做（NZ 1.66%/BNBD 1.73%） |
| **BBND ND2NZ 读放大修复** | **已做（本轮，BBND −9.19%，见第二部分）** |

剩余空间集中在：**BNBD 的 GM→L1 搬运带宽效率**、**AIV Vector/AIC Scalar 计算侧**、**cube 利用率**。

## 1. 关键代码事实（方案落地基础）

- 布局搬运分两路 [CopyFullKvPage](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L550-L580)：
  - **NZ（KvLayoutType==3）**：分形连续，`DataCopy` 整块直载，最快。
  - **BBND/BNBD**：`CopyFp4RowsGm2L1` 逐行跨步搬运 + `Dn2Nz` 格式转换。
- 整页拷贝资格 [CanCopyFullKvPage](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L530-L535)：要求 `blockSize==s2BaseSize` 且 BBND 的 `n2Size<=65535/dVBaseSize`（**scale-copy 源 stride 是 16-bit 字段**，大 head stride 退化为逐行）。
- decode M64 路径 `s2BaseSize=256 ≠ page128`，**不满足整页拷贝**，decode 一律逐行搬运。
- KV 预取 [PrefetchKvL1](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L510-L528)，`KV_PREFETCH_LEAD=1` 三布局统一。

## 2. PA_BBND 方案（瓶颈：MTE2 搬运量 / 跨步局部性）

### B1. 优化逐行跨步搬运 CopyFp4RowsGm2L1（已实现，见第二部分）
- **机制**：BBND token 主序，按头 gather 跨步 `N×D`。原 ND2NZ 用 128B 行宽 + 256B 源步长触发 2× sector 读放大；修复为奇偶 token 拆分各 512B 步长（双矩阵）。
- **作用面**：重 prefill/mixed、长 decode（MTE2 占比 84.72%）。
- **状态**：本轮已实现并验证，**BBND 整体 C4 −9.19%**（decode_2 −34%、decode_1 −26%、mixed_2 −12.8%）。详见第二部分。

### B2. 扩展整页拷贝资格 / 规避 16-bit stride 退化
- **机制**：`CanCopyFullKvPage` 的 16-bit `srcDValue` 限制使大 head stride 退化逐行。拆分大 stride 为多段合法 stride 的整页拷贝，或预重排到合法 stride。
- **作用面**：大 N_kv×D 的 BBND 形状。
- **风险/工作量**：中。需保证 scale 分形寻址正确。

### B3. 按布局调 KV 预取深度
- **机制**：BBND 跨步 MTE2 延迟高，`KV_PREFETCH_LEAD` 从 1 提到 2 可能更好隐藏延迟（NZ 已最优不动）。
- **风险/工作量**：小~中。需 A/B；预取槽数随之增加，注意 L1 容量。

## 3. PA_BNBD 方案（瓶颈：MTE2 带宽效率 89.7<100 + 分形转换）

### N1. 提升 MTE2 突发带宽至 ≥100 GB/s（首选）
- **机制**：BNBD 头主序连续但行主序，突发效率不足（89.66 GB/s，差 10.34）。优化访问对齐 / 突发长度 / 减少 Dn2Nz 转换的中间搬运。
- **作用面**：prefill、长 decode。
- **风险/工作量**：中。文档已给出明确带宽目标，msprof 可量化。
- **预期**：MTE2 占比 57.7% 下降，向 NZ 靠拢。

### N2. 减少 L1→L0 分形转换（向 NZ 靠拢）
- **机制**：BNBD 进 cube 需 `Dn2Nz`（MTE1 466µs）。评估在 GM 侧预分形（即转 NZ）或 kernel 内直接分形加载，省转换。
- **作用面**：全用例。
- **风险/工作量**：大。涉及缓存格式约定，需与推理框架侧协调；本质是"用 NZ 替代 BNBD"。

## 4. PA_NZ 方案（瓶颈：AIV Vector 计算，搬运已最优）

### Z1. VF 指令进一步融合（MulAdd 类）
- **机制**：ExpSub 已融合，剩余 rowsum/PV 更新/输出归一化的乘加链用 `MulDstAdd`/`MulAddDst` 融合，削 AIV Vector 指令数（占比 80.79%）。
- **作用面**：全用例（NZ 搬运已最优，计算是唯一上限）。
- **风险/工作量**：中。历史 ExpSub+乘加仅 ~0.5%，需找未融合的大指令块；精度门限内验证。

### Z2. 提升 cube 利用率（46%→更高）
- **机制**：Cube 性能比仅 ~46%、MAC 占比 ~49%，cube 未吃饱。改善 cube/vector 重叠、减少流水气泡（Fixpipe 697µs 与 MTE1 的衔接）。
- **风险/工作量**：大。需 Roofline + InstrTimeline 定位气泡。

## 5. 三布局共性方案

### C1. 削 AIC Scalar（占比 ~60%）
- **机制**：按 Q 行派发后 scalar 已从 ~87% 降到 ~60%，仍有循环/调度开销。循环不变量外提、减少每 task 标量 setup、基本块合并（文档优化方向 2）。
- **作用面**：全用例，尤其 task 数多的长尾。
- **风险/工作量**：中。

### C2. decode 短尾节奏按布局 + FD 精调（已验证，可继续）
- **机制**：本轮 FD 感知 12/15 使 NZ decode_4 转负但 BNBD/BBND 仍回退。按 `layoutKv_` 细分档：NZ 用 12/15、BNBD/BBND 的 FD 开 decode_4 回退默认 16/20，兼得各布局收益。
- **作用面**：decode_3/4。
- **风险/工作量**：小（仅 AICPU 分档几行）。**投入最小、收益确定**。

## 6. 优先级与推荐路线

| 优先级 | 方案 | 投入 | 收益确定性 | 作用面 |
| --- | --- | --- | --- | --- |
| 已完成 | B1 BBND ND2NZ 读放大修复 | 中 | 高（已验证 −9.19%） | 重 prefill/mixed/长 decode |
| ★★★ | C2 节奏按布局+FD 精调 | 小 | 高（已验证机制） | decode 短尾 |
| ★★ | N1 BNBD MTE2 带宽 | 中 | 中（有明确目标） | prefill/长 decode |
| ★★ | C1 AIC Scalar 削减 | 中 | 中 | 全用例 |
| ★ | Z1 NZ VF MulAdd 融合 | 中 | 中~低 | 全用例 |
| ★ | B2/B3 BBND 整页/预取 | 小~中 | 中 | BBND |
| 长期 | N2 BNBD 转 NZ / Z2 cube 利用率 | 大 | 高上限 | 全用例 |

**推荐下一步**：C2（按布局细分节奏档）——仅改 AICPU 几行，消除 BNBD/BBND decode_4 回退同时保留 NZ 收益；或 N1（BNBD MTE2 带宽）——BNBD 是当前搬运效率唯一低于 100 GB/s 目标的布局。

## 7. 验证口径（沿用验收标准）

- 精度：document small + bench16k × 三布局（小改动）；大改动补 document full。
- 性能：bench16k Graph+Event，预热 3、5 轮×20 回放取中位数，**同轮同卡 A/B**，看 spread_pct 噪声带。
- 搬运类方案另用 msprof PipeUtilization / Roofline 复算 MTE2 读量与带宽（参考文档 dual_prefill_1 采集法）。
- 注意 NPU7 外部抢占风险，必要时用干净卡（如 NPU5）并标注设备。

---

# 第二部分　PA_BBND ND2NZ 读放大修复实现与验证

- 来源方案：《PA_BBND 的 ND2NZ 读放大与修复》（归档 2026-11-26，基线 `5f2d913c3`，`bbnd-fix` 分支）
- 本仓：`gqa-c4a4-kernel2`，基线 HEAD `54a208a35`（k2base），修复包 k2bbnd
- 环境：宿主机 `179.223.2.2` / 容器 `k831`，CANN 9.2.1，Ascend950PR，性能干净卡 NPU5

## 1. 问题与修复机理

**读放大根因**：BBND token 主序交错头，固定 KV head 搬运时 `DataCopy<uint8_t>(Nd2NzParams)` 用 `dValue=128`（D256 有效行宽）+ `srcDValue=256`（相邻 token 同 head 起点差）。该组合使 DMA 每个 128B 有效行带回**两个 128B sector**（相邻 sector 属同 token 另一 head），约 **2× HBM 读放大**。原文档实测 BBND decode_2 实读 1.089 GiB/次 vs BNBD 0.571 GiB/次（1.91×）。

**修复**：把奇偶 token 拆开，各自用 `srcDValue=512` 步长（只取本头有效行所需 sector），`dstNzNStride=2` 还原 NZ 排布（偶数行写 L1 偶数 NZ 行、奇数行写奇数 NZ 行，奇数基址偏移 32B）：
- 行数为偶：一次 `ndNum=2` 双矩阵（`srcNdMatrixStride=256`、`dstNzMatrixStride=32`），省一次发指令、缩短 MTE2。
- 行数为奇：两矩阵 `nValue` 不等，退化为两次单矩阵。

## 2. 本仓实现

`bbnd-fix` 分支不在本仓可访问远端，据文档给出的 Nd2NzParams 规格与地址公式独立实现于 [CopyFp4RowsGm2L1](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L802-L871)：

- 函数模板化 `CopyFp4RowsGm2L1<IsBbndKvPayload=false>`，新增 BBND 奇偶拆分/双矩阵路径。
- 触发条件：`IsBbndKvPayload && sourceRowByteStride==256 && rowByteCount<256`（覆盖 D256 两 KV head 128B 行、D128 四 KV head 64B 行）。
- 两个 KV 调用点传 `<KvLayoutType==1>`：[CopyFullKvPage](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L568)（整页）、[CopyKvPayloadGm2L1](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L1027)（跨页）。Q/scale/BNBD/NZ 路径不变。
- 与节奏优化正交：本修复改搬运侧（block_cube），节奏优化改流水侧（kernel_mxfp4/aicpu），可叠加。本轮 k2bbnd 仅叠加在基线上以隔离效果。

## 3. 精度验证

document small + bench16k × 三布局共 **648/648 通过**（document small 612、bench16k 36），无 failed/error/skip。BBND 为受影响布局，BNBD/NZ 路径不变亦全过。

## 4. 性能验证（全 bench16k 同轮 A/B，NPU5，Graph+Event 中位数）

### 4.1 PA_BBND（受影响，单位 µs，变化% = bbnd/base − 1）

| case | base C4 | bbnd C4 | 变化 | base C8 | bbnd C8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode_1 | 276.123 | 204.713 | **−25.86%** | 310.578 | 310.911 |
| decode_2 | 789.128 | 520.254 | **−34.07%** | 793.587 | 793.193 |
| decode_3 | 31.386 | 31.181 | −0.65% | 41.668 | 41.798 |
| decode_4 | 48.693 | 47.561 | −2.32% | 48.786 | 47.981 |
| single_prefill_1 | 249.951 | 250.476 | +0.21% | 243.502 | 242.754 |
| single_prefill_2 | 952.075 | 948.806 | −0.34% | 1070.707 | 1068.258 |
| single_prefill_3 | 1419.744 | 1299.605 | −8.46% | 1564.661 | 1692.744 |
| dual_prefill_1 | 1249.508 | 1230.814 | −1.50% | 1349.937 | 1359.719 |
| dual_prefill_2 | 1332.241 | 1268.731 | −4.77% | 1595.092 | 1612.635 |
| dual_prefill_3 | 2373.528 | 2278.861 | −3.99% | 2757.754 | 2753.564 |
| mixed_1 | 1340.461 | 1237.278 | −7.70% | 1353.387 | 1366.421 |
| mixed_2 | 3975.402 | 3467.127 | **−12.79%** | 3672.675 | 3622.563 |

几何平均：

| 指标 | base | bbnd |
| --- | ---: | ---: |
| C4 速度比（base/bbnd，all 12） | — | **1.1012（−9.19% 耗时）** |
| C8/C4 all gm | 1.0810 | 1.1977 |
| C8/C4 decode gm | 1.1075 | 1.3303 |

decode_2 从 789µs 降到 520µs，逼近 BNBD（475µs）/NZ（426µs），与文档"双矩阵 BBND 接近 BNBD"结论一致。decode C4 极差均 ≤1.7%，decode_1/2 的 −26%/−34% 远超噪声带，结论坚实。

### 4.2 PA_BNBD / PA_NZ（路径不变，确认无回退）

| 布局 | C4 速度比（base/bbnd） | 折合耗时变化 |
| --- | ---: | ---: |
| PA_BNBD | 0.9930 | +0.70%（噪声） |
| PA_NZ | 0.9975 | +0.25%（噪声） |

修复仅触发 `KvLayoutType==1`（BBND），BNBD/NZ 搬运路径不变，差异在噪声带内。

## 5. 归因与噪声说明

- 收益集中在 **KV 体量大**的用例（长 decode_1/2、mixed_2、single_prefill_3）：读放大按 KV 总量累积，搬运量越大收益越大。短 decode_3/4 KV 短，读放大占比小，收益微（−0.65%/−2.32%）。
- 重 prefill（single_prefill_3、dual_prefill_*）两版共有 8%~15% 五轮极差（固有噪声带），其 −4%~−8% 改善须对照噪声带解读；但方向与搬运量下降一致，且 decode/mixed_2 的大幅改善（远超噪声）佐证机理。
- C8 路径不受修复影响（C8 走 MXFP8 搬运），各例 C8 基本持平，进一步证明 C4 改善来自 BBND 读放大修复而非测量漂移。
- 本轮未采 msprof HBM 实读计数（文档已量化 −48%）；Graph 时延改善与文档 MTE2 读量/时间下降方向一致。如需 HBM 闭环可按文档 §7 脚本补采。

## 6. 结论

据文档规格独立实现的 BBND ND2NZ 奇偶拆分 + 双矩阵修复：
- 精度 648/648 保持。
- **BBND 整体 C4 耗时减少 9.19%**，长 decode 减少 26%~34%，mixed_2 减少 12.8%；BNBD/NZ 无回退。
- 命中瓶颈分析中"BBND prefill/长 decode 被 MTE2 读放大拖住"的头号问题，是本任务迄今收益最大的单项优化。

## 附：原始数据位置（容器 /home/k831/perf-opt/）

| 数据 | 路径 |
| --- | --- |
| 全 bench16k A/B | `results/bbnd-k2{base,bbnd}-PA_{BBND,BNBD,NZ}/`（NPU5） |
| 精度日志 | `k2bbnd-smoke-PA_*.log`、`k2bbnd-docsmall-PA_*.log` |
| 性能日志 | `bbnd-k2{base,bbnd}-PA_*.log` |
| 构建 | `k2bbnd-build`（全新构建自 candidate-src + BBND 修复），安装 `k2bbnd-install` |