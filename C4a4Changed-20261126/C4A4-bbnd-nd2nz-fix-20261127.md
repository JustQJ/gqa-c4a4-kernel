# PA_BBND ND2NZ 读放大修复移植验证报告

- 日期：2026-11-27
- 来源方案：用户提供的《PA_BBND 的 ND2NZ 读放大与修复》（归档 2026-11-26，基线 `5f2d913c3`，`bbnd-fix` 分支）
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