# quant_flash_attn C4A4 三布局性能优化可行方案

- 日期：2026-11-27
- 依据：[C4A4-layout-bottleneck-analysis-20261127.md](C4A4-layout-bottleneck-analysis-20261127.md) 的瓶颈归因
- 代码锚点：[quant_flash_attn_block_cube_mxfp4.h](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h)、[vf_softmax_fp32_mxfp4.h](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/vf/vf_softmax_fp32_mxfp4.h)

## 0. 已耗尽 / 已做的方向（避免重复投入）

| 方向 | 状态 |
| --- | --- |
| softmax Sub→ExpSub 融合 | 已做（VF 中大量 `Reg::ExpSub`），单独再收益薄 |
| 输出归一化倒数复用 | 已做（`98e3d8d1a`） |
| InitPaddingL0 补列紧凑化 | 已做（`bc68af786`，L1 常数区 17KiB→1~2KiB） |
| KV 预取四拍→一拍 | 已做（`8e0989914`，NZ −7.7%），一拍当前最优 |
| D256 QK Chunk128 + PV 复用 | 已做（`00e1713d7`） |
| decode 短尾节奏下发 | 本轮已做（NZ 1.66%/BNBD 1.73%） |

剩余空间集中在：**BBND/BNBD 的 GM→L1 搬运效率**、**AIV Vector/AIC Scalar 计算侧**、**cube 利用率**。

## 1. 关键代码事实（方案落地基础）

- 布局搬运分两路 [CopyFullKvPage](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L550-L580)：
  - **NZ（KvLayoutType==3）**：分形连续，`DataCopy` 整块直载，最快。
  - **BBND/BNBD**：`CopyFp4RowsGm2L1` 逐行跨步搬运 + `Dn2Nz` 格式转换。
- 整页拷贝资格 [CanCopyFullKvPage](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L530-L535)：要求 `blockSize==s2BaseSize` 且 BBND 的 `n2Size<=65535/dVBaseSize`（**scale-copy 源 stride 是 16-bit 字段**，大 head stride 退化为逐行）。
- decode M64 路径 `s2BaseSize=256 ≠ page128`，**不满足整页拷贝**，decode 一律逐行搬运。
- KV 预取 [PrefetchKvL1](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn/op_kernel/arch35/quant_flash_attn_block_cube_mxfp4.h#L510-L528)，`KV_PREFETCH_LEAD=1` 三布局统一。

## 2. PA_BBND 方案（瓶颈：MTE2 搬运量 / 跨步局部性）

### B1. 优化逐行跨步搬运 CopyFp4RowsGm2L1（首选）
- **机制**：BBND token 主序，按头 gather 跨步 `N×D`，逐行短突发。增大单次搬运的行批 / 突发长度、合并相邻行减少 GM 往返；对 scale 搬运同样优化。
- **作用面**：重 prefill/mixed、长 decode（MTE2 占比 84.72%）。
- **风险/工作量**：中。需 msprof MTE2 读量/带宽复算验证；不改语义。
- **预期**：BBND MTE2 耗时向 BNBD 靠拢（1043→~700µs 量级），重负载用例个位数百分比收益。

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
| ★★★ | C2 节奏按布局+FD 精调 | 小 | 高（已验证机制） | decode 短尾 |
| ★★★ | B1 BBND 逐行搬运优化 | 中 | 中~高 | 重 prefill/mixed/长 decode |
| ★★ | N1 BNBD MTE2 带宽 | 中 | 中（有明确目标） | prefill/长 decode |
| ★★ | C1 AIC Scalar 削减 | 中 | 中 | 全用例 |
| ★ | Z1 NZ VF MulAdd 融合 | 中 | 中~低 | 全用例 |
| ★ | B2/B3 BBND 整页/预取 | 小~中 | 中 | BBND |
| 长期 | N2 BNBD 转 NZ / Z2 cube 利用率 | 大 | 高上限 | 全用例 |

**推荐第一步**：C2（按布局细分节奏档）——仅改 AICPU 几行，消除 BNBD/BBND decode_4 回退同时保留 NZ 收益，一轮构建+精度+decode A/B 即可验证，把三布局 decode 净收益都稳定推到 ≥1.3%。

**推荐第二步**：B1（BBND 逐行搬运）——BBND 是唯一 prefill 被 MTE2 拖住的布局，搬运优化收益面最大；用 msprof MTE2 读量/带宽复算闭环验证。

## 7. 验证口径（沿用验收标准）

- 精度：document small + bench16k × 三布局（小改动）；大改动补 document full。
- 性能：bench16k Graph+Event，预热 3、5 轮×20 回放取中位数，**同轮同卡 A/B**，看 spread_pct 噪声带。
- 搬运类方案另用 msprof PipeUtilization / Roofline 复算 MTE2 读量与带宽（参考文档 dual_prefill_1 采集法）。
- 注意 NPU7 外部抢占风险，必要时用干净卡（如 NPU5）并标注设备。