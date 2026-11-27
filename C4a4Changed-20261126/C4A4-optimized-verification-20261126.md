# quant_flash_attn C4A4 量化性能验证报告（改动后优化版）

- 日期：2026-11-26
- 仓库：`gqa-c4a4-kernel2`，分支 `perf-nz-bnbd`，基线 HEAD `54a208a35`
- 优化包：`cann_ops_transformer_qfa_bbnd_copy`（由 `candidate-src-k2rhy` 构建，安装目录 `k2rhy-install`）
- 验收依据：`attention/quant_flash_attn/docs/kernel-optimized.md`
- 对照基线：`C4a4withoutChange-20261126`（kernel2 原样源码）

## 1. 本轮优化方案

### 1.1 方案选取

按任务要求，从历史 quant_flash_attn C4A4 优化中**排除仅对 BBND 生效的方案**（同页双 KV head 合并 `f1d13043b`、gSize 收紧 `6b9da048a`），选取对 NZ/BNBD/BBND 三布局通用的方案：

**D4「运行时流水节奏下发」推广到三布局 ND decode**。原 D4 仅对 BBND 合并后的短尾 decode 生效；本轮去掉布局门槛，使三种 KV 布局的 ND decode 共用同一套按真实单核 task 数下发的流水节奏。

### 1.2 实现要点（11 个源码文件）

- `section_stream_k.h/_def.h/_impl.h`：`SectionStreamKResult` 导出 `maxCoreBlock`（单核最大基本块数），在 `ScheduleFa` 中按 `coreCache.block` 取最大值。
- `quant_flash_attn_metadata.h`：新增 header 索引 `HEAD_GROUP_N_INDEX=6`、`HEAD_PRELOAD_N_INDEX=7`。
- `quant_flash_attn_metadata_aicpu.cpp/.h`：新增 `rhythmDecode_` 门控（`isMxfp4Decode && quantMode_==5 && 非 Ascend960`，**无布局限制**）与 `SetPipelineRhythm`，按 `maxCoreBlock` 分档下发：
  - `≥40`：写 0/0，kernel 用编译期默认 `GROUP_N=16 / PRELOAD_N=20`（长尾保持深流水）；
  - `20~39`：写 8/11；
  - `<20`：写 4/7。
- `quant_flash_attn_kernel_mxfp4.h`：新增 `groupN_/preloadN_` 成员与 `InitPipelineRhythm`（读回 header[6]/[7]，校验 `g<=16, p<=20, p>=g+3`，非法值回退默认）；`DispatchRows` 用比较推进组内计数生成 `isGroupLast`，排空段 `while (tick < created + preloadN_)`；`ExecuteTick`（Cube/Vec）的 C2/V2 滞后改用 `preloadN_`。缓冲区仍按编译期上界静态分配，运行时只取更小值，不扩容。
- `quant_flash_attn_tiling_data.h`：新增 `METADATA_HEADER_GROUP_N_INDEX=6 / PRELOAD_N_INDEX=7`，与 AICPU 一致。
- golden 三处同步：`mxfp4_schedule.py` 读 `meta[6]` 得 `group_tasks`；`cpu_mxfp4_golden_kernel.py` 用 `group_tasks` 分组；`triton_mxfp4_golden_kernel.py` 新增 `GROUP_TASKS` constexpr。

### 1.3 测试 harness 修复（两版一致）

kernel2 `common/perf_convert.py` 原无条件 `import triton`，本容器无 Triton Ascend wheel 致性能用例全失败。移植主仓已有的 bit-exact torch 回退（`try/except` + `_convert_payload_torch`），仅用于无 Triton 环境的 E2M1 展开，逐位一致且在计时区外。基线与优化版共用同一 harness，A/B 可比。

### 1.4 header 下发值实测（NPU7，三布局一致）

| case | header[6] groupN | header[7] preloadN | 生效节奏 |
| --- | ---: | ---: | --- |
| decode_1 | 0 | 0 | 默认 16/20（maxCoreBlock≥40） |
| decode_2 | 0 | 0 | 默认 16/20 |
| decode_3 | 8 | 11 | 8/11（maxCoreBlock 20~39，FD 关） |
| decode_4 | 8 | 11 | 8/11（maxCoreBlock 20~39，FD 开） |

三布局下发值完全一致，证明该方案对 NZ/BNBD/BBND 通用，非 BBND 专属。prefill/mixed 不进入 `rhythmDecode_`，路径不变。

## 2. 测试环境与方法

与基线一致：宿主机 `179.223.2.2` / 容器 `k831`，CANN 9.2.1，Ascend950PR。性能固定 NPU7 串行，Graph + Event 计时，预热 3、5 轮 × 20 回放取中位数；D256/Nq16/Nkv2/page128/schema2/mask3/LSE 关，31374 页固定池。精度 document small 用 NPU4、bench16k 冒烟用 NPU4。

## 3. 精度验证

document small + bench16k × 三布局共 6 批次全部通过：

| 测试集 | PA_BBND | PA_BNBD | PA_NZ | 合计 |
| --- | ---: | ---: | ---: | ---: |
| document small | 204 passed | 204 passed | 204 passed | 612 |
| bench16k | 12 passed | 12 passed | 12 passed | 36 |
| 合计 | 216 | 216 | 216 | **648** |

无 failed / error / skip。CPU 分块 golden 已跟随 header 下发的 `group_tasks` 分组，参考与 kernel 节奏一致。满足验收标准（小改动：document small + bench16k × 三布局）。

## 4. 性能验证

### 4.1 decode 段干净同轮 A/B（优化目标，`--perf-kind decode`，NPU7）

为消除全量 A/B 中外部进程抢占 NPU7 造成的单点停滞，decode 段单独做干净同轮 A/B。单位 µs，变化% = rhy/base − 1，负值表示耗时减少。

| case | BBND base | BBND rhy | BBND 变化 | BNBD base | BNBD rhy | BNBD 变化 | NZ base | NZ rhy | NZ 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decode_1 | 277.505 | 278.349 | +0.30% | 188.073 | 188.028 | −0.02% | 164.727 | 166.506 | +1.08% |
| decode_2 | 791.588 | 791.119 | −0.06% | 475.295 | 475.979 | +0.14% | 426.363 | 427.067 | +0.16% |
| decode_3 | 32.374 | 29.509 | **−8.85%** | 31.854 | 28.955 | **−9.10%** | 31.144 | 28.910 | **−7.17%** |
| decode_4 | 48.353 | 48.673 | +0.66% | 45.636 | 46.362 | +1.59% | 45.425 | 45.739 | +0.69% |

decode 段 C4 耗时比几何平均（base/rhy，>1 表示优化版更快）：

| KV 布局 | decode C4 速度比 | 折合耗时减少 |
| --- | ---: | ---: |
| PA_BBND | 1.0211 | 2.07% |
| PA_BNBD | 1.0198 | 1.94% |
| PA_NZ | 1.0139 | 1.37% |

收益集中在 `decode_3`（短尾、FD 关，三布局 −7%~−9%）：`preloadN` 由 20 缩到 11 直接减少排空段 tick。`decode_4`（FD 开）基本中性（+0.7%~+1.6%，组缩小带来的 V2/Pscale 更新开销与排空收益相抵）。`decode_1/2` 走默认深流水，路径不变，差异在噪声带内。

### 4.2 prefill/mixed 段（路径不变，噪声参考）

prefill/mixed 不进入节奏优化，kernel 路径与基线逐位一致。全量 A/B 中该 8 例的 C4 差异几何平均：BBND +1.49%、BNBD +0.33%、NZ −0.17%（耗时），均由重 prefill 用例的轮间噪声主导（BBND single_prefill_3 单例 +10.95%，其五轮极差 ~12%），不构成优化效果。

### 4.3 噪声带与数据有效性

- decode 段干净 A/B 的 C4 极差普遍 ≤1%；NZ rhy decode_3 单轮极差 85.69% 为一次外部抖动，但中位数 28.910 与 BBND/BNBD rhy decode_3（~29 µs）跨布局一致，中位数可信。
- 全量 A/B 中 BNBD 基线 decode_3 出现 41063 µs 停滞（五轮一致 ~41 ms，外部进程持续占用 NPU7），该点无效，decode 对比一律采用 4.1 节干净重测值。
- 重 prefill/mixed 用例（single_prefill_3、dual_prefill_*）两版共有 8%~12% 极差，属固有噪声带，解读单例须对照噪声带。

## 5. 结论

优化版（D4 节奏下发推广到三布局 ND decode）在宿主机 k831 / NPU7：

- 精度：document small + bench16k × 三布局 **648/648 通过**，满足验收标准。
- 性能：decode 段三布局净耗时减少 **BBND 2.07% / BNBD 1.94% / NZ 1.37%**，由 decode_3 改善 7%~9% 驱动；prefill/mixed 路径不变。方案对 NZ/BNBD/BBND 通用，符合「排除 BBND 专属、选取三布局通用优化」的要求。

原始数据：容器 `/home/k831/perf-opt/results/` 下 `dec-k2{base,rhy}-PA_*`（decode 干净 A/B）、`ab-k2{base,rhy}-PA_*`（全量 A/B）；精度日志 `k2rhy-smoke-PA_*.log`、`k2rhy-docsmall-PA_*.log`。详细改动前后对比见同目录 [C4A4-comparison-20261126.md](C4A4-comparison-20261126.md)。