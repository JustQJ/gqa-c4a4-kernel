# quant_flash_attn C4A4 量化性能复验报告（改动前基线）

- 日期：2026-11-26
- 仓库：`gqa-c4a4-kernel2`，分支 `perf-nz-bnbd`，HEAD `54a208a35`（"add m optimize"）
- 基线包：`cann_ops_transformer_qfa_bbnd_copy`（由 kernel2 原样源码构建，安装目录 `k2base-install`）
- 验收依据：`attention/quant_flash_attn/docs/kernel-optimized.md`

## 1. 测试环境与方法

| 项 | 值 |
| --- | --- |
| 宿主机 / 容器 | `179.223.2.2` / `k831` |
| CANN | 9.2.1 |
| 设备 | Ascend950PR，性能固定物理卡 NPU7 串行；精度 document small 用 NPU6、bench16k 冒烟用 NPU7 |
| Python / torch | 3.12 / torch 2.10.0+cpu + torch_npu 2.10.0.post7 |
| 计时口径 | Graph 回放 + Event 计时；预热 3 次，测量 5 轮，每轮 20 次调用，取中位数 |
| 用例参数 | D256、Nq16、Nkv2、page128、schema2、mask3、LSE 关闭，K/V 各 31374 页固定池 |
| 性能命令 | `test_quant_flash_attn_perf_rdv.py --perf-case-set bench16k --run-perf --perf-backends c4,c8 --perf-mode graph --perf-warmup 3 --perf-rounds 5 --perf-repeats 20`（12 例） |
| 精度命令 | `test_quant_flash_attn_func_rdv.py --accuracy-case-set {document --scope small, bench16k} --kv-layout {PA_BBND,PA_BNBD,PA_NZ}` |

输入准备、metadata 与布局转换均在计时区外。三布局逐例输入 SHA 与 case 指纹一致。

### 测试 harness 说明（两版一致）

kernel2 的 `common/perf_convert.py` 原本无条件 `import triton`，而本容器 venv 未安装 Triton Ascend wheel，导致性能用例在输入转换阶段 `ModuleNotFoundError` 全部失败。本轮将主仓 `gqa-c4a4-kernel` 中已有的 **bit-exact torch 回退**（`try/except ModuleNotFoundError` + `_convert_payload_torch`）移植到 kernel2 的 `perf_convert.py`。该回退仅用于无 Triton 环境的 E2M1 展开，结果逐位一致，且发生在计时区外，不影响性能数值。基线与优化版使用同一份 harness，A/B 可比。

## 2. 精度验证

按验收标准执行 document small + bench16k 两套 case-set × PA_BBND/PA_BNBD/PA_NZ 三种 layout，共 6 批次，全部通过：

| 测试集 | PA_BBND | PA_BNBD | PA_NZ | 合计 |
| --- | ---: | ---: | ---: | ---: |
| document small | 204 passed | 204 passed | 204 passed | 612 |
| bench16k | 12 passed | 12 passed | 12 passed | 36 |
| 合计 | 216 | 216 | 216 | **648** |

无 failed / error / skip。参考实现为 CPU 分块 golden（默认 `--reference-backend kernel`），沿用原比较门限。

## 3. 性能验证（bench16k，Graph + Event 中位数，单位 µs）

case 省略 `bench16k_` 前缀。C8/C4 为同用例同布局 C8 耗时除以 C4 耗时，大于 1 表示 C4 更快。

| case | BBND C4 | BBND C8 | BBND C8/C4 | BNBD C4 | BNBD C8 | BNBD C8/C4 | NZ C4 | NZ C8 | NZ C8/C4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decode_1 | 276.763 | 312.014 | 1.1274 | 187.142 | 317.502 | 1.6966 | 167.742 | 304.389 | 1.8146 |
| decode_2 | 789.263 | 795.353 | 1.0077 | 475.497 | 807.347 | 1.6979 | 426.032 | 779.663 | 1.8301 |
| decode_3 | 31.574 | 44.466 | 1.4083 | 30.740 | 40.521 | 1.3182 | 31.035 | 41.391 | 1.3337 |
| decode_4 | 47.109 | 49.528 | 1.0514 | 45.814 | 49.333 | 1.0768 | 45.175 | 48.743 | 1.0790 |
| single_prefill_1 | 249.471 | 244.951 | 0.9819 | 246.830 | 242.493 | 0.9824 | 247.715 | 242.860 | 0.9804 |
| single_prefill_2 | 950.231 | 1069.967 | 1.1260 | 948.994 | 1069.024 | 1.1265 | 950.447 | 1067.762 | 1.1234 |
| single_prefill_3 | 1387.676 | 1653.469 | 1.1915 | 1298.490 | 1640.078 | 1.2631 | 1297.255 | 1595.675 | 1.2300 |
| dual_prefill_1 | 1233.936 | 1289.993 | 1.0454 | 1228.001 | 1340.519 | 1.0916 | 1229.076 | 1291.953 | 1.0512 |
| dual_prefill_2 | 1268.426 | 1475.662 | 1.1634 | 1267.496 | 1492.611 | 1.1776 | 1270.825 | 1510.570 | 1.1887 |
| dual_prefill_3 | 2332.316 | 2722.283 | 1.1672 | 2184.643 | 2657.990 | 1.2167 | 2200.064 | 2661.136 | 1.2096 |
| mixed_1 | 1332.020 | 1437.685 | 1.0793 | 1163.501 | 1324.138 | 1.1381 | 1158.049 | 1267.301 | 1.0943 |
| mixed_2 | 3770.525 | 3597.475 | 0.9541 | 3190.365 | 3481.055 | 1.0911 | 3108.831 | 3411.255 | 1.0973 |

按 case 等权计算 C8/C4 的几何平均：

| KV 布局 | all（12） | decode（4） |
| --- | ---: | ---: |
| PA_BBND | 1.1029 | 1.1388 |
| PA_BNBD | 1.2221 | 1.4220 |
| PA_NZ | 1.2279 | 1.4785 |

相对 PA_BBND，PA_BNBD/PA_NZ 的 C4 整体耗时更低，decode 段优势尤为明显（BNBD decode C4 约为 BBND 的 60%~68%，NZ 约 54%~60%），与 kernel2 已含的 NZ/BNBD 布局优化一致。

### 噪声带（五轮极差 spread_pct）

- decode 段 C4 极差均 ≤1.6%，测量稳定。
- prefill/mixed 段部分用例 C4/C8 极差达 8%~14%（如 BBND single_prefill_3 / dual_prefill_1/2/3、mixed_1），属重负载用例的轮间波动；解读单例变化时须对照同轮 A/B 与噪声带。
- BBND decode_3 的 C8 单点极差异常大（114.76%），为短用例（~44 µs）单点抖动所致；该例 C4 极差仅 1.17%，C4 侧可信。

## 4. 结论

kernel2 原样源码（HEAD `54a208a35`）在宿主机 k831 / NPU7 上：

- 精度：document small + bench16k × 三布局共 **648/648 通过**，满足验收标准。
- 性能：bench16k 12 例 × 三布局 × C4/C8 共 72 路计时全部 passed，数据见上表。

本目录数据作为改动前基线，供 `C4a4Changed-20261126` 的同轮 A/B 对比使用。原始逐例 JSON 位于容器 `/home/k831/perf-opt/results/k2base-PA_{BBND,BNBD,NZ}/`，精度日志为 `k2base-smoke-PA_*.log`、`k2base-docsmall-PA_*.log`，性能日志为 `k2base-perf2-PA_*.log`。