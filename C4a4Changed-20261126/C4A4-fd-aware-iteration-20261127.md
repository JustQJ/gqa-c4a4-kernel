# 方向一迭代：FD 感知节奏下发（2026-11-27）

- 基线：kernel2 原样源码 HEAD `54a208a35`（包 `k2base-install`）
- 上一版优化：D4 节奏推广，短尾统一 8/11（包 `k2rhy-install`，见 [C4A4-comparison-20261126.md](C4A4-comparison-20261126.md)）
- 本轮迭代：FD 感知分档（包 `k2fd-install`）
- 环境：宿主机 `179.223.2.2` / 容器 `k831`，CANN 9.2.1，Ascend950PR

## 1. 动机与改动

上一版（k2rhy）短尾 decode 统一 8/11，decode_3（FD 关）收益 7%~9%，但 decode_4（FD 开）回退 0.7%~1.6%。假设：回退来自 group 16→8 使 V2/Pscale 更新频率翻倍。

**改动**（仅 [SetPipelineRhythm](file:///d:/Project/GQA-C4A4-A5/gqa-c4a4-kernel2/attention/quant_flash_attn_metadata/op_kernel_aicpu/quant_flash_attn_metadata_aicpu.cpp#L1129-L1152) 几行）：在 20~39 档按 FD 实际启用状态（`splitRes.sectionFdResult[].usedVecNum > 0`，与 header[1] 同源）区分：

| 条件 | groupN / preloadN |
| --- | --- |
| FD 关（decode_3） | 8 / 11（保持） |
| FD 开（decode_4） | 12 / 15（温和档，满足 g+3≤p） |
| 长尾 ≥40（decode_1/2） | 0 / 0（默认 16/20） |

kernel/golden 无需改动（`group_tasks` 已跟随 header）。header 实测三布局一致：decode_3=8/11、decode_4=12/15、decode_1/2=0/0。

## 2. 精度验证

document small + bench16k × 三布局共 **648/648 通过**（document small 612、bench16k 36），无 failed/error/skip。

## 3. 性能验证（decode 干净同轮 A/B，NPU5）

本轮 NPU7 被外部进程（PID 1270833，8735 MB，容器外）持续抢占，k2fd 侧多例停滞（spread 102%~342%，C8 同样膨胀），数据无效。改用无外部进程的 **NPU5** 重测 base→fd 同轮 A/B（`dec3-k2{base,fd}-PA_*`）。单位 µs，变化% = fd/base − 1，负值更快。

### PA_BBND

| case | base C4 | fd C4 | 变化 | base C8 | fd C8 | 节奏 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| decode_1 | 276.749 | 279.170 | +0.87% | 311.949 | 311.509 | 默认 |
| decode_2 | 791.612 | 793.443 | +0.23% | 793.388 | 793.329 | 默认 |
| decode_3 | 32.393 | 30.378 | −6.22% | 41.363 | 44.160 | 8/11 |
| decode_4 | 47.480 | 47.884 | +0.85% | 49.058 | 49.131 | 12/15 |

### PA_BNBD

| case | base C4 | fd C4 | 变化 | base C8 | fd C8 | 节奏 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| decode_1 | 187.187 | 188.507 | +0.71% | 314.518 | 314.468 | 默认 |
| decode_2 | 475.796 | 476.218 | +0.09% | 807.258 | 807.655 | 默认 |
| decode_3 | 31.946 | 29.082 | −8.97% | 40.096 | 41.255 | 8/11 |
| decode_4 | 45.594 | 46.349 | +1.66% | 49.730 | 49.753 | 12/15 |

### PA_NZ

| case | base C4 | fd C4 | 变化 | base C8 | fd C8 | 节奏 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| decode_1 | 164.403 | 164.720 | +0.19% | 303.129 | 303.646 | 默认 |
| decode_2 | 427.096 | 428.991 | +0.44% | 779.178 | 778.225 | 默认 |
| decode_3 | 30.913 | 29.125 | −5.78% | 41.502 | 41.528 | 8/11 |
| decode_4 | 45.459 | 44.832 | **−1.38%** | 48.737 | 48.606 | 12/15 |

### decode 段几何平均（base/fd，>1 更快）

| KV 布局 | C4 速度比 | 折合耗时减少 | 是否 ≥1.3% |
| --- | ---: | ---: | --- |
| PA_NZ | 1.0169 | **1.66%** | ✓ |
| PA_BNBD | 1.0176 | **1.73%** | ✓ |
| PA_BBND | 1.0112 | 1.11% | — |

## 4. 与上一版（k2rhy 8/11）对比

| 布局 | k2rhy decode 净收益（NPU7） | k2fd decode 净收益（NPU5） |
| --- | ---: | ---: |
| PA_NZ | 1.37% | **1.66%** |
| PA_BNBD | 1.94% | 1.73% |
| PA_BBND | 2.07% | 1.11% |

注：两版在不同卡/轮次测量，短 decode 用例（~30~47 µs）跨轮噪声约 1%~3%（decode_3 收益在 6%~9% 间波动），跨版直接比较仅供参考；各版自身的同轮 A/B 才是有效结论。

## 5. 机理修正与结论

- **假设部分证伪**：12/15 与 8/11 对 BNBD/BBND 的 decode_4 回退几乎无差别（+1.66%/+0.85% vs +1.59%/+0.66%），说明该回退**主要由 preload 缩短本身引起**（FD 开 decode_4 需深流水隐藏延迟），而非 group 缩小导致的 V2 频率。
- **布局相关收益**：12/15 使 **NZ decode_4 由 +0.69% 转为 −1.38%**，带动 NZ 净收益从 1.37% 升到 1.66%；BNBD/BBND decode_4 未受益。
- **目标达成**：NZ（1.66%）与 BNBD（1.73%）decode 净收益均 **≥1.3%**，精度 648/648 保持。
- 进一步优化空间：BNBD/BBND 的 decode_4 若改回默认 16/20（FD 开完全不缩 preload）可消除其回退，但会牺牲 NZ decode_4 的 −1.38% 收益；需按布局细分档（AICPU 可见 layoutKv_）才能兼得，属后续方向。

## 附：原始数据与复现要点

| 项 | 位置 |
| --- | --- |
| decode 干净 A/B | 容器 `results/dec3-k2{base,fd}-PA_{BBND,BNBD,NZ}/`（NPU5） |
| 被污染轮（弃用） | `results/dec2-k2{base,fd}-PA_*`（NPU7 外部抢占） |
| 精度日志 | `k2fd-smoke-PA_*.log`、`k2fd-docsmall-PA_*.log` |
| 构建 | 复用 `k2rhy-build` 增量编译，安装 `k2fd-install` |

**构建坑**：AICPU 链接目标 `libtransformer_aicpu_kernels.so` 的 make 规则无显式 .o 依赖，增量编译重编 .o 后**不会自动重链接 .so**。须先 `rm k2rhy-build/libtransformer_aicpu_kernels.so` 再 `cmake --build` 强制重链，否则安装的仍是旧 AICPU 二进制（本轮曾因此首测 header 仍为 8/11，删 .so 重链后修正）。