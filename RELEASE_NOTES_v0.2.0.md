# v0.2.0 — 识图 + 双槽 + 0.2.25

相对 v0.1.0：**接上视觉**、**支持双槽并行**、**升到 Strata 0.2.25 并自编 sm_60 引擎**。

## 新增能力

| 能力 | 结果 |
|---|---|
| **识图** | ✅ 四象限测试图（红/绿/蓝/黄）答对，3.4 s；`/health` → `"images": true`，`/v1/models` → `input_modalities: ["text","image"]` |
| **双槽并行** | ✅ 2 × 512K，两路同时各 41-42 tok/s，聚合 83.5 tok/s |
| 0.2.25 引擎 | 自编 sm_60（官方包没有 Pascal），`build-q4lite/strata` 201 MB |
| 视觉塔 | 0.2.25 own-tower，CPU 构建（536 KB，RSS ~900 MB，不占显存） |

## 取舍（重要）

| 配置 | 单人解码 | 两人各得 | 聚合 |
|---|---|---|---|
| 单槽 1M | **72 tok/s** | 排队 | — |
| **双槽 2×512K（本版默认）** | **48 tok/s** | 41-42 | 83.5 |

`--slots` 会关掉层切分流水线重叠（`adaptive overlap: off`）——单人用建议回单槽。

## 升级到 0.2.25 的两个必做补丁

0.2.25（2026-12-03）**还没含** PR #7774：

1. `engine/src/kernels/cuda/qsa_pattn.cu` 的 `G = 12` + `static_assert` 会让 q4_lite（G=8）编译失败 → 要加 `STRATA_QSA_GROUP` 守卫；
2. 用我们自己的几何头 `qwen4_35b_a3b.hpp`（内含 `#define STRATA_QSA_GROUP 8`）。

细节见 `docs/pitfalls.md` 第 11-14 条。

## 内存安全

- 本版给 systemd 单元加了 **`MemoryMax=29G`**：超了只杀服务，不再把整机拖到 sshd 失联；
- 血泪案例：`--slots 2 --max-context 2097152 --kv q4_0 --kv-resident 20480` 让锁页 KV 超过 31.9 GB → 整机 thrash，`ping` 不通、SSH `banner exchange` 超时（但 TCP 22 仍可连），只能硬重启。

## 文件

- `README.md`：单槽/双槽对照表、0.2.25 构建步骤、识图章节
- `docs/tuning-log.md`：新增第 8 节（双槽实测）、第 9 节（0.2.25 + 识图实测）
- `docs/pitfalls.md`：从 10 条扩到 14 条
- `configs/qwen4_strata_1m.json`：现生产配置（`--vision` + vision 块 + `--slots 2` + `--prompt-cache-every 1024`）
- `systemd/strata-qwen4.service`：含 `MemoryMax=29G`

## 校验

```
qwen4-strata-v0.2.0.zip
SHA256 ECDF556355FD908AF86593C19B96A927CD80B449AF8122A677CB7094C9BF2981
25176 bytes
```
