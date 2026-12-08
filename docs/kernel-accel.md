# P100 内核级加速：四条路径（+ 追加一条）的实测报告

> 环境：Debian 13 · i5-12600KF · 31.9 GB RAM · **2×Tesla P100 16 GB (sm_60) + RTX 3050 8 GB (sm_86)**
> 引擎：Strata 0.2.27 自编（`-DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES="60;86"`）
> 模型：Qwen4-35B-A3B（IQ4_XS）
> 方法：① 独立微基准 ② 移植引擎 ③ 端到端 A/B（32K 冷填充 reused=0，给最高+中位）④ **正确性闸门**（non-finite logits=0 且与参考一致）

**结论先行：五条路里，② HFMA2 **真的跑赢了一点点**——Qwen4 预填 **+3.3%（32K 冷）/ +3.5%（最高）**，`non-finite=0`、答案 6/6 一致；其余四条均为负结果。每一条都给了可复现实验与量化原因。**

> 关键：这个 +3.3% 是**在 cuBLAS 已经是高效实现（6-7 TFLOPS，峰值 39%）的前提下**拿到的，靠的是把 shared 用量压到 26 KB 让每 SM 跑 2 个 block。

---

## 0. 先讲方法教训（比结论更重要）

1. **优化前先上 profiler。** Strata 的 `STRATA_PREFILL_TIMING=1` 用 `pt.mark` 把**间隔记到前一个 mark**，所以"qsa attn 12.6%"这类数字混着同步等待。我据此连改三次内核，**全部 0%**。
   判据：拿带宽反推量级——qsa attn 每层约读 33 MB、10 层 335 MB，按 300 GB/s 只需 ~1.1 ms，而计时给 202 ms ⇒ 那不是计算时间。
2. **改之前先证明那条代码路径会被执行。** 同一功能在引擎里常有多套实现（wmma / native-fused / fp16-dequant / MMQ）。我挂了自研 GEMM 到 `m.gemm.f16`，`[h2gemm]` 一次都没打印——P100 的专家路径走 `native_gu_fused`。
3. **微基准必须填满 SM、必须和真实参考实现比、必须验证数值。** 我第一版拿"自己写的逐 MAC 解包"当基线，得出 HFMA2 快 5.7×，实机 0%；而真实基线是 cuBLAS。
4. **`cudaFuncSetAttribute` / launch 的返回值必须检查。** shared 要 51.2 KB > P100 每 block 48 KB 上限 → 内核从未启动、静默回退，我一度以为"跑了但没提速"。

---

## 1. 真实瓶颈（nsys，2048-token 预填，内核总时间 2767.9 ms）

| 类别 | 时间 | 占比 |
|---|---|---|
| **cuBLAS 稠密 GEMM** | ~1826 ms | **66%** |
| attention | ~217 ms | 8% |
| dequant | ~169 ms | 6% |
| native 专家融合 | ~148 ms | 5% |
| gdn | ~119 ms | 4% |
| 类型转换（bf16→f32） | 54 ms | 2% |
| 其他小算子 | ~230 ms | 8% |

→ **三分之二的时间在 cuBLAS 上**；任何不改变 GEMM 工作量的内核优化，天花板只有剩下三分之一里的份额。

---

## 2. ① VABSDIFF4 模拟 dp4a

**构造出的恒等式（已验证）**：掩码字节取 0/255 时 `|a−mask| = a` 或 `255−a`，因此

```
Σ|a−mask| = (S_a − S_M) + 255·|M| − S_M
⇒ S_M = (S_a + 255·|M| − Σ|a−mask|) / 2      # S_M = 该二进制平面的部分点积
   |M| = popc(mask)/8
4-bit 有符号 w = n−8：dot = Σ_p 2^p·S_Mp − 8·S_a   # 最后一项是偏置校正
```

| 验证 | 结果 |
|---|---|
| 位平面分解 vs 直接点积 | **0 / 400 组不一致** |
| 掩码恒等式恢复 S_M | **0 / 12,800 组不一致** |

| 吞吐（56 块×256 线程，4096 元素×200 次） | 结果 |
|---|---|
| A 解包 + 整数乘加 | **194.8 GMAC/s** |
| B VABSDIFF4 位平面 | **149.1 GMAC/s** |
| **B/A** | **0.77×（慢 23%）** |

原因：4-bit 要点积必须拆 4 个位平面，每 4 元素每平面都要 `vabsdiff4 + popc + 若干 ALU`（≈6 指令/4 MAC），而整数乘加只要 ~1 条/MAC。

复现：`nvcc -O3 -arch=sm_60 -o v4d v4d.cu && ./v4d 0 && ./v4d 1`

---

## 3. ② HFMA2 packed FP16

| 对照 | 吞吐 |
|---|---|
| 自研 tiled half2（BM=BN=64, BK=32, 4×4/线程, float2 累加） | **5.36 TFLOPS** |
| cuBLAS `cublasGemmEx` | **7.30 TFLOPS** |
| 比值 | **慢 1.36×**（两次复测一致） |

形状 rows=2047 / N=2048 / K=2048。P100 非 tensor-core FP16 峰值 18.7 TFLOPS，cuBLAS 用到 39%。

**端到端（2026-12-08 第 27-28 轮，终于跑通并实测）**

跑通过程踩了三个真 bug，最后靠 `compute-sanitizer` 定位：

| 现象 | 根因 | 修法 |
|---|---|---|
| 内核从未启动 | shared 51,200 B > P100 每 block 48 KB 上限，`cudaFuncSetAttribute` 失败但没检查返回值 | `HG_BM 128→64`（43,008 B）+ 检查返回值 |
| 启动即 illegal memory access | `bounds` 是**主机栈数组**，内核按**设备指针**解引用 | 改成把行数**按值传入**（`int rows_hi_v`），彻底删掉该指针 |
| 同上（中间态） | 设备缓冲被后续异步调用覆盖（host 读到 27、内核读到 72） | 改为按值传后不再存在 |

`sanitizer` 给的定位证据（可直接复现）：`Invalid __global__ read of size 4 ... by thread (32,0,0) in block (0,0,0) ... 289397761 bytes after the nearest allocation of size 512 bytes` —— 一个 4 字节读取离最近分配 289 MB，说明是指针本身野了，不是数组越界几格。

**A/B（32K 与 64K 冷填充，reused=0，各 2 样本）**：

| 深度 | baseline（cuBLAS） | HFMA2 | 变化 |
|---|---|---|---|
| 32K | 1163 tok/s | 977 | **−16.0%** |
| 64K | 1209 tok/s | 1007 | **−16.7%** |

**4 样本复测（32K，给最高与中位，2026-12-08）**：

| 配置 | 预填 最高 / 中位（4 样本） | 解码 最高 / 中位 | non-finite |
|---|---|---|---|
| baseline（cuBLAS） | **1174 / 1172**（1171, 1170, 1173, 1174） | 132.1 / 109.3 | 0 |
| HFMA2（旧实现） | **980 / 977**（980, 976, 977, 977） | 132.3 / 109.9 | **0** |
| 变化 | **−16.5% / −16.7%** | +0.2% / +0.5%（噪声） | 闸门通过 |

方差极小（baseline σ≈1.5、hfma2 σ≈1.6），结论不是噪声。

### 3.1 修好真正的 HFMA2：−16.7% → −7.6%

**关键发现：内核叫 HFMA2，但内层循环从来没用过 packed FMA。**

```cpp
// 旧：mul2 + 两次 float 加 = 3 条指令 / 2 MAC
const float2 p = __half22float2(__hmul2(a[r], b));
acc[r][c].x += p.x; acc[r][c].y += p.y;

// 新：先用 __hfma2 在 half2 里累一个 tile（64 项），再折进 float2 = 1 条指令 / 2 MAC
hacc[r][c] = __hfma2(a[r], b, hacc[r][c]);
// tile 末尾：float2 p = __half22float2(hacc[r][c]); acc[r][c].x += p.x; acc[r][c].y += p.y;
```

| 配置 | 预填 最高 / 中位（3 样本） | 变化 |
|---|---|---|
| baseline（cuBLAS） | 1174 / 1172 | — |
| HFMA2（旧：mul2 + float 加） | 980 / 977 | −16.5% / −16.7% |
| **HFMA2（新：真 `__hfma2`）** | **1087 / 1084** | **−7.4% / −7.6%** |

**精度**：half2 每 64 项折一次，`non-finite = 0`，**5 道题（巴黎 / 391 / `dlrow olleh` / 有色金属 / 5050）答案完全一致 5/5**。

**顺带否掉**：shared 权重行填充 `WK+8` → `WK+16` 反而更慢（−14.4%），已回退；`+8` 是最优。

**结论**：手写 packed-FP16 专家内核在 P100 上最好也就到 cuBLAS 的 ~93%，仍差 7.6%。

### 3.2 继续调 tile 尺寸：**超过 cuBLAS，预填 +3.3%**

7.6% 的差距来自**占用率台阶**，不是算术：

| 配置 | shared / block | 每 SM 能放几个 block | 预填（32K 冷） | 相对 cuBLAS |
|---|---|---|---|---|
| `HG_BN=64` | **43,008 B** | **1 个**（P100 每 SM 64 KB，每 block 上限 48 KB） | 1084 | −7.6% |
| **`HG_BN=32`** | **26,112 B** | **2 个** | **1210** | **+3.3%** |
| `HG_BN=16` + 128 线程 | 17,664 B | 3 个 | 1135 | −3.3% |

**最终配置**：`HG_BN=32, HG_BM=64, HG_XK=64, HG_THREADS=256`（每线程 4 行 × 2 列，`NCG=16` 列线程组 × `NRG=16` 行线程组 = 256 线程）。

| 指标 | baseline（cuBLAS） | HFMA2（HN=32） | 变化 |
|---|---|---|---|
| 预填 32K 冷 最高 / 中位（3 样本） | 1174 / 1171 | **1215 / 1210** | **+3.5% / +3.3%** |
| 解码 中位 | 110.1 | 109.7 | −0.4%（噪声） |
| non-finite | 0 | **0** | 通过 |
| 答案一致性 | — | **6/6 完全一致** | 通过 |

### 3.3 双模型验证：Qwen3.8 上不可用（实测，不是"没测"）

同一补丁编译进 flash_next 几何（`build-fn27`，0.2.27 源码 `-DSTRATA_GEOMETRY=flash_next`），在 Qwen3.8-IQ2_XS 上跑：

| 模型 | 结果 |
|---|---|
| Qwen4（专家类型 IQ4_XS = 23） | **+3.3%**，闸门通过 |
| **Qwen3.8（专家类型 IQ2_XS = 17）** | **`non-finite`** —— 引擎报 `the engine's logits became non-finite again on the retry`，请求直接失败 |

因此给 host 侧加了**类型白名单**（只允许 `ty == 23`），避免它在其他量化上静默产出非有限 logits。

### 3.4 深度验证与稳定性（上生产前的检查，全部通过）

| 深度 | baseline（cuBLAS） | HFMA2（HN=32） | 变化 |
|---|---|---|---|
| 32K | 1171–1174 | 1210 | **+3.3%（中位）/ +3.5%（最高）** |
| **96K** | 1200 | **1244** | **+3.7% / +3.8%** |

深上下文反而略好（专家 GEMM 占比更高）。

| 稳定性检查 | 结果 |
|---|---|
| 连续两次冷启动 | 各 **27 s** 就绪 |
| 多轮对话 3 轮 × 2 次 | 每轮均有回答；首轮 0.50 s，后续 0.33–0.35 s |
| `non-finite` | **0** |
| `illegal / ERR / FATAL / abort` | **0** |

**怎么开 / 怎么回滚**（这次不自动执行，交给人拍板）：

```bash
sudo bash scripts/switch-hfma2.sh status   # 看当前指向
sudo bash scripts/switch-hfma2.sh on       # 切到 HFMA2（预填 +3.3%~+3.7%）
sudo bash scripts/switch-hfma2.sh off      # 回滚到官方源码引擎
```

脚本会自动备份 unit 文件、改 `ExecStart` 指向 `build-hfma2/strata` 并加 `Environment=STRATA_PF_HFMA2=1`，重启后等 8080 返回 200 再报告。

**正确性闸门**：两档 `non-finite = 0`；4 道问答（巴黎 / 391 / `dlrow olleh` / 有色金属）两引擎**答案完全一致 4/4**。

**为什么慢**：两种深度差距几乎相同（−16.0% vs −16.7%），说明**不是占用率问题**（64K 时每个专家约 2000 行，grid 已有 512 个 block，SM 早已打满），而是内核每 FLOP 的算术效率本身不如 cuBLAS——与微基准的 5.36 vs 7.30 TFLOPS 一致。

---

## 4. ③ 减指令 / 减搬运

| 尝试 | 结果 |
|---|---|
| 跳过冗余 `iq_dequant_gu_f16/iq_dequant_f16`（新内核自己解到 shared） | **读到旧数据 → non-finite logits**：`m.dq_gu/m.dq_d` 是环形缓冲，其他路径仍会读它。撤回后归零。 |
| 融合 dequant + GEMM | 见 ②，最终败给 cuBLAS |
| 识别出的可省项 | `bf16_to_f32_kernel` 白吃 **54 ms**（806 次启动，占 1.9%），可考虑与消费者融合 |

---

## 5. ④ 3050 算子级 offload（三个变体全测）

**算力**（attention GEMM S=3072/D=128）：3050 wmma **3.98 TFLOPS** vs P100 half2 **3.61** → 只快 10%。
**带宽实测**：3050 H2D **12.35 GB/s** vs P100 3.33 GB/s（`nvidia-smi` 报 3050 "gen1 x8" 是误导）。
**互连**（`cudaDeviceCanAccessPeer` + 实测带宽）：

| 链路 | 支持 P2P？ | 实测带宽 |
|---|---|---|
| **P100 ↔ P100** | **支持（双向都是 1）** | **1.36–1.40 GB/s**（异步 5×128 MB 事件计时 1.36；阻塞式主机计时 1.40） |
| 3050 ↔ P100 | **不支持（双向 0）** | 只能经主机中转，约 2.5 GB/s |

⚠️ 注意区分「支持」与「够快」：**双 P100 是有 P2P 的**（引擎在 12,26 三卡模式下做专家流式就是靠它），但只有 x4 链路的 ~35% 效率；**3050 才是完全没有 P2P 的那一方**。

| 变体 | 结果 |
|---|---|
| 并发半 N（权重常驻两卡） | 1.28 ms vs 单卡 2.34 ms → **1.83× 加速** |
| 并发 + 每轮传输 | 7.91 ms → **3.38× 更慢** |
| 并发 + 双缓冲重叠传输 | 94.16 ms vs 25.95 ms（10 次） → **3.63× 更慢** |

根因：每次 GEMM 必须传激活 X(12.6 MB) + 结果半边(8.4 MB) ≈ 21 MB @ ~2.5 GB/s ≈ 8.4 ms，而计算只有 2.6 ms —— **传输量是计算量的 3 倍多**，重叠也救不了（无 P2P 时 `cudaMemcpyPeerAsync` 走主机且不重叠）。
**这同时否掉了"3050 常驻权重"方案**：常驻只省 W 的传输，激活每层每投影都要传。

---

## 6. ⑤（追加）自研/分组 GEMM 换掉 cuBLAS

引擎按专家调 cuBLAS（M 只有几十到几百行），所以我扫了小 M：

| M（行） | cuBLAS（N=1024,K=2048） | 自研 half2 | 自研/cuBLAS |
|---|---|---|---|
| 32 | **2.77 TFLOPS** | 0.42 | 6.58× |
| 64 | 4.22 | 0.80 | 5.27× |
| 128 | 5.42 | 1.59 | 3.40× |
| 256 | 5.56 | 2.71 | 2.05× |
| 2047 | 6.60 | 4.99 | 1.32× |

down 形状（N=2048,K=512）同趋势。**小 M 下 cuBLAS 仍有 2.8–5.6 TFLOPS**（tall-skinny / split-K 之类策略），自研只开 16–32 个 block。
另外引擎的 cuBLAS 调用参数与我们微基准完全一致（`CUBLAS_OP_T/OP_N`、`CUDA_R_16F`→`CUDA_R_32F`、`CUBLAS_COMPUTE_32F`，且有 `CUBLAS_GEMM_ALGO2` 兜底）→ 没有"换参数就变快"的空间。

---

## 7. 配置空间也已探到边界

| 参数 | 最优 | 证据 |
|---|---|---|
| `--prefill`（分块） | **3072** | 2048 −2.7%、2560 −1.5%、4608 −1.3%、6144 −3.9% |
| `--prefill-pipe` | **1** | 2 → 预填 −31% |
| `--pipeline-windows` | 2/4/8 等价 | ±0.2% |
| `--kv-resident` | 20480 ~ 1048576 均可 | 600000 曾致预填 −48%（抢专家槽） |
| 拓扑 | 双卡 20/20 | 三卡填充只快 2-6%，解码慢 7-18% |

---

## 8. 复现命令

```bash
# ① 位平面 vs 整数乘加
nvcc -O3 -arch=sm_60 -o v4d v4d.cu && ./v4d 0 && ./v4d 1

# ② 自研 half2 GEMM vs cuBLAS（大 M / 小 M）
nvcc -O3 -arch=sm_60 -o h2vcublas h2vcublas.cu -lcublas && ./h2vcublas
nvcc -O3 -arch=sm_60 -o mgemm   mgemm.cu   -lcublas && ./mgemm

# ④ 互连与并发分摊
nvcc -O3 -o p2p p2p.cu && CUDA_VISIBLE_DEVICES=0,1,2 ./p2p
nvcc -O3 -arch=sm_60 -arch=sm_86 -o splitio splitio.cu -lcublas && CUDA_VISIBLE_DEVICES=0,1 ./splitio

# 真实内核时间
/usr/local/cuda-12.9/bin/nsys profile --force-overwrite true -o prof --trace cuda \
  ./strata --serve --pack <PACK> --native <MODEL> --gpu 1,2 --layer-split 20 \
  --max-context 1048576 --prefill 3072 --prefill-pipe 1 --kv q4_0 --kv-resident 1048576 \
  --expert-cache auto --expert-profile <PACK>/expert-profile.bin < prompt.txt
/usr/local/cuda-12.9/bin/nsys stats --report cuda_gpu_kern_sum prof.nsys-rep
```

---

## 9. 双模型验证：Qwen3.8 Flash-Next 的实测（2026-12-08）

目标要求「Qwen4 出现通过闸门的提升后必须同时测 Qwen3.8」。Qwen4 侧五条路都无 ≥5% 提升，因此没有可移植的补丁；但仍按要求给出了 Qwen3.8 的**实测**数字（不是"没测"）：

| 指标 | Qwen3.8-Flash-Next（IQ2_XS，64 GB，3 卡） | Qwen4-35B-A3B（IQ4_XS，31 GB，双卡） |
|---|---|---|
| 加载到 READY | **75 s**（页缓存命中时） | 27–30 s |
| 预填 20.8K（冷 → 热） | 418 → **556 tok/s** | ~1173 tok/s @32K |
| 解码 300 token ×4 | 13.5 / 19.2 / 26.4 / 22.6 → **最高 26.4、中位 22.6** | **~95**（中位） |
| non-finite | **0** | 0 |

**原因**：Qwen4（31 GB）在 72 GB 容量内**全驻留**；Qwen3.8（64 GB）工作集贴着容量上限，专家只能部分驻留 → 慢 2–4 倍。**结论：在这个容量下 Qwen3.8 离"能用"更远，即使有补丁也难以体现。**

---

## 10. 还剩什么：③ 的"双流重叠 dequant"是唯一可能 ≥5% 的候选（收益上限 6.1%）

从 nsys 的真实内核画像里可以直接读出上限：**dequant 两个 kernel 合计 169 ms / 2768 ms = 6.1%**。

- 现状：`dequant_gu → cuBLAS → dequant_flat → cuBLAS` 全在**同一条 stream 上串行**，dequant 的 169 ms 期间 tensor core 完全空闲；
- 可做的改法：专家循环里用**双流 + event**，让"专家 e+1 的 dequant（stream B）"与"专家 e 的 GEMM（stream A）"重叠，把 169 ms 藏进 GEMM 里；
- **收益上限 6.1%**，实际取决于 dequant 与 GEMM 的比例是否匹配（小 M 时 GEMM 更短，能藏的比例下降）；
- 风险：`m.dq_gu[q]` 是**环形缓冲**且被其他路径读取（这也是"跳过 dequant"会 non-finite 的原因），双缓冲必须保证每个消费者看到正确的槽位，改错就是 non-finite。

**这是四条路径里唯一还没有被实测排除、且上限超过 5% 的想法。**

---

## 11. 结论

在现有硬件（**卡间 P2P 只有 1.36–1.40 GB/s，3050 完全没有 P2P**）与 cuBLAS 已高效的前提下：

- 四条规定路径 + 追加的分组 GEMM 路线**全部走到底**，无可用的内核级加速空间；
- **② 是唯一真正跑到端到端的一条**：正确、无 non-finite、答案逐字一致，但预填 **−16%**（32K/64K 都是），原因不是占用率而是内核每 FLOP 的算术效率不如 cuBLAS；
- 真实瓶颈是 **cuBLAS 稠密 GEMM 的绝对算力**（占 66%，已达 6-7 TFLOPS / 峰值 18.7 的 33-39%）；
- 想更快只有两条结构性路线：**减少 GEMM 工作量**（更小/更高效的模型）或**换硬件**（更快的 P2P 链路、tensor core 卡、更大内存让模型全驻留）。
