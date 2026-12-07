# 千问 435BA3B in Strata（Qwen4-35B-A3B on Strata）

在 **2×Tesla P100（sm_60）+（可选）1×RTX 3050** 的老矿卡上，用自编译的 [Strata](https://github.com/Niko1221/Strata) 引擎跑 **Qwen4-35B-A3B**（无审查 Heretic IQ4_XS 拆分版），并接上 **真 MTP 草稿器**，拿到：

| 指标 | **双 P100（20/20，现用）** | 三卡（12,26） | 双槽 2×512K（三卡） |
|---|---|---|---|
| 上下文 | **1M**（实测 **793K 深度针检索命中**） | 1M | 2×512K |
| 填充 · 8K（新鲜） | ~1000 tok/s | **1182 tok/s** | ~1000 tok/s |
| 填充 · 32K（冷，read 口径） | 1172 tok/s | **1689 tok/s** | — |
| 填充 · 52K / 180K | — | **1754 / 1678 tok/s** | — |
| 解码 · 单人 | **92.5 tok/s（中位）** | 80.5 tok/s | 48-58 tok/s |
| 解码 · 两人同时 | 排队 | 排队 | **各 41-46，聚合 93** |
| 多轮对话（第 2 轮起） | **0.2-0.3 秒** | 同 | 同（每槽独立复用） |
| **识图** | ✅ | ✅ | ✅ |
| 显存 | 13.9 / 14.6 GB（3050 空出） | 6.9 / 10.0 / 11.0 GB | 6.9 / 13.2 / 13.2 GB |

> **三卡填充快 44%，双卡解码快 15%**。按"32K 文档 + 300 token"算总延迟：三卡 23.1 s vs 双卡 31.1 s；纯短对话则双卡快 13%。双卡的额外价值是**把 3050 完全空出来**（可给 ComfyUI / 视觉）。数据见 [docs/tuning-log.md](docs/tuning-log.md) §15。

## 📦 下载

[v0.1.0 Release](https://github.com/o2606063-cyber/qwen4-35b-a3b-in-strata/releases/tag/v0.1.0) —— qwen4-strata-v0.1.0.zip（21,865 bytes，sha256 477f3cc3…f233）
同机对比 **llama.cpp**（`-ub 2048 -b 8192`，三卡，192K）：解码 +25%、8K 填充 +13%、32K 填充 +228%、上下文 5.2×。

---

## 1. 这是什么

一个**可复现的移植 + 调优记录**，解决三件在官方路径上还不通的事：

1. **形状不对**：Qwen4-35B-A3B 是 `qwen4exp` 架构下的 `q4_lite` 形状（hidden 2048、40 层、16:2 头、30 GDN + 10 QSA、256 专家 top-8、ff 512、HC rank 256、1M），而引擎的 `kCompiledGeometry` 是编译期常量——要用 `-DSTRATA_GEOMETRY=q4_lite` 重编；
2. **张量是融合的**：官方 GGUF 里 `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` 是 llama.cpp 的合并布局，引擎要分离版；
3. **MTP 侧车不是引擎格式**：官方 `mtp-Qwen4-35B-A3B-Q8_0.gguf` 要转成 `dense.bin / experts.bin / draft_vocab.bin`。

本仓库给出**脚本 + 配置 + 全部 A/B 数据**，以及踩过的坑（含 14 个已排除的"看起来应该有用"的开关）。

> 与上游 [PR #7774](https://github.com/Niko1221/Strata/pull/7774)（saatvik-viniak 的官方 Qwen4 支持）的关系：思路一致，我们是**独立并行**做出来的（同一天），并且额外做了 **MTP 草稿器**、**1M + 前缀复用**与**三卡切分调优**。PR 里也提供了更规范的 `tools/qwen4_split_gguf.py` 与 `tools/mtp_qwen4_rt.py`，能合并上游时优先用它们的。

## 2. 硬件与软件栈

| 项 | 值 |
|---|---|
| GPU | 2×Tesla P100-PCIE-16GB（sm_60）+ RTX 3050 8GB（sm_86） |
| 显存 | 40 GB 合计 |
| 内存 | 31.9 GB（DDR4） |
| OS | Debian 13，驱动 580 系，CUDA 12.9 工具链 |
| 引擎 | Strata **0.2.27** 自编译（官方已内置 Qwen4，**无需本地补丁**；`-DSTRATA_GEOMETRY=q4_lite -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES="60;86"`） |
| 视觉 | `strata-vision` 0.2.25 own-tower（**CPU 构建**，读取 `mmproj`，引擎加 `--vision`） |
| 模型 | `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF` 的 `IQ4_XS`（31.26 GiB）+ MTP 侧车 |

**Pascal 注意**：官方二进制没有 sm_60（CUDA 13 已弃），必须自己编；`-DSTRATA_EXPERIMENTAL_SM60=ON` 是前提。
**0.2.25 注意**：它**还没含** PR #7774 的 Qwen4 补丁，所以必须先把 `qsa_pattn.cu` 的 `STRATA_QSA_GROUP` 守卫和 `qwen4_35b_a3b.hpp` 几何头从本仓库/旧版移植过去，否则 `G=8` 的 `static_assert` 会让编译失败。

## 3. 快速开始

```bash
# 0) 环境
export STRATA_GGUF_PY=/path/to/llama.cpp/gguf-py

# 1) 编引擎（0.2.25；几何用我们自己的 qwen4_35b_a3b 头）
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DCMAKE_CUDA_ARCHITECTURES="60;86" -DSTRATA_EXPERIMENTAL_SM60=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
      -DSTRATA_GEOMETRY=qwen4_35b_a3b
cmake --build build-q4lite --target strata -j 8

# 1b) 编视觉工具（CPU-only，own-tower，不依赖 llama.cpp）
cmake -S terminal/tools/vision -B build-vision -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j 8

# 2) 拆分融合张量（输出 40 层主干视图，逐字节无损）
python3 scripts/split_gguf.py --gguf Qwen4-35B-A3B-...-IQ4_XS.gguf --out trunk40.gguf

# 3) 建 pack
python3 terminal/tools/iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16 --experts-bin

# 4) MTP 草稿器：Q8_0 侧车 → BF16 raw → Strata GGUF → rt 目录
python3 scripts/mtp_build_src.py --gguf mtp-...-Q8_0.gguf --out mtp/src
python3 terminal/tools/mtp_pack.py --src mtp/src --experts q2_0 --out mtp/mtp.gguf
python3 terminal/tools/mtp_rt.py --gguf mtp/mtp.gguf --out mtp/rt    # 需要见 docs/pitfalls.md 的两处形状参数化
python3 terminal/tools/draft_vocab.py --gguf trunk40.gguf \
        --base mtp/rt/draft_vocab.bin --add cjk --out mtp/rt/draft_vocab.bin

# 5) 起服务
strata serve --profile configs/qwen4_strata_1m.json --host 127.0.0.1 --port 8080
```

服务起好后：`curl http://127.0.0.1:8080/v1/models`，模型 id 为 `qwen4-35b-a3b`。

## 4. 已验证的调优结论

### 4.1 最有价值的四个发现

| 发现 | 效果 |
|---|---|
| **`--prompt-cache-every 1024`**（默认 16384） | 多轮对话从"每轮全量重算"变成 **0.2-0.3 s**——agent 客户端每轮重发整段对话时，第 N 轮只算新增 token |
| **`--layer-split 15,27`**（非 18/32） | 填充 +11%，解码 −4%；按"32K 上下文 + 300 token 回复"的总延迟算快 8% |
| **`--prefill 3072`** | 8K +9%、32K +16%（4096 与 8192 都更差） |
| **旧 `STRATA_*` 环境变量仍有效** | 10 个开关合起来解码 **+4%**（74.7 vs 71.5），别当垃圾清掉 |

### 4.2 详细 A/B 与排除清单

见 [docs/tuning-log.md](docs/tuning-log.md)，包含：

- 解码演进：54.8（无 MTP）→ 65.5（spec4/p0.8）→ 71.4（spec2/p0.9）→ 76.6（18,32）→ 75.2（3072/p0.95）→ 72（15,27，换填充）；
- 上下文能力：512K / 768K / 1M 的实测（能加载 ≠ 能用，看每卡专家槽数）；
- **14 项已排除**：`--kv int8`、`--kv k8v4`、`--mtp-q4 *`、`STRATA_PIPED_CONCURRENT=1`、多槽 `--slots`、3050 当 helper cache、`--prefill 8192/1024`、`spec 3/4`、`pipeline-windows 8/2`、`--prompt-cache-root`、`--prompt-cache-spread` 等。
- **内核级加速的五条路全部实测无收益**（VABSDIFF4 位平面 0.77×、HFMA2 5.36 vs cuBLAS 7.30 TFLOPS、跳过 dequant 导致 non-finite、3050 offload 因无 P2P 反而慢 3.4-3.6×、分组 GEMM 在小 M 仍输 cuBLAS），含全部复现命令与真实内核画像：见 [docs/kernel-accel.md](docs/kernel-accel.md)。

## 5. 怎么用 DSH / OpenAI 客户端

`strata serve` 暴露 OpenAI 兼容接口：

```yaml
provider: qwen-p100
baseURL: http://127.0.0.1:8080/v1
model: qwen4-35b-a3b
contextWindow: 1048576
maxTokens: 32768
reasoningEfforts: { "off": none }
```

思考开关由请求的 `reasoning_effort` 决定（`none` = 不思考）；服务端不要强制 `enable_thinking=false`，否则与 `reasoning_effort=high` 冲突报 500。

## 6. 已知问题

- **`ignore_merges` 未实现**：llama.cpp 对 `tokenizer.ggml.pre="qwen4"` 设了 `ignore_merges=true`，Strata 只映射了 pre-tokenizer 规则 → 纯文本 tokenize 可能与 llama.cpp 有细微差异；
- **跨会话共享系统提示不复用**：引擎按会话匹配检查点，`--prompt-cache-root` 无法让两个不同会话共享同一段系统提示；
- **首个请求偏慢**：短 prompt 有约 0.78 s 的固定开销（未找到可调旋钮）；
- **双槽会关掉流水线重叠**：开 `--slots 2` 后单人解码 72 → 48（`adaptive overlap: off`），换来两人并行；
- **2M 上下文不可行**：锁页 KV 会吃穿 32 GB 内存（实测把整机拖到 sshd 失联，只能硬重启）——务必给服务加 `MemoryMax=`。

## 6.1 识图（vision）

0.2.25 起可行，profile 里加 `--vision` 与 vision 块：

```json
"vision": {
  "exe": ".../build-vision/bin/strata-vision",
  "mmproj": ".../mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf",
  "model": ".../Qwen4-35B-A3B-Heretic-IQ4_XS-split.gguf",
  "gpu": false, "max_tokens": 300, "threads": 16
}
```

实测：`/health` → `"images": true`；四象限测试图（红/绿/蓝/黄）答对，3.4 s；视觉塔以 CPU 运行（`own tower (qwen3vl_merger, 27 layers, width 1152) loaded in 0.4 s`），不占显存。

> 0.1.59 的 `strata-vision` 读不了 `qwen4` tokenizer（`unknown pre-tokenizer type`），必须 0.2.25 的 own-tower 版本。

## 6.2 长上下文：793K 深度实测通过

在单槽、`--max-context 1048576`、`--kv q4_0`、**不加 `--rope-scaling`** 的配置下：

| 深度 | prompt tokens | 耗时 | 结果 |
|---|---|---|---|
| 253K | 252,925 | 166 s | ✅ 命中 |
| **409K** | 408,925 | 299 s | ✅ 命中（两个位置） |
| **793K** | 792,925 | **729 s** | ✅ **命中（两个位置）** |

填充速率（冷态、单请求全量读）：253K ≈ 1525、409K ≈ 1368、793K ≈ **1088 tok/s**；峰值内存 24.5/31.9 GB、显存 6.8/11.3/9.9 GB。

**两条结论**：

1. 引擎启动时那条 `past the model's trained context of 262144, no rope scaling is active` 是**保守警告**（它按 `--yarn-orig-ctx` 默认 262144 判断），模型文件自己的 `qwen4exp.context_length = 1048576` 才是准的——**400K/793K 不扩上下文也答得对**；
2. 所以 `contextWindow: 1048576` 有实测支撑，前提是**单会话、单请求 prompt ≲800K**。

## 7. 第三方来源与许可

| 组件 | 来源 | 许可 |
|---|---|---|
| Strata 引擎 | [Niko1221/Strata](https://github.com/Niko1221/Strata) | MIT |
| Qwen4 上游移植 PR | [PR #7774](https://github.com/Niko1221/Strata/pull/7774) by saatvik-viniak | MIT |
| llama.cpp（GGUF 工具链/转换语义参考） | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT |
| Qwen4-35B-A3B 基座模型 | Qwen 官方（HF） | Apache-2.0 |
| 无审查权重（Heretic IQ4_XS / MTP 侧车） | `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF` | 见该仓库说明（基于 Apache-2.0 派生） |

本仓库的脚本与文档：**MIT**。

## 8. 复现脚本

| 文件 | 用途 |
|---|---|
| `scripts/split_gguf.py` | 融合张量按输出维拆分，逐字节无损（sha256 自校验） |
| `scripts/mtp_build_src.py` | MTP 侧车 Q8_0 → HF 命名 BF16 raw + manifest |
| `scripts/make_profile_shape.py` | 生成 40×256 的 expert profile（上游工具硬编码 48×512） |
| `scripts/ab_bench.py` | 通用 A/B 基准（同条件多次，给最高+中位，解析 `reused/read`） |
| `configs/qwen4_strata_1m.json` | 生产配置（1M / 15,27 / prefill 3072 / spec2 / 复用） |
| `systemd/strata-qwen4.service` | systemd 单元 |

> 测量纪律：**任何填充数字都要看日志里的 `reused / read` 拆分**。前缀复用会把同一个 prompt 的第二次请求变成 `32767 reused + 1 read`，报出十几万 tok/s 的假数据。
