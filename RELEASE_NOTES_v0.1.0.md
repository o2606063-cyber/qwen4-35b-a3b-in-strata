# v0.1.0 — 千问435BA3B in Strata 首次发布

在 **2×Tesla P100（sm_60）+ RTX 3050** 上把 **Qwen4-35B-A3B**（`qwen4exp` / `q4_lite` 形状，无审查 Heretic IQ4_XS）跑进自编译的 **Strata** 引擎，并接上 **真 MTP 草稿器**。同一天内完成的移植 + 调优，全部数字为实测。

## 实测成绩

| 指标 | 数值 | 同机 llama.cpp |
|---|---|---|
| 上下文 | **1M**（102K 针检索命中） | 192K |
| 填充 · 8K（新鲜） | **1218 tok/s** | 1083 |
| 填充 · 32K（冷） | **3142 tok/s** | 958 |
| 解码 · 代码类 | **72-75 tok/s** | 57-60 |
| 多轮对话（第 2 轮起） | **0.2-0.3 s** | 每轮全量重算 |
| 显存 / 内存 | 6.9 / 11.3 / 9.9 GB · 23 / 31.9 GB | — |

## 本版包含

- `README.md`：结果、快速开始（8 步）、DSH/OpenAI 客户端对接、已知问题、**第三方归属与许可**
- `docs/tuning-log.md`：解码 55.8→76.6 的完整演进、层切分/上下文/前缀复用的 A/B 表、**14 项已排除**、质量抽检
- `docs/pitfalls.md`：10 条踩坑（几何编译期常量、`qsa_pattn` 的 `G=12`、融合张量拆分、tokenizer 两处补丁、chat template 的 `generation` 标签、MTP 制作链、测量陷阱…）
- `scripts/`：`split_gguf.py`（逐字节无损拆分 + sha256 自校验）、`mtp_build_src.py`（MTP 侧车→BF16 raw）、`make_profile_shape.py`（40×256 expert profile）、`ab_bench.py`（A/B 基准，含 reused/read 解析）
- `configs/qwen4_strata_1m.json`：生产配置（1M / 15,27 / prefill 3072 / spec2 / 前缀复用）
- `systemd/strata-qwen4.service`：服务单元（注意按需把 `--host` 改成 `0.0.0.0` 才能局域网访问）

## 四个最有价值的发现

1. **`--prompt-cache-every 1024`**（默认 16384）：agent 客户端每轮重发整段对话时，第 N 轮只算新增 token → 0.3 秒；
2. **`--layer-split 15,27`**（非 18/32）：填充 +11%、解码 −4%，长上下文总延迟更优；
3. **`--prefill 3072`**：8K +9%、32K +16%（4096/8192 都更差）；
4. **旧 `STRATA_*` 环境变量仍有效**：10 个开关合起来解码 +4%，别当垃圾清掉。

## 校验

```
qwen4-strata-v0.1.0.zip
SHA256 477F3CC34D78B6F99615C9FAB98FB1A5C66A304A9C13D84D005983E7F118F233
21865 bytes
```

## 第三方

- **Strata** 引擎：[Niko1221/Strata](https://github.com/Niko1221/Strata)（MIT）
- **Qwen4 上游移植 PR**：[#7774](https://github.com/Niko1221/Strata/pull/7774) by saatvik-viniak（MIT）——我们与之平行独立完成
- **llama.cpp**：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT，GGUF 工具链与转换语义参考）
- **Qwen4-35B-A3B** 基座：Qwen 官方（Apache-2.0）
- **无审查权重**：`synthetic0x/Qwen4-35B-A3B-Heretic-GGUF`（基于 Apache-2.0 派生）

本仓库脚本与文档：MIT。
