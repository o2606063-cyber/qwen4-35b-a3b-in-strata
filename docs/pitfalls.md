# 踩坑清单（按痛感排序）

## 1. 引擎几何是编译期常量，不是运行期读 GGUF

`kCompiledGeometry` 由 configure 时的 `-DSTRATA_GEOMETRY=<name>` 或 `-DSTRATA_GEOMETRY_FILE=<path>` 选定。Qwen4-35B-A3B 对应已存在的 `q4_lite`：hidden 2048 / 40 层 / 16:2 头 / 30 GDN + 10 QSA / 256 专家 top-8 / ff 512 / HC rank 256 / 1M。

**症状**：不重编直接跑，引擎报 `native experts: expert geometry is not whole blocks`（因为它拿的是 Flash-Next 的 2560/640）。

## 2. `qsa_pattn.cu` 把 `G=12` 写死

`G = n_head / n_head_kv`，Flash-Next 是 24/2=12，Qwen4 是 16/2=8。该 kernel 的 reduce-scatter 是 12 头的**手工因式分解**（`% 6`、`r6[6]`、`r3[3]`），无法泛化。

**处理**：加编译期开关（如 `STRATA_QSA_GROUP`），G≠12 时不编译这条 opt-in 测试路径；生产路径 `qsa_decode_attn` / `qsa_prompt_attn` 本来就按几何推导 G。

## 3. 融合张量：`attn_qkv_gate` 是 `[q | gate]`，但沿输出维切就够

`attn_qkv_gate [2048, 12288]` → `attn_qkv [2048,8192]` + `attn_gate [2048,4096]`；`ssm_beta_alpha [2048,64]` → beta/alpha 各 32；`hc_*_down_inject [8192,260]` → down 256 + inject 4。

**要点**：量化块在输入维（`ne0`）上，沿**输出行**切是**逐字节无损**的。切完做了 882/882 张量的 sha256 校验。

> 注意：`attn_q` 的 `[q|gate]` 是**按 head 交错**的（每 head `[q(256)|gate(256)]`），如果想拆成独立的 q 和 gate 必须去交错；但**HF 侧的 `q_proj` 本来就是同样的融合布局**，所以做 MTP 时 1:1 直通、不需要拆。

## 4. tokenizer `pre="qwen4"`：两处都要补

- 引擎/工具侧：`strata_tokenizer.py` 的 `pre_tokenizer_kind()` 加 `qwen4 → qwen35`（依据 llama.cpp 的 `LLAMA_VOCAB_PRE_TYPE_QWEN35`）；
- **包装器**用的是 `components/control/<ver>/tools/strata_tokenizer.py`（不是 `terminal/<ver>/tools/` 那份），启动 `strata serve` 时才报 `Strata doesn't have yet ('qwen4')`。

**且**：llama.cpp 对 qwen4 还设了 `ignore_merges=true`，Strata 未实现 → 纯文本 tokenize 可能与 llama.cpp 有细微差异。

## 5. chat template 里的 `{% generation %}` 包装器不认

Qwen4 的 HF 模板用了 `{% generation %}`/`{% endgeneration %}`（assistant-token-mask 扩展）。包装器自带的 jinja2 报 `Encountered unknown tag 'generation'`；llama.cpp 的 minja 认，所以同一模板在 llama.cpp 上没问题。

**处理**：从 `pack/tokenizer/chat_template.jinja` 剥掉这两个标签（只影响 mask，不影响推理），再用包装器的 jinja2 编译验证。

## 6. MTP 草稿器制作链的三个坑

1. `mtp_pack.py --experts` **必须 q2_0**（`mtp_rt.py` 断言专家块是 Q2_0；q4_0 直接 assert 失败）；
2. `mtp_pack.py` 吃的是 **HF 命名的 BF16 raw**（`<u2` 再左移 16），不是 GGUF 里的 Q8_0 原始字节 → 要先反量化；
3. `mtp_rt.py` 把 Flash-Next 的形状写死（`H, FF, NE = 2560, 640, 512`，assert 里 `720/180`）→ 改成 `2048, 512, 256` 并由 `H//64*18` / `FF//64*18` 推导。

另外：无 drafter 时 native pack 仍强制 `--spec ≥ 2`，而 `--spec` 又要求非空 expert profile → 需要 `make_profile_shape.py` 造一个 40×256 的 profile（上游工具硬编码 48×512）。

## 7. 测量陷阱：前缀复用会伪造"天文数字"

```
prompt 32768 tokens = 32767 reused + 1 read in 18 ms   → 149,352 tok/s
```

**任何填充数字都要看日志里的 `reused / read` 拆分**，否则会把缓存命中当成引擎速度。

## 8. 1M 上下文：先看 KV 放哪

`--kv-resident 0`（默认）= KV 全进显存 → 1M 时把专家挤到 97 个槽，解码 7.4 tok/s。要么 `--kv-resident 20480`（KV 主要在锁页内存），要么确认显存够（q4_0 KV @1M 约 8 GB，全放得下）。**判定标准是日志里的 `expert cache N slots` 总和**，不是"能不能启动"。

## 9. 多槽 `--slots` 会关掉流水线

日志出现 `adaptive overlap: off: not on a layer split` —— 批处理模式放弃流水线重叠，q4_lite 在这台机器上最大的性能来源被关掉。c4 聚合：单槽 100.5 vs 四槽 85.3。

参数上还有一层坑：包装器 `--parallel` 必须在 1..1024，且**不能与 run config args 里的 `--slots`/`--batch` 同时出现**。

## 10. 包装器的两个必改点（切模型时）

- `pack/tokenizer/` 里的 `tokenizer.json` 的 `pre` 值必须被包装器认识（见第 4 条）；
- 服务端**不要**强制 `enable_thinking=false`：与请求里的 `reasoning_effort=high` 冲突会返回 500（模板 `raise_exception`）。交给请求控制（`none` = 不思考）。
