# nanoinfer

A from-scratch C++20 inference engine for Llama-architecture language models on the CPU, used to
study where quantisation error comes from in a small LLM (SmolLM2-135M).

**Paper:** [Where Does Quantisation Error Come From in a Small Language Model?](paper/nanoinfer.pdf)

## What is in it

About 1,600 lines of C++20, no dependencies. It includes:

- **GGUF loader** (v2/v3; F32, F16 and BF16 tensors).
- **Byte-level BPE tokenizer.** It produces token ids identical to Hugging Face `tokenizers` on all
  3.1M tokens of WikiText-2 (test, valid and train). CI checks this.
- **Llama forward pass:** RMSNorm, RoPE, grouped-query attention with a KV cache, SwiGLU and tied
  embeddings.
- **Quantisation, group-wise or per row:**
  - `q8`: int8;
  - `q4`: int4, Q4_0-style;
  - `q4c`: int4 with an MSE clipping search;
  - `q4a`: asymmetric int4, Q4_1-style.

  Options per plan:
  - per-tensor-class overrides;
  - int8 activations with AVX2 integer dot products (`a8`);
  - an int8 KV cache (`kv8`).
- **Tools:** perplexity, KL and top-1 agreement against a reference (`ni_ppl`); llama-bench-style
  speed (`ni_bench`); chat (`ni_chat`); tokenizer (`ni_tokenize`).

Plans are strings, for example `q4c:g32,embed=q8,attn_v=q8,ffn_down=q8,kv8`.

Full-precision perplexity matches llama.cpp to three decimals (18.950 against 18.950 on 64 WikiText-2
chunks). The matching quantised formats agree within 0.011 nats/token of KL.

## Findings (SmolLM2-135M, WikiText-2, 32,640 scored tokens, paired bootstrap CIs)

| Plan | bits/weight | perplexity change | KL (nats/token) | top-1 agreement |
|---|---|---|---|---|
| q8, groups of 32 | 8.5 | +0.2% | 0.0014 | 97.6% |
| q4, groups of 32 | 4.5 | +39.6% | 0.337 | 67.8% |
| q4, one scale per row | 4.0 | +138.9% | 0.899 | 50.9% |
| q4 with clipping search, per row | 4.0 | +381.9% | 1.568 | 39.9% |
| q4c:g32 with embed, attn_v and ffn_down at q8 | 6.2 | +11.5% | 0.104 | 81.3% |

- **8 bits are free, 4 bits are not** for a model this small. Group size matters most.
- **Clipping by weight MSE backfires.** It lowers the overall weight error by 8–27% but makes the
  error on the largest 1% of weights 3–7 times worse. The model gets worse for groups of 64 and
  much worse per row.
- **Error is concentrated, not proportional to size.**
  - The tied embedding/output matrix (21% of the weights) causes 30% of the error.
  - The attention value projection (2.5% of the weights) causes 16%.
  - Per-class errors add up almost linearly (89%).
- **Mixed precision works.** Keeping the embedding, value and down projections at 8 bits cuts the
  KL by 69% for 1.7 extra bits per weight.
- **int8 activations and an int8 KV cache add little** on top of 4-bit weights.

Speed on a laptop (Intel Core Ultra 9 185H, 8 threads), in tokens/s:

| Plan | prompt (pp512) | generation (tg128) |
|---|---|---|
| f32 | 725 | 74 |
| q8, groups of 32 | 969 | 124 |
| q4, groups of 32 | 770 | 141 |

Against llama.cpp on the same cloud runner (Xeon Platinum 8370C, 4 threads), llama.cpp is 1.5–2.6×
faster. For example, the 4-bit format generates 233 tokens/s in llama.cpp and 89 in nanoinfer. That is
expected for a 1,600-line engine with AVX2 kernels and no hand-tuned register blocking. The point of
nanoinfer is to measure where quantisation error comes from, not to compete on speed.

## Build, test, run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build                         # unit tests
NI_MODEL=SmolLM2-135M-Instruct-f16.gguf ./build/test_nanoinfer   # + integration test on the model
./build/ni_chat --model SmolLM2-135M-Instruct-f16.gguf --plan q8:g32 --prompt "What is a GGUF file?"
./build/ni_ppl --model SmolLM2-135M-Instruct-f16.gguf --text wiki.test.raw --plan q4:g32 --ref f32 --chunks 128 --out r.jsonl
```

Options: `-DNI_NATIVE=ON` (`-march=native`), `-DNI_PORTABLE_SCALAR=ON` (no SIMD). CI builds on Linux
(GCC) and Windows (MSVC). It also runs the tokenizer parity check and a perplexity smoke test on the
real model.

## Reproduce the paper

```bash
sh scripts/run_quality.sh MODEL wiki.test.raw results/quality.jsonl 0 1 128 8   # 36 plans
sh scripts/run_bench.sh build MODEL results/bench.jsonl                          # speed grid
python scripts/weight_error.py --model MODEL                                     # clipping analysis
python scripts/analyze.py                                                        # tables and figures
```

The comparison with llama.cpp (perplexity, KL and speed on the same runner) is
`.github/workflows/compare.yml`. Raw per-chunk results are in `results/`.

## Layout

```
include/nanoinfer/  gguf.hpp, tokenizer.hpp (+ generated unicode_data.hpp), quant.hpp (formats, kernels),
                    model.hpp (forward pass, plans), threadpool.hpp
tools/              ni_ppl, ni_bench, ni_chat, ni_tokenize
scripts/            quality grid, speed grid, tokenizer parity, llama.cpp log parser, analysis
paper/              LaTeX source, figures, tables, PDF
```

## License

MIT © Meriem Benalia
