# nanoinfer

A from-scratch C++20 inference engine for Llama-architecture language models on the CPU (GGUF
loader, exact byte-level BPE tokenizer, int8/int4 group quantisation with AVX2 integer kernels,
KV cache, persistent thread pool), used to study where quantisation error comes from in a small
LLM (SmolLM2-135M).

Work in progress: results and paper are being produced.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/ni_chat --model SmolLM2-135M-Instruct-f16.gguf --plan q8:g32 --prompt "What is a GGUF file?"
```
