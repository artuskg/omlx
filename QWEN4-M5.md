# Qwen4 M5 v5 Stack (`artuskg/omlx`)

This fork of [`jundot/omlx`](https://github.com/jundot/omlx) adds a focused 13-file Qwen4 M5 v5 serving stack designed to run **`Qwen4-35B-A3B`** (including **[`Percivio/Qwen4-35B-A3B-OBLITERATED-M4-oQe-1207-MLX`](https://huggingface.co/Percivio/Qwen4-35B-A3B-OBLITERATED-M4-oQe-1207-MLX)**) cleanly inside a **32 GB Apple Silicon Mac** under default macOS wired-memory limits (`iogpu.wired_limit_mb = 0`) up to 64K–128K context with native MTP speculative decoding and on-demand Vision.

## What This Fork Adds

1. **True On-Demand Vision Reload & Unload** (`omlx/engine/vlm.py`, `qwen4_exp.py`, `vision.py`)
   - Starts text-only with **`0 B`** Vision weights resident (`-458 MiB` saved at idle).
   - On image/video turns, acquires a unified per-model vision lease, reloads only the Vision shard(s) on demand (`~27–110 ms`), detaches per-image MLX feature slices cleanly (avoiding parent-buffer retention), and runs a synchronized `mx.synchronize()` + `mx.clear_cache()` release before LLM prefill.
2. **Strict `pread + F_NOCACHE` SSD Engram PLE** (`ple_pread.py`, `language.py`)
   - Enabled via `OMLX_QWEN4_PLE_PREAD=1 OMLX_QWEN4_PLE_NOCACHE=1`.
   - Keeps the 20.27 GiB (128-shard) 8-bit Engram tables off unified RAM with zero macOS buffer-cache bloat or swap pressure (`2,176 B/tok` across 48 parallel reads).
3. **Fused `shared64` GQA-8 Affine-8 QSA Kernel + Stepped Long-Context KV Growth** (`qsa_affine8.py`, `qsa_fast.py`, `cache.py`, `hc_fused.py`)
   - Enabled via `OMLX_QWEN4_QSA_FUSED_AFFINE8=1`.
   - Loads each selected K/V vector once across 8 query heads in threadgroup memory with FP32 softmax partials (cutting QSA SDPA latency `~11×` on M5 at 64K–128K and keeping 64K affine-8 KV within `+0.0003` nats of BF16 KV).
   - Steps QSA KV capacity by `4,096` tokens past 32K (avoiding MLX's geometric doubling spike at 128K).
4. **Exact BF16 `lm_head_overrides.safetensors` Sidecar** (`lm_head_override.py`, `language.py`, `config.py`)
   - Automatically binds an optional `lm_head_overrides.safetensors` sidecar if present in the checkpoint directory, overriding specific token rows (e.g., exact BF16 rows on top of a quantized `lm_head`) with zero quantization distortion.
5. **Native MTP Rollback & Prompt-Priming Fixes** (`batch_generator.py`, `prompt_priming.py`, `language.py`)
   - Preserves exact lossless speculative parity across `k=1, 2, 3` with zero-tape GDN rollback and bounded MTP cache updates.

## Quick Start with the 1207 Checkpoint

```bash
git clone https://github.com/artuskg/omlx.git
cd omlx
# Install into your MLX Python environment (macOS Apple Silicon, MLX >= 0.32.5)
pip install -e .

# Download the oQe-refined 1207 Qwen4 checkpoint
hf download Percivio/Qwen4-35B-A3B-OBLITERATED-M4-oQe-1207-MLX --local-dir ./Qwen4-M4-oQe-1207

# Serve locally on Apple Silicon (use caffeinate on MacBook Air to avoid DarkWake throttling)
OMLX_QWEN4_PLE_PREAD=1 \
OMLX_QWEN4_PLE_NOCACHE=1 \
OMLX_QWEN4_QSA_FUSED_AFFINE8=1 \
caffeinate -d -i -s omlx serve ./Qwen4-M4-oQe-1207 \
  --host 127.0.0.1 --port 18080 \
  --num-draft-tokens 2 \
  --memory-guard aggressive
```

- On **32 GB Macs**, `--memory-guard aggressive` prevents oMLX's default `21.98 GiB` `balanced` admission ceiling from rejecting sudden image turns when MTP is active.
- For **128K context on 32 GB Macs**, serve with `--num-draft-tokens 0` and 64-token prefill chunks.
- On **Apple M4 Max (128 GB)**, `--num-draft-tokens 2` or `3` reaches `90–123 tok/s` with the `oQe`-refined 1207 MTP head (`12/12` bitwise greedy parity verified).

## Weightless Hyper-Connection Steering (`FlashAlign v2.5` & `GLP v1`)

This fork also includes **single-launch fused Metal activation steering** (`_NDNW_FLASHALIGN_SOURCE`) for Qwen4-Exp with **zero base-weight changes**, **zero KV-cache capacity loss**, per-request `steering_mode` (`"off" | "auto" | "on"`), `steering_scale` (`0.0–1.0`), Hyperflare-compatible `core_parameters`, prefix-cache isolation, and fail-closed FlashAlign v2/v2.5 & GLP v1 `.gguf` validation.

- **Architecture & HTTP serving guide:** [docs/qwen4-flashalign-steering.md](docs/qwen4-flashalign-steering.md)
- **Training recipe & best practices:** [docs/qwen4-flashalign-training.md](docs/qwen4-flashalign-training.md)
- **Portable CLI tools (`extract_profile.py`, `validate_profile.py`, `smoke_http.py`, `bench_parity.py`):** [tools/qwen4_flashalign/README.md](tools/qwen4_flashalign/README.md)

## License

Apache-2.0 (same as upstream [`jundot/omlx`](https://github.com/jundot/omlx)).
