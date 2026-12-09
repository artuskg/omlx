# Qwen4 FlashAlign Tools

Standalone CLI utilities for extracting, validating, smoke-testing, and benchmarking **FlashAlign v2.5** and **GLP v1** steering sidecars on `Qwen4-35B-A3B` in `oMLX`.

## Tools

| Script | Purpose |
|---|---|
| `validate_profile.py` | Fail-closed validator for FlashAlign v2/v2.5 sidecar directories and GLP v1 `.gguf` files (reuses the production `SteeringSidecar.load()` loader). |
| `extract_profile.py` | On-quant Rank-2 (`<think>`-entry + `</think>`-exit) direction extractor with optional verbosity orthogonalization and early-latch `(L9, L10, L11)` Streams-1&2 Ridge (`alpha=4.0`) K-fold OOF threshold calibrator. Includes `--synthetic-demo` (benign formatting-style contrast) so you can test the full pipeline end-to-end without external datasets. |
| `smoke_http.py` | End-to-end HTTP smoke test against a running `oMLX` server checking `422`/`400` validation, `off`/`auto`/`on`/`core_parameters`, real warm prefix-cache hits vs. cold outputs, and `<tool_response>` latch blocking. |
| `bench_parity.py` | Bit-exact greedy `k=0..3` MTP parity check and warmed counterbalanced ABBA throughput benchmark (`Stock` vs `OFF` vs fused single-launch `ON`). |

## Quickstart

```bash
# 1. Validate any existing FlashAlign directory or GLP v1 .gguf artifact
python tools/qwen4_flashalign/validate_profile.py /path/to/sidecar_or_glp.gguf

# 2. Extract & calibrate a demo formatting-style FlashAlign v2.5 sidecar on-quant
python tools/qwen4_flashalign/extract_profile.py \
  --model-path /path/to/Qwen4-35B-A3B-MLX \
  --synthetic-demo \
  --output-dir ./demo_sidecar

# 3. Serve Stock checkpoint + sidecar with oMLX
OMLX_QWEN4_STEERING_PROFILE=./demo_sidecar \
  python -m omlx.server --model-dir /path/to/models --host 127.0.0.1 --port 8000

# 4. Run live HTTP serving & cache-isolation smoke test
python tools/qwen4_flashalign/smoke_http.py \
  --base-url http://127.0.0.1:8000 \
  --model Qwen4-35B-A3B-MLX
```

See [docs/qwen4-flashalign-steering.md](../../docs/qwen4-flashalign-steering.md) and [docs/qwen4-flashalign-training.md](../../docs/qwen4-flashalign-training.md) for full architecture, API, and training details.
