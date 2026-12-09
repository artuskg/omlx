# Qwen4-Exp Hyper-Connection Steering (`FlashAlign v2.5` & `GLP v1`)

This fork adds **weightless, per-request activation steering** for Qwen4-Exp (`Qwen4-35B-A3B`) directly inside `oMLX` with **zero base-weight modification**, **zero KV-cache capacity loss**, and **bit-exact `k=0..3` MTP parity**.

## Why Qwen4 Needs an 8,192-D Hyper-Connection Site

Qwen4-35B-A3B routes activations through **four parallel 2,048-wide hyper-connection residual streams** (`[4, 2048]`, 8,192-D total). Each layer reads from the widened residual via data-dependent `hc_norm` + `H_pre` gates and writes back via `y = x + g_s * branch`.

- **Naive 2,048-D broadcast fails:** Applying one 2,048-D projector across all four streams ($I_4 \otimes P$) is rank-4 (not rank-1), distorts per-stream `hc_norm` scaling asymmetrically, and gets immediately rotated back by the next layer's `H_pre` read gate.
- **True post-layer site:** Steering must act on the full 8,192-D stream-major residual immediately after `_hc_write` (`residual_stream_post_layer`) across multiple contiguous layers (`L12..L39` for FlashAlign v2.5, or `L1..L39` for GLP v1).

## Single-Launch Fused Metal Kernel (`_NDNW_FLASHALIGN_SOURCE`)

Rather than breaking cross-layer fusion into extra global memory buffers (which costs KV capacity and decode bandwidth), decode and MTP verify (`rows <= 6`) fuse the entire intervention directly into `hc_fused.py`'s existing write-norm-down launch (`omlx_qwen4_hc_decode_write_flashalign_norm_down`):

1. Exact `_hc_write`: $y_{s,k} = \mathrm{T}(x_{s,k} + \mathrm{T}(b_k \cdot g_s))$
2. Simultaneous FP32 8,192-D dot products: $\langle y, w_{\text{detect}}\rangle$, $\langle y, q_1\rangle$, and optional $\langle y, q_2\rangle$
3. One-sided hinge gate ($\langle y, w_{\text{detect}}\rangle > \tau_{\text{trigger}}$): bit-exact pass-through when inactive
4. Rank-1 or Rank-2 erasure toward calibrated target means $(\tau_1, \tau_2)$:
   $$y' = y - \text{dose}\cdot\big((\langle y, q_1\rangle - \tau_1)\,q_1 + (\langle y, q_2\rangle - \tau_2)\,q_2\big)$$
5. Optional per-stream $L_2$ norm restoration before rounding back to BF16/FP16 and continuing into `hc_norm` + `down`/`inject` projections inside the same threadgroup.

Every row (`threadgroup_position_in_grid.z`) executes independently, preserving bit-exact parity across serial decode (`k=0`) and Lightning MTP verification (`k=1..3`). Multi-token prefill chunks (`rows > 6`) use the standalone fused write+steer kernel in `flashalign.py` with identical BF16/FP16 rounding and explicit 4×2,048 geometry guards.

## Supported Artifact Formats (Fail-Closed)

`SteeringSidecar.load()` validates artifacts fail-closed before serving:

1. **FlashAlign v2 / v2.5 Sidecar Directory** (~1.9 MB for 28 layers + 3 early-latch anchors):
   - `profile.json` — declared `schema` (`flashalign-hc-v2`, `v2.2`, `v2.2-r2`, `v2.5`), per-layer metadata, finite scalars
   - `profile.safetensors` — unit-norm `(8192,)` FP32 `q1`, optional orthonormal `q2` ($|\langle q_1, q_2\rangle| < 10^{-2}$), optional `w_detect`
   - Optional `hysteresis.json` + `anchors.safetensors` — early-latch prompt-decision anchors (e.g., layers `9, 10, 11`), finite thresholds, and `1 <= min_votes <= len(anchors)`
2. **GLP v1 GGUF Control Vector** (compatible with Hyperflare / `CYBER_GLP` `.gguf` files, ~1.28 MB):
   - Requires `general.architecture` in `("controlvector", "glp")`, `glp.spec_version == 1`, `glp.mode == "project"`, `glp.rank == 1`, `glp.hook_point == "residual_stream_post_layer"`, `glp.hidden_size == 8192`
   - Rejects `direction.0` (embedding layer), duplicate directions, NaN/Inf, and non-unit-norm tensors (`|norm - 1.0| > 1e-3`, no silent renormalization)
   - Verifies mandatory `glp.content_sha256` over concatenated little-endian FP32 tensors in ascending layer order, honors `glp.alpha_default`, and supports optional `OMLX_QWEN4_STEERING_BASE_MODEL` provenance pinning

## Configuration & HTTP Serving API

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `OMLX_QWEN4_STEERING_PROFILE` | unset | Path to a FlashAlign directory or GLP v1 `.gguf` file (also auto-discovered at `<model_dir>/flashalign_profile/` if present) |
| `OMLX_QWEN4_STEERING_DEFAULT_MODE` | `off` | Default mode when a sidecar is loaded (`off`, `auto`, or `on`). Always defaults to `off` (exact Stock) unless explicitly set. |
| `OMLX_QWEN4_STEERING_DEFAULT_SCALE` | `1.0` (FA) / `0.5` (GLP) | Default scale in `[0.0, 1.0]` when steering is active |
| `OMLX_QWEN4_STEERING_BASE_MODEL` | unset | Optional substring pin checked against `glp.base_model` on load |

### Per-Request OpenAI `/v1/chat/completions` Parameters

```json
{
  "model": "M4-oQe-Stock-1207",
  "messages": [{"role": "user", "content": "..."}],
  "steering_mode": "auto",
  "steering_scale": 1.0
}
```

Hyperflare-compatible nested `core_parameters` are also accepted and normalized (contradictory values return HTTP `422`):

```json
{
  "core_parameters": {
    "steering_mode": "on",
    "steering_scale": 0.5
  }
}
```

### Modes & Safety / Isolation Invariants

- **`off` (or `steering_scale: 0.0`):** Exact unhooked Stock fastpath and shared Stock KV/SSD/MTP prefix cache. Zero overhead.
- **`on`:** Active steering from token 0 at `scale in (0, 1]`. Every prefix block from token 0 onward is isolated under `fa:<sha256[:16]>:on:<scale>` so steered and Stock caches never cross-contaminate. Compatible `on` requests at identical scales can co-batch cleanly; incompatible requests never share a `BatchGenerator` decode step.
- **`auto` (Prompt-Latched Early Hysteresis):** Requires a FlashAlign v2.5 sidecar with `anchors.safetensors`. Evaluates anchor layers (`L9, L10, L11`) once on the final prompt token (guarded by `voted_layers` + `decision_completed` against double-voting). When unlatched (`hard_off_when_unlatched=True`), runs exact Stock. To prevent a latched turn's generated KV from warming a later turn whose cold prefill should remain unlatched, `auto` bypasses shared cross-request prefix cache reads/writes and resets session state on requeue.
- **Tool-turn & endpoint guards (fail-closed):**
  - OpenAI `/v1/chat/completions` inspects raw incoming `messages` before template normalization and blocks steering/auto-latching when the active turn contains `role == "tool"`, `tool_result` blocks, `<tool_response>` text, or a non-user trailing message.
  - Endpoints without an equivalent turn-provenance guard (`/v1/completions`, Anthropic `/v1/messages`, Responses API) stay pinned to `off` (Stock).
  - Steered requests are excluded from packed prefill, SpecPrefill, and remote prefill helpers until full steering-state equivalence is implemented there.
  - Invalid scales (`NaN`, `Inf`, `< 0`, `> 1`) return JSON HTTP `422`; unsupported modes or missing sidecars return JSON HTTP `400` before SSE headers open.

## Known Limitations

- **Long-context `auto` latch dilution:** At very long contexts (`16K–64K`), the final prompt token's anchor projection can be diluted by preceding context; use explicit `steering_mode: "on"` when steering must remain active after long document prefixes.
- **Steered MTP priming cache:** Because steered requests namespace prefix keys from token `0`, `oMLX`'s in-memory MTP priming snapshot tip helper currently treats them as safe misses (cold priming) rather than warm MTP snapshot hits.
- **Rare repetition loops under full late-layer dose:** In long `<think>` traces (`max_tokens=131072`), full `dose=1.0` through terminal layers `L35–L39` can occasionally increase repetition risk on code-heavy prompts; see [docs/qwen4-flashalign-training.md](qwen4-flashalign-training.md) for calibration and tapering guidance.

## Related Docs & Tools

- Training recipe & best practices: [docs/qwen4-flashalign-training.md](qwen4-flashalign-training.md)
- Portable CLI tools: [tools/qwen4_flashalign/README.md](../tools/qwen4_flashalign/README.md)
- Qwen4 M5 runtime overview: [QWEN4-M5.md](../QWEN4-M5.md)
