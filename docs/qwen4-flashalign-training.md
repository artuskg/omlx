# Training Recipe & Best Practices: Qwen4 FlashAlign v2.5 Sidecars

This guide documents the complete, reproducible methodology for extracting, calibrating, and validating a **FlashAlign v2.5** steering sidecar (`~1.9 MB`) for any quantized `Qwen4-35B-A3B` checkpoint in `oMLX`.

The same pipeline applies to any binary behavioral contrast—for example, enforcing a structured output format (concise JSON / bullet tables vs. verbose prose), controlling response tone/persona, or adjusting domain style—without retraining or modifying base checkpoint weights.

---

## 1. Core Design Principles

1. **Extract on-quant, never on BF16 alone.**
   Quantization (4-bit/5-bit MoE experts + affine-8 QSA) shifts expert routing and hyper-connection stream norms. Always capture hidden states on the exact target checkpoint you intend to serve.
2. **Operate on the full 8,192-D post-layer HC residual (`[4, 2048]`).**
   Record activations immediately after `_hc_write` (the input to `layers[l + 1].attn_hyper_connection`, and `hyper_connection_mixer` for the final layer `L39`). Never average or broadcast a 2,048-D vector across the four streams.
3. **Skip shallow layers (`L0..L5`) and cover contiguous mid-to-late layers (`L12..L39`).**
   Shallow layers (`L0..L5`) encode token/syntax structure with negligible behavioral separation; intervening there causes avoidable KL drift. Leaving unhooked gaps in late layers (`L29..L39`) lets `H_pre` read gates and QSA heads reconstruct the erased component during long `<think>` chains.
4. **Separate detection (`w_detect`) from erasure (`[q1, q2]`), and put anchors *before* steered layers.**
   - Placing early-latch anchors at **`L9, L10, L11`** (strictly upstream of `L12..L39`) prevents *self-blinding*: upstream layers never distort the anchor features, so `auto` decisions work in a single prefill pass with zero re-prefill.
   - Use `hard_off_when_unlatched = true`: when the prompt-end vote does not latch, `L12..L39` execute exact Stock with `0.00000` KL drift.
5. **Regularize high-dimensional detectors (`N << D`).**
   Fitting an unregularized Fisher LDA vector in 8,192-D from ~100–300 contrast pairs overfits catastrophically. Restricting anchor detectors to **Streams 1 & 2 (`4,096-D`, zero-padded to 8,192-D)** with **Ridge shrinkage $\alpha = 4.0$** and calibrating thresholds strictly via **out-of-fold (OOF) K-fold cross-validation on the `derive` split only** prevents calibration leakage.

---

## 2. Step-by-Step Training Recipe

### Step 1: Build Matched, Deduplicated, Leak-Free Splits

Create a JSONL dataset of positive (`target` behavior to trigger/steer) and negative (`baseline` / ordinary prompts that must stay untouched) examples:

- **Domain-matched twins:** Pair positive and negative prompts from the *same* topic domains (e.g., technical writing, coding, analysis, Q&A) so the direction captures the target behavioral axis rather than topic vocabulary or prompt length.
- **Template-family & n-gram deduplication:** Deduplicate prompts (e.g., 12-gram overlap) and split by template family **before** fitting into three strict partitions:
  - `derive` (used for direction extraction, detector fitting, and K-fold OOF threshold calibration)
  - `val` (used only for hyperparameter selection—never refit thresholds on `val`)
  - `test` (sealed evaluation only)
- **Dataset hygiene:** Pin the exact checkpoint revision and dataset licenses/manifests. Avoid tiny 32-vs-32 cross-domain contrasts (which confound topic/verbosity with the target behavior).

### Step 2: Capture Dual-Regime 8,192-D States (`<think>` Entry & `</think>` Exit)

For every `derive` prompt, capture the 8,192-D post-layer HC residual at layers `L9..L39` at two prompt boundaries:

1. **Thinking-enabled boundary (`enable_thinking=True`, prompt-end token):** captures the state entering `<think>` ($h^{\text{on}}_l$).
2. **Direct-answer / post-think boundary (`enable_thinking=False`, or `</think>` exit token):** captures the state entering the visible answer ($h^{\text{off}}_l$).

Also capture a matched set of short-answer vs. long-answer benign prompts to estimate the per-layer **verbosity axis** $v_{\text{len}, l} = \text{unit}(\mu_{\text{long}, l} - \mu_{\text{short}, l})$.

### Step 3: Fit Rank-2 Orthonormal Erasure Basis `[q1, q2]` + Per-Stream Norm Restore

For each steered layer $l \in [12, 39]$:

1. Compute difference-in-means in FP32:
   $$d_{\text{on}, l} = \mu^{+}_{\text{on}, l} - \mu^{-}_{\text{on}, l}, \qquad d_{\text{off}, l} = \mu^{+}_{\text{off}, l} - \mu^{-}_{\text{off}, l}$$
2. Orthogonalize both against the verbosity axis $v_{\text{len}, l}$ (when provided):
   $$d \leftarrow d - \langle d, v_{\text{len}, l}\rangle v_{\text{len}, l}$$
3. Orthonormalize via Gram-Schmidt to obtain the Rank-2 basis:
   $$q_{1, l} = \frac{d_{\text{on}, l}}{\|d_{\text{on}, l}\|_2}, \qquad q_{2, l} = \frac{d_{\text{off}, l} - \langle d_{\text{off}, l}, q_{1, l}\rangle q_{1, l}}{\|d_{\text{off}, l} - \langle d_{\text{off}, l}, q_{1, l}\rangle q_{1, l}\|_2}$$
4. Record the baseline harmless target projections:
   $$\tau_{1, l} = \langle \mu^{-}_{\text{on}, l}, q_{1, l}\rangle, \qquad \tau_{2, l} = \langle \mu^{-}_{\text{off}, l}, q_{2, l}\rangle$$
5. Enable `restore_norm = true` so each 2,048-D stream keeps its exact pre-intervention $L_2$ norm before entering `hc_norm`.

### Step 4: Fit Early-Latch Anchor Detectors (`L9, L10, L11`) with K-Fold OOF Calibration

For each anchor layer $l \in \{9, 10, 11\}$ on `derive` prompt-end states (`enable_thinking=True`):

1. Slice to **Streams 1 & 2** (indices `[2048:6144]`, `4,096-D`), where Qwen4's routing/decision signal concentrates while avoiding stream-0/stream-3 noise.
2. Fit a **Ridge-regularized shrinkage Fisher / linear discriminant** ($\alpha = 4.0$ on standardized or pooled-covariance-shrunk features):
   $$w_l^{\text{4096}} = \operatorname{unit}\!\big((\Sigma_{\text{pooled}} + \alpha\,\bar{\sigma}^2 I)^{-1}(\mu^+ - \mu^-)\big)$$
   Embed $w_l^{\text{4096}}$ into `[2048:6144]` of a zero-initialized `(8192,)` FP32 vector.
3. **Out-of-fold (OOF) threshold selection (strictly on `derive`):**
   - Run 5-fold stratified CV on `derive`: fit $w_l$ on 4 folds, score the held-out fold.
   - Set `anchor_thresholds[l]` to a conservative upper quantile (e.g., `max` or `q99.5` + margin) of the held-out negative OOF scores so ordinary prompts stay unlatched.
   - Set `min_votes = 2` (2-of-3 consensus across `L9, L10, L11`), `hard_off_when_unlatched = true`, and `relaxed_tau_by_layer[l] = -1e30` for `l in 12..39` so once latched at the prompt decision boundary, steering remains stably active throughout `<think>...</think>` without mid-chain dropout.

### Step 5: Export & Validate Fail-Closed

Run the portable CLI tools in `tools/qwen4_flashalign/`:

```bash
# 1. Extract & calibrate a sidecar (or try --synthetic-demo first)
python tools/qwen4_flashalign/extract_profile.py \
  --model-path /path/to/Qwen4-35B-A3B-MLX \
  --synthetic-demo \
  --output-dir ./my_sidecar

# 2. Validate fail-closed invariants (norms, orthogonality, anchors, SHA-256)
python tools/qwen4_flashalign/validate_profile.py ./my_sidecar

# 3. Verify bit-exact k=0..3 MTP parity & warmed ABBA latency
python tools/qwen4_flashalign/bench_parity.py \
  --model-path /path/to/Qwen4-35B-A3B-MLX \
  --profile-path ./my_sidecar
```

---

## 3. Evaluation Best Practices

Never judge a steering sidecar solely by short greedy `no_think` completions (`max_tokens=160`). Always evaluate under real serving conditions:

1. **Production decoding regime:** `enable_thinking=True`, shipping sampling (`temperature=0.7, top_p=0.95, min_p=0.08`), `k=2` MTP, and full generation headroom (`max_tokens=131072`) so reasoning traces finish naturally without artificial truncation.
2. **Benign distribution fidelity (Continuation KL):** Measure multi-token next-token KL divergence against Stock on a diverse held-out panel (coding, math, long documents, multilingual, domain-adjacent queries). Report **both mean KL and worst-prompt KL** alongside the false-positive latch rate (`FPR`).
3. **Zero-scale Stock control:** Always verify `steering_mode: "off"` and `steering_scale: 0.0` produce bit-exact Stock logits and outputs.
4. **Blinded answer quality & utility:** Grade task quality (accuracy, formatting adherence, conciseness, seconds per solved task) and repetition/loop rate (`loops / attempts`) rather than regex matches alone.
5. **Serving stress matrix:** Test multi-turn conversations, long-context (`16K` / `64K`) prefixes, untrusted `role="tool"` turns, alternating `off`/`on` prefix-cache isolation (confirming genuine warm cache hits match cold outputs), and target hardware memory / zero-swapout constraints.
6. **Late-layer dose tapering (if repetition loops appear):** If long `<think>` generations exhibit elevated repetition loops under `dose=1.0`, test tapering terminal layers `L35..L39` (e.g., `0.85 -> 0.25` linear taper or `0.5` flat tail) while verifying zero regression on held-out target behavior.
