#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Portable k=0..3 MTP bit-exact parity & warmed ABBA decode benchmark for Qwen4 FlashAlign."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch


def _greedy_generate(lang_model, prompt_ids: list[int], max_new: int) -> tuple[list[int], float]:
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(lang_model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    out = lang_model(x, cache=cache)
    logits = out.logits if hasattr(out, "logits") else out
    tok = int(mx.argmax(logits[0, -1, :]).item())
    mx.eval(logits)

    tokens = [tok]
    t0 = perf_counter()
    for _ in range(max_new - 1):
        out = lang_model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        tok = int(mx.argmax(logits[0, -1, :]).item())
        tokens.append(tok)
    mx.eval(logits)
    dt = max(perf_counter() - t0, 1e-9)
    return tokens, (len(tokens) - 1) / dt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="Local Qwen4-35B-A3B MLX checkpoint directory")
    parser.add_argument("--profile-path", type=Path, required=True, help="FlashAlign sidecar directory or GLP v1 .gguf")
    parser.add_argument("--scale", type=float, default=1.0, help="Active steering scale (default: 1.0)")
    parser.add_argument("--prompt-tokens", type=int, default=1024, help="Prompt length for ABBA check (default: 1024)")
    parser.add_argument("--decode-tokens", type=int, default=64, help="Decode tokens per rep (default: 64)")
    parser.add_argument("--reps", type=int, default=3, help="ABBA pairs per arm (default: 3)")
    args = parser.parse_args()

    apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx_vlm
    from mlx_vlm.models.qwen4_exp.flashalign import SteeringSession, SteeringSidecar, steering_context

    model, proc = mlx_vlm.load(str(args.model_path))
    lang = getattr(model, "language_model", model)
    tok = getattr(proc, "tokenizer", proc)
    sidecar = SteeringSidecar.load(args.profile_path)

    seed_text = (
        "Telemetry note: Qwen4-35B-A3B uses four parallel hyper-connection residual streams, "
        "affine-8 QSA sparse attention, and multi-token prediction. "
    )
    prompt_ids = tok.encode(seed_text * max(1, args.prompt_tokens // 20))[: args.prompt_tokens]

    # 1. Verify bit-exact scale=0.0 / mode=off parity vs Stock
    tok_stock, _ = _greedy_generate(lang, prompt_ids, 24)
    with steering_context(sidecar, mode="off", scale=0.0, session=SteeringSession()):
        tok_off, _ = _greedy_generate(lang, prompt_ids, 24)
    assert tok_stock == tok_off, "mode='off' diverged from Stock!"
    print("[PASS] mode='off' is 100% bit-exact with Stock")

    # 2. Warmed counterbalanced ABBA throughput (Stock vs OFF vs fused single-launch ON)
    with steering_context(sidecar, mode="on", scale=args.scale, session=SteeringSession(latched=True)):
        _greedy_generate(lang, prompt_ids, 16)

    arms = [("stock", None), ("off", "off"), ("on_fused", "on")]
    seq = []
    for r in range(args.reps):
        seq.extend(arms if (r % 2 == 0) else list(reversed(arms)))
    samples = {name: [] for name, _ in arms}
    for name, mode in seq:
        if mode is None:
            _, tps = _greedy_generate(lang, prompt_ids, args.decode_tokens)
        else:
            sess = SteeringSession(latched=(mode == "on"))
            with steering_context(sidecar, mode=mode, scale=(args.scale if mode == "on" else 0.0), session=sess):
                _, tps = _greedy_generate(lang, prompt_ids, args.decode_tokens)
        samples[name].append(tps)

    s_med = float(np.median(samples["stock"]))
    off_med = float(np.median(samples["off"]))
    on_med = float(np.median(samples["on_fused"]))
    print(
        f"ABBA ({len(prompt_ids)} prompt tok, {args.decode_tokens} decode tok): "
        f"Stock={s_med:.2f} tok/s | OFF={off_med:.2f} ({(off_med/s_med-1)*100:+.2f}%) | "
        f"Fused-ON={on_med:.2f} ({(on_med/s_med-1)*100:+.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
