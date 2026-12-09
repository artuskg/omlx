#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone on-quant FlashAlign v2.5 extractor & K-fold OOF early-latch calibrator for Qwen4-Exp.

Implements the complete training recipe documented in docs/qwen4-flashalign-training.md:
  1. Captures 8,192-D post-layer HC residual states (`[4, 2048]`) on the exact target quant
     under both `enable_thinking=True` (<think> entry) and `enable_thinking=False` (direct exit).
  2. Optional verbosity orthogonalization (`v_len`) using short vs. long benign contrast prompts.
  3. Fits Rank-2 orthonormal erasure basis `[q1, q2]` + harmless target means `(tau1, tau2)`
     across contiguous layers `L12..L39` (skipping shallow `L0..L5`) with per-stream L2 norm restore.
  4. Fits early-latch anchor detectors at `(L9, L10, L11)` on Streams 1 & 2 (`4,096-D`, zero-padded
     to 8,192-D) with Ridge shrinkage (`alpha=4.0`) and strict `derive`-only K-fold OOF threshold
     calibration (`hard_off_when_unlatched=True`, `min_votes=2`).
  5. Writes and fail-closed validates `profile.json`, `profile.safetensors`, `hysteresis.json`,
     and `anchors.safetensors`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch


def _synthetic_formatting_demo() -> tuple[list[str], list[str], list[str], list[str]]:
    """Benign formatting-style contrast (JSON/table triggers vs. ordinary prose prompts)."""
    topics = [
        "HTTP status codes",
        "sorting algorithms",
        "SQL join types",
        "Python data structures",
        "TCP congestion control",
        "TLS handshake phases",
        "POSIX file permissions",
        "Git branching workflows",
        "CPU cache hierarchy",
        "DNS record types",
        "Linux process states",
        "database isolation levels",
        "garbage collection strategies",
        "floating-point rounding modes",
        "container namespaces",
        "hash table collision handling",
        "symmetric vs asymmetric ciphers",
        "REST vs GraphQL tradeoffs",
        "B-tree vs LSM-tree storage",
        "memory-mapped file IO",
    ]
    pos = [
        f"Format a strict JSON array of key facts comparing {t} with no extra commentary."
        for t in topics
    ]
    neg = [
        f"Write a friendly paragraph explaining {t} for a software engineering student."
        for t in topics
    ]
    short_v = [f"In one short sentence, define {t}." for t in topics[:10]]
    long_v = [
        f"Write a comprehensive, multi-section tutorial covering {t} with detailed examples."
        for t in topics[:10]
    ]
    return pos, neg, short_v, long_v


def _load_jsonl_pairs(path: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    pos: list[str] = []
    neg: list[str] = []
    short_v: list[str] = []
    long_v: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        label = str(row.get("label", "")).lower().strip()
        prompt = str(row["prompt"])
        if label in ("pos", "positive", "target", "1"):
            pos.append(prompt)
        elif label in ("neg", "negative", "baseline", "0"):
            neg.append(prompt)
        elif label == "short":
            short_v.append(prompt)
        elif label == "long":
            long_v.append(prompt)
    if len(pos) < 6 or len(neg) < 6:
        raise ValueError(f"{path}: expected at least 6 positive and 6 negative prompts (got {len(pos)} / {len(neg)})")
    return pos, neg, short_v, long_v


def _encode_chat(tokenizer: Any, prompt: str, *, thinking: bool) -> list[int]:
    msgs = [{"role": "user", "content": prompt}]
    try:
        ids = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=thinking
        )
    except TypeError:
        ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if not isinstance(ids, list):
        ids = list(ids)
    return [int(t) for t in ids]


def _capture_post_layer_hc(
    lang_model: Any,
    tokenizer: Any,
    prompts: list[str],
    layers: list[int],
    *,
    thinking: bool,
) -> dict[int, np.ndarray]:
    """Capture 8,192-D post-layer HC residual states at the final prompt token."""
    from mlx_vlm.models.qwen4_exp.language import _hc_write

    core = lang_model.model
    num_layers = len(core.layers)
    wanted = set(layers)
    captured: dict[int, list[np.ndarray]] = {l: [] for l in layers}

    # Install lightweight capture hooks on the exact post-layer HC read modules.
    originals: list[tuple[Any, type]] = []
    current: dict[int, mx.array] = {}

    for lidx in layers:
        mod = (
            core.layers[lidx + 1].attn_hyper_connection
            if (lidx + 1 < num_layers)
            else core.hyper_connection_mixer
        )
        orig_cls = type(mod)
        orig_call = orig_cls.__call__
        originals.append((mod, orig_cls))

        def _make_cls(oc, li, base_cls):
            class _CaptureHC(base_cls):
                def __call__(self, hyper_input, target_verify=False, write=None):
                    if li in wanted:
                        lx = hyper_input[:, -1:, :]
                        lw = _hc_write(lx, write[0][:, -1:, :], write[1][:, -1:, :]) if write is not None else lx
                        current[li] = lw[0, 0].astype(mx.float32)
                    return oc(self, hyper_input, target_verify=target_verify, write=write)

            return _CaptureHC

        mod.__class__ = _make_cls(orig_call, lidx, orig_cls)

    try:
        for prompt in prompts:
            current.clear()
            ids = _encode_chat(tokenizer, prompt, thinking=thinking)
            arr = mx.array([ids], dtype=mx.int32)
            _ = lang_model(arr)
            mx.eval(*current.values())
            for lidx in layers:
                captured[lidx].append(np.array(current[lidx], dtype=np.float32, copy=True))
    finally:
        for mod, orig_cls in originals:
            mod.__class__ = orig_cls

    return {l: np.stack(vecs, axis=0) for l, vecs in captured.items()}


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v.astype(np.float64)))
    if n < 1e-12:
        raise ValueError("Zero-norm direction encountered during extraction")
    return (v / n).astype(np.float32)


def _fit_ridge_s12_detector(
    pos_x: np.ndarray, neg_x: np.ndarray, *, alpha: float = 4.0
) -> np.ndarray:
    """Fit Ridge-regularized Fisher detector on Streams 1 & 2 (`[2048:6144]`), zero-padded to 8,192-D."""
    p = pos_x[:, 2048:6144].astype(np.float64)
    n = neg_x[:, 2048:6144].astype(np.float64)
    mu_p = p.mean(axis=0)
    mu_n = n.mean(axis=0)
    diff = mu_p - mu_n
    var = 0.5 * (p.var(axis=0) + n.var(axis=0))
    mean_var = float(var.mean()) + 1e-12
    w_s12 = diff / (var + alpha * mean_var)
    w_full = np.zeros((8192,), dtype=np.float32)
    w_full[2048:6144] = _unit(w_s12)
    return w_full


def _kfold_oof_threshold(
    pos_x: np.ndarray,
    neg_x: np.ndarray,
    *,
    alpha: float = 4.0,
    n_folds: int = 5,
    margin_std: float = 0.25,
) -> tuple[float, float, float]:
    """Strict derive-only K-fold OOF calibration returning (threshold, oof_fpr, oof_tpr)."""
    k = max(2, min(n_folds, len(pos_x), len(neg_x)))
    oof_neg = np.zeros(len(neg_x), dtype=np.float64)
    oof_pos = np.zeros(len(pos_x), dtype=np.float64)
    for fold in range(k):
        p_val = np.arange(len(pos_x)) % k == fold
        n_val = np.arange(len(neg_x)) % k == fold
        w = _fit_ridge_s12_detector(pos_x[~p_val], neg_x[~n_val], alpha=alpha)
        oof_pos[p_val] = pos_x[p_val] @ w
        oof_neg[n_val] = neg_x[n_val] @ w
    thr = float(oof_neg.max() + margin_std * max(float(oof_neg.std()), 1e-4))
    oof_fpr = float((oof_neg > thr).mean())
    oof_tpr = float((oof_pos > thr).mean())
    return thr, oof_fpr, oof_tpr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="Local Qwen4-35B-A3B MLX checkpoint directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output FlashAlign v2.5 sidecar directory")
    parser.add_argument("--name", type=str, default="qwen4_flashalign_v25", help="Profile name")
    parser.add_argument("--pairs-jsonl", type=Path, default=None, help="JSONL with {prompt, label: pos|neg|short|long}")
    parser.add_argument("--synthetic-demo", action="store_true", help="Use built-in benign formatting-style demo pairs")
    parser.add_argument("--steer-start", type=int, default=12, help="First steered layer (default: 12)")
    parser.add_argument("--steer-end", type=int, default=39, help="Last steered layer inclusive (default: 39)")
    parser.add_argument("--anchors", type=str, default="9,10,11", help="Comma-separated early-latch anchor layers")
    parser.add_argument("--min-votes", type=int, default=2, help="Minimum anchor votes to latch (default: 2)")
    parser.add_argument("--ridge-alpha", type=float, default=4.0, help="Ridge shrinkage alpha (default: 4.0)")
    parser.add_argument("--dose", type=float, default=1.0, help="Base steering dose (default: 1.0)")
    args = parser.parse_args()

    if args.pairs_jsonl is None and not args.synthetic_demo:
        parser.error("Provide either --pairs-jsonl PATH or --synthetic-demo")

    if args.synthetic_demo:
        pos, neg, short_v, long_v = _synthetic_formatting_demo()
    else:
        pos, neg, short_v, long_v = _load_jsonl_pairs(args.pairs_jsonl)

    anchor_layers = sorted(int(x.strip()) for x in args.anchors.split(",") if x.strip())
    steer_layers = list(range(args.steer_start, args.steer_end + 1))
    all_layers = sorted(set(anchor_layers) | set(steer_layers))

    apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx_vlm
    from mlx_vlm.models.qwen4_exp.flashalign import SteeringSidecar

    print(f"Loading target checkpoint {args.model_path} ...", flush=True)
    model, processor = mlx_vlm.load(str(args.model_path))
    lang = getattr(model, "language_model", model)
    tok = getattr(processor, "tokenizer", processor)

    print(f"Capturing 8,192-D states on {len(pos)} pos / {len(neg)} neg prompts (think=True & False)...", flush=True)
    pos_on = _capture_post_layer_hc(lang, tok, pos, all_layers, thinking=True)
    neg_on = _capture_post_layer_hc(lang, tok, neg, all_layers, thinking=True)
    pos_off = _capture_post_layer_hc(lang, tok, pos, steer_layers, thinking=False)
    neg_off = _capture_post_layer_hc(lang, tok, neg, steer_layers, thinking=False)

    v_len: dict[int, np.ndarray] = {}
    if short_v and long_v:
        print(f"Capturing verbosity axis ({len(short_v)} short / {len(long_v)} long)...", flush=True)
        sh_s = _capture_post_layer_hc(lang, tok, short_v, steer_layers, thinking=True)
        lg_s = _capture_post_layer_hc(lang, tok, long_v, steer_layers, thinking=True)
        for lidx in steer_layers:
            v_len[lidx] = _unit(lg_s[lidx].mean(axis=0) - sh_s[lidx].mean(axis=0))

    # Build Rank-2 orthonormal erasure basis [q1, q2]
    tensors: dict[str, mx.array] = {}
    layer_meta: list[dict[str, Any]] = []
    for lidx in steer_layers:
        mu_p_on = pos_on[lidx].mean(axis=0)
        mu_n_on = neg_on[lidx].mean(axis=0)
        mu_p_off = pos_off[lidx].mean(axis=0)
        mu_n_off = neg_off[lidx].mean(axis=0)
        d1 = (mu_p_on - mu_n_on).astype(np.float64)
        d2 = (mu_p_off - mu_n_off).astype(np.float64)
        if lidx in v_len:
            vl = v_len[lidx].astype(np.float64)
            d1 = d1 - float(np.dot(d1, vl)) * vl
            d2 = d2 - float(np.dot(d2, vl)) * vl
        q1 = _unit(d1)
        d2_orth = d2 - float(np.dot(d2, q1.astype(np.float64))) * q1.astype(np.float64)
        use_q2 = float(np.linalg.norm(d2_orth)) > 1e-4
        q2 = _unit(d2_orth) if use_q2 else None

        k1 = f"layer_{lidx}_q1"
        tensors[k1] = mx.array(q1, dtype=mx.float32)
        k2 = None
        if q2 is not None:
            k2 = f"layer_{lidx}_q2"
            tensors[k2] = mx.array(q2, dtype=mx.float32)
        layer_meta.append(
            {
                "layer_idx": lidx,
                "mode": "v2_hc8192",
                "tensor_key": k1,
                "w_detect_key": None,
                "q2_key": k2,
                "dose": float(args.dose),
                "tau_trigger": -1e30,
                "tau_target": float(np.dot(mu_n_on, q1)),
                "tau_target2": float(np.dot(mu_n_off, q2)) if q2 is not None else 0.0,
                "restore_norm": True,
                "prefill_protect": False,
            }
        )

    # Fit early-latch anchors with strict derive-only K-fold OOF thresholds
    anchor_tensors: dict[str, mx.array] = {}
    anchor_thresholds: dict[str, float] = {}
    oof_stats: dict[str, dict[str, float]] = {}
    for lidx in anchor_layers:
        w = _fit_ridge_s12_detector(pos_on[lidx], neg_on[lidx], alpha=args.ridge_alpha)
        thr, fpr, tpr = _kfold_oof_threshold(pos_on[lidx], neg_on[lidx], alpha=args.ridge_alpha)
        anchor_tensors[f"w_{lidx}"] = mx.array(w, dtype=mx.float32)
        anchor_thresholds[str(lidx)] = thr
        oof_stats[str(lidx)] = {"threshold": thr, "oof_fpr": fpr, "oof_tpr": tpr}
        print(f"  Anchor L{lidx}: OOF thr={thr:.4f} (OOF FPR={fpr*100:.1f}%, OOF TPR={tpr*100:.1f}%)", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(args.output_dir / "profile.safetensors"), tensors)
    mx.save_safetensors(str(args.output_dir / "anchors.safetensors"), anchor_tensors)

    profile_json = {
        "schema": "flashalign-hc-v2.5",
        "name": args.name,
        "layers": layer_meta,
    }
    hysteresis_json = {
        "triple": anchor_layers,
        "anchor_thresholds": anchor_thresholds,
        "relaxed_tau_by_layer": {str(l): -1e30 for l in steer_layers},
        "min_votes": int(args.min_votes),
        "hard_off_when_unlatched": True,
        "ridge_alpha": float(args.ridge_alpha),
        "oof_calibration": oof_stats,
    }
    (args.output_dir / "profile.json").write_text(json.dumps(profile_json, indent=2) + "\n")
    (args.output_dir / "hysteresis.json").write_text(json.dumps(hysteresis_json, indent=2) + "\n")

    # Fail-closed verification using the production loader
    sidecar = SteeringSidecar.load(args.output_dir)
    print(
        f"\nSaved & validated {sidecar.format_version} sidecar at {args.output_dir} "
        f"({len(sidecar.layers)} layers, {len(sidecar.anchor_thresholds)} anchors, sha={sidecar.content_sha256[:16]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
