#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed CLI validator for Qwen4 FlashAlign v2/v2.5 directories and GLP v1 GGUF files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate a Qwen4-Exp FlashAlign v2/v2.5 sidecar directory or GLP v1 .gguf file."
    )
    parser.add_argument("artifact", type=Path, help="Path to FlashAlign directory or GLP v1 .gguf file")
    parser.add_argument("--hidden-size", type=int, default=2048, help="Per-stream hidden size (default: 2048)")
    parser.add_argument("--hc-count", type=int, default=4, help="Hyper-connection stream count (default: 4)")
    parser.add_argument("--num-layers", type=int, default=40, help="Model decoder layer count (default: 40)")
    parser.add_argument("--json", action="store_true", help="Emit validation summary as JSON")
    args = parser.parse_args()

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.flashalign import SteeringSidecar

    try:
        sidecar = SteeringSidecar.load(
            args.artifact,
            hidden_size=args.hidden_size,
            hc_count=args.hc_count,
            num_layers=args.num_layers,
        )
    except Exception as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1

    layers = sorted(sidecar.layers.keys())
    anchors = sorted(sidecar.anchor_thresholds.keys())
    rank2_layers = sum(1 for spec in sidecar.layers.values() if spec.q2 is not None)
    summary = {
        "valid": True,
        "name": sidecar.name,
        "format_version": sidecar.format_version,
        "source_path": str(sidecar.source_path),
        "content_sha256": sidecar.content_sha256,
        "layer_count": len(layers),
        "layer_range": [layers[0], layers[-1]] if layers else [],
        "rank2_layer_count": rank2_layers,
        "supports_auto": sidecar.supports_auto,
        "anchor_layers": anchors,
        "min_votes": sidecar.min_votes,
        "hard_off_when_unlatched": sidecar.hard_off_when_unlatched,
        "default_mode": sidecar.default_mode,
        "default_scale": sidecar.default_scale,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"VALID {summary['format_version']} sidecar {summary['name']!r}: "
            f"{summary['layer_count']} layers ({summary['layer_range'][0]}..{summary['layer_range'][1]}, "
            f"{summary['rank2_layer_count']} rank-2), anchors={anchors} (min_votes={summary['min_votes']}), "
            f"default={summary['default_mode']}@{summary['default_scale']:.2f}, "
            f"sha256={summary['content_sha256'][:16]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
