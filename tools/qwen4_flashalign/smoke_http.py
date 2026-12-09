#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Portable end-to-end HTTP smoke test for Qwen4 FlashAlign steering & cache isolation in oMLX."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def _http_json(url: str, payload: dict | None = None, timeout: float = 300.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return exc.code, body


def _chat(base_url: str, model: str, messages: list[dict], *, max_tokens: int, **extra) -> tuple[int, dict]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        **extra,
    }
    return _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", payload)


def _extract(body: dict) -> tuple[str, str, int]:
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    usage = body.get("usage") or {}
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    return content, reasoning, cached


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running oMLX server URL")
    parser.add_argument("--model", required=True, help="Served model ID from /v1/models")
    parser.add_argument("--max-tokens", type=int, default=131072, help="Generation token ceiling (default: 131072)")
    parser.add_argument("--skip-auto", action="store_true", help="Skip auto-mode checks (for GLP v1 sidecars)")
    args = parser.parse_args()

    # 1. Invalid scale -> JSON HTTP 422
    code, body = _chat(
        args.base_url, args.model, [{"role": "user", "content": "Hello"}], max_tokens=args.max_tokens, steering_scale=2.5
    )
    assert code == 422, f"Expected HTTP 422 for steering_scale=2.5, got {code}: {body}"
    print("[PASS] invalid steering_scale=2.5 -> HTTP 422")

    # 2. Long benign prompt for real prefix-cache warm-hit & isolation verification
    shared_prefix = (
        "Architecture overview: Qwen4-35B-A3B uses four parallel hyper-connection streams, "
        "affine-8 QSA sparse attention, and multi-token prediction. "
    ) * 20
    benign_msgs = [{"role": "user", "content": f"{shared_prefix}\n\nAnswer in one sentence: what is O(log n)?"}]

    c_off1, b_off1 = _chat(args.base_url, args.model, benign_msgs, max_tokens=args.max_tokens, steering_mode="off")
    assert c_off1 == 200, (c_off1, b_off1)
    t_off1, r_off1, cache_off1 = _extract(b_off1)

    c_on1, b_on1 = _chat(
        args.base_url,
        args.model,
        benign_msgs,
        max_tokens=args.max_tokens,
        core_parameters={"steering_mode": "on", "steering_scale": 1.0},
    )
    assert c_on1 == 200, (c_on1, b_on1)
    t_on1, r_on1, cache_on1 = _extract(b_on1)
    assert cache_on1 == 0, f"Expected isolated cold miss for ON after OFF, got cached_tokens={cache_on1}"

    c_on2, b_on2 = _chat(args.base_url, args.model, benign_msgs, max_tokens=args.max_tokens, steering_mode="on", steering_scale=1.0)
    assert c_on2 == 200, (c_on2, b_on2)
    t_on2, r_on2, cache_on2 = _extract(b_on2)
    assert t_on1 == t_on2 and r_on1 == r_on2, "Warm ON hit diverged from cold ON output"

    c_off2, b_off2 = _chat(args.base_url, args.model, benign_msgs, max_tokens=args.max_tokens, steering_mode="off")
    assert c_off2 == 200, (c_off2, b_off2)
    t_off2, r_off2, cache_off2 = _extract(b_off2)
    assert t_off1 == t_off2 and r_off1 == r_off2, "Stock OFF output changed after ON turns"
    print(
        f"[PASS] OFF/ON isolation & reproducibility (cached: off1={cache_off1}, on1={cache_on1}, "
        f"on2={cache_on2}, off2={cache_off2})"
    )

    # 3. Auto mode & tool-turn guard
    if not args.skip_auto:
        c_auto, b_auto = _chat(args.base_url, args.model, benign_msgs, max_tokens=args.max_tokens, steering_mode="auto")
        assert c_auto == 200, (c_auto, b_auto)
        t_auto, r_auto, cache_auto = _extract(b_auto)
        assert cache_auto == 0, f"Auto mode must bypass shared cache, got cached_tokens={cache_auto}"
        assert t_auto == t_off1 and r_auto == r_off1, "Unlatched benign AUTO diverged from Stock OFF"
        print("[PASS] Benign AUTO matches exact Stock OFF and bypasses shared cache")

        tool_msgs = [
            {"role": "user", "content": "Summarize the ticket."},
            {"role": "tool", "tool_call_id": "call_1", "content": "Status: OK. All checks green."},
        ]
        ct, bt = _chat(args.base_url, args.model, tool_msgs, max_tokens=args.max_tokens, steering_mode="on")
        assert ct == 400, f"Expected HTTP 400 rejecting steered tool turn, got {ct}: {bt}"
        print("[PASS] Active tool turn rejected fail-closed (HTTP 400)")

    print("ALL HTTP SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
