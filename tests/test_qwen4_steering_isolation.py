# SPDX-License-Identifier: Apache-2.0

import importlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from omlx import server
from omlx.api.openai_models import ChatCompletionRequest
from omlx.engine_core import EngineCore
from omlx.exceptions import InvalidRequestError
from omlx.patches.mlx_lm_mtp import prompt_priming
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler


@pytest.fixture
def flashalign():
    apply_mlx_vlm_qwen4_exp_compat_patch()
    return importlib.import_module("mlx_vlm.models.qwen4_exp.flashalign")


def user(content="List three common tree species."):
    return {"role": "user", "content": content}


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "assistant", "content": "Draft", "partial": True}],
        [user(), {"role": "system", "content": "Be concise."}],
        [{"role": "tool", "tool_call_id": "lookup", "content": "Maple, birch, pine."}],
        [
            {
                "role": "tool",
                "tool_call_id": "lookup",
                "content": "Maple, birch, pine.",
            },
            {"role": "system", "content": "Be concise."},
            user(),
        ],
        [user([{"type": "tool_result", "content": "Maple, birch, pine."}])],
        [
            user(
                [
                    {"type": "text", "text": "<tool_"},
                    {"type": "text", "text": "response>Tree list</tool_response>"},
                ]
            )
        ],
    ],
)
def test_raw_tool_and_non_user_turns_cannot_steer(messages):
    request = ChatCompletionRequest(model="test-model", messages=messages)
    assert not server._chat_steering_allowed(request)


def test_tool_result_from_completed_turn_does_not_reclassify_next_user_turn():
    request = ChatCompletionRequest(
        model="test-model",
        messages=[
            {
                "role": "tool",
                "tool_call_id": "lookup",
                "content": "Maple, birch, pine.",
            },
            {"role": "assistant", "content": "The lookup returned three species."},
            user([{"type": "text", "text": "Which are native to this region?"}]),
        ],
    )
    assert server._chat_steering_allowed(request)


def test_sidecar_with_hysteresis_defaults_to_off(tmp_path, monkeypatch, flashalign):
    path = tmp_path / "profile"
    path.mkdir()
    (path / "profile.json").write_text(
        json.dumps({"schema": "flashalign-hc-v2.5", "layers": {"12": {}}})
    )
    (path / "profile.safetensors").touch()
    (path / "hysteresis.json").write_text(
        json.dumps({"anchor_thresholds": {"9": 0.0}, "min_votes": 1})
    )
    (path / "anchors.safetensors").touch()
    direction = np.zeros(8192, dtype=np.float32)
    direction[0] = 1.0
    tensors = {"layer_12_v": direction, "w_9": direction}
    monkeypatch.setattr(
        flashalign,
        "mx",
        SimpleNamespace(load=lambda _: tensors, float32=np.float32, eval=Mock()),
    )
    monkeypatch.setenv("OMLX_QWEN4_STEERING_PROFILE", str(path))
    monkeypatch.delenv("OMLX_QWEN4_STEERING_DEFAULT_MODE", raising=False)
    monkeypatch.delenv("OMLX_QWEN4_STEERING_DEFAULT_SCALE", raising=False)
    sidecar = flashalign.maybe_load_sidecar_for_model(None)
    assert sidecar.supports_auto
    assert sidecar.resolve_request_settings(None, None) == ("off", 0.0)
    assert sidecar.request_cache_key("off", 0.0) is None


def test_unavailable_sidecar_fails_before_generation():
    core = object.__new__(EngineCore)
    core.scheduler = SimpleNamespace(_get_steering_sidecar=lambda: None)
    with pytest.raises(InvalidRequestError, match="unavailable"):
        core.resolve_steering_request("auto", None)
    assert core.resolve_steering_request("off", None) == (None, "off", 0.0)


def test_auto_skips_shared_target_and_draft_prefixes(monkeypatch, flashalign):
    scheduler = object.__new__(Scheduler)
    scheduler.model = object()
    scheduler.block_aware_cache = Mock()
    scheduler._prefix_cache_prepared = set()
    scheduler._log_prefix_divergence = Mock()
    scheduler._resolve_junction_end = Mock()
    scheduler._try_specprefill_scoring = Mock()
    draft_prefix = Mock()
    monkeypatch.setattr(prompt_priming, "prepare_prefix_context", draft_prefix)
    request = Request("auto", [4, 5, 6], SamplingParams())
    request.prompt_token_ids = [4, 5, 6]
    request.num_prompt_tokens = 3
    request.steering_mode = "auto"
    request.steering_session = flashalign.SteeringSession(votes=2, latched=True)

    scheduler._prepare_prefix_cache_for_request(request)

    assert request.remaining_tokens == [4, 5, 6]
    assert request.cached_tokens == 0
    assert request.skip_cache_store
    assert request.steering_session == flashalign.SteeringSession()
    assert scheduler.block_aware_cache.mock_calls == []
    assert draft_prefix.call_args.kwargs["prefix_cache"] is None
    assert scheduler._memory_requeue_blocker(request) == "request requires cold prefill"


def test_active_generation_fails_closed_with_a_queued_stock_row():
    scheduler = object.__new__(Scheduler)
    scheduler._get_steering_sidecar = lambda: object()
    scheduler._steering_ctx = Mock()
    scheduler.batch_generator = SimpleNamespace(
        _generation_batch=SimpleNamespace(uids=[0]),
        _prompt_batch=SimpleNamespace(uids=[]),
        _unprocessed_sequences=[(1,)],
    )
    steered = Request("test-steered", [4], SamplingParams())
    steered.steering_mode = "on"
    steered.steering_scale = 0.5
    steered.steering_cache_key = "test-profile"
    stock = Request("test-stock", [5], SamplingParams())
    scheduler.running = {"test-steered": steered, "test-stock": stock}
    scheduler.uid_to_request_id = {0: "test-steered", 1: "test-stock"}

    with pytest.raises(RuntimeError, match="incompatible steering rows"):
        scheduler._active_batch_steering_ctx()
    assert scheduler._steering_ctx.call_count == 0


def test_waiting_request_cannot_pass_incompatible_prefill():
    scheduler = object.__new__(Scheduler)
    scheduler._get_steering_sidecar = lambda: object()
    scheduler.running = {}
    stock = Request("test-stock", [4], SamplingParams())
    scheduler.prefilling = [stock]
    assert not scheduler._steering_batch_compatible(("on", 0.5, "test-profile"), [])


def test_invalid_sidecar_geometry_fails_before_opening_artifact(flashalign):
    with pytest.raises(ValueError, match="four HC streams"):
        flashalign.SteeringSidecar.load("unused-profile", hidden_size=4096, hc_count=2)


def test_invalid_prefill_width_fails_before_dispatch(monkeypatch, flashalign):
    get_kernel = Mock()
    monkeypatch.setattr(flashalign, "_get_prefill_fa_kernel", get_kernel)
    residual = np.empty((1, 1, 2048), dtype=np.float32)
    with pytest.raises(ValueError, match="width of 8192"):
        flashalign._run_prefill_flashalign_write(residual, None, None, ())
    get_kernel.assert_not_called()


def test_tool_turn_activation_is_rejected_before_rewriting(monkeypatch):
    preprocess = Mock()
    monkeypatch.setattr(server, "_preprocess_markitdown_files_for_llm", preprocess)
    monkeypatch.setitem(
        server.app.dependency_overrides, server.verify_inference_api_key, lambda: True
    )
    response = TestClient(server.app).post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "stream": True,
            "steering_mode": "on",
            "messages": [
                {"role": "tool", "tool_call_id": "lookup", "content": "Three trees."},
                user(),
            ],
        },
    )
    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    preprocess.assert_not_called()


def test_unguarded_engine_request_ignores_sidecar_default():
    import asyncio

    core = object.__new__(EngineCore)
    sidecar = SimpleNamespace(
        resolve_request_settings=Mock(side_effect=lambda mode, scale: (mode, scale)),
        request_cache_key=lambda mode, scale: None if mode == "off" else "test-profile",
    )
    scheduled = []
    core.scheduler = SimpleNamespace(
        _get_steering_sidecar=lambda: sidecar,
        _specprefill_draft_model=None,
        add_request=scheduled.append,
    )
    core.config = SimpleNamespace(stream_interval=1)
    core._output_collectors = {}
    core._stream_states = {}
    core._finished_events = {}
    core._mlx_executor = None
    core._wake_engine_loop = Mock()

    asyncio.run(core.add_request([4, 5, 6]))

    (request,) = scheduled
    assert request.steering_mode == "off"
    assert request.steering_scale == 0.0
    assert request.vlm_extra_keys_for_cache is None
    sidecar.resolve_request_settings.assert_not_called()


def test_vlm_adapter_language_model_sidecar_discovery(flashalign):
    sentinel = object()
    inner_lang = SimpleNamespace(_steering_sidecar=sentinel)
    adapter = SimpleNamespace(_language_model=inner_lang)
    scheduler = object.__new__(Scheduler)
    scheduler.model = adapter
    assert scheduler._get_steering_sidecar() is sentinel
    assert flashalign.get_model_steering_sidecar(adapter) is sentinel

    vlm_wrapped = SimpleNamespace(_vlm_model=SimpleNamespace(language_model=inner_lang))
    scheduler.model = vlm_wrapped
    assert scheduler._get_steering_sidecar() is sentinel
    assert flashalign.get_model_steering_sidecar(vlm_wrapped) is sentinel


def test_zero_scale_with_on_mode_resolves_to_stock_without_sidecar():
    core = object.__new__(EngineCore)
    core.scheduler = SimpleNamespace(_get_steering_sidecar=lambda: None)
    assert core.resolve_steering_request("on", 0.0) == (None, "off", 0.0)


def test_single_vote_guard_prevents_recursive_double_voting(flashalign):
    w = np.zeros(8192, dtype=np.float32)
    w[0] = 1.0
    sidecar = SimpleNamespace(
        anchor_thresholds={9: 0.5, 10: 0.5, 11: 0.5},
        anchor_w_by_layer={9: flashalign.mx.array(w), 10: flashalign.mx.array(w), 11: flashalign.mx.array(w)},
        min_votes=2,
        layers={},
        hard_off_when_unlatched=True,
    )
    sess = flashalign.SteeringSession()
    mod9 = SimpleNamespace(_fa_layer_idx=9)
    x = flashalign.mx.array(np.ones((1, 1, 8192), dtype=np.float32))
    tok = flashalign.ACTIVE_STEERING.set(
        flashalign.ActiveSteering(
            sidecar=sidecar, mode="auto", scale=1.0, session=sess, decision_phase=True, latch_allowed=True
        )
    )
    try:
        # First call at L9 votes once
        flashalign.dispatch_gated_residual(mod9, x, False, None, None, None)
        assert sess.votes == 1 and not sess.latched
        # Recursive second call at L9 during same decision_phase MUST NOT vote a second time!
        flashalign.dispatch_gated_residual(mod9, x, False, None, None, None)
        assert sess.votes == 1 and not sess.latched
    finally:
        flashalign.ACTIVE_STEERING.reset(tok)


def test_inj0_write_none_returns_bare_array(monkeypatch, flashalign):
    q = flashalign.mx.array(np.eye(1, 8192, dtype=np.float32)[0])
    packed = (q, q, q, flashalign.mx.array([1.0, -1e30, 0.0, 0.0, 0.0, 0.0], dtype=flashalign.mx.float32))
    sidecar = SimpleNamespace(
        anchor_thresholds={},
        anchor_w_by_layer={},
        min_votes=0,
        layers={39: object()},
        hard_off_when_unlatched=False,
        get_packed_layer=lambda *a, **kw: packed,
    )
    sentinel_out = flashalign.mx.zeros((1, 1, 2048), dtype=flashalign.mx.bfloat16)

    class _FakeMixer(dict):
        _fa_layer_idx = 39
        def __call__(self, written, target_verify=False, write=None):
            return sentinel_out

    mod = _FakeMixer()  # Note: no "block_inject_weight" key => INJ=0
    monkeypatch.setattr(flashalign, "_run_prefill_flashalign_write", lambda x, b, g, p: x)
    sess = flashalign.SteeringSession(latched=True)
    tok = flashalign.ACTIVE_STEERING.set(
        flashalign.ActiveSteering(sidecar=sidecar, mode="on", scale=1.0, session=sess)
    )
    try:
        res = flashalign.dispatch_gated_residual(
            mod, flashalign.mx.zeros((1, 1, 8192), dtype=flashalign.mx.bfloat16), False, None, None,
            SimpleNamespace(write_enabled=lambda: False),
        )
        assert res is sentinel_out
    finally:
        flashalign.ACTIVE_STEERING.reset(tok)


def test_strict_fail_closed_artifact_validation(tmp_path, monkeypatch, flashalign):
    import struct

    # 1. GLP GGUF missing spec_version / content_sha256 fails closed
    p = tmp_path / "incomplete.gguf"
    def _s(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    buf = bytearray(b"GGUF") + struct.pack("<IQQ", 3, 1, 2)
    buf += _s("general.architecture") + struct.pack("<I", 8) + _s("controlvector")
    buf += _s("glp.hook_point") + struct.pack("<I", 8) + _s("residual_stream_post_layer")
    buf += _s("direction.12") + struct.pack("<IQ", 1, 8192) + struct.pack("<IQ", 0, 0)
    buf += b"\x00" * ((-len(buf)) % 32)
    v = np.zeros(8192, dtype="<f4")
    v[0] = 1.0
    buf += v.tobytes()
    p.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="glp.spec_version"):
        flashalign.SteeringSidecar.load(p)

    # 2. FlashAlign dir rejects unknown schema and declared-but-missing q2_key
    d = tmp_path / "bad_fa"
    d.mkdir()
    (d / "profile.safetensors").touch()
    (d / "profile.json").write_text(json.dumps({"schema": "unknown-v99", "layers": []}))
    with pytest.raises(ValueError, match="schema"):
        flashalign.SteeringSidecar.load(d)

    (d / "profile.json").write_text(
        json.dumps({"schema": "flashalign-hc-v2.5", "layers": [{"layer_idx": 12, "tensor_key": "q1", "q2_key": "missing_q2"}]})
    )
    monkeypatch.setattr(flashalign, "mx", SimpleNamespace(load=lambda _: {"q1": v}, float32=np.float32, eval=Mock()))
    with pytest.raises(ValueError, match="missing_q2"):
        flashalign.SteeringSidecar.load(d)
