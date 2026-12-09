# SPDX-License-Identifier: Apache-2.0

import pytest
from fastapi.testclient import TestClient

from omlx import server
from omlx.api.openai_models import ChatCompletionRequest

CHAT = {
    "model": "test-model",
    "messages": [{"role": "user", "content": "List three common tree species."}],
}


@pytest.fixture
def client(monkeypatch):
    async def get_engine(model, *, lease):
        return object()

    monkeypatch.setitem(
        server.app.dependency_overrides, server.verify_inference_api_key, lambda: True
    )
    monkeypatch.setattr(server, "get_engine_for_model", get_engine)
    monkeypatch.setattr(server._server_state, "oq_manager", None)
    return TestClient(server.app)


@pytest.mark.parametrize("scale", ["NaN", "Inf", "-Inf", "1.01", "-0.01"])
@pytest.mark.parametrize("nested", [False, True])
def test_invalid_scale_is_rejected_before_streaming(client, scale, nested):
    settings = {"steering_scale": scale}
    if nested:
        settings = {"core_parameters": settings}
    response = client.post(
        "/v1/chat/completions", json={**CHAT, **settings, "stream": True}
    )
    assert response.status_code == 422
    assert response.headers["content-type"] == "application/json"


@pytest.mark.parametrize(
    "settings",
    [
        {"steering_mode": "on"},
        {"core_parameters": {"steering_mode": "auto"}},
        {"steering_scale": 0.5},
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_unavailable_steering_is_a_json_error(client, settings, stream):
    response = client.post(
        "/v1/chat/completions", json={**CHAT, **settings, "stream": stream}
    )
    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["param"] == "steering_mode"


@pytest.mark.parametrize(
    "settings",
    [
        {"steering_mode": "invalid"},
        {"steering_mode": "on", "core_parameters": {"steering_mode": "off"}},
        {"steering_scale": 0.25, "core_parameters": {"steering_scale": 0.5}},
    ],
)
def test_bad_steering_settings_are_rejected(client, settings):
    response = client.post("/v1/chat/completions", json={**CHAT, **settings})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"steering_mode": "off", "steering_scale": 0.5},
        {"core_parameters": {"steering_mode": "off", "steering_scale": 0.0}},
    ],
)
def test_stock_settings_do_not_request_steering(settings):
    request = ChatCompletionRequest(**CHAT, **settings)
    assert not request.requests_active_steering
