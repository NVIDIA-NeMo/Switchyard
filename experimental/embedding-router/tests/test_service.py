# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from embedding_router.server import create_app
from fastapi.testclient import TestClient

# A short agent conversation in Switchyard's message format.
SWITCHYARD_MESSAGES = [
    {"role": "system", "content": [{"type": "text", "text": "You are an agent."}]},
    {"role": "user", "content": [{"type": "text", "text": "Fix the failing test in parser.py"}]},
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me look."},
            {
                "type": "tool_call",
                "id": "c1",
                "name": "bash",
                "arguments": {"command": "pytest -q"},
            },
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_call_id": "c1",
                "content": [{"type": "text", "text": "1 failed, 3 passed"}],
            }
        ],
    },
]

# What the router receives: the same conversation as chat-completions messages.
CHAT_MESSAGES = [
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": "Fix the failing test in parser.py"},
    {
        "role": "assistant",
        "content": "Let me look.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"pytest -q"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "1 failed, 3 passed"},
]


class FakeRouter:
    def __init__(self, score):
        self.value = score
        self.seen = None

    def score(self, messages):
        self.seen = messages
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def client(router, api_key="secret"):
    return TestClient(create_app(router, api_key))


def post(client, body, key="secret"):
    headers = {"authorization": f"Bearer {key}"} if key else {}
    response = client.post("/v1/decisions", json=body, headers=headers)
    return response.status_code, response.json()


def decision_request(choices=("capable", "efficient")):
    # Shaped like Switchyard's OpenAI Decisions request: the conversation is a JSON string.
    return {
        "model": "embedding-router",
        "input": json.dumps(SWITCHYARD_MESSAGES),
        "questions": [
            {
                "name": "route",
                "type": "choice",
                "instructions": "Pick a model.",
                "choices": [{"value": c, "description": c} for c in choices],
            }
        ],
    }


def test_answers_route_question_with_score():
    router = FakeRouter(0.3)
    status, body = post(client(router), decision_request())
    assert status == 200
    (route,) = body["answers"]
    assert route["name"] == "route"
    assert route["choice"] == "capable"
    probabilities = {p["value"]: p["probability"] for p in route["probabilities"]}
    assert probabilities == {"capable": pytest.approx(0.7), "efficient": 0.3}
    assert router.seen == CHAT_MESSAGES
    # Switchyard rejects a response without these usage fields.
    assert body["usage"]["input_tokens_details"] == {"cached_tokens": 0, "cache_write_tokens": 0}
    assert body["usage"]["output_tokens_details"] == {"reasoning_tokens": 0}


def test_rejects_missing_or_wrong_key():
    service = client(FakeRouter(0.3))
    assert post(service, decision_request(), key=None)[0] == 401
    assert post(service, decision_request(), key="wrong")[0] == 401


def test_rejects_other_questions_before_scoring():
    router = FakeRouter(0.3)
    status, body = post(client(router), decision_request(choices=("yes", "no")))
    assert status == 400
    assert "capable and efficient" in body["detail"]
    assert router.seen is None


def test_scoring_failure_is_a_server_error():
    service = client(FakeRouter(RuntimeError("GPU lost")))
    assert post(service, decision_request())[0] == 500
    assert service.get("/health").json() == {"ok": True, "scored": 0, "errors": 1}


def test_health():
    service = client(FakeRouter(0.3), api_key=None)
    post(service, decision_request(), key=None)
    assert service.get("/health").json() == {"ok": True, "scored": 1, "errors": 0}
