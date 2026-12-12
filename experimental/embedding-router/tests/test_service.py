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


def client(router):
    return TestClient(create_app(router))


def post(client, body):
    response = client.post("/v1/decisions", json=body)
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


def test_rejects_other_questions_before_scoring():
    router = FakeRouter(0.3)
    status, body = post(client(router), decision_request(choices=("yes", "no")))
    assert status == 400
    assert "capable and efficient" in body["detail"]
    assert router.seen is None


def test_rejects_input_that_is_not_a_message_list():
    router = FakeRouter(0.3)
    request = decision_request() | {"input": json.dumps({"role": "user"})}
    assert post(client(router), request)[0] == 400
    assert router.seen is None


@pytest.mark.parametrize("score", [RuntimeError("GPU lost"), float("nan"), 1.5])
def test_scoring_failure_is_a_server_error(score):
    status, body = post(client(FakeRouter(score)), decision_request())
    assert status == 500
    # The error type only: exception text can carry conversation content.
    assert body["detail"] in {"scoring failed: RuntimeError", "scoring failed: ValueError"}


def test_health():
    assert client(FakeRouter(0.3)).get("/health").json() == {"ok": True}
