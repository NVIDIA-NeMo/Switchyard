# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from embedding_router.server import Service, make_handler, to_chat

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

CHAT_MESSAGES = [
    {"role": "system", "content": [{"type": "text", "text": "You are an agent."}]},
    {"role": "user", "content": [{"type": "text", "text": "Fix the failing test in parser.py"}]},
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Let me look."}],
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command": "pytest -q"}'},
            }
        ],
    },
    {"role": "user", "content": []},
    {"role": "tool", "tool_call_id": "c1", "content": "1 failed, 3 passed"},
]


def test_switchyard_messages_become_chat_messages():
    assert to_chat(SWITCHYARD_MESSAGES) == CHAT_MESSAGES


class FakeRouter:
    def __init__(self, score):
        self.value = score
        self.seen = None

    def score(self, messages):
        self.seen = messages
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


@pytest.fixture
def serve():
    servers = []

    def start(router, api_key="secret"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Service(router, api_key)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()


def post(url, body, key="secret"):
    headers = {"content-type": "application/json"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        url + "/v1/decisions", data=json.dumps(body).encode(), headers=headers
    )
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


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


def test_answers_route_question_with_score(serve):
    router = FakeRouter(0.3)
    status, body = post(serve(router), decision_request())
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


def test_rejects_missing_or_wrong_key(serve):
    url = serve(FakeRouter(0.3))
    assert post(url, decision_request(), key=None)[0] == 401
    assert post(url, decision_request(), key="wrong")[0] == 401


def test_rejects_other_questions_before_scoring(serve):
    router = FakeRouter(0.3)
    status, body = post(serve(router), decision_request(choices=("yes", "no")))
    assert status == 400
    assert "capable and efficient" in body["error"]
    assert router.seen is None


def test_scoring_failure_is_a_server_error(serve):
    status, _ = post(serve(FakeRouter(RuntimeError("GPU lost"))), decision_request())
    assert status == 500


def test_health(serve):
    url = serve(FakeRouter(0.3), api_key=None)
    post(url, decision_request(), key=None)
    with urllib.request.urlopen(url + "/health") as response:
        assert json.loads(response.read()) == {"ok": True, "scored": 1, "errors": 0}
