# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from embedding_router.render import RenderSettings, SimpleTokenCounter, render
from embedding_router.server import Service, make_handler, to_chat

# The same conversation in Switchyard's message format and in chat-completions format.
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
    {
        "role": "assistant",
        "content": [
            {"type": "tool_call", "id": "c2", "name": "edit", "arguments": {"path": "parser.py"}}
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_call_id": "c2",
                "content": [{"type": "text", "text": "ok\n\nCommand exited with code 2"}],
            }
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "tool_call", "id": "c3", "name": "bash", "arguments": {"command": "ls"}}
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_call_id": "c3",
                "content": [{"type": "text", "text": "parser.py"}],
            }
        ],
    },
]

# Output of the training code's render for this conversation with these settings.
EXPECTED_TEXT = (
    "[TASK]\nFix the failing test in parser.py\n\n"
    "[STEP 1]\nCOMMAND: pytest -q\nOUTPUT (exit 0):\n1 failed, 3 passed\n\n"
    '[STEP 2]\nCALL edit: {"path": "parser.py"}\nOUTPUT (exit 2):\nok\n\n'
    "[STEP 3]\nCOMMAND: ls\nOUTPUT (exit 0):\nparser.py"
)
SETTINGS = RenderSettings(budget_tokens=500, last_steps=3, assume_exit_zero=True)


def test_switchyard_messages_render_like_training():
    text = render(to_chat(SWITCHYARD_MESSAGES), SETTINGS, SimpleTokenCounter()).text
    assert text == EXPECTED_TEXT


def test_render_drops_oldest_steps_over_budget():
    text = render(
        to_chat(SWITCHYARD_MESSAGES),
        RenderSettings(budget_tokens=60, last_steps=3),
        SimpleTokenCounter(),
    ).text
    assert text.startswith(
        "[TASK]\nFix the failing test in parser.py\n\n[2 earlier steps not shown]"
    )
    assert text.endswith("[STEP 3]\nCOMMAND: ls\nOUTPUT:\nparser.py")


class FakeRouter:
    def __init__(self, score):
        self.value = score
        self.seen = None

    def prepare(self, messages):
        self.seen = messages
        return messages

    def score(self, prepared):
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
    return {
        "model": "embedding-router",
        "input": SWITCHYARD_MESSAGES,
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
    assert router.seen == to_chat(SWITCHYARD_MESSAGES)
    # Switchyard's Decisions client rejects a response without these usage fields.
    assert body["usage"]["input_tokens_details"] == {"cached_tokens": 0, "cache_write_tokens": 0}
    assert body["usage"]["output_tokens_details"] == {"reasoning_tokens": 0}


def test_accepts_messages_as_a_json_string(serve):
    router = FakeRouter(0.3)
    request = decision_request()
    request["input"] = json.dumps(SWITCHYARD_MESSAGES)
    assert post(serve(router), request)[0] == 200
    assert router.seen == to_chat(SWITCHYARD_MESSAGES)


def test_rejects_missing_or_wrong_key(serve):
    url = serve(FakeRouter(0.3))
    assert post(url, decision_request(), key=None)[0] == 401
    assert post(url, decision_request(), key="wrong")[0] == 401


def test_rejects_other_questions(serve):
    status, body = post(serve(FakeRouter(0.3)), decision_request(choices=("yes", "no")))
    assert status == 500
    assert "capable and efficient" in body["error"]


def test_scoring_failure_is_a_server_error(serve):
    status, _ = post(serve(FakeRouter(RuntimeError("GPU lost"))), decision_request())
    assert status == 500


def test_health(serve):
    url = serve(FakeRouter(0.3), api_key=None)
    post(url, decision_request(), key=None)
    with urllib.request.urlopen(url + "/health") as response:
        assert json.loads(response.read()) == {"ok": True, "scored": 1, "errors": 0}
