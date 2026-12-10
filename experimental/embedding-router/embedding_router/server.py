# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision service for Switchyard's `llm_classifier` route in capability mode.

Switchyard sends the conversation in the OpenAI Decisions format and asks one
question, `route`, with the choices `capable` and `efficient`. The service answers
with P(efficient) = p and P(capable) = 1 - p, where p is the router score. The
threshold lives in the Switchyard route: `cutoff = 1 - T` serves the efficient
model when p >= T.

    python -m embedding_router.server --checkpoint DIR --port 8765

Endpoints: `POST /v1/decisions` and `GET /health`. When the environment variable
named by `--api-key-env` is set, every POST must carry it as a bearer token.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHOICES = {"capable", "efficient"}


def _block_text(blocks) -> str:
    out = []
    for block in blocks or []:
        if isinstance(block, dict) and block.get("type") == "text":
            out.append(str(block.get("text", "")))
        elif isinstance(block, str):
            out.append(block)
    return "\n".join(out)


def to_chat(messages: list[dict] | str) -> list[dict]:
    """Switchyard's messages (role and typed content blocks) as chat-completions messages.

    The router was trained on chat-completions messages. Text blocks become text parts,
    `tool_call` blocks become assistant `tool_calls`, and `tool_result` blocks become
    `tool` messages. Other blocks are dropped because the router does not read them.
    """
    if isinstance(messages, str):  # the OpenAI Decisions client sends the messages as a JSON string
        messages = json.loads(messages)
    chat: list[dict] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, str) or content is None or "tool_calls" in message:
            chat.append(message)
            continue
        texts, calls, results = [], [], []
        for block in content:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "text":
                texts.append({"type": "text", "text": block.get("text", "")})
            elif kind == "tool_call":
                arguments = block.get("arguments")
                calls.append(
                    {
                        "id": block.get("id"),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": arguments
                            if isinstance(arguments, str)
                            else json.dumps(arguments),
                        },
                    }
                )
            elif kind == "tool_result":
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.get("tool_call_id"),
                        "content": _block_text(block.get("content")),
                    }
                )
        if role == "tool":
            chat.extend(results or [{"role": "tool", "content": _block_text(content)}])
            continue
        if texts or calls or role != "assistant":
            chat_message = {"role": role, "content": texts}
            if calls:
                chat_message["tool_calls"] = calls
            chat.append(chat_message)
        chat.extend(results)
    return chat


def answer(request: dict, score: float) -> dict:
    """The Decisions response for one score. Rejects any question other than capable/efficient."""
    answers = []
    for question in request.get("questions", []):
        options = [choice.get("value") for choice in question.get("choices") or []]
        if set(options) != CHOICES:
            raise ValueError(
                f"question {question.get('name')!r} must offer capable and efficient, got {options}"
            )
        probabilities = {"efficient": score, "capable": 1.0 - score}
        answers.append(
            {
                "name": question["name"],
                "type": "choice",
                "choice": "efficient" if score >= 0.5 else "capable",
                "probabilities": [{"value": o, "probability": probabilities[o]} for o in options],
            }
        )
    return {
        "model": request.get("model", "embedding-router"),
        "answers": answers,
        # Switchyard's Decisions client requires every usage field. The router uses no LLM tokens.
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


class Service:
    """Scores conversations with one router. `router` needs `prepare` and `score`."""

    def __init__(self, router, api_key: str | None):
        self.router = router
        self.api_key = api_key
        self.lock = threading.Lock()  # one model on one GPU: one forward pass at a time
        self.counts = {"scored": 0, "errors": 0}

    def decide(self, request: dict) -> dict:
        prepared = self.router.prepare(to_chat(request["input"]))
        with self.lock:
            score = self.router.score(prepared)
            self.counts["scored"] += 1
        return answer(request, score)


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, status: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if service.api_key is None:
                return True
            header = self.headers.get("authorization", "")
            token = header[7:].strip() if header.lower().startswith("bearer ") else ""
            return hmac.compare_digest(token.encode(), service.api_key.encode())

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                return self._send(200, {"ok": True, **service.counts})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("content-length", "0"))
            body = self.rfile.read(length)
            if not self._authorized():
                return self._send(401, {"error": "unauthorized"})
            if self.path.split("?", 1)[0].rstrip("/") != "/v1/decisions":
                return self._send(404, {"error": "not found"})
            try:
                request = json.loads(body or b"{}")
            except json.JSONDecodeError as error:
                return self._send(400, {"error": f"invalid JSON: {error}"})
            try:
                return self._send(200, service.decide(request))
            except Exception as error:  # noqa: BLE001 - Switchyard's fail_open decides what a failure means
                service.counts["errors"] += 1
                print(
                    f"decision failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True
                )
                return self._send(500, {"error": f"{type(error).__name__}: {error}"[:500]})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True, help="router checkpoint directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--api-key-env", default="EMBEDDING_ROUTER_API_KEY")
    args = parser.parse_args()

    from .model import EmbeddingRouter

    service = Service(
        EmbeddingRouter(args.checkpoint, args.device), os.environ.get(args.api_key_env)
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    server.daemon_threads = True
    print(f"embedding router listening on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
