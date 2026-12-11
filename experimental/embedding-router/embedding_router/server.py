# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision service for Switchyard's llm_classifier route in capability mode. See README.md."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHOICES = {"capable", "efficient"}


def _text(blocks: list[dict]) -> str:
    return "\n".join(block["text"] for block in blocks if block.get("type") == "text")


def to_chat(messages: list[dict]) -> list[dict]:
    """Switchyard's messages as chat-completions messages, the format the router reads.

    Text blocks become text parts, `tool_call` blocks become assistant `tool_calls`, and
    `tool_result` blocks become `tool` messages. Other blocks are dropped.
    """
    chat: list[dict] = []
    for message in messages:
        role = message["role"]
        texts, calls, results = [], [], []
        for block in message["content"]:
            kind = block.get("type")
            if kind == "text":
                texts.append({"type": "text", "text": block["text"]})
            elif kind == "tool_call":
                arguments = block.get("arguments")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
                calls.append(
                    {
                        "id": block.get("id"),
                        "type": "function",
                        "function": {"name": block.get("name", ""), "arguments": arguments},
                    }
                )
            elif kind == "tool_result":
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.get("tool_call_id"),
                        "content": _text(block.get("content") or []),
                    }
                )
        if role == "tool":
            chat.extend(results or [{"role": "tool", "content": _text(message["content"])}])
            continue
        if texts or calls or role != "assistant":
            chat_message = {"role": role, "content": texts}
            if calls:
                chat_message["tool_calls"] = calls
            chat.append(chat_message)
        chat.extend(results)
    return chat


class Service:
    def __init__(self, router, api_key: str | None):
        self.router = router
        self.api_key = api_key
        self.lock = threading.Lock()
        self.counts = {"scored": 0, "errors": 0}

    def decide(self, request: dict) -> dict:
        questions = request["questions"]
        for question in questions:
            options = [choice["value"] for choice in question["choices"]]
            if set(options) != CHOICES:
                raise ValueError(
                    f"question {question['name']!r} must offer capable and efficient, got {options}"
                )
        # Switchyard sends the conversation as a JSON string.
        score = self.router.score(to_chat(json.loads(request["input"])))
        with self.lock:
            self.counts["scored"] += 1
        probabilities = {"efficient": score, "capable": 1.0 - score}
        return {
            "model": request["model"],
            "answers": [
                {
                    "name": question["name"],
                    "type": "choice",
                    "choice": "efficient" if score >= 0.5 else "capable",
                    "probabilities": [
                        {"value": choice["value"], "probability": probabilities[choice["value"]]}
                        for choice in question["choices"]
                    ],
                }
                for question in questions
            ],
            # Switchyard requires every usage field. The router uses no LLM tokens.
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }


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
            if self.path == "/health":
                with service.lock:
                    return self._send(200, {"ok": True, **service.counts})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            if not self._authorized():
                return self._send(401, {"error": "unauthorized"})
            if self.path != "/v1/decisions":
                return self._send(404, {"error": "not found"})
            try:
                response = service.decide(json.loads(body))
            except (ValueError, KeyError, TypeError) as error:
                return self._send(400, {"error": f"{type(error).__name__}: {error}"[:500]})
            except Exception as error:  # noqa: BLE001 - Switchyard's fail_open sends the call to the capable model
                with service.lock:
                    service.counts["errors"] += 1
                print(
                    f"decision failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True
                )
                return self._send(500, {"error": f"{type(error).__name__}: {error}"[:500]})
            return self._send(200, response)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Hugging Face repo id or local directory of the router"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    # The model repo carries its own code: how to render a conversation and score it.
    router_class = get_class_from_dynamic_module("router.EmbeddingRouter", args.model)
    service = Service(
        router_class.from_pretrained(args.model, args.device),
        os.environ.get("EMBEDDING_ROUTER_API_KEY"),
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    server.daemon_threads = True
    print(f"embedding router listening on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
