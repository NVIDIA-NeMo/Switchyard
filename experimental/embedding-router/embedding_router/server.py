# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision service for Switchyard's llm_classifier route in capability mode. See README.md."""

import argparse
import hmac
import json
import logging
import os
import threading
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from switchyard.translation import TranslationEngine

CHOICES = {"capable", "efficient"}

logger = logging.getLogger(__name__)


class Choice(BaseModel):
    value: str


class Question(BaseModel):
    name: str
    choices: list[Choice]


class DecisionRequest(BaseModel):
    model: str
    # Switchyard sends its messages as a JSON string.
    input: str
    questions: list[Question]


def create_app(router, api_key: str | None) -> FastAPI:
    app = FastAPI(title="Embedding router")
    engine = TranslationEngine()
    lock = threading.Lock()
    counts = {"scored": 0, "errors": 0}
    bearer = HTTPBearer(auto_error=False)

    def authorize(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if api_key is None:
            return
        token = credentials.credentials if credentials else ""
        if not hmac.compare_digest(token.encode(), api_key.encode()):
            raise HTTPException(401, "unauthorized")

    @app.get("/health")
    def health() -> dict:
        with lock:
            return {"ok": True, **counts}

    # A plain def: FastAPI runs it in a worker thread, so scoring does not block the server.
    @app.post("/v1/decisions", dependencies=[Depends(authorize)])
    def decide(request: DecisionRequest) -> dict:
        for question in request.questions:
            options = [choice.value for choice in question.choices]
            if set(options) != CHOICES:
                raise HTTPException(
                    400,
                    f"question {question.name!r} must offer capable and efficient, got {options}",
                )
        try:
            messages = json.loads(request.input)
        except json.JSONDecodeError as error:
            raise HTTPException(400, f"input is not JSON: {error}") from error
        try:
            chat = engine.encode_request("openai_chat", {"messages": messages})
            score = router.score(chat["body"]["messages"])
        except Exception as error:
            # Switchyard's fail_open sends the call to the capable model.
            with lock:
                counts["errors"] += 1
            logger.exception("decision failed")
            raise HTTPException(500, f"{type(error).__name__}: {error}"[:500]) from error
        with lock:
            counts["scored"] += 1

        probabilities = {"efficient": score, "capable": 1.0 - score}
        return {
            "model": request.model,
            "answers": [
                {
                    "name": question.name,
                    "type": "choice",
                    "choice": "efficient" if score >= 0.5 else "capable",
                    "probabilities": [
                        {"value": choice.value, "probability": probabilities[choice.value]}
                        for choice in question.choices
                    ],
                }
                for question in request.questions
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

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Hugging Face repo id or local directory of the router"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    import uvicorn
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    # The model repo carries its own code: how to render a conversation and score it.
    router_class = get_class_from_dynamic_module("router.EmbeddingRouter", args.model)
    router = router_class.from_pretrained(args.model, args.device)
    app = create_app(router, os.environ.get("EMBEDDING_ROUTER_API_KEY"))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
