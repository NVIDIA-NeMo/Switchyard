# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision service for Switchyard's llm_classifier route in capability mode. See README.md."""

import argparse
import json
import logging
import math
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from switchyard.translation import TranslationEngine

CHOICES = {"capable", "efficient"}

logger = logging.getLogger(__name__)


class Router(Protocol):
    def score(self, messages: list[dict[str, Any]]) -> float:
        """P(the efficient model can take the next call), from chat-completions messages."""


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


def create_app(router: Router) -> FastAPI:
    app = FastAPI(title="Embedding router")
    engine = TranslationEngine()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True}

    # Sync on purpose: FastAPI runs it in a worker thread.
    @app.post("/v1/decisions")
    def decide(request: DecisionRequest) -> dict[str, Any]:
        for question in request.questions:
            options = [choice.value for choice in question.choices]
            if set(options) != CHOICES:
                raise HTTPException(
                    400,
                    f"question {question.name!r} must offer capable and efficient, got {options}",
                )
        try:
            messages = json.loads(request.input)
            chat = engine.encode_request("openai_chat", {"messages": messages})
        except Exception as error:
            raise HTTPException(
                400, f"input is not a Switchyard message list: {type(error).__name__}"
            ) from error
        try:
            score = router.score(chat["body"]["messages"])
            if not (math.isfinite(score) and 0.0 <= score <= 1.0):
                raise ValueError(f"router score {score} is not a probability")
        except Exception as error:
            logger.exception("scoring failed")
            raise HTTPException(500, f"scoring failed: {type(error).__name__}") from error

        probabilities = {"efficient": score, "capable": 1.0 - score}
        return {
            "model": request.model,
            "answers": [
                {
                    "name": question.name,
                    "type": "choice",
                    # Capability mode routes on the probabilities; the format also requires a choice.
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

    # Runs code from the model repo.
    router_class = get_class_from_dynamic_module("router.EmbeddingRouter", args.model)
    router = router_class.from_pretrained(args.model, device=args.device)
    # Keep idle connections open longer than Switchyard does (90 seconds). With uvicorn's default of
    # 5 seconds, Switchyard can reuse a connection just as this server closes it; that decision call
    # then fails and the route falls back to the capable model.
    uvicorn.run(create_app(router), host=args.host, port=args.port, timeout_keep_alive=120)


if __name__ == "__main__":
    main()
