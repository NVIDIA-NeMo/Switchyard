# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embed Switchyard in a Chat Completions harness. Uses a local model provider."""

import asyncio
import json
import sys
import urllib.request
from pathlib import Path
from uuid import uuid4

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from switchyard.libsy import AlgorithmFactory, Step
from switchyard.libsy.deferred_images import DeferredImages
from switchyard.libsy.delegation import (
    HANDBACK,
    specialist_request,
    validate_handback,
    visible_history,
)
from switchyard.translation import TranslationEngine

SOURCE = Path(__file__).with_name("routes.toml").read_text()
CONFIG = tomllib.loads(SOURCE)
CLIENTS = CONFIG["llm_clients"]
TEAM = AlgorithmFactory.from_toml(SOURCE).build_configured()["team"]
TARGETS = TEAM.target_models()
CODEC = TranslationEngine()


def complete(client, body):
    # Replace this function with the harness's instrumented provider client.
    request = urllib.request.Request(
        CLIENTS[client]["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def tool_result(tool, output):
    return {"role": "tool", "tool_call_id": tool["id"], "content": json.dumps(output)}


async def execute_work(tool, handlers):
    function = tool["function"]
    handler = handlers.get(function["name"])
    if handler is None:
        raise ValueError("Unknown work tool")
    return tool_result(tool, await handler(**json.loads(function["arguments"])))


async def switchyard_delegate(call, allowed, original, args, handlers, turn_limit):
    if not isinstance(args, dict) or args.get("target") not in allowed:
        raise ValueError("Invalid specialist target")
    if args.keys() - {"inherit_trajectory"} != {"target", "assignment"}:
        raise ValueError("Invalid specialist arguments")
    target = args["target"]
    inherit = args.get("inherit_trajectory", True)
    fork = specialist_request(
        original,
        assignment=args["assignment"],
        inherit_trajectory=inherit,
        tools=original.get("tools", ()),
    )
    start = len(fork["messages"])
    turns = 0
    while turn_limit is None or turns < turn_limit:
        turns += 1
        reply = await call(target, fork)
        reply = {**reply, "role": "assistant"}
        tools = reply.get("tool_calls") or []
        if not tools and not reply.get("content"):
            raise ValueError("Empty specialist turn")
        fork["messages"] = [*fork["messages"], reply]
        if any(t["function"]["name"] == HANDBACK for t in tools):
            if len(tools) != 1:
                raise ValueError("Handback must be the only call in its turn")
            handback = json.loads(tools[0]["function"]["arguments"])
            validate_handback(handback)
            trajectory = visible_history(fork["messages"][start:])
            if not inherit:
                return {"target": target, **handback, "shown_to_user": False}, trajectory
            # Show only text delivered with or immediately before a successful handback.
            text = trajectory[-1].get("content")
            if not text and len(trajectory) > 1 and trajectory[-2]["role"] == "assistant":
                text = trajectory[-2].get("content")
            shown = handback["status"] == "completed" and bool(text)
            if shown:
                print(f"[{target}] {text}")
            receipt = {
                "target": target,
                "status": handback["status"],
                "shown_to_user": shown,
                "history": "Specialist turns follow in delegation order through switchyard_handback.",
            }
            return receipt, trajectory
        for tool in tools:
            fork["messages"].append(await execute_work(tool, handlers))
    raise RuntimeError("Specialist turn limit reached before handback")


def merge_forks(history, answer, results, forks):
    # Chat requires all sibling calls to have results before the next assistant turn.
    merged = [*history, answer, *results]
    used = {t["id"] for m in merged for t in m.get("tool_calls") or []}
    for parent_id, target, trajectory in forks:
        # Call IDs are local to a provider. Rename collisions on the returned copy only.
        ids = {}
        for message in trajectory:
            for tool in message.get("tool_calls") or []:
                previous = tool["id"]
                if previous in used:
                    tool["id"] = f"call_{uuid4().hex}"
                ids[previous] = tool["id"]
                used.add(tool["id"])
            if message["role"] == "tool":
                message["tool_call_id"] = ids[message["tool_call_id"]]
            merged.append(message)
        handback = trajectory[-1]["tool_calls"][0]
        merged.append(tool_result(handback, {"returned_from": target, "delegation_id": parent_id}))
    return merged


async def run(prompt, provider=complete, work_tools=(), specialist_turn_limit=None):
    """Supply (Chat function definition, async handler) pairs approved for both models."""
    defer_images = "image_target" in CONFIG["routes"]["team"]
    reserved = {"switchyard_delegate", HANDBACK}
    if defer_images:
        reserved.update({"forward_image", "attach_image"})
    definitions, handlers = [], {}
    for definition, handler in work_tools:
        name = definition["function"]["name"]
        if name in reserved or name in handlers:
            raise ValueError("Reserved or duplicate work tool")
        definitions.append(definition)
        handlers[name] = handler

    async def call(target, body):
        model = TARGETS[target]
        result = await asyncio.to_thread(provider, model["client"], {**body, "model": model["id"]})
        usage = result.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        # Emit one quote input per response, even when the provider omits usage.
        record = {
            "target": target,
            "model": model["id"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
        print(json.dumps(record), file=sys.stderr)
        return result["choices"][0]["message"]

    history = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
    images = DeferredImages(history) if defer_images else None
    if images:
        history = images.history
    for _ in range(4):
        original = {"model": "team", "messages": history}
        if definitions:
            original["tools"] = definitions
        # Only the lead's copy includes images it has asked to inspect.
        lead = original
        if images:
            lead = {**original, "messages": images.lead_view(history)}
        request = CODEC.decode_request("openai_chat", lead)
        step = await anext(TEAM.run_stream(request["request"]))
        if not isinstance(step, Step.Done):
            raise RuntimeError("Delegation should select the lead without a model call")
        outcome = step.outcome
        body = CODEC.encode_request("openai_chat", outcome.request)["body"]
        allowed = next(
            tool["function"]["parameters"]["properties"]["target"]["enum"]
            for tool in body["tools"]
            if tool["function"]["name"] == "switchyard_delegate"
        )
        if images:
            # Eligibility rules can replace the configured target on this turn.
            image_target = outcome.metadata.evidence["image_target"]
            body["tools"].extend(images.tools())
        answer = await call(outcome.selected_model_ids[0], body)
        if not answer.get("tool_calls"):
            return answer["content"]
        # Sibling calls share the same history, without pending calls or partial results.
        results, forks = [], []
        for tool in answer["tool_calls"]:
            function = tool["function"]
            name = function["name"]
            source = original
            destinations = allowed
            if images and name == "attach_image":
                ids = images.attach(json.loads(function["arguments"]))
                results.append(tool_result(tool, {"attached": ids}))
                continue
            if images and name == "forward_image":
                messages, args = images.forward(
                    history, json.loads(function["arguments"]), image_target
                )
                destinations = [image_target]
                source = {**original, "messages": messages}
            elif name == "switchyard_delegate":
                args = json.loads(function["arguments"])
            else:
                results.append(await execute_work(tool, handlers))
                continue
            receipt, trajectory = await switchyard_delegate(
                call, destinations, source, args, handlers, specialist_turn_limit
            )
            results.append(tool_result(tool, receipt))
            if args.get("inherit_trajectory", True):
                forks.append((tool["id"], receipt["target"], trajectory))
        history = merge_forks(history, answer, results, forks)
    raise RuntimeError("Turn limit reached")


if __name__ == "__main__":
    print(asyncio.run(run(sys.argv[1])))
