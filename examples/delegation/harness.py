# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embed Switchyard in a Chat Completions caller using a local provider."""

import asyncio
import json
import sys
import urllib.request
from functools import partial
from pathlib import Path
from uuid import uuid4

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from switchyard.libsy import AlgorithmFactory, Step, delegation
from switchyard.translation import TranslationEngine

if __package__:
    from .deferred_images import DeferredImages
else:
    from deferred_images import DeferredImages

SOURCE = Path(__file__).with_name("routes.toml").read_text()
CODEC = TranslationEngine()


def complete(clients, client, body):
    base_url = clients[client]["base_url"].rstrip("/")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    # The example allows two minutes per socket operation for local inference.
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def tool_result(tool, output):
    return {"role": "tool", "tool_call_id": tool["id"], "content": json.dumps(output)}


async def execute_work(tool, handlers):
    function = tool["function"]
    handler = handlers.get(function["name"])
    if handler is None:
        raise ValueError("Unknown work tool")
    args = json.loads(function["arguments"])
    return tool_result(tool, await handler(**args))


def validate_delegate(args, tools):
    if not isinstance(args, dict) or args.keys() - {"target", "assignment", "inherit_trajectory"}:
        raise ValueError("Invalid specialist arguments")
    # Only the targets offered on this turn are eligible, not every configured model.
    for tool in tools:
        function = tool["function"]
        if function["name"] == "switchyard_delegate":
            targets = function["parameters"]["properties"]["target"]["enum"]
            if args.get("target") in targets:
                return
    raise ValueError("The lead did not receive this delegation target")


def reserve_call_ids(tools, used):
    # Each result must point to one call, even if two models reuse the same ID.
    for tool in tools:
        if tool["id"] in used:
            tool["id"] = f"call_{uuid4().hex}"
        used.add(tool["id"])


async def switchyard_delegate(call, parent_id, original, args, handlers, turn_limit, used_ids):
    target = args["target"]
    inherit = args.get("inherit_trajectory", True)
    fork = delegation.specialist_request(
        original, args.get("assignment"), inherit, tools=original.get("tools", ())
    )
    messages = fork["messages"]
    start = len(messages)
    turns = 0
    while turn_limit is None or turns < turn_limit:
        turns += 1
        reply = await call(target, fork)
        tools = reply.get("tool_calls") or []
        if not tools and not reply.get("content"):
            raise ValueError("Empty specialist turn")
        reserve_call_ids(tools, used_ids)
        messages.append({**reply, "role": "assistant"})
        if any(tool["function"]["name"] == delegation.HANDBACK for tool in tools):
            if len(tools) != 1:
                raise ValueError("Handback must be the only call in its turn")
            break
        for tool in tools:
            messages.append(await execute_work(tool, handlers))
    else:
        raise RuntimeError("Specialist turn limit reached before handback")

    handback = json.loads(tools[0]["function"]["arguments"])
    delegation.validate_handback(handback)
    if not inherit:
        return {"target": target, **handback, "shown_to_user": False}, []

    trajectory = delegation.visible_history(messages[start:])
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
    ack = {"returned_from": target, "delegation_id": parent_id}
    trajectory.append(tool_result(tools[0], ack))
    return receipt, trajectory


def usage_record(target, model, usage):
    details = usage.get("prompt_tokens_details") or {}
    creation = usage.get("cache_creation") or {}
    record = {
        "target": target,
        "model": model,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }
    if "cost" in usage:
        record["provider_reported_usd"] = usage["cost"]
    if "cache_write_tokens" in details or "cache_creation_tokens" in details:
        record["cache_creation_tokens"] = details.get(
            "cache_write_tokens", details.get("cache_creation_tokens")
        )
    if "ephemeral_1h_input_tokens" in creation:
        record["cache_creation_1h_tokens"] = creation["ephemeral_1h_input_tokens"]
        # One-hour writes are only a subset. They don't tell us the total.
        record.setdefault("cache_creation_tokens", None)
    return record


async def run(
    prompt,
    provider=None,
    work_tools=(),
    specialist_turn_limit: int | None = None,
    config_toml: str = SOURCE,
    lead_turn_limit: int = 4,
):
    """Run the example with approved (schema, async_handler) work tools.

    Four lead turns allow three rounds of tools and a final answer. Each specialist
    runs until handback unless the caller sets a separate limit per assignment.
    """
    team = AlgorithmFactory.from_toml(config_toml).build_configured()["team"]
    targets = team.target_models()
    config = tomllib.loads(config_toml)
    if provider is None:
        provider = partial(complete, config["llm_clients"])

    async def call(target, body):
        model = targets[target]
        payload = {**body, "model": model["id"], "messages": list(body["messages"])}
        result = await asyncio.to_thread(provider, model["client"], payload)
        record = usage_record(target, model["id"], result.get("usage") or {})
        print(json.dumps(record), file=sys.stderr)
        return result["choices"][0]["message"]

    history = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
    used_ids = {tool["id"] for message in history for tool in message.get("tool_calls") or []}
    reserved = {"switchyard_delegate", delegation.HANDBACK}
    images = None
    if "image_target" in config["routes"]["team"]:
        images = DeferredImages(history)
        history = images.history
        reserved.update(("forward_image", "attach_image"))

    definitions = []
    handlers = {}
    for definition, handler in work_tools:
        name = definition["function"]["name"]
        if name in reserved or name in handlers:
            raise ValueError("Reserved or duplicate work tool")
        definitions.append(definition)
        handlers[name] = handler

    # Specialists share the history and approved tools, not the lead's routing prompt or tools.
    shared = {"model": "team", "messages": history}
    if definitions:
        shared["tools"] = definitions
    for _ in range(lead_turn_limit):
        lead = shared
        if images is not None:
            lead = {**shared, "messages": images.lead_view(history)}
        request = CODEC.decode_request("openai_chat", lead)["request"]
        step = await anext(team.run_stream(request))
        if not isinstance(step, Step.Done):
            raise RuntimeError("Delegation must select the lead without a model call")
        body = CODEC.encode_request("openai_chat", step.outcome.request)["body"]
        image_target = (step.outcome.metadata.evidence or {}).get("image_target")
        if image_target is not None:
            body.setdefault("tools", []).extend(images.tools())

        answer = await call(step.outcome.selected_model_ids[0], body)
        if not answer.get("tool_calls"):
            return answer["content"]
        reserve_call_ids(answer["tool_calls"], used_ids)
        results = []
        specialist_turns = []
        for tool in answer["tool_calls"]:
            function = tool["function"]
            name = function["name"]
            if name == "switchyard_delegate":
                args = json.loads(function["arguments"])
                validate_delegate(args, body.get("tools", ()))
                source = shared
            elif image_target is not None and name == "forward_image":
                messages, args = images.forward(
                    history, json.loads(function["arguments"]), image_target
                )
                source = {**shared, "messages": messages}
            elif image_target is not None and name == "attach_image":
                attached = images.attach(json.loads(function["arguments"]))
                results.append(tool_result(tool, {"attached": attached}))
                continue
            else:
                results.append(await execute_work(tool, handlers))
                continue

            receipt, trajectory = await switchyard_delegate(
                call, tool["id"], source, args, handlers, specialist_turn_limit, used_ids
            )
            results.append(tool_result(tool, receipt))
            specialist_turns.extend(trajectory)

        # Finish every lead call before appending any specialist turns.
        history.append(answer)
        history.extend(results)
        history.extend(specialist_turns)
    raise RuntimeError("Lead turn limit reached before the final answer")


if __name__ == "__main__":
    print(asyncio.run(run(sys.argv[1])))
