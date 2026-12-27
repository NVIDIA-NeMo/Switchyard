# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embed Switchyard in a Chat Completions caller using a local provider."""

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

from switchyard.libsy import AlgorithmFactory, Step, delegation
from switchyard.libsy.deferred_images import DeferredImages
from switchyard.translation import TranslationEngine

SOURCE = Path(__file__).with_name("routes.toml").read_text()
CLIENTS = tomllib.loads(SOURCE)["llm_clients"]
TEAM = AlgorithmFactory.from_toml(SOURCE).build_configured()["team"]
CODEC = TranslationEngine()


def complete(client, body):
    req = urllib.request.Request(CLIENTS[client]["base_url"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def tool_result(tool, output):
    return {"role": "tool", "tool_call_id": tool["id"], "content": json.dumps(output)}


async def execute_work(tool, handlers):
    if (handler := handlers.get(tool["function"]["name"])) is None:
        raise ValueError("Unknown work tool")
    return tool_result(tool, await handler(**json.loads(tool["function"]["arguments"])))


async def switchyard_delegate(call, allowed, original, args, handlers, turn_limit):
    if not isinstance(args, dict) or args.get("target") not in allowed or not {"target", "assignment"} <= args.keys() <= {"target", "assignment", "inherit_trajectory"}:
        raise ValueError("Invalid specialist arguments")
    target, inherit = args["target"], args.get("inherit_trajectory", True)
    fork = delegation.specialist_request(original, args["assignment"], inherit, original.get("tools", ()))
    start, turns = len(fork["messages"]), 0
    while turn_limit is None or turns < turn_limit:
        turns += 1
        reply = {**(await call(target, fork)), "role": "assistant"}
        tools = reply.get("tool_calls") or []
        if not tools and not reply.get("content"):
            raise ValueError("Empty specialist turn")
        fork["messages"].append(reply)
        if not any(t["function"]["name"] == delegation.HANDBACK for t in tools):
            fork["messages"].extend([await execute_work(t, handlers) for t in tools])
            continue
        if len(tools) != 1:
            raise ValueError("Handback must be the only call in its turn")
        handback = json.loads(tools[0]["function"]["arguments"])
        delegation.validate_handback(handback)
        trajectory = delegation.visible_history(fork["messages"][start:])
        if not inherit:
            return {"target": target, **handback, "shown_to_user": False}, trajectory
        text = trajectory[-1].get("content") or (trajectory[-2].get("content") if len(trajectory) > 1 and trajectory[-2]["role"] == "assistant" else None)
        if shown := handback["status"] == "completed" and bool(text):
            print(f"[{target}] {text}")
        return {"target": target, "status": handback["status"], "shown_to_user": shown, "history": "Specialist turns follow in delegation order through switchyard_handback."}, trajectory
    raise RuntimeError("Specialist turn limit reached before handback")


def merge_forks(history, answer, results, forks):
    merged = [*history, answer, *results]
    used = {t["id"] for m in merged for t in m.get("tool_calls") or []}
    for parent_id, target, trajectory in forks:
        ids = {}
        for msg in trajectory:
            for tool in msg.get("tool_calls") or []:
                old = tool["id"]
                # Replace duplicate tool call IDs from specialist turns so the merged history keeps
                # unique IDs across all turns.
                tool["id"] = ids[old] = f"call_{uuid4().hex}" if old in used else old
                used.add(tool["id"])
            if msg["role"] == "tool":
                msg["tool_call_id"] = ids[msg["tool_call_id"]]
            merged.append(msg)
        merged.append(tool_result(trajectory[-1]["tool_calls"][0], {"returned_from": target, "delegation_id": parent_id}))
    return merged


async def run(prompt, provider=complete, work_tools=(), specialist_turn_limit=None, config_toml: str = SOURCE, lead_turn_limit: int = 4):
    """Run the lead-specialist loop with optional (schema, async_handler) work tools."""
    team = AlgorithmFactory.from_toml(config_toml).build_configured()["team"]
    targets = team.target_models()
    defer_images = "image_target" in tomllib.loads(config_toml)["routes"]["team"]
    reserved = {"switchyard_delegate", delegation.HANDBACK} | ({"forward_image", "attach_image"} if defer_images else set())
    items = list(work_tools)
    definitions, handlers = [d for d, _ in items], {d["function"]["name"]: h for d, h in items}
    if len(handlers) != len(definitions) or handlers.keys() & reserved:
        raise ValueError("Reserved or duplicate work tool")

    async def call(target, body):
        model = targets[target]
        payload = {**body, "model": model["id"], "messages": [*body["messages"]]}
        result = await asyncio.to_thread(provider, model["client"], payload)
        usage = result.get("usage") or {}
        print(json.dumps({"target": target, "model": model["id"], "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "completion_tokens": usage.get("completion_tokens")}), file=sys.stderr)
        return result["choices"][0]["message"]

    raw = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
    images = DeferredImages(raw) if defer_images else None
    history = images.history if images else raw
    for _ in range(lead_turn_limit):
        original = {"model": "team", "messages": history, **({"tools": definitions} if definitions else {})}
        step = await anext(team.run_stream(CODEC.decode_request("openai_chat", {**original, "messages": images.lead_view(history)} if images else original)["request"]))
        if not isinstance(step, Step.Done):
            raise RuntimeError("Delegation must select the lead without a model call")
        body = CODEC.encode_request("openai_chat", step.outcome.request)["body"]
        del_tool = next((t for t in body.get("tools") or () if t["function"]["name"] == "switchyard_delegate"), None)
        allowed = del_tool["function"]["parameters"]["properties"]["target"]["enum"] if del_tool else []
        image_target = (step.outcome.metadata.evidence or {}).get("image_target")
        can_image = bool(images and image_target is not None)
        if can_image and (extra := images.tools()):
            body.setdefault("tools", []).extend(extra)
        answer = await call(step.outcome.selected_model_ids[0], body)
        if not answer.get("tool_calls"):
            return answer["content"]
        results, forks = [], []
        for tool in answer["tool_calls"]:
            name, raw_args = tool["function"]["name"], tool["function"]["arguments"]
            if can_image and name == "attach_image":
                results.append(tool_result(tool, {"attached": images.attach(json.loads(raw_args))}))
            elif (can_image and name == "forward_image") or name == "switchyard_delegate":
                parsed = json.loads(raw_args)
                if name == "forward_image":
                    msgs, args = images.forward(history, parsed, image_target)
                    dest, source = [image_target], {**original, "messages": msgs}
                else:
                    dest, source, args = allowed, original, parsed
                receipt, trajectory = await switchyard_delegate(call, dest, source, args, handlers, specialist_turn_limit)
                results.append(tool_result(tool, receipt))
                if args.get("inherit_trajectory", True):
                    forks.append((tool["id"], receipt["target"], trajectory))
            else:
                results.append(await execute_work(tool, handlers))
        history = merge_forks(history, answer, results, forks)
    raise RuntimeError("Turn limit reached")


if __name__ == "__main__":
    print(asyncio.run(run(sys.argv[1])))
