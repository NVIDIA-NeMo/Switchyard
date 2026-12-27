# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test the delegation example and specialist request builder."""

import json

import pytest

from examples.delegation.harness import CODEC, TEAM, run
from switchyard.libsy.delegation import specialist_request


def tc(name, call_id, args=None):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args or {})}}]}

def delegate(assignment="Translate hello", call_id="call_1", target="translator", inherit=None):
    return tc("switchyard_delegate", call_id, {"target": target, "assignment": assignment, **({} if inherit is None else {"inherit_trajectory": inherit})})

def handback(status="completed", summary="Done"):
    return tc("switchyard_handback", "return_1", {"status": status, "summary": summary})

def record(replies):
    calls, answers = [], iter(replies)
    return calls, lambda client, body: (calls.append(body), {"choices": [{"message": next(answers)}]})[1]


async def test_delegation_roundtrip_and_usage(capsys):
    calls, replies = [], iter([delegate(), {"content": "Hola"}, handback(), {"content": "Checked."}])

    def provider(client, body):
        calls.append((client, body))
        usage = {"usage": {"prompt_tokens": 100 * len(calls), "prompt_tokens_details": {"cached_tokens": 10}, "completion_tokens": len(calls)}} if len(calls) != 3 else {}
        return {"choices": [{"message": next(replies)}], **usage}

    assert await run("Translate hello", provider) == "Checked."
    out = capsys.readouterr()
    assert [c for c, _ in calls] == ["local"] * 4 and [b["model"] for _, b in calls] == ["frontier", "small", "small", "frontier"]
    records = [json.loads(line) for line in out.err.splitlines()]
    assert [r["target"] for r in records] == ["lead", "translator", "translator", "lead"]
    assert records[1] == {"target": "translator", "model": "small", "prompt_tokens": 200, "cached_tokens": 10, "completion_tokens": 2}
    assert records[2]["prompt_tokens"] is None and records[2]["completion_tokens"] is None and out.out.strip() == "[translator] Hola"
    history = calls[3][1]["messages"]
    assert json.loads(history[-4]["content"])["shown_to_user"] is True and json.loads(history[-1]["content"])["returned_from"] == "translator"


async def test_siblings_work_tools_and_id_collision(capsys):
    first = delegate("Look up", "call_1", inherit=False)
    first["tool_calls"].extend(delegate("Check", "call_2", inherit=True)["tool_calls"])
    calls, provider = record([first, tc("lookup", "call_1", {"key": "a"}), {"role": "assistant", "content": "draft", "reasoning_content": "secret"}, handback(summary="Hola"), tc("lookup", "call_1", {"key": "b"}), handback("needs_review", "Check b"), {"content": "Done"}])

    async def lookup(key):
        return {"a": 1, "b": 2}[key]

    defn = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"key": {"type": "string"}}}}}
    await run("Translate hello", provider, work_tools=[(defn, lookup)])
    history = calls[-1]["messages"]
    assert not capsys.readouterr().out and "complete result" in calls[1]["messages"][-1]["content"]
    assert "secret" not in json.dumps(history) and "draft" not in json.dumps(history)
    assert json.loads(history[-6]["content"]) == {"target": "translator", "status": "completed", "summary": "Hola", "shown_to_user": False}
    assert history[-4]["tool_calls"][0]["id"] != "call_1" and history[-4]["tool_calls"][0]["id"] == history[-3]["tool_call_id"]
    assert json.loads(history[-1]["content"])["delegation_id"] == "call_2"


async def test_specialist_request_formats_and_reasoning_stripping():
    req = {"model": "team", "input": [{"role": "user", "content": "Hi"}]}
    step = await anext(TEAM.run_stream(CODEC.decode_request("openai_responses", req)["request"]))
    (tool,) = CODEC.encode_request("openai_responses", step.outcome.request)["body"]["tools"]
    assert tool["name"] == "switchyard_delegate" and tool["parameters"]["required"] == ["target", "assignment"]
    resp_in = [{"role": "user", "content": [{"type": "input_text", "text": "Fix"}]}, {"type": "additional_tools", "tools": [{"type": "function", "name": "lead_only"}]}, {"type": "reasoning", "encrypted_content": "secret"}, {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{}"}]
    fork = specialist_request({"instructions": "Keep style.", "input": resp_in}, assignment="Check", inherit_trajectory=False, tools=())
    assert set(fork) == {"instructions", "input", "tools"} and "secret" not in json.dumps(fork) and "lead_only" not in json.dumps(fork) and "complete result" in fork["input"][-1]["content"]
    assert specialist_request({"input": "Hi"}, "Go")["input"][0] == {"role": "user", "content": "Hi"}
    visible = {"type": "text", "text": "Visible"}
    chat_hist = [{"role": "assistant", "content": [{"type": "thinking", "thinking": "secret"}]}, {"role": "assistant", "content": [{"type": "reasoning", "text": "secret"}, visible], "reasoning_content": "secret"}]
    assert specialist_request({"messages": chat_hist}, "Read")["messages"][:-1] == [{"role": "assistant", "content": [visible]}]


async def test_handback_required_before_turn_limit():
    calls = []

    def provider(client, body):
        calls.append(body["model"])
        return {"choices": [{"message": delegate() if body["model"] == "frontier" else {"content": "Done"}}]}

    with pytest.raises(RuntimeError, match="before handback"):
        await run("Hi", provider, specialist_turn_limit=3)
    assert calls == ["frontier"] + ["small"] * 3


@pytest.mark.parametrize("args", [{"target": "lead", "assignment": "Go"}, {"target": "translator"}, {"target": "translator", "assignment": "Go", "extra": 1}, {"target": "translator", "assignment": " "}, {"target": "translator", "assignment": "Go", "inherit_trajectory": "false"}])
async def test_rejects_invalid_delegation(args):
    calls, provider = record([tc("switchyard_delegate", "id", args)])
    with pytest.raises(ValueError):
        await run("Hi", provider)
    assert [b["model"] for b in calls] == ["frontier"]


@pytest.mark.parametrize("invalid", [handback("maybe"), handback(summary=" "), {**handback(), "tool_calls": [*handback()["tool_calls"], *tc("lookup", "bad")["tool_calls"]]}, delegate(), tc("lookup", "id")])
async def test_rejects_invalid_handback_or_unauthorized_tool(invalid):
    _, provider = record([delegate(), invalid])
    with pytest.raises(ValueError):
        await run("Hi", provider)
