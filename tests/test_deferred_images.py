# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test deferred image hiding, forwarding, and attachment."""

import json
from copy import deepcopy

import pytest

from examples.delegation import harness
from examples.delegation.harness import run
from switchyard.libsy.deferred_images import DeferredImages
from switchyard.libsy.delegation import specialist_request

FIRST = {"type": "image_url", "image_url": {"url": "https://example.org/a.jpg", "detail": "low"}}
SECOND = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}
TEXT = {"type": "text", "text": "Translate these signs."}
HISTORY = [{"role": "user", "content": [FIRST, TEXT, SECOND]}]


def call(name, call_id, args=None):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args or {})}}

def handback(summary, status="completed"):
    return {"tool_calls": [call("switchyard_handback", "back", {"status": status, "summary": summary})]}

def record(replies):
    calls, answers = [], iter(replies)
    return calls, lambda client, body: (calls.append(deepcopy(body)), {"choices": [{"message": next(answers)}]})[1]

def images(body):
    return [p for m in body["messages"] if isinstance(m.get("content"), list) for p in m["content"] if p["type"] == "image_url"]


async def test_forward_attach_and_delegate_image_isolation(capsys):
    prompt = deepcopy(HISTORY)
    calls, provider = record([{"tool_calls": [call("attach_image", "a", {"image_ids": ["img_2"]}), call("forward_image", "f", {"image_ids": ["img_1"], "assignment": "Read A"})]}, {"content": "internal draft"}, handback("Pare", "needs_review"), {"tool_calls": [call("switchyard_delegate", "d", {"target": "translator", "assignment": "Check"})]}, handback("OK"), {"content": "Done"}])
    assert await run(prompt, provider) == "Done" and prompt == HISTORY and not capsys.readouterr().out
    assert [c["model"] for c in calls] == ["frontier", "small-vision", "small-vision", "frontier", "small", "frontier"]
    assert list(map(images, calls)) == [[], [FIRST], [FIRST], [SECOND], [], [SECOND]]
    assert calls[1]["messages"][-1]["content"].endswith("Read A") and "internal draft" not in json.dumps(calls[3])


async def test_default_scope_and_opt_out():
    prompt = [{"role": "user", "content": [FIRST]}, {"role": "assistant", "content": "Pare"}, {"role": "user", "content": [TEXT, SECOND]}]
    calls, provider = record([{"tool_calls": [call("attach_image", "a")]}, {"content": "Done"}])
    await run(prompt, provider)
    assert list(map(images, calls)) == [[], [SECOND]]
    no_img, provider = record([{"content": "Done"}])
    await run("Hello", provider)
    assert [t["function"]["name"] for t in no_img[0]["tools"]] == ["switchyard_delegate"]
    direct, provider = record([{"content": "Done"}])
    await run(HISTORY, provider, config_toml=harness.SOURCE.replace('image_target = "vision"', ""))
    assert images(direct[0]) == [FIRST, SECOND]


def test_responses_deferred_images_and_user_placeholder():
    text, image = {"type": "input_text", "text": "[Image img_1 withheld]"}, {"type": "input_image", "file_id": "file_secret", "detail": "high"}
    store = DeferredImages([{"role": "user", "content": [text, image]}])
    assert "file_secret" not in json.dumps(store.history) and [t["name"] for t in store.tools(chat=False)] == ["attach_image", "forward_image"]
    store.attach({})
    assert specialist_request({"input": store.lead_view(store.history)}, "Translate", False)["input"][0]["content"] == [text, {"type": "input_text", "text": "[Image img_1]"}, image]


@pytest.mark.parametrize("tool", [call("forward_image", "f", {"target": "lead"}), call("switchyard_delegate", "d", {"target": "vision", "assignment": "Read"}), call("forward_image", "f", {"assignment": " "}), call("forward_image", "f", {"image_ids": ["img_1", "img_3"]}), call("attach_image", "a", {"image_ids": []}), call("attach_image", "a", {"image_ids": ["img_1", "img_1"]}), call("attach_image", "a", {"image_ids": "img_1"})])
async def test_invalid_calls_never_send_an_image(tool):
    calls, provider = record([{"tool_calls": [tool]}])
    with pytest.raises(ValueError):
        await run(HISTORY, provider)
    assert list(map(images, calls)) == [[]]
