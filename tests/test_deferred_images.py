# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the exact media sent to each provider in the embedded harness."""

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
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args or {})},
    }


def handback(summary, status="completed"):
    args = {"status": status, "summary": summary}
    return {"tool_calls": [call("switchyard_handback", "back", args)]}


def record(replies):
    calls = []
    answers = iter(replies)

    def provider(client, body):
        calls.append(deepcopy(body))
        return {"choices": [{"message": next(answers)}]}

    return calls, provider


def images(body):
    return [
        part
        for message in body["messages"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part["type"] == "image_url"
    ]


async def test_forward_then_inspect_one_image(capsys):
    prompt = deepcopy(HISTORY)
    calls, provider = record(
        [
            {"tool_calls": [call("forward_image", "f")]},
            {"content": "internal draft"},
            handback("img_1: Pare. Check img_2.", "needs_review"),
            {"tool_calls": [call("attach_image", "a", {"image_ids": ["img_2"]})]},
            {"content": "Pare. Salida."},
        ]
    )
    result = await run(prompt, provider)
    assert result == "Pare. Salida."
    assert prompt == HISTORY
    assert not capsys.readouterr().out
    first, specialist, _, resumed, final = calls
    assert [c["model"] for c in calls] == [
        "frontier",
        "small-vision",
        "small-vision",
        "frontier",
        "frontier",
    ]
    assert "img_1" in json.dumps(first["messages"])
    assert TEXT["text"] in json.dumps(first["messages"])
    tools = {tool["function"]["name"]: tool["function"] for tool in first["tools"]}
    assert set(tools["forward_image"]["parameters"]["properties"]) == {"image_ids", "assignment"}
    assert tools["switchyard_delegate"]["parameters"]["properties"]["target"]["enum"] == [
        "translator"
    ]
    assert "attach_image" in tools
    for body in (first, resumed):
        for image in (FIRST, SECOND):
            assert image["image_url"]["url"] not in json.dumps(body)
    assert images(specialist) == [FIRST, SECOND]
    assert TEXT in specialist["messages"][0]["content"]
    assert [t["function"]["name"] for t in specialist["tools"]] == ["switchyard_handback"]
    assert "internal draft" not in json.dumps(resumed)
    receipt = json.loads(resumed["messages"][-1]["content"])
    assert receipt["summary"] == "img_1: Pare. Check img_2."
    assert receipt["status"] == "needs_review"
    assert images(final) == [SECOND]
    assert final["messages"][-1]["tool_call_id"] == "a"


async def test_siblings_and_later_delegates_only_receive_selected_images():
    calls, provider = record(
        [
            {
                "tool_calls": [
                    call("attach_image", "a", {"image_ids": ["img_2"]}),
                    call(
                        "forward_image", "f", {"image_ids": ["img_1"], "assignment": "Read sign A"}
                    ),
                ]
            },
            handback("Pare"),
            {
                "tool_calls": [
                    call(
                        "switchyard_delegate",
                        "d",
                        {"target": "translator", "assignment": "Check spelling"},
                    )
                ]
            },
            handback("OK"),
            {"content": "Done"},
        ]
    )
    await run(HISTORY, provider)
    assert list(map(images, calls)) == [[], [FIRST], [SECOND], [], [SECOND]]
    assert [calls[i]["model"] for i in (1, 3)] == ["small-vision", "small"]
    assert calls[1]["messages"][-1]["content"].endswith("Read sign A")
    assert [m["tool_call_id"] for m in calls[2]["messages"][-2:]] == ["a", "f"]
    assert all(image["image_url"]["url"] not in json.dumps(calls[3]) for image in (FIRST, SECOND))


async def test_default_scope_excludes_prior_attachments():
    prompt = [
        {"role": "user", "content": [FIRST]},
        {"role": "assistant", "content": "Pare"},
        {"role": "user", "content": [TEXT, SECOND]},
    ]
    calls, provider = record([{"tool_calls": [call("attach_image", "a")]}, {"content": "Done"}])
    await run(prompt, provider)
    assert list(map(images, calls)) == [[], [SECOND]]
    assert FIRST["image_url"]["url"] not in json.dumps(calls)


async def test_text_only_requests_keep_their_original_tools():
    calls, provider = record([{"content": "Done"}])
    await run("Hello", provider)
    assert [t["function"]["name"] for t in calls[0]["tools"]] == ["switchyard_delegate"]


async def test_omitting_image_target_preserves_direct_input(monkeypatch):
    source = harness.SOURCE.replace('image_target = "vision"', "")
    team = harness.AlgorithmFactory.from_toml(source).build_configured()["team"]
    monkeypatch.setattr(harness, "CONFIG", harness.tomllib.loads(source))
    monkeypatch.setattr(harness, "TEAM", team)
    calls, provider = record([{"content": "Done"}])
    await run(HISTORY, provider)
    assert images(calls[0]) == [FIRST, SECOND]
    assert [t["function"]["name"] for t in calls[0]["tools"]] == ["switchyard_delegate"]


@pytest.mark.parametrize(
    "tool",
    [
        call("forward_image", "f", {"target": "lead"}),
        call("forward_image", "f", {"target": "translator"}),
        call("forward_image", "f", {"target": "vision"}),
        call("switchyard_delegate", "d", {"target": "vision", "assignment": "Read this"}),
        call("forward_image", "f", {"inherit_trajectory": True}),
        call("forward_image", "f", {"assignment": " "}),
        call("forward_image", "f", {"image_ids": ["img_1", "img_3"]}),
        call("attach_image", "a", {"image_ids": []}),
        call("attach_image", "a", {"image_ids": None}),
        call("attach_image", "a", {"image_ids": ["img_1", "img_1"]}),
        call("attach_image", "a", {"image_ids": "img_1"}),
        call("attach_image", "a", {"target": "translator"}),
    ],
)
async def test_invalid_calls_never_send_an_image(tool):
    calls, provider = record([{"tool_calls": [tool]}])
    with pytest.raises(ValueError):
        await run(HISTORY, provider)
    assert list(map(images, calls)) == [[]]


def test_responses_preserves_native_parts_and_ignores_user_written_placeholders():
    text = {"type": "input_text", "text": "[Image img_1 withheld]"}
    image = {"type": "input_image", "file_id": "file_secret", "detail": "high"}
    history = [{"role": "user", "content": [text, image]}]
    store = DeferredImages(history)
    assert "file_secret" not in json.dumps(store.history)
    assert [tool["name"] for tool in store.tools(chat=False)] == ["attach_image", "forward_image"]
    store.attach({})
    visible = store.lead_view(store.history)
    fork = specialist_request({"input": visible}, assignment="Translate", inherit_trajectory=False)
    assert fork["input"][0]["content"] == [
        text,
        {"type": "input_text", "text": "[Image img_1]"},
        image,
    ]
    assert "file_secret" not in json.dumps(store.history)


async def test_batch_of_one_hundred_images_only_escalates_three():
    batch = [
        {"type": "image_url", "image_url": {"url": f"https://example.org/{i}.jpg"}}
        for i in range(100)
    ]
    calls, provider = record(
        [
            {"tool_calls": [call("forward_image", "f")]},
            handback("Check img_2, img_30 and img_100.", "needs_review"),
            {
                "tool_calls": [
                    call("attach_image", "a", {"image_ids": ["img_100", "img_2", "img_30"]})
                ]
            },
            {"content": "Done"},
        ]
    )
    await run([{"role": "user", "content": [TEXT, *batch]}], provider)
    assert list(map(images, calls)) == [[], batch, [], [batch[1], batch[29], batch[99]]]
