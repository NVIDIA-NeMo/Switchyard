# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the embedded harness with a recording provider."""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import IsolatedAsyncioTestCase

from examples.delegation.harness import CODEC, TEAM, run
from switchyard.libsy.delegation import specialist_request


def tool_call(name, call_id, args=None):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args or {}),
                },
            }
        ],
    }


def delegate(assignment="Translate the greeting", call_id="call_1", target="translator"):
    return tool_call("switchyard_delegate", call_id, {"target": target, "assignment": assignment})


def handback(status="completed", summary="Checked the translation"):
    return tool_call("switchyard_handback", "return_1", {"status": status, "summary": summary})


class DelegationTest(IsolatedAsyncioTestCase):
    async def test_harness_owns_history_and_usage(self):
        calls = []
        replies = iter([delegate(), {"content": "Hola"}, handback(), {"content": "Checked."}])

        def provider(client, body):
            calls.append((client, body))
            result = {"choices": [{"message": next(replies)}]}
            if len(calls) != 3:
                result["usage"] = {
                    "prompt_tokens": 100 * len(calls),
                    "prompt_tokens_details": {"cached_tokens": 10},
                    "completion_tokens": len(calls),
                }
            return result

        usage, output = StringIO(), StringIO()
        with redirect_stderr(usage), redirect_stdout(output):
            self.assertEqual(await run("Translate hello", provider), "Checked.")
        self.assertEqual([client for client, _ in calls], ["local"] * 4)
        self.assertEqual(
            [body["model"] for _, body in calls], ["frontier", "small", "small", "frontier"]
        )
        records = [json.loads(line) for line in usage.getvalue().splitlines()]
        self.assertEqual(
            [r["target"] for r in records], ["lead", "translator", "translator", "lead"]
        )
        self.assertEqual(
            records[1],
            {
                "target": "translator",
                "model": "small",
                "prompt_tokens": 200,
                "cached_tokens": 10,
                "completion_tokens": 2,
            },
        )
        self.assertIsNone(records[2]["prompt_tokens"])
        self.assertIsNone(records[2]["cached_tokens"])
        self.assertIsNone(records[2]["completion_tokens"])
        self.assertEqual(output.getvalue().strip(), "[translator] Hola")
        schema = calls[0][1]["tools"][0]["function"]["parameters"]
        self.assertEqual(schema["required"], ["target", "assignment"])
        self.assertIs(schema["properties"]["inherit_trajectory"]["default"], True)
        self.assertNotIn("task", schema["properties"])
        specialist = calls[1][1]
        self.assertEqual(set(specialist), {"model", "messages", "tools"})
        original, handoff = specialist["messages"]
        self.assertEqual(original, {"role": "user", "content": "Translate hello"})
        self.assertIn("Translate the greeting", handoff["content"])
        self.assertEqual(specialist["tools"][0]["function"]["name"], "switchyard_handback")
        self.assertEqual(calls[2][1]["messages"][-1]["content"], "Hola")
        history = calls[3][1]["messages"]
        self.assertIn("material errors", history[0]["content"])
        self.assertEqual(history[-5]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(history[-4]["tool_call_id"], "call_1")
        self.assertTrue(json.loads(history[-4]["content"])["shown_to_user"])
        self.assertEqual(history[-3]["content"], "Hola")
        self.assertEqual(history[-2]["tool_calls"][0]["function"]["name"], "switchyard_handback")
        self.assertEqual(history[-1]["tool_call_id"], "return_1")
        self.assertEqual(json.loads(history[-1]["content"])["returned_from"], "translator")
        self.assertNotIn(handoff, history)

    async def test_responses_requires_assignment(self):
        body = {"model": "team", "input": [{"role": "user", "content": "Translate hello"}]}
        request = CODEC.decode_request("openai_responses", body)["request"]
        step = await anext(TEAM.run_stream(request))
        routed = CODEC.encode_request("openai_responses", step.outcome.request)["body"]
        (tool,) = routed["tools"]
        self.assertEqual(tool["name"], "switchyard_delegate")
        self.assertEqual(tool["parameters"]["required"], ["target", "assignment"])
        self.assertIs(tool["strict"], False)
        self.assertEqual(tool["parameters"]["properties"]["inherit_trajectory"]["type"], "boolean")
        fork = specialist_request(body, assignment="Translate", inherit_trajectory=False)
        self.assertIn("complete result", fork["input"][-1]["content"])

    async def test_siblings_can_return_different_amounts_of_history(self):
        answer = tool_call(
            "switchyard_delegate",
            "first",
            {
                "target": "translator",
                "assignment": "Look up the greeting",
                "inherit_trajectory": False,
            },
        )
        second = tool_call(
            "switchyard_delegate",
            "second",
            {
                "target": "translator",
                "assignment": "Check the greeting",
                "inherit_trajectory": True,
            },
        )
        answer["tool_calls"].extend(second["tool_calls"])
        replies = iter(
            [
                answer,
                tool_call("lookup", "lookup_id"),
                {"content": "unreviewed draft"},
                handback(summary="Hola"),
                handback("blocked", "Need a name"),
                {"content": "Done"},
            ]
        )
        calls = []

        def provider(client, body):
            calls.append(body)
            return {"choices": [{"message": next(replies)}]}

        async def lookup():
            return "raw lookup result"

        definition = {"type": "function", "function": {"name": "lookup", "parameters": {}}}
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            await run("Translate hello", provider, work_tools=[(definition, lookup)])
        self.assertFalse(output.getvalue())
        self.assertIn("complete result", calls[1]["messages"][-1]["content"])
        self.assertIn("raw lookup result", calls[2]["messages"][-1]["content"])
        self.assertEqual(calls[1]["messages"][:-1], calls[4]["messages"][:-1])
        history = calls[-1]["messages"]
        self.assertEqual([m["tool_call_id"] for m in history[-4:-2]], ["first", "second"])
        self.assertEqual(
            json.loads(history[-4]["content"]),
            {
                "target": "translator",
                "status": "completed",
                "summary": "Hola",
                "shown_to_user": False,
            },
        )
        self.assertNotIn("unreviewed draft", json.dumps(history))
        self.assertNotIn("raw lookup result", json.dumps(history))
        self.assertIn("Need a name", history[-2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(json.loads(history[-1]["content"])["delegation_id"], "second")

    async def test_sibling_calls_share_the_original_context(self):
        answer = delegate()
        second = delegate("Use formal Spanish", "call_2")["tool_calls"][0]
        answer["tool_calls"].append(second)
        calls = []
        replies = iter([answer, handback(), handback("blocked"), {"content": "Done"}])

        def provider(client, body):
            calls.append(body["messages"])
            return {"choices": [{"message": next(replies)}]}

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            await run("Translate hello", provider)
        self.assertEqual(calls[1][:-1], calls[2][:-1])
        self.assertTrue(calls[2][-1]["content"].endswith("Use formal Spanish"))
        history = calls[3]
        self.assertEqual([m["tool_call_id"] for m in history[-6:-4]], ["call_1", "call_2"])
        ids = []
        for i, parent_id in [(-4, "call_1"), (-2, "call_2")]:
            call_id = history[i]["tool_calls"][0]["id"]
            ids.append(call_id)
            self.assertEqual(history[i + 1]["tool_call_id"], call_id)
            self.assertEqual(json.loads(history[i + 1]["content"])["delegation_id"], parent_id)
        self.assertNotEqual(*ids)

    async def test_chat_forwards_original_instructions_and_completed_tool_calls(self):
        call = {
            "type": "function",
            "id": "read_1",
            "function": {"name": "read_file", "arguments": '{"path":"lib.py"}'},
        }
        history = [
            {"role": "system", "content": "You are a programmer."},
            {"role": "developer", "content": "Change one line."},
            {"role": "user", "content": "Fix the sign."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [call],
                "reasoning_content": "private",
                "reasoning_details": [{"text": "private"}],
            },
            {"role": "tool", "tool_call_id": "read_1", "content": "return a - b"},
        ]
        original = json.dumps(history)
        calls = []
        replies = iter([delegate(), handback("needs_review", "Use +."), {"content": "Done"}])

        def provider(client, body):
            calls.append(body)
            return {"choices": [{"message": next(replies)}]}

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            await run(history, provider)
        self.assertEqual(json.dumps(history), original)
        specialist = calls[1]
        self.assertEqual(set(specialist), {"model", "messages", "tools"})
        self.assertEqual(
            specialist["messages"][:-1],
            [
                *history[:3],
                {"role": "assistant", "content": None, "tool_calls": [call]},
                history[4],
            ],
        )
        self.assertIn("switchyard_handback", specialist["messages"][-1]["content"])
        self.assertNotIn("switchyard_delegate", json.dumps(specialist))

    def test_responses_preserves_native_items_and_top_level_instructions(self):
        history = [
            {"role": "developer", "content": "Check all edge cases."},
            {"role": "user", "content": [{"type": "input_text", "text": "Fix one line."}]},
            {"type": "reasoning", "encrypted_content": "private state"},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Reading the file."}],
            },
            {
                "type": "function_call",
                "call_id": "a",
                "name": "read_file",
                "arguments": '{"path":"lib.py"}',
            },
            {"type": "function_call_output", "call_id": "a", "output": "return a - b"},
        ]
        request = {
            "instructions": "Preserve formatting.",
            "input": history,
            "tools": [{"type": "function", "name": "switchyard_delegate"}],
            "model": "lead",
            "previous_response_id": "lead-only",
        }
        body = specialist_request(request, assignment="Check the sign", tools=request["tools"])
        self.assertEqual(set(body), {"instructions", "input", "tools"})
        (tool,) = body["tools"]
        self.assertEqual(tool["name"], "switchyard_handback")
        self.assertEqual(tool["parameters"]["required"], ["status", "summary"])
        self.assertEqual(body["instructions"], request["instructions"])
        self.assertEqual(body["input"][:-1], history[:2] + history[3:])
        self.assertTrue(body["input"][-1]["content"].endswith("Check the sign"))
        self.assertNotIn("private", json.dumps(body))
        body["input"][1]["content"][0]["text"] = "edited"
        self.assertEqual(history[1]["content"][0]["text"], "Fix one line.")

    def test_responses_string_input_and_chat_reasoning_blocks(self):
        body = specialist_request({"input": "Translate hello"}, assignment="Translate")
        self.assertEqual(body["input"][0], {"role": "user", "content": "Translate hello"})
        visible = {"type": "text", "text": "Reading the file."}
        history = [
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "private"}]},
            {"role": "assistant", "content": [{"type": "reasoning", "text": "private"}, visible]},
        ]
        messages = specialist_request({"messages": history}, assignment="Read")["messages"]
        self.assertEqual(messages[:-1], [{"role": "assistant", "content": [visible]}])

    async def test_work_loop_returns_full_trajectory(self):
        calls = []
        replies = iter(
            [
                delegate("Check both totals"),
                tool_call("lookup", "call_1", {"key": "a"}),
                tool_call("lookup", "next", {"key": "b"}),
                {"role": "assistant", "content": "Mismatch", "reasoning_content": "private"},
                handback("needs_review", "Check the second total"),
                {"content": "Reviewing."},
            ]
        )

        async def lookup(key):
            return {"a": 1, "b": 2}[key]

        def provider(client, body):
            calls.append(body)
            return {"choices": [{"message": next(replies)}]}

        definition = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
            },
        }
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            await run("Check totals", provider, work_tools=[(definition, lookup)])
        self.assertFalse(output.getvalue())
        self.assertEqual(
            [body["model"] for body in calls], ["frontier"] + ["small"] * 4 + ["frontier"]
        )
        for body in calls[1:-1]:
            self.assertEqual(
                [t["function"]["name"] for t in body["tools"]], ["lookup", "switchyard_handback"]
            )
        self.assertEqual(calls[2]["messages"][-1]["content"], "1")
        self.assertEqual(calls[3]["messages"][-1]["content"], "2")
        final = calls[-1]
        self.assertEqual(
            [t["function"]["name"] for t in final["tools"]], ["lookup", "switchyard_delegate"]
        )
        history = final["messages"]
        self.assertNotIn("private", json.dumps(history))
        self.assertEqual(sum(m["role"] == "user" for m in history), 1)
        self.assertEqual(history[-3]["content"], "Mismatch")
        self.assertIn(
            "Check the second total", history[-2]["tool_calls"][0]["function"]["arguments"]
        )
        for i in (-7, -5, -2):
            self.assertEqual(history[i]["tool_calls"][0]["id"], history[i + 1]["tool_call_id"])
        self.assertNotEqual(history[-7]["tool_calls"][0]["id"], "call_1")
        self.assertEqual([history[i]["content"] for i in (-6, -4)], ["1", "2"])

    async def test_handback_can_deliver_text_in_the_same_turn(self):
        reply = handback()
        reply["content"] = "Hola"
        replies = iter([delegate(), reply, {"content": "Checked."}])

        def provider(client, body):
            return {"choices": [{"message": next(replies)}]}

        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            await run("Translate hello", provider)
        self.assertEqual(output.getvalue().strip(), "[translator] Hola")

    async def test_no_completion_without_explicit_handback(self):
        calls = []

        def provider(client, body):
            calls.append(body["model"])
            reply = delegate() if body["model"] == "frontier" else {"content": "Done"}
            return {"choices": [{"message": reply}]}

        with self.assertRaisesRegex(RuntimeError, "before handback"), redirect_stderr(StringIO()):
            await run("Translate hello", provider, specialist_turn_limit=5)
        self.assertEqual(calls, ["frontier"] + ["small"] * 5)

    async def test_rejects_invalid_delegation(self):
        for args in (
            {},
            {"focus": "hint"},
            {"assignment": " "},
            {"assignment": None},
            {"assignment": "Translate", "inherit_trajectory": "false"},
            {"assignment": "Translate", "inherit_trajectory": 0},
            {"assignment": "Translate", "inherit_trajectory": None},
        ):

            def provider(client, body, args=args):
                self.assertEqual(body["model"], "frontier")
                reply = tool_call("switchyard_delegate", "id", {"target": "translator", **args})
                return {"choices": [{"message": reply}]}

            with (
                self.subTest(args=args),
                self.assertRaises(ValueError),
                redirect_stderr(StringIO()),
            ):
                await run("Translate hello", provider)

    async def test_rejects_invalid_handback_or_unauthorized_tools(self):
        mixed = handback()
        mixed["tool_calls"].append(tool_call("lookup", "bad")["tool_calls"][0])
        for invalid in (
            handback("maybe"),
            handback(summary=" "),
            mixed,
            delegate(),
            tool_call("lookup", "id"),
        ):
            replies = iter([delegate(), invalid])

            def provider(client, body, replies=replies):
                return {"choices": [{"message": next(replies)}]}

            with (
                self.subTest(invalid=invalid),
                self.assertRaises(ValueError),
                redirect_stderr(StringIO()),
            ):
                await run("Translate hello", provider)

    async def test_model_cannot_select_an_unadvertised_target(self):
        def provider(client, body):
            return {"choices": [{"message": delegate(target="lead")}]}

        with self.assertRaisesRegex(ValueError, "Invalid specialist"), redirect_stderr(StringIO()):
            await run("Translate hello", provider)
