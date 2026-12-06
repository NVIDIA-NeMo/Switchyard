# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from switchyard.libsy import ContextReuse, DocumentSpan, EvidenceReuse


def document(text):
    key, separator, body = text.partition("\n")
    return [DocumentSpan(key, len(key) + 1, len(text))] if separator and body else []


def result(identifier, content, name="find_article"):
    return [
        {"role": "assistant", "tool_calls": [{"id": identifier, "function": {"name": name}}]},
        {"role": "tool", "tool_call_id": identifier, "content": content},
    ]


def test_references_are_local_to_the_visible_history_and_preserve_metadata():
    reuse = EvidenceReuse("find_article", document, lambda first: f"[{first.result}/{first.rank}]")
    original = result("a", "rates\nLong policy") + result("b", "rates\nLong policy")
    projected = reuse.project(original)
    assert projected[:3] == original[:3]
    assert projected[3] == {**original[3], "content": "rates\n[1/1]"}
    assert original[3]["content"] == "rates\nLong policy"
    assert reuse.project(original[2:]) == original[2:]
    assert reuse.project(original + result("c", "terms\nOther"))[:4] == projected


def test_changed_sources_and_unrelated_tools_keep_their_text():
    reuse = EvidenceReuse("find_article", document)
    original = (
        result("a", "rates\nJanuary")
        + result("b", "rates\nApril")
        + result("c", "rates\nJanuary")
        + result("d", "rates\nJanuary", "another_tool")
        + [{"role": "user", "content": "rates\nJanuary"}]
    )
    assert reuse.project(original) == original
    unrelated = result("a", "rates\nJanuary", "another_tool") + result("b", "rates\nJanuary")
    assert reuse.project(unrelated) == unrelated


def test_an_invalid_span_leaves_the_whole_observation_out_of_the_index():
    def spans(text):
        outputs = [DocumentSpan("a", 0, 3)]
        if len(text) > 3:
            outputs.append(DocumentSpan("b", 1, 5))
        return outputs

    original = result("a", "abcde") + result("b", "abc")
    assert EvidenceReuse("find_article", spans).project(original) == original


def test_multiple_documents_in_one_result_point_back_to_the_correct_positions():
    reuse = EvidenceReuse(
        "find_article",
        lambda _: [DocumentSpan("a", 1, 2), DocumentSpan("b", 3, 4)],
        lambda first: f"#{first.result}.{first.rank}",
    )
    records = result("a", "/A/B/") + result("b", "*A*B*")
    assert reuse.project(records)[-1]["content"] == "*#1.1*#1.2*"


def test_prepared_request_rewrites_only_the_tool_body():
    reuse = ContextReuse(
        tool="find_article",
        find_reusable_context=document,
        format_reference=lambda source: f"See {source.result}",
    )
    history = result("a", "rates\nDeposit policy") + result("b", "rates\nDeposit policy")
    history[2]["reasoning_details"] = [{"type": "reasoning.text", "text": "Next search"}]
    request = {"model": "demo", "messages": history, "tools": [], "reasoning": {"effort": "max"}}
    prepared = reuse.prepare_request(request)
    expected = [*history[:-1], {**history[-1], "content": "rates\nSee 1"}]
    assert prepared == {**request, "messages": expected}
    assert history[-1]["content"] == "rates\nDeposit policy"


def test_a_title_change_even_with_the_same_body_keeps_the_full_document():
    def parts(text):
        title, _, body = text.partition("|")
        return [DocumentSpan("same-id", len(title) + 1, len(text), title)]

    history = result("a", "Old|Full policy") + result("b", "New|Full policy") + result("c", "Old|Full policy")
    assert EvidenceReuse("find_article", parts).project(history) == history


def test_unicode_spans_and_original_body_digest():
    from hashlib import sha256

    reuse = EvidenceReuse("find_article", document, lambda src: src.sha256)
    history = result("a", "café\n崩れた支払い") + result("b", "café\n崩れた支払い")
    expected = sha256("崩れた支払い".encode()).hexdigest()
    assert reuse.project(history)[-1]["content"] == "café\n" + expected


def test_context_reuse_default_formatter_uses_python_character_offsets():
    from hashlib import sha256

    reuse = ContextReuse(tool="find_article", find_reusable_context=document)
    history = result("a", "café\n預金") + result("b", "café\n預金")
    digest = sha256("預金".encode()).hexdigest()
    request = {"messages": history}
    prepared = reuse.prepare_request(request)

    assert prepared["messages"][-1]["content"] == (
        f"café\n[See result 1, document 1, ID café, SHA-256 {digest}.]"
    )
    assert reuse.prepare_request({"messages": history[2:]})["messages"] == history[2:]
