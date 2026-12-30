# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the dictionary-based libsy Python API."""

import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import pytest

from switchyard.libsy import (
    Algorithm,
    ContextWindowExceededError,
    CustomClassifierConfig,
    DeescalationConfig,
    EscalationClassifierConfig,
    LibsyError,
    LlmClassifierConfig,
    LlmResponse,
    ModelCall,
    OutcomeMetadata,
    RoutingOutcome,
    Step,
    TaskClassifierConfig,
    algorithms,
    session_close_id,
    session_key,
)


def request_body() -> dict[str, Any]:
    return {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "hello"}],
            }
        ],
    }


class EchoClient:
    def __init__(self, model: str) -> None:
        self.model = model
        self.calls: list[dict[str, Any]] = []

    async def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(request)
        return {
            "model": self.model,
            "outputs": [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": self.model}],
                    "stop_reason": "end_turn",
                }
            ],
        }


async def ready(
    response: LlmResponse.Agg | LlmResponse.Stream,
) -> LlmResponse.Agg | LlmResponse.Stream:
    return response


async def aggregate(client: Any, request: dict[str, Any]) -> LlmResponse.Agg:
    return LlmResponse.Agg(await client.call(request))


async def run_algorithm(
    algorithm: Algorithm,
    clients: dict[str, Any] | None = None,
    *,
    models: dict[str, list[str]] | None = None,
    request: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    async def serve(call: ModelCall) -> LlmResponse.Agg:
        for index, target in enumerate(call.models):
            candidate_request = {**call.request, "model": target}
            try:
                return await aggregate((clients or {})[target], candidate_request)
            except ContextWindowExceededError:
                if index + 1 == len(call.models):
                    raise
        raise AssertionError("model call has no candidates")

    runtime_models = models if models is not None else {"any": list((clients or {}).keys())}
    async for step in algorithm.run_stream(
        request or request_body(), runtime_models, headers=headers
    ):
        match step:
            case Step.CallModel(call):
                await call.respond(serve(call))
            case Step.Done(outcome):
                assert isinstance(outcome.metadata, OutcomeMetadata)
                assert isinstance(outcome.candidate_requests, dict)
                assert UUID(outcome.metadata.outcome_id).version == 7
                if outcome.response is not None:
                    match outcome.response:
                        case LlmResponse.Agg(response):
                            return outcome.selected_model_ids[0], response
                        case LlmResponse.Stream(_):
                            raise AssertionError("test helper expected an aggregate response")
                candidates = outcome.selected_model_ids
                for index, target in enumerate(candidates):
                    candidate_request = {
                        **outcome.candidate_requests.get(target, outcome.request),
                        "model": target,
                    }
                    client = (clients or {})[target]
                    try:
                        response = await client.call(candidate_request)
                    except ContextWindowExceededError:
                        if index + 1 == len(candidates):
                            raise
                    else:
                        return outcome.selected_model_ids[0], response
    raise AssertionError("algorithm stream ended without an outcome")


async def test_random_streams_complex_steps_and_accepts_a_dictionary_response() -> None:
    client = EchoClient("fast")
    algorithm = algorithms.random()
    outcome: RoutingOutcome | None = None
    variants: list[str] = []

    models = {"any": ["fast"]}
    async for step in algorithm.run_stream(request_body(), models):
        match step:
            case Step.Done(done):
                variants.append("done")
                outcome = done

    assert variants == ["done"]
    assert outcome is not None
    assert outcome.selected_model_ids == ["fast"]
    assert outcome.response is None
    assert outcome.metadata is not None
    assert UUID(outcome.metadata.outcome_id).version == 7
    assert outcome.metadata.algorithm == "random"
    assert outcome.metadata.evidence is None
    response = await client.call(outcome.request)
    assert client.calls[0]["model"] == "fast"
    assert client.calls[0]["messages"][0]["content"] == [{"type": "text", "text": "hello"}]
    assert response["model"] == "fast"
    assert response["outputs"][0]["content"] == [{"type": "text", "text": "fast"}]


async def test_routing_call_accepts_a_streamed_response() -> None:
    async def events() -> AsyncIterator[dict[str, object]]:
        for chunk in [
            {"MessageStart": {"id": "response-1", "model": "judge"}},
            {"TextDelta": {"index": 0, "text": '{"target":"efficient"}'}},
            {"MessageStop": {"reason": "end_turn"}},
        ]:
            yield {"preservation": None, "normalized": [chunk]}

    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["target"],
        "properties": {"target": {"type": "string", "enum": ["capable", "efficient"]}},
    }
    algorithm = algorithms.llm_classifier(
        LlmClassifierConfig.custom(
            default_target="capable",
            config=CustomClassifierConfig("Choose a target.", schema, "/target"),
        )
    )
    outcome: RoutingOutcome | None = None

    models = {
        "judge": ["judge"],
        "capable": ["model-a"],
        "efficient": ["model-b"],
        "any": ["model-a", "model-b"],
    }
    async for step in algorithm.run_stream(request_body(), models):
        match step:
            case Step.CallModel(call):
                await call.respond(ready(LlmResponse.Stream(events())))
            case Step.Done(done):
                outcome = done

    assert outcome is not None
    assert outcome.selected_model_ids == ["model-b", "model-a"]


async def test_classifier_config_accepts_a_prompt_override() -> None:
    """Verify that a configured classifier prompt is rendered for the judge."""

    class JudgeClient(EchoClient):
        async def call(self, request: dict[str, Any]) -> dict[str, Any]:
            self.calls.append(request)
            return {
                "model": self.model,
                "outputs": [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    '{"crux":"bounded task","primary_rule":"SUP-1",'
                                    '"capability_boundary":"supported","p_solve":0.9}'
                                ),
                            }
                        ],
                        "stop_reason": "end_turn",
                    }
                ],
            }

    judge = JudgeClient("judge")
    weak = EchoClient("weak")
    algorithm = algorithms.llm_classifier(
        LlmClassifierConfig.capability(
            config=TaskClassifierConfig(
                0.5,
                threshold_step=0.1,
                prompt="Custom capability rubric.",
            ),
        ),
    )

    outcome: RoutingOutcome | None = None
    models = {
        "judge": ["judge"],
        "efficient": ["weak"],
        "capable": ["strong"],
        "any": ["weak", "strong"],
    }
    async for step in algorithm.run_stream(request_body(), models):
        match step:
            case Step.CallModel(call):
                await call.respond(aggregate(judge, call.request))
            case Step.Done(done):
                outcome = done

    assert outcome is not None
    assert outcome.selected_model_ids[0] == "weak"
    assert outcome.metadata is not None
    assert outcome.metadata.evidence == {
        "source": "llm-classifier",
        "score": pytest.approx(0.9),
        "threshold": pytest.approx(0.5),
    }
    response = await weak.call(outcome.request)

    prompt = judge.calls[0]["instructions"][0]["content"][0]["text"]
    assert prompt == "Custom capability rubric."
    assert judge.calls[0]["output"]["response_format"]["json_schema"]["schema"]["properties"][
        "p_solve"
    ]
    assert response["model"] == "weak"


def test_escalation_accepts_optional_deescalation_config() -> None:
    config = EscalationClassifierConfig(
        deescalation=DeescalationConfig(
            strong_min_calls=3,
            confirmations=2,
            strong_max_calls=6,
            weak_cooldown_calls=8,
        )
    )
    algorithm = LlmClassifierConfig.escalation(config=config)

    assert isinstance(algorithms.llm_classifier(algorithm), Algorithm)


async def test_custom_classifier_routes_across_named_targets() -> None:
    class JudgeClient(EchoClient):
        async def call(self, request: dict[str, Any]) -> dict[str, Any]:
            self.calls.append(request)
            return {
                "model": self.model,
                "outputs": [
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": '{"target":"efficient"}'}],
                        "stop_reason": "end_turn",
                    }
                ],
            }

    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["target"],
        "properties": {"target": {"type": "string", "enum": ["capable", "efficient"]}},
    }
    algorithm = algorithms.llm_classifier(
        LlmClassifierConfig.custom(
            default_target="capable",
            config=CustomClassifierConfig("Choose a target.", schema, "/target"),
        )
    )

    _, response = await run_algorithm(
        algorithm,
        {
            "judge": JudgeClient("judge"),
            "model-a": EchoClient("model-a"),
            "model-b": EchoClient("model-b"),
            "model-c": EchoClient("model-c"),
        },
        models={
            "judge": ["judge"],
            "capable": ["model-a", "model-c"],
            "efficient": ["model-b"],
            "any": ["model-a", "model-b", "model-c"],
        },
    )

    assert response["model"] == "model-b"


async def test_classifier_config_accepts_json_object_output() -> None:
    """Verify that Python can select JSON Object mode for a classifier judge."""

    class JudgeClient(EchoClient):
        async def call(self, request: dict[str, Any]) -> dict[str, Any]:
            self.calls.append(request)
            return {
                "model": self.model,
                "outputs": [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    '{"crux":"bounded task","primary_rule":"SUP-1",'
                                    '"capability_boundary":"supported","p_solve":0.9}'
                                ),
                            }
                        ],
                        "stop_reason": "end_turn",
                    }
                ],
            }

    judge = JudgeClient("judge")
    weak = EchoClient("weak")
    algorithm = algorithms.llm_task_classifier(
        config=TaskClassifierConfig(0.5, response_format_type="json_object"),
    )

    _, response = await run_algorithm(
        algorithm,
        {
            "judge": judge,
            "weak": weak,
            "strong": EchoClient("strong"),
        },
        models={
            "judge": ["judge"],
            "efficient": ["weak"],
            "capable": ["strong"],
            "any": ["weak", "strong"],
        },
    )

    assert judge.calls[0]["output"]["response_format"] == {"type": "json_object"}
    prompt = judge.calls[0]["instructions"][0]["content"][0]["text"]
    assert "JSON Schema" in prompt
    assert '"p_solve"' in prompt
    assert response["model"] == "weak"


def test_classifier_config_rejects_unknown_response_format() -> None:
    invalid_response_format: Any = "yaml"

    with pytest.raises(
        ValueError,
        match="response_format_type must be 'json_schema' or 'json_object'",
    ):
        TaskClassifierConfig(0.5, response_format_type=invalid_response_format)


async def test_random_weights_and_seed_are_reproducible() -> None:
    def algorithm():
        return algorithms.random(
            weights=[1, 3],
            seed=42,
        )

    first_router = algorithm()
    second_router = algorithm()
    clients = {"fast": EchoClient("fast"), "capable": EchoClient("capable")}
    first = [(await run_algorithm(first_router, clients))[1]["model"] for _ in range(100)]
    second = [(await run_algorithm(second_router, clients))[1]["model"] for _ in range(100)]

    assert first == second
    assert 65 <= second.count("capable") <= 85


def test_random_rejects_invalid_weights() -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        algorithms.random(weights=[-1])


async def test_noop_needs_no_client() -> None:
    selected_model, response = await run_algorithm(algorithms.noop())

    assert selected_model == "auto"
    assert response["outputs"][0]["content"] == [{"type": "text", "text": "OK"}]


@pytest.mark.parametrize(("method", "base"), [("model_dump", object), ("to_dict", dict)])
def test_conversion_getter_error_propagates(method: str, base: type) -> None:
    error = RuntimeError("conversion getter failed")

    def fail(self: Any) -> Any:
        raise error

    request_type = type("Request", (base,), {method: property(fail)})
    request = request_type(request_body()) if base is dict else request_type()
    with pytest.raises(RuntimeError) as caught:
        algorithms.noop().run_stream(request, {"any": ["fixture"]})
    assert caught.value is error


@pytest.mark.parametrize(
    ("headers", "message"),
    [
        ({"invalid header": "value"}, "invalid HTTP header name"),
        ({"x-valid": "invalid\nvalue"}, "failed to parse header value"),
    ],
)
def test_algorithm_rejects_invalid_headers(headers: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        algorithms.noop().run_stream(request_body(), {}, headers=headers)


async def test_algorithm_accepts_case_insensitive_duplicate_names() -> None:
    selected_model, _ = await run_algorithm(
        algorithms.noop(), headers={"X-Unused": "first", "x-unused": "second"}
    )

    assert selected_model == "auto"


def test_algorithm_rejects_header_map_capacity_overflow() -> None:
    headers = {f"x-header-{index}": "value" for index in range(32_769)}

    with pytest.raises(ValueError, match="max size reached"):
        algorithms.noop().run_stream(request_body(), {}, headers=headers)


def test_algorithm_exposes_only_streaming_execution() -> None:
    algorithm = algorithms.noop()

    assert callable(algorithm.run_stream)
    assert not hasattr(algorithm, "run")


def test_invalid_request_is_rejected_at_the_boundary() -> None:
    algorithm = algorithms.random()

    with pytest.raises(ValueError, match="unknown variant"):
        algorithm.run_stream(
            {
                "model": "auto",
                "messages": [{"role": "invalid", "content": []}],
            },
            {"any": ["fast"]},
        )


async def test_context_window_failure_falls_back_to_the_next_model() -> None:
    class OverflowClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def call(self, request: dict[str, Any]) -> dict[str, Any]:
            self.calls.append(request)
            raise ContextWindowExceededError("request exceeds context window")

    overflow = OverflowClient()
    algorithm = algorithms.stage_router(
        picker="efficient_first",
        confidence_threshold=0.5,
        efficient_system_prompt="Use the efficient tier.",
    )
    selected_model, response = await run_algorithm(
        algorithm,
        {"fast": overflow, "strong": EchoClient("strong")},
        models={
            "efficient": ["fast"],
            "capable": ["strong"],
            "any": ["fast", "strong"],
        },
    )

    assert selected_model == "fast"
    assert response["model"] == "strong"
    assert overflow.calls[0]["instructions"] == [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Use the efficient tier."}],
        }
    ]


async def test_escalation_falls_back_on_first_stream_context_overflow() -> None:
    async def overflow() -> AsyncIterator[dict[str, object]]:
        if False:
            yield {}
        raise ContextWindowExceededError("weak first-event context overflow")

    algorithm = algorithms.llm_classifier(
        LlmClassifierConfig.escalation(
            config=EscalationClassifierConfig(confirmations=1),
        )
    )
    calls: list[list[str]] = []
    outcome: RoutingOutcome | None = None
    models = {
        "judge": ["judge"],
        "efficient": ["weak"],
        "capable": ["strong"],
        "any": ["weak", "strong"],
    }

    async for step in algorithm.run_stream({**request_body(), "stream": True}, models):
        match step:
            case Step.CallModel(call):
                calls.append(call.models)
                await call.respond(ready(LlmResponse.Stream(overflow())))
            case Step.Done(done):
                outcome = done

    assert calls == [["weak"]]
    assert outcome is not None
    assert outcome.selected_model_ids == ["strong", "weak"]
    assert outcome.response is None
    assert outcome.metadata is not None
    assert outcome.metadata.evidence == {
        "source": "fallback",
        "reason_code": "context_window",
    }


async def test_stage_router_applies_additive_tool_semantics() -> None:
    """Verify that configured mutation semantics reach stage-router scoring."""

    algorithm = algorithms.stage_router(
        picker="capable_first",
        confidence_threshold=0.3,
        tool_semantics={
            "observe": ["KB_search"],
            "mutate": ["send_payment_request"],
            "plan": ["create_research_plan"],
            "new": ["send_message_to_user"],
        },
    )

    selected_model, _ = await run_algorithm(
        algorithm,
        {"strong": EchoClient("strong"), "fast": EchoClient("fast")},
        models={
            "efficient": ["fast"],
            "capable": ["strong"],
            "any": ["fast", "strong"],
        },
        request={
            "model": "auto",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "pay the balance"}],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_call",
                            "id": "call_1",
                            "name": "send_payment_request",
                            "arguments": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_call_id": "call_1",
                            "content": [{"type": "text", "text": "payment sent"}],
                            "is_error": None,
                        }
                    ],
                },
            ],
        },
    )

    assert selected_model == "fast"


def test_stage_router_rejects_unknown_tool_semantics_category() -> None:
    with pytest.raises(ValueError, match="unknown tool_semantics category"):
        algorithms.stage_router(
            picker="efficient_first",
            confidence_threshold=0.5,
            tool_semantics={"complete": ["end_conversation"]},
        )


async def test_caller_managed_state_and_session_key_across_independent_routers() -> None:
    """Two independent Python routers share session state via state/outcome.state."""
    assert session_key(None) is None
    assert session_key({}) is None
    assert session_key({"x-switchyard-session-id": "s-1"}) == (
        {"session_id": "s-1", "agent_id": None},
        False,
    )
    assert session_key(
        {
            "x-switchyard-session-id": "s-1",
            "x-claude-code-agent-id": "worker-2",
            "x-switchyard-session-final": "true",
        }
    ) == (
        {"session_id": "s-1", "agent_id": "worker-2"},
        True,
    )
    assert (
        session_key(
            {
                "x-switchyard-session-id": "s-1",
                "x-openai-subagent": "compact",
            }
        )
        is None
    )

    cfg = TaskClassifierConfig(0.5, session_affinity=True)
    pod_a = algorithms.llm_task_classifier(config=cfg)
    pod_b = algorithms.llm_task_classifier(config=cfg)
    models = {
        "judge": ["judge"],
        "efficient": ["fast"],
        "capable": ["strong"],
        "any": ["strong", "fast"],
    }
    headers = {"x-switchyard-session-id": "s-1"}
    req = {
        "model": "auto",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "design consensus"}]}],
    }

    judge_calls = 0

    async def drive_once(
        algo: Algorithm,
        state: dict[str, object],
        hdrs: dict[str, str],
    ) -> tuple[str, dict[str, object]]:
        nonlocal judge_calls
        stream = algo.run_stream(req, models, headers=hdrs, state=state)
        async for step in stream:
            match step:
                case Step.CallModel(call):
                    judge_calls += 1
                    verdict = {
                        "crux": "consensus",
                        "primary_rule": "ESC-1",
                        "capability_boundary": "exceeded",
                        "p_solve": 0.1,
                    }
                    msg = {
                        "role": "assistant",
                        "content": [{"type": "text", "text": json.dumps(verdict)}],
                        "stop_reason": "end_turn",
                    }
                    resp = LlmResponse.Agg({"model": "judge", "outputs": [msg]})

                    async def _reply(r: LlmResponse.Agg = resp) -> LlmResponse.Agg:
                        return r

                    await call.respond(_reply())
                case Step.Done(outcome):
                    return outcome.selected_model_ids[0], outcome.state
        raise AssertionError("missing Done step")

    selected_1, saved_state = await drive_once(pod_a, {}, headers)
    assert selected_1 == "strong"
    assert judge_calls == 1
    assert saved_state

    selected_2, saved_state_2 = await drive_once(pod_b, saved_state, headers)
    assert selected_2 == "strong"
    assert judge_calls == 1
    assert saved_state_2 == saved_state

    selected_final, cleared_state = await drive_once(
        pod_b,
        saved_state_2,
        {**headers, "x-switchyard-session-final": "true"},
    )
    assert selected_final == "strong"
    assert judge_calls == 1
    assert cleared_state == {}


async def test_session_key_partitions_stateless_store_across_root_and_subagents() -> None:
    pod_a = algorithms.stage_router(picker="efficient_first", confidence_threshold=0.5)
    pod_b = algorithms.stage_router(picker="efficient_first", confidence_threshold=0.5)
    models = {
        "efficient": ["fast"],
        "capable": ["strong"],
        "any": ["strong", "fast"],
    }
    escalating_req = {
        "model": "auto",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "fix the build"}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_call",
                        "id": "call_1",
                        "name": "Bash",
                        "arguments": {"command": "cargo test"},
                    }
                ],
            },
            {
                "role": "tool",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_call_id": "call_1",
                        "content": [{"type": "text", "text": "fatal runtime error: out of memory"}],
                        "is_error": True,
                    }
                ],
            },
        ],
    }
    store: dict[tuple[str, str, str | None], str] = {}

    def clear_session(route_id: str, session_id: str) -> None:
        for stored_key in [k for k in store if k[0] == route_id and k[1] == session_id]:
            store.pop(stored_key, None)

    async def route_with_store(
        algo: Algorithm,
        req: dict[str, object],
        hdrs: dict[str, str],
        run_models: dict[str, list[str]] = models,
    ) -> str:
        extracted = session_key(hdrs)
        assert extracted is not None
        ident, session_final = extracted
        key = ("coding-route", ident["session_id"], ident["agent_id"])
        loaded = json.loads(store[key]) if key in store else {}
        try:
            async for step in algo.run_stream(req, run_models, headers=hdrs, state=loaded):
                if isinstance(step, Step.Done):
                    if not session_final:
                        if not step.outcome.state:
                            store.pop(key, None)
                        else:
                            store[key] = json.dumps(step.outcome.state)
                    return step.outcome.selected_model_ids[0]
        finally:
            if session_final:
                clear_session("coding-route", ident["session_id"])
        raise AssertionError("missing Done step")

    root_headers = {"x-switchyard-session-id": "ent-sess-1"}
    child_a_headers = {**root_headers, "x-claude-code-agent-id": "child-a"}
    child_b_headers = {**root_headers, "x-claude-code-agent-id": "child-b"}

    assert await route_with_store(pod_a, escalating_req, child_a_headers) == "strong"
    assert await route_with_store(pod_b, request_body(), child_a_headers) == "strong"
    assert await route_with_store(pod_b, request_body(), root_headers) == "fast"
    assert await route_with_store(pod_a, request_body(), child_b_headers) == "fast"
    assert set(store) == {
        ("coding-route", "ent-sess-1", "child-a"),
        ("coding-route", "ent-sess-1", None),
        ("coding-route", "ent-sess-1", "child-b"),
    }

    with pytest.raises(LibsyError):
        await route_with_store(
            pod_b,
            request_body(),
            {**child_a_headers, "x-switchyard-session-final": "true"},
            run_models={},
        )
    assert store == {}


async def test_correlation_headers_reject_conflicting_case_variants() -> None:
    router = algorithms.stage_router(picker="efficient_first", confidence_threshold=0.5)
    models = {"efficient": ["fast"], "capable": ["strong"], "any": ["fast", "strong"]}

    matching = {
        "X-Switchyard-Session-Id": "same-session",
        "x-switchyard-session-id": "same-session",
        "X-Switchyard-Session-Final": "True",
        "x-switchyard-session-final": "1",
        "X-Task-Id": "client-task-a",
        "x-task-id": "client-task-b",
    }
    assert session_key(matching) == (
        {"session_id": "same-session", "agent_id": None},
        True,
    )
    assert session_close_id(matching) == "same-session"

    unidentifiable_child_final = {
        "x-switchyard-session-id": "family-close-1",
        "x-switchyard-is-subagent": "true",
        "x-switchyard-session-final": "true",
    }
    assert session_key(unidentifiable_child_final) is None
    assert session_close_id(unidentifiable_child_final) == "family-close-1"
    assert session_close_id({"x-switchyard-session-id": "active-only"}) is None

    escaped_codex = {
        "x-codex-turn-metadata": '{"session_id":"caf\\u00e9","thread_id":"t1"}',
        "x-switchyard-session-final": "true",
    }
    assert session_key(escaped_codex) == (
        {"session_id": "café", "agent_id": "t1"},
        True,
    )
    assert session_close_id(escaped_codex) == "café"
    assert (
        session_close_id(
            {
                "X-Codex-Turn-Metadata": '{"session_id":"caf\\u00e9","thread_id":"t1"}',
                "x-codex-turn-metadata": '{"session_id":"caf\\u00e9","thread_id":"t2"}',
                "x-switchyard-session-final": "true",
            }
        )
        == "café"
    )
    with pytest.raises(ValueError, match="conflicting values for correlation header"):
        session_close_id(
            {
                "X-Codex-Turn-Metadata": '{"session_id":"caf\\u00e9","thread_id":"t1"}',
                "x-codex-turn-metadata": '{"session_id":"other","thread_id":"t2"}',
                "x-switchyard-session-final": "true",
            }
        )
    with pytest.raises(ValueError, match="conflicting values for correlation header"):
        session_close_id(
            {
                "X-Codex-Turn-Metadata": '{"session_id":{"a":1,"b":2},"thread_id":"t1"}',
                "x-codex-turn-metadata": '{"session_id":{"b":2,"a":1},"thread_id":"t2"}',
                "x-switchyard-session-final": "true",
            }
        )

    overridden_aliases = {
        "x-switchyard-session-id": "canonical-sess",
        "X-Session-Id": "client-a",
        "x-session-id": "client-b",
        "x-switchyard-agent-id": "canonical-agent",
        "X-Claude-Code-Agent-Id": "child-1",
        "x-claude-code-agent-id": "child-2",
        "X-Codex-Turn-Metadata": '{"turn_id":"turn-1"}',
        "x-codex-turn-metadata": '{"turn_id":"turn-2"}',
        "x-switchyard-session-final": "true",
        "X-Dynamo-Session-Final": "false",
        "x-dynamo-session-final": "true",
    }
    assert session_key(overridden_aliases) == (
        {"session_id": "canonical-sess", "agent_id": "canonical-agent"},
        True,
    )
    assert session_close_id(overridden_aliases) == "canonical-sess"

    equivalent_codex = {
        "X-Codex-Turn-Metadata": '{"session_id":"s\\u0031","thread_id":"t1"}',
        "x-codex-turn-metadata": '{"thread_id": "t1", "session_id": "s1"}',
        "x-switchyard-session-final": "true",
    }
    assert session_key(equivalent_codex) == (
        {"session_id": "s1", "agent_id": "t1"},
        True,
    )
    assert session_close_id(equivalent_codex) == "s1"

    for conflicting in (
        {
            "X-Switchyard-Session-Id": "spoofed-session",
            "x-switchyard-session-id": "trusted-session",
        },
        {
            "x-switchyard-session-id": "trusted-session",
            "X-Switchyard-Session-Final": "false",
            "x-switchyard-session-final": "true",
        },
    ):
        with pytest.raises(ValueError, match="conflicting values for correlation header"):
            session_key(conflicting)
        with pytest.raises(ValueError, match="conflicting values for correlation header"):
            session_close_id(conflicting)
        with pytest.raises(ValueError, match="conflicting values for correlation header"):
            router.run_stream(request_body(), models, headers=conflicting, state={})


async def test_boolean_header_spellings_and_telemetry_request_id_do_not_block_routing() -> None:
    headers = {
        "x-switchyard-session-id": "s1",
        "X-Switchyard-Session-Final": "yes",
        "x-switchyard-session-final": "on",
        "X-Request-Id": "req-upper",
        "x-request-id": "req-lower",
        "X-Switchyard-Turn-Id": "turn-upper",
        "x-switchyard-turn-id": "turn-lower",
    }
    assert session_key(headers) == ({"session_id": "s1", "agent_id": None}, True)
    assert session_close_id(headers) == "s1"
    assert session_key(
        {
            "x-switchyard-session-id": "s1",
            "X-Switchyard-Session-Final": "no",
            "x-switchyard-session-final": "off",
        }
    ) == ({"session_id": "s1", "agent_id": None}, False)

    router = algorithms.stage_router(picker="efficient_first", confidence_threshold=0.5)
    models = {"efficient": ["fast"], "capable": ["strong"], "any": ["fast", "strong"]}
    steps = [
        step async for step in router.run_stream(request_body(), models, headers=headers, state={})
    ]
    done = next(step for step in steps if isinstance(step, Step.Done))
    assert done.outcome.selected_model_ids[0] in ("fast", "strong")
    assert done.outcome.state == {}

    classifier_router = algorithms.llm_task_classifier(
        config=TaskClassifierConfig(0.5, session_affinity=True)
    )
    tiered_only_models = {
        "efficient": ["fast"],
        "capable": ["strong"],
        "judge": ["judge-8b"],
    }
    continuation_req = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "fix tests"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_call", "id": "c1", "name": "bash", "arguments": {"cmd": "ls"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_call_id": "c1", "content": []}],
            },
        ]
    }
    models_with_any = {**tiered_only_models, "any": ["fast", "strong"]}
    valid_stream = classifier_router.run_stream(
        continuation_req,
        models_with_any,
        headers={"x-switchyard-session-id": "s-sec"},
        state={
            "affinity.target": {"string": "strong"},
            "affinity.category": {"string": "capable"},
        },
    )
    valid_step = await anext(valid_stream)
    assert isinstance(valid_step, Step.Done)
    assert valid_step.outcome.selected_model_ids == ["strong", "fast"]

    for candidate_models in (models_with_any, tiered_only_models):
        for tampered_state in (
            {"affinity.target": {"string": "unauthorized-admin"}},
            {
                "affinity.target": {"string": "unauthorized-admin"},
                "affinity.category": {"string": "capable"},
            },
            {
                "affinity.target": {"string": "judge-8b"},
                "affinity.category": {"string": "judge"},
            },
        ):
            stream = classifier_router.run_stream(
                continuation_req,
                candidate_models,
                headers={"x-switchyard-session-id": "s-sec"},
                state=tampered_state,
            )
            first_step = await anext(stream)
            assert isinstance(first_step, Step.CallModel)
            assert first_step.call.models == ["judge-8b"]
            del stream

    offsetting_duplicates = {
        "x-switchyard-session-id": "s",
        "x-switchyard-agent-id": "agent",
        "x-switchyard-parent-agent-id": "parent",
        "X-Claude-Code-Agent-Id": "child",
        "x-claude-code-agent-id": "",
        "X-Codex-Turn-Metadata": '{"thread_source":"subagent"}',
        "x-codex-turn-metadata": '{"thread_source":"user"}',
    }
    with pytest.raises(ValueError, match="conflicting values for correlation header"):
        session_key(offsetting_duplicates)
    with pytest.raises(ValueError, match="conflicting values for correlation header"):
        router.run_stream(request_body(), models, headers=offsetting_duplicates, state={})

    many_unrelated_duplicates = {
        "x-switchyard-session-id": "s-unrelated",
        "x-switchyard-session-final": "true",
        **{f"X-Debug-{i}": f"upper-{i}" for i in range(8)},
        **{f"x-debug-{i}": f"lower-{i}" for i in range(8)},
    }
    assert session_key(many_unrelated_duplicates) == (
        {"session_id": "s-unrelated", "agent_id": None},
        True,
    )
    assert session_close_id(many_unrelated_duplicates) == "s-unrelated"
    unrelated_steps = [
        step
        async for step in router.run_stream(
            request_body(), models, headers=many_unrelated_duplicates, state={}
        )
    ]
    assert any(isinstance(step, Step.Done) for step in unrelated_steps)
