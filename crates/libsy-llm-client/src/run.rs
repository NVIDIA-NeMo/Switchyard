// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive a libsy algorithm to completion, making the model calls it offloads.
//!
//! [`switchyard_libsy::Algorithm::run_stream`] is the whole libsy API: it yields a stream of
//! steps and expects its consumer to serve every offloaded model call. [`run()`] is that
//! consumer — it drives the stream with [`switchyard_libsy::drive`], hands routing-time calls to
//! a [`RoutedLlmClient`], and serves the terminal routing outcome.
//!
//! libsy owns the stream mechanics; what this module adds is per-target request preparation,
//! ordered candidate fallback, and the `libsy.client_call` span around each candidate. Each
//! completion candidate exhausts its backend retry budget before fallback advances. Routing
//! calls stop on the first candidate's failure unless the algorithm enables error recovery.
//! A timeout stops completion calls.
//!
//! A Responses continuation can refer to state through `previous_response_id` or `conversation`.
//! [`ClientRouter`] sends native Responses state back to its provider; for Chat or Anthropic
//! targets it retains the canonical history needed to materialize the continuation.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use futures::{StreamExt, TryStreamExt, stream};
use http::StatusCode;
use parking_lot::Mutex;
use serde_json::{Value, json};
use switchyard_costs::Pricing;
use switchyard_costs::session::{SessionCall, prompt_bytes};
use switchyard_libsy::{
    Algorithm, AnswerSummary, Call, CallDecision, LibsyError, OutcomeMetadata, Result,
    RoutingOutcome, RuntimeModels, SessionGuard, drive, prepend_system_prompt,
};
use switchyard_observability::{
    ModelCallObservation, ObservedCall, RequestAccounting, RunObservation, RunObserver, UsageStats,
};
use switchyard_protocol::{
    AggLlmResponse, CallPurpose, CallUsageContext, LlmClientError, LlmRequest, LlmResponse,
    LlmResponseChunk, LlmResponseStream, Message, Metadata, ModelId, Request, RequestUsageContext,
    Response, ResponseAccumulator, RoutedDecisionClient, RoutedLlmClient, RoutingFallbackReason,
    SessionKey, Usage, WireFormat,
};
use switchyard_translation::{is_terminal_stream_event, prepare_request_for_target};

use crate::{metrics, observability};

#[derive(Clone)]
struct SentRequest {
    request: Option<Arc<LlmRequest>>,
    bytes: u64,
    logical_call_id: Option<String>,
}

#[derive(Clone, Copy)]
enum RequestCapture {
    None,
    BytesOnly,
    Full,
}

impl RequestCapture {
    fn capture(self, request: &LlmRequest, call: Option<&CallUsageContext>) -> Option<SentRequest> {
        if matches!(self, Self::None) {
            return None;
        }
        Some(SentRequest {
            request: matches!(self, Self::Full).then(|| Arc::new(request.clone())),
            bytes: prompt_bytes(request),
            logical_call_id: call.map(|call| call.logical_call_id.clone()),
        })
    }
}

struct RoutingRequests {
    capture: RequestCapture,
    requests: Mutex<Vec<SentRequest>>,
}

// Correlate the returned response with the exact call, even when several calls use the same target.
const ROUTING_REQUEST_INDEX: &str = "switchyard.routing_request_index";
const ROUTING_OBSERVATION_INDEX_KEY: &str = "switchyard.routing_observation_index";

/// Request-scoped callback for the finalized answer and its normalized request.
/// The host can append the call to its own session. Keep this callback fast because
/// it runs inline, including while the host drains a streaming response.
pub type SessionCallObserver = Arc<dyn Fn(SessionCall) + Send + Sync>;

/// Run one request to completion, serving every offloaded model call with `client`.
///
/// Returns the model selected by the algorithm and the final [`Response`]. `observer`, when
/// present, receives metadata for the routing outcome, each completed routing or answer call,
/// and the routing overhead.
///
/// `clients` resolves each offloaded call to the client for the target the algorithm
/// selected — an algorithm may route among targets served by different providers, so this is
/// a per-call lookup, not one client for the whole run. Use
/// [`ClientRouter::single`](ClientRouter::single) when one client serves every target.
///
/// Routing calls are buffered; client failures stop the request unless the call enables recovery.
/// Once routing completes, non-timeout failures may try the outcome's ordered fallback candidates.
pub async fn run(
    algorithm: Arc<dyn Algorithm>,
    clients: ClientRouter,
    request: Request,
    models: Arc<RuntimeModels>,
    observer: Option<RunObserver>,
) -> Result<(ModelId, Response)> {
    run_with_session_observer(algorithm, clients, request, models, observer, None).await
}

/// Like [`run`], with opt-in observation of the completed answer call for a host-owned
/// session. The observer sees the served fallback if one answered, and receives a
/// streamed answer after it has completed. An algorithm can track its own copy independently.
pub async fn run_with_session_observer(
    algorithm: Arc<dyn Algorithm>,
    clients: ClientRouter,
    request: Request,
    models: Arc<RuntimeModels>,
    accounting: impl Into<RequestAccounting>,
    session_observer: Option<SessionCallObserver>,
) -> Result<(ModelId, Response)> {
    let algorithm_name = algorithm.name().to_string();
    let run_started = Instant::now();
    let (clients, observer) = clients.start_request(accounting.into());
    let routing_clients = clients.clone();
    let routing_observations = observer.as_ref().map(|_| Arc::new(Mutex::new(Vec::new())));
    let needs_full_call = session_observer.is_some();
    let routing_requests = (needs_full_call || algorithm.tracks_calls(&request)).then(|| {
        Arc::new(RoutingRequests {
            capture: if needs_full_call {
                RequestCapture::Full
            } else {
                RequestCapture::BytesOnly
            },
            requests: Mutex::new(Vec::new()),
        })
    });
    let mut outcome = match clients.stored_state_owner(&request) {
        Some(owner) => Ok(continue_on(owner, &algorithm_name, request)),
        None => {
            drive(Arc::clone(&algorithm), request, models, {
                let routing_observations = routing_observations.clone();
                let routing_requests = routing_requests.clone();
                move |call| {
                    serve(
                        routing_clients.clone(),
                        call,
                        routing_observations.clone(),
                        routing_requests.clone(),
                    )
                }
            })
            .await
        }
    };
    let answer_observation_index = outcome
        .as_mut()
        .ok()
        .and_then(|outcome| outcome.response.as_mut())
        .and_then(|response| take_metadata_index(response, ROUTING_OBSERVATION_INDEX_KEY));
    emit_routing_observations(&observer, &routing_observations, answer_observation_index);
    let mut outcome = outcome?;
    let overhead = run_started.elapsed();
    metrics::record_routing_overhead(&algorithm_name, overhead);

    let selected_model_id = outcome.selected_model_id()?.clone();
    let session_guard = outcome.take_session_guard();
    if let Some(observer) = &observer
        && let Some(metadata) = outcome.metadata
    {
        observer(RunObservation::Outcome(metadata));
    }
    let tracks_calls = algorithm.tracks_calls(&outcome.request);
    let tracks_answers = algorithm.tracks_answers();
    let metadata = outcome.request.metadata.as_ref();
    let session = metadata
        .and_then(|metadata| metadata.session_id.as_deref())
        .filter(|id| !id.is_empty());
    let session_key = (tracks_calls || tracks_answers)
        .then(|| metadata.and_then(Metadata::session_key))
        .flatten();
    let collect_call = (tracks_calls && session_key.is_some()) || needs_full_call;
    let capture_request = if needs_full_call {
        RequestCapture::Full
    } else if collect_call {
        RequestCapture::BytesOnly
    } else {
        RequestCapture::None
    };
    // Prepared request of the target that answered, including a successful fallback.
    let mut sent_request = None;
    let result = if let Some(mut response) = outcome.response {
        if let Some(requests) = &routing_requests {
            sent_request = take_routing_request(&mut response, requests);
        }
        let result = clients.remember_state_owner(&outcome.request, response);
        let served_model = result
            .as_ref()
            .ok()
            .and_then(Response::served_model)
            .unwrap_or(&selected_model_id);
        let served_model = clients.provider_model(served_model).clone();
        metrics::observe_routed_request(&algorithm_name, &served_model, None, result)
    } else {
        let observe = |observation| {
            if let Some(observer) = &observer {
                observer(RunObservation::AnswerCall(observation));
            }
            None
        };
        call_first_available(
            &clients,
            &algorithm_name,
            &outcome.request,
            outcome.fallback_request.as_ref(),
            &outcome.candidate_requests,
            &outcome.selected_model_ids,
            &observe,
            capture_request,
        )
        .await
        .and_then(|(request, response, prepared)| {
            sent_request = prepared;
            clients.remember_state_owner(request, response)
        })
    };
    if let Some(observer) = &observer {
        observer(RunObservation::RoutingOverhead(overhead));
    }
    let mut response = result?;
    if collect_call {
        let target = response.served_model().unwrap_or(&selected_model_id);
        let sent_bytes = sent_request.as_ref().map(|sent| sent.bytes);
        let request = if needs_full_call {
            sent_request
                .as_mut()
                .and_then(|sent| sent.request.take())
                .unwrap_or_else(|| Arc::new(outcome.request.llm_request.clone()))
        } else {
            SessionCall::empty_request()
        };
        let mut call = SessionCall::new(ObservedCall {
            outcome: ModelCallObservation {
                logical_call_id: sent_request.and_then(|sent| sent.logical_call_id),
                selected_model: clients.provider_model(target).clone(),
                is_success: true,
                duration: std::time::Duration::ZERO,
                usage: None,
            },
            request,
            response: None,
        });
        // Keep the IDs used to group calls. Request headers may contain credentials.
        call.request_metadata = metadata.map(|metadata| Metadata {
            session_id: session.map(str::to_owned),
            agent_id: metadata.agent_id.clone(),
            turn_id: metadata.turn_id.clone(),
            ..Default::default()
        });
        call.response_metadata = Some(Metadata {
            served_model: Some(target.clone()),
            ..Default::default()
        });
        // An algorithm can return a synthesized response with no matching upstream request.
        if let Some(bytes) = sent_bytes {
            call.record_sent_request(bytes);
        }
        let feedback = session_key
            .as_ref()
            .filter(|_| tracks_calls)
            .map(|key| (Arc::clone(&algorithm), key.clone()));
        response = report_call(
            feedback,
            session_observer,
            call,
            run_started,
            session_guard.clone(),
            response,
        )
        .await;
    }
    if tracks_answers && let Some(session_key) = session_key {
        response = report_answer(algorithm, session_key, session_guard, response).await;
    }
    Ok((selected_model_id, response))
}

/// Reports a completed answer call once. A stream can report
/// its usage after its finish reason.
async fn report_call(
    feedback: Option<(Arc<dyn Algorithm>, SessionKey)>,
    observer: Option<SessionCallObserver>,
    call: SessionCall,
    started: Instant,
    session_guard: Option<SessionGuard>,
    mut response: Response,
) -> Response {
    let needs_answer = observer.is_some();
    let report = async move |mut call: SessionCall,
                             usage: Option<Usage>,
                             answer: Option<AggLlmResponse>,
                             _session_guard: Option<SessionGuard>| {
        call.observed.outcome.usage = usage;
        call.observed.response = answer.map(Arc::new);
        call.observed.outcome.duration = started.elapsed();
        if let Some((algorithm, session_key)) = &feedback {
            let algorithm_call = if let Some(observer) = &observer {
                let stripped = call.without_payload();
                observer(call);
                stripped
            } else {
                call
            };
            algorithm.observe_call(session_key, algorithm_call).await;
        } else if let Some(observer) = &observer {
            observer(call);
        }
    };
    match response.llm_response {
        LlmResponse::Agg(ref answer) => {
            let usage = Some(answer.usage.clone());
            let body = needs_answer.then(|| answer.clone());
            report(call, usage, body, session_guard).await;
        }
        LlmResponse::Stream(mut upstream) => {
            response.llm_response = LlmResponse::Stream(Box::pin(async_stream::stream! {
                let mut usage = None;
                let mut stopped = false;
                let mut failed = false;
                // Empty once the call is reported or the stream fails.
                let mut report_state = Some((call, needs_answer.then(ResponseAccumulator::new), session_guard));
                while let Some(item) = upstream.next().await {
                    match &item {
                        Ok(event) => for chunk in event.normalized() {
                            if let Some((_, Some(answer), _)) = &mut report_state {
                                answer.push(chunk.clone());
                            }
                            match chunk {
                                LlmResponseChunk::Usage(value) => usage = Some(value.clone()),
                                LlmResponseChunk::MessageStop { .. } => stopped = true,
                                LlmResponseChunk::StreamError { .. } | LlmResponseChunk::DecodeError { .. } => failed = true,
                                _ => {}
                            }
                        },
                        Err(_) => failed = true,
                    }
                    if failed {
                        report_state = None;
                    }
                    // Native clients can drop the stream on its terminal event. Chat's
                    // finish reason can precede usage or an error, so wait for its EOF.
                    if stopped && !failed && let Ok(event) = &item
                        && let Some(frame) = event.preservation()
                        && is_terminal_stream_event(frame)
                        && let Some((call, answer, guard)) = report_state.take()
                    {
                        report(call, usage.clone(), answer.map(ResponseAccumulator::finish), guard).await;
                    }
                    yield item;
                }
                // A decoder returns an error when its stream ends before the terminal
                // event, so a clean end is a completed answer. Some Chat providers send
                // no finish reason before it.
                if !failed && let Some((call, answer, guard)) = report_state {
                    report(call, usage, answer.map(ResponseAccumulator::finish), guard).await;
                }
            }));
        }
    }
    response
}

/// Reports the served answer to the algorithm; a stream reports it before its final chunk
/// so the client cannot send its next request first.
async fn report_answer(
    algorithm: Arc<dyn Algorithm>,
    session_key: SessionKey,
    session_guard: Option<SessionGuard>,
    mut response: Response,
) -> Response {
    let stream = match response.llm_response {
        LlmResponse::Agg(aggregate) => {
            algorithm
                .observe_answer(&session_key, AnswerSummary::of(&aggregate))
                .await;
            response.llm_response = LlmResponse::Agg(aggregate);
            return response;
        }
        LlmResponse::Stream(stream) => stream,
    };
    algorithm
        .observe_answer(&session_key, AnswerSummary { final_reply: false })
        .await;
    let report = (
        algorithm,
        session_key,
        Some((ResponseAccumulator::new(), session_guard)),
    );
    response.llm_response = LlmResponse::Stream(Box::pin(stream::unfold(
        (stream, report),
        |(mut stream, (algorithm, session_key, mut pending))| async move {
            let item = stream.next().await?;
            let failed = match &item {
                Err(_) => true,
                Ok(event) => event.normalized().iter().any(|chunk| {
                    matches!(
                        chunk,
                        LlmResponseChunk::StreamError { .. } | LlmResponseChunk::DecodeError { .. }
                    )
                }),
            };
            if failed && let Some((_, _guard)) = pending.take() {
                algorithm
                    .observe_answer(&session_key, AnswerSummary { final_reply: false })
                    .await;
            }
            let mut stopped = false;
            if let (Ok(event), Some((answer, _))) = (&item, pending.as_mut()) {
                for chunk in event.normalized() {
                    stopped |= matches!(chunk, LlmResponseChunk::MessageStop { .. });
                    answer.push(chunk.clone());
                }
            }
            if stopped && let Some((answer, _guard)) = pending.take() {
                let answer = AnswerSummary::of(&answer.finish());
                algorithm.observe_answer(&session_key, answer).await;
            }
            Some((item, (stream, (algorithm, session_key, pending))))
        },
    )));
    response
}

/// Run an algorithm to a routing decision without serving its terminal completion.
///
/// Routing-time calls are served normally. The returned request is prepared only for the selected
/// target; use [`run`] to execute selected and fallback candidates.
pub async fn decide(
    algorithm: Arc<dyn Algorithm>,
    clients: ClientRouter,
    request: Request,
    models: Arc<RuntimeModels>,
) -> Result<RoutingOutcome> {
    decide_with_observer(algorithm, clients, request, models, None).await
}

/// Like [`decide`], with opt-in observation of completed routing calls.
///
/// Calls are reported before a routing error is returned. A routing call whose response becomes
/// the answer is reported as [`RunObservation::AnswerCall`].
pub async fn decide_with_observer(
    algorithm: Arc<dyn Algorithm>,
    clients: ClientRouter,
    request: Request,
    models: Arc<RuntimeModels>,
    accounting: impl Into<RequestAccounting>,
) -> Result<RoutingOutcome> {
    let (clients, observer) = clients.start_request(accounting.into());
    let routing_clients = clients.clone();
    let routing_observations = observer.as_ref().map(|_| Arc::new(Mutex::new(Vec::new())));
    let mut outcome = match clients.stored_state_owner(&request) {
        Some(owner) => Ok(continue_on(owner, algorithm.name(), request)),
        None => {
            drive(algorithm, request, models, {
                let routing_observations = routing_observations.clone();
                move |call| {
                    serve(
                        routing_clients.clone(),
                        call,
                        routing_observations.clone(),
                        None,
                    )
                }
            })
            .await
        }
    };
    let answer_observation_index = outcome
        .as_mut()
        .ok()
        .and_then(|outcome| outcome.response.as_mut())
        .and_then(|response| take_metadata_index(response, ROUTING_OBSERVATION_INDEX_KEY));
    emit_routing_observations(&observer, &routing_observations, answer_observation_index);
    let mut outcome = outcome?;
    let selected_model_id = outcome.selected_model_id()?.clone();
    outcome.request = clients.prepare_completion_request(outcome.request, &selected_model_id);
    outcome.response = outcome
        .response
        .map(|response| clients.remember_state_owner(&outcome.request, response))
        .transpose()?;
    Ok(outcome)
}

#[tracing::instrument(
    name = "libsy.decision_client_call",
    skip_all,
    fields(algorithm = %call.algorithm, selected_model = %call.model, outcome = tracing::field::Empty),
)]
async fn serve_decision(
    clients: &ClientRouter,
    call: CallDecision,
    observations: &Option<Arc<Mutex<Vec<RunObservation>>>>,
) -> Result<()> {
    let client = clients.route_decision(&call.model);
    let model = call.model.clone();
    let request = call.request.clone();
    let usage_context = clients.call_usage_context(&model, CallPurpose::Decision);
    let logical_call_id = observations
        .as_ref()
        .and(usage_context.as_ref())
        .map(|call| call.logical_call_id.clone());
    call.respond(async {
        let started = Instant::now();
        let result = async {
            client?
                .call_with_usage_observer(request, usage_context)
                .await
        }
        .await;
        tracing::Span::current().record("outcome", if result.is_ok() { "ok" } else { "error" });
        if let Some(observations) = observations {
            observations
                .lock()
                .push(RunObservation::DecisionCall(ModelCallObservation {
                    logical_call_id,
                    selected_model: model.clone(),
                    is_success: result.is_ok(),
                    duration: started.elapsed(),
                    usage: result.as_ref().ok().map(|response| response.usage.clone()),
                }));
        }
        result.map_err(|error| LibsyError::client_call(model, error))
    })
    .await
}

/// Emits completed routing calls after the outcome reveals whether one response became the answer.
fn emit_routing_observations(
    observer: &Option<RunObserver>,
    observations: &Option<Arc<Mutex<Vec<RunObservation>>>>,
    answer_observation_index: Option<usize>,
) {
    let (Some(observer), Some(observations)) = (observer, observations) else {
        return;
    };
    for (index, observation) in observations.lock().drain(..).enumerate() {
        observer(match observation {
            RunObservation::LlmCall(call) if answer_observation_index == Some(index) => {
                RunObservation::AnswerCall(call)
            }
            observation => observation,
        });
    }
}

/// Serve one offloaded call and fulfill its promise.
///
/// LLM failures stop the run unless the call enables recovery. Decision results,
/// including client failures, go back to the algorithm for its routing policy.
async fn serve(
    clients: ClientRouter,
    call: Call,
    observations: Option<Arc<Mutex<Vec<RunObservation>>>>,
    routing_requests: Option<Arc<RoutingRequests>>,
) -> Result<()> {
    let call = match call {
        Call::Model(call) => *call,
        Call::Decision(call) => return serve_decision(&clients, *call, &observations).await,
    };
    let observe = |observation| {
        observations.as_ref().map(|observations| {
            let mut observations = observations.lock();
            let index = observations.len();
            observations.push(RunObservation::LlmCall(observation));
            index
        })
    };
    let target = call.models.first().cloned().ok_or(LibsyError::NoTargets)?;
    let request = clients.prepare_routing_request(call.request.clone(), &target);
    let algorithm = call.algorithm.clone();
    let candidates = call.models.len();
    let purpose = call.purpose();
    call.respond(async {
        let capture = routing_requests
            .as_ref()
            .map_or(RequestCapture::None, |requests| requests.capture);
        let (mut response, sent_request) = call_one(
            &clients,
            &target,
            request,
            &algorithm,
            &observe,
            0,
            candidates,
            CallPhase::Routing(purpose),
            capture,
        )
        .await?;
        if let Some((requests, sent_request)) = routing_requests.zip(sent_request) {
            let mut requests = requests.requests.lock();
            response
                .metadata
                .get_or_insert_default()
                .extra_metadata
                .get_or_insert_default()
                .insert(ROUTING_REQUEST_INDEX.to_owned(), requests.len().to_string());
            requests.push(sent_request);
        }
        Ok(response)
    })
    .await
}

fn take_routing_request(
    response: &mut Response,
    requests: &RoutingRequests,
) -> Option<SentRequest> {
    let index = take_metadata_index(response, ROUTING_REQUEST_INDEX)?;
    requests.requests.lock().get(index).cloned()
}

fn take_metadata_index(response: &mut Response, key: &str) -> Option<usize> {
    let metadata = response.metadata.as_mut()?;
    let extra = metadata.extra_metadata.as_mut()?;
    let index = extra.remove(key)?.parse::<usize>().ok()?;
    if extra.is_empty() {
        metadata.extra_metadata = None;
    }
    Some(index)
}

/// Try candidates in order until one succeeds or a failure stops fallback.
#[allow(clippy::too_many_arguments)]
async fn call_first_available<'a>(
    clients: &ClientRouter,
    algorithm: &str,
    request: &'a Request,
    fallback_request: Option<&'a Request>,
    candidate_requests: &'a HashMap<ModelId, Request>,
    models: &[ModelId],
    observe: &(dyn Fn(ModelCallObservation) -> Option<usize> + Send + Sync),
    capture_request: RequestCapture,
) -> Result<(&'a Request, Response, Option<SentRequest>)> {
    for (index, target) in models.iter().enumerate() {
        let request = candidate_requests
            .get(target)
            .unwrap_or(match fallback_request {
                Some(fallback) if index > 0 => fallback,
                _ => request,
            });
        let prepared = clients.prepare_completion_request(request.clone(), target);
        match call_one(
            clients,
            target,
            prepared,
            algorithm,
            observe,
            index,
            models.len(),
            CallPhase::Completion,
            capture_request,
        )
        .await
        {
            Ok((response, sent_request)) => return Ok((request, response, sent_request)),
            Err(error) if index + 1 == models.len() => return Err(error),
            Err(error)
                if clients.rate_limit_fallback_disabled.contains(target)
                    && matches!(&error, LibsyError::ClientCall {
                        source: LlmClientError::UpstreamHttp { status, .. }, ..
                    } if *status == StatusCode::TOO_MANY_REQUESTS) =>
            {
                return Err(error);
            }
            Err(error) => match if algorithm == "vgr"
                && fallback_request.is_some()
                && matches!(&error, LibsyError::ClientCall { source, .. }
                    if source.is_attachment_rejection())
            {
                Some(RoutingFallbackReason::Unavailable)
            } else {
                fallback_reason(&error, fallback_request.is_none())
            } {
                Some(reason) => tracing::info!(
                    from = %target,
                    to = %models[index + 1],
                    reason = reason.as_str(),
                    "model call failed; trying next candidate"
                ),
                None => return Err(error),
            },
        }
    }
    Err(LibsyError::NoTargets)
}

/// The stage of the Switchyard run in which a model call was issued.
///
/// A routing-phase call may still supply the final answer. This is deliberately
/// distinct from the `routing`/`answer` role assigned after the outcome is known.
#[derive(Clone, Copy)]
enum CallPhase {
    Routing(CallPurpose),
    Completion,
}

impl CallPhase {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Routing(_) => "routing",
            Self::Completion => "completion",
        }
    }

    const fn purpose(self) -> CallPurpose {
        match self {
            Self::Routing(purpose) => purpose,
            Self::Completion => CallPurpose::Answer,
        }
    }
}

/// Call one candidate model and record its observation and span.
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(
    target = "libsy",
    name = "libsy.client_call",
    skip_all,
    fields(
        algorithm = algorithm,
        switchyard.algorithm = algorithm,
        switchyard.candidate = index + 1,
        switchyard.candidate_count = count,
        switchyard.call_phase = phase.as_str(),
        selected_model = %clients.provider_model(model_id),
        selected_target = %model_id,
        otel.kind = "client",
        otel.name = %format_args!("chat {}", clients.provider_model(model_id)),
        openinference.span.kind = "LLM",
        gen_ai.operation.name = "chat",
        gen_ai.request.model = %clients.provider_model(model_id),
        gen_ai.request.stream = tracing::field::Empty,
        gen_ai.request.temperature = tracing::field::Empty,
        gen_ai.request.top_p = tracing::field::Empty,
        gen_ai.request.top_k = tracing::field::Empty,
        gen_ai.request.max_tokens = tracing::field::Empty,
        gen_ai.request.reasoning.level = tracing::field::Empty,
        gen_ai.output.type = tracing::field::Empty,
        gen_ai.conversation.id = tracing::field::Empty,
        server.address = tracing::field::Empty,
        server.port = tracing::field::Empty,
        gen_ai.response.id = tracing::field::Empty,
        gen_ai.response.model = tracing::field::Empty,
        gen_ai.usage.input_tokens = tracing::field::Empty,
        gen_ai.usage.output_tokens = tracing::field::Empty,
        gen_ai.usage.cache_read.input_tokens = tracing::field::Empty,
        gen_ai.usage.cache_creation.input_tokens = tracing::field::Empty,
        gen_ai.usage.cache_creation_1h.input_tokens = tracing::field::Empty,
        gen_ai.usage.reasoning.output_tokens = tracing::field::Empty,
        outcome = tracing::field::Empty,
        otel.status_code = tracing::field::Empty,
        error.type = tracing::field::Empty,
        error = tracing::field::Empty,
    )
)]
async fn call_one(
    clients: &ClientRouter,
    model_id: &ModelId,
    request: Request,
    algorithm: &str,
    observe: &(dyn Fn(ModelCallObservation) -> Option<usize> + Send + Sync),
    // index is for span log
    index: usize,
    // count is for span log
    count: usize,
    phase: CallPhase,
    capture: RequestCapture,
) -> Result<(Response, Option<SentRequest>)> {
    let is_routing = matches!(phase, CallPhase::Routing(_));
    let span = tracing::Span::current();
    observability::record_gen_ai_request(&span, &request.llm_request);
    if let Some(session_id) = request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.session_id.as_deref())
    {
        span.record("gen_ai.conversation.id", session_id);
    }
    // Resolved before the clock starts: picking the client is Switchyard's work, not
    // the provider's, so it belongs in the routing overhead.
    let client = clients.route(model_id);
    let usage_context = clients.call_usage_context(model_id, phase.purpose());
    let sent_request = capture.capture(&request.llm_request, usage_context.as_ref());
    let logical_call_id = usage_context
        .as_ref()
        .map(|call| call.logical_call_id.clone());
    let started = Instant::now();
    let mut routing_usage = None;
    let result = async {
        let response = async {
            client?
                .call_with_usage_observer(request, usage_context)
                .await
        }
        .await
        .map_err(|source| LibsyError::client_call(model_id.clone(), source));
        // Observe dispatch and live I/O once; buffering must not re-observe replay.
        let mut response = observability::observe_client_call(response)?;
        if is_routing && let LlmResponse::Stream(chunks) = response.llm_response {
            let (chunks, usage) = buffer_routing_stream(chunks, &response.upstream_headers)
                .await
                .map_err(|source| LibsyError::client_call(model_id.clone(), source))?;
            routing_usage = usage;
            response.llm_response = LlmResponse::Stream(chunks);
        }
        Ok(response)
    }
    .await;
    let duration = started.elapsed();

    let result = result.map(|mut response| {
        response.set_served_model(model_id);
        response
    });
    let mut result = if is_routing {
        result
    } else {
        metrics::observe_routed_request(
            algorithm,
            clients.provider_model(model_id),
            Some(duration),
            result,
        )
    };
    let observation_index = observe(ModelCallObservation {
        logical_call_id,
        selected_model: model_id.clone(),
        is_success: result.is_ok(),
        duration,
        usage: result
            .as_ref()
            .ok()
            .and_then(|response| response.llm_response.as_agg())
            .map(|response| response.usage.clone())
            .or(routing_usage),
    });
    if let Some(index) = observation_index
        && let Ok(response) = &mut result
    {
        response
            .metadata
            .get_or_insert_default()
            .extra_metadata
            .get_or_insert_default()
            .insert(ROUTING_OBSERVATION_INDEX_KEY.to_owned(), index.to_string());
    }
    result.map(|response| (response, sent_request))
}

// Routing logs need the final usage, but replay must keep signed provider events intact.
async fn buffer_routing_stream(
    mut chunks: LlmResponseStream,
    upstream_headers: &http::HeaderMap,
) -> std::result::Result<(LlmResponseStream, Option<Usage>), LlmClientError> {
    let mut events = Vec::new();
    let mut usage = None;
    while let Some(event) = chunks.try_next().await? {
        for chunk in event.normalized() {
            match chunk {
                LlmResponseChunk::Usage(latest) => usage = Some(latest.clone()),
                LlmResponseChunk::DecodeError { message } => {
                    return Err(LlmClientError::ResponseTranslation(message.clone()));
                }
                LlmResponseChunk::StreamError { message } => {
                    return Err(LlmClientError::UpstreamHttp {
                        status: StatusCode::BAD_GATEWAY,
                        body: message.clone(),
                        headers: Box::new(upstream_headers.clone()),
                    });
                }
                _ => {}
            }
        }
        events.push(event);
    }
    Ok((stream::iter(events.into_iter().map(Ok)).boxed(), usage))
}

/// Whether a failed candidate is worth routing around.
fn fallback_reason(
    error: &LibsyError,
    allow_policy_fallback: bool,
) -> Option<RoutingFallbackReason> {
    let LibsyError::ClientCall { source, .. } = error else {
        return None;
    };
    match source {
        LlmClientError::ContextWindowExceeded { .. } => Some(RoutingFallbackReason::ContextWindow),
        LlmClientError::Transport { .. } | LlmClientError::TemporarilyUnavailable => {
            Some(RoutingFallbackReason::Unavailable)
        }
        LlmClientError::UpstreamHttp { status, body, .. } => {
            let policy_denial = serde_json::from_str::<Value>(body).is_ok_and(|value| {
                value["error"]["code"].as_str() == Some("content_policy_violation")
            });
            if policy_denial && !allow_policy_fallback {
                return None;
            }
            ((*status == StatusCode::BAD_REQUEST && policy_denial)
                || matches!(
                    *status,
                    StatusCode::FORBIDDEN
                        | StatusCode::REQUEST_TIMEOUT
                        | StatusCode::TOO_MANY_REQUESTS
                )
                || status.is_server_error())
            .then_some(RoutingFallbackReason::Unavailable)
        }
        _ => None,
    }
}

/// Route to `owner` without fallbacks and record why the algorithm did not run.
fn continue_on(owner: StateOwner, algorithm: &str, mut request: Request) -> RoutingOutcome {
    tracing::debug!(
        target = %owner.model,
        trigger = owner.trigger,
        "routing Responses continuation to the model that holds its state"
    );
    if let Some(history) = owner.history {
        let mut messages = Vec::with_capacity(history.len + request.llm_request.messages.len());
        history.extend(&mut messages);
        messages.append(&mut request.llm_request.messages);
        request.llm_request.messages = messages;
    }
    let mut outcome = RoutingOutcome::route_to(owner.model, Vec::new(), request);
    outcome.metadata = Some(OutcomeMetadata::new(
        algorithm.to_string(),
        Some(json!({"source": "stored_state", "trigger": owner.trigger})),
    ));
    outcome
}

/// The model that served the stored state and the request field that refers to it.
struct StateOwner {
    model: ModelId,
    trigger: &'static str,
    history: Option<Arc<MessageHistory>>,
}

struct MessageHistory {
    parent: Option<Arc<Self>>,
    segment: Arc<[Message]>,
    len: usize,
}

impl MessageHistory {
    fn new(parent: Option<Arc<Self>>, segment: Arc<[Message]>) -> Self {
        let len = parent.as_ref().map_or(0, |history| history.len) + segment.len();
        Self {
            parent,
            segment,
            len,
        }
    }

    fn extend(&self, messages: &mut Vec<Message>) {
        let mut segments = Vec::new();
        let mut history = Some(self);
        while let Some(node) = history {
            segments.push(node.segment.as_ref());
            history = node.parent.as_deref();
        }
        for segment in segments.into_iter().rev() {
            messages.extend_from_slice(segment);
        }
    }
}

#[derive(Clone)]
struct StoredState {
    model: ModelId,
    /// `None` means the provider owns the state and only routing must be pinned.
    history: Option<Arc<MessageHistory>>,
}

#[derive(Clone)]
struct CanonicalInput {
    parent: Option<Arc<MessageHistory>>,
    messages: Arc<[Message]>,
}

/// Stored Responses IDs and conversation IDs, with their provider or canonical state.
///
/// Keep earlier response IDs because a client can continue from any stored response.
/// Reject new IDs at capacity rather than forgetting where an earlier response is stored.
#[derive(Default)]
struct StateOwners {
    by_id: HashMap<String, StoredState>,
}

const MAX_STATE_OWNERS: usize = 65_536;

impl StateOwners {
    fn owner(&self, id: &str) -> Option<&StoredState> {
        self.by_id.get(id)
    }

    fn remember(
        &mut self,
        response_id: Option<&str>,
        conversation_id: Option<&str>,
        model: &ModelId,
        history: Option<Arc<MessageHistory>>,
    ) -> std::result::Result<(), LlmClientError> {
        let materialized = history.is_some();
        let ids = [
            response_id,
            conversation_id.filter(|id| Some(*id) != response_id),
        ];
        let mut new_ids = 0;
        for id in ids.into_iter().flatten() {
            match self.by_id.get(id) {
                Some(owner) if owner.model != *model && !materialized => {
                    return Err(LlmClientError::ResponseStateConflict);
                }
                None => new_ids += 1,
                _ => {}
            }
        }
        if self.by_id.len() + new_ids > MAX_STATE_OWNERS {
            return Err(LlmClientError::ResponseStateLimitExceeded {
                limit: MAX_STATE_OWNERS,
            });
        }
        let state = StoredState {
            model: model.clone(),
            history,
        };
        if let Some(id) = response_id {
            if materialized {
                self.by_id.insert(id.to_owned(), state.clone());
            } else {
                self.by_id
                    .entry(id.to_owned())
                    .or_insert_with(|| state.clone());
            }
        }
        if let Some(id) = conversation_id {
            self.by_id.entry(id.to_owned()).or_insert(state);
        }
        Ok(())
    }
}

/// Read the Responses `conversation` ID from a string or an object.
fn conversation_id(fields: &serde_json::Map<String, Value>) -> Option<&str> {
    let conversation = fields.get("conversation")?;
    conversation
        .as_str()
        .or_else(|| conversation.get("id").and_then(Value::as_str))
}

/// Resolves a routed call's selected model to the client that serves it.
///
/// An algorithm routes among named targets; which provider each target lives on is the
/// host's concern, and two targets in one run may sit on different providers. A router owns
/// that mapping and resolves the client for each kind of call.
///
/// Cloning is cheap — the mapping is shared, so one router can serve every request.
#[derive(Clone)]
pub struct ClientRouter {
    inner: Arc<ClientRouting>,
    rate_limit_fallback_disabled: Arc<HashSet<ModelId>>,
    decision_usage_targets: Arc<HashMap<ModelId, Option<ModelId>>>,
    usage_context: Option<Arc<RequestUsageContext>>,
    usage: UsageStats,
    pricing: Option<Arc<Pricing>>,
}

struct ClientRouting {
    routing: Routing,
    decision_clients: HashMap<ModelId, Arc<dyn RoutedDecisionClient>>,
    target_prompts: HashMap<ModelId, String>,
    routing_answer_target: Option<ModelId>,
    /// Provider-owned routing pins and materialized cross-format history.
    state_owners: Mutex<StateOwners>,
    /// Native Responses state only needs a routing pin when answer targets span clients.
    track_provider_state: bool,
}

enum Routing {
    /// One client serves every model.
    Single(Arc<dyn RoutedLlmClient>),
    /// Each model is served by the client configured for it.
    ByModel(HashMap<ModelId, Arc<dyn RoutedLlmClient>>),
}

impl ClientRouter {
    /// Build a router over `model name -> client`, for targets spread across providers.
    pub fn new(by_model: HashMap<ModelId, Arc<dyn RoutedLlmClient>>) -> Self {
        Self::new_with_target_prompts(by_model, HashMap::new(), None)
    }

    /// Build a router with target prompts used by [`run`] and [`decide`].
    ///
    /// `routing_answer_target` identifies a routing-time call whose response may become the
    /// answer. Pass `None` when routing only selects a later completion target. Prompt keys and
    /// `routing_answer_target` use the resolved model IDs stored in `by_model`.
    /// This constructor treats every model in `by_model` as a possible completion target.
    /// Use [`Self::new_with_completion_targets`] to exclude classifier-only models from the
    /// comparison of completion clients.
    pub fn new_with_target_prompts(
        by_model: HashMap<ModelId, Arc<dyn RoutedLlmClient>>,
        target_prompts: HashMap<ModelId, String>,
        routing_answer_target: Option<ModelId>,
    ) -> Self {
        let completion_targets = by_model.keys().cloned().collect::<Vec<_>>();
        Self::new_with_completion_targets(
            by_model,
            target_prompts,
            routing_answer_target,
            &completion_targets,
        )
    }

    /// Build a router with an explicit list of models that can answer requests.
    ///
    /// `by_model` contains callable LLMs, including LLM classifiers. Only the model IDs in
    /// `completion_targets` determine whether native Responses state needs a routing pin.
    /// Cross-format state is recorded lazily when a Responses request uses a Chat or Anthropic
    /// target. `target_prompts` and `routing_answer_target` have the same meaning as in
    /// [`Self::new_with_target_prompts`].
    pub fn new_with_completion_targets(
        by_model: HashMap<ModelId, Arc<dyn RoutedLlmClient>>,
        target_prompts: HashMap<ModelId, String>,
        routing_answer_target: Option<ModelId>,
        completion_targets: &[ModelId],
    ) -> Self {
        Self::new_with_decision_clients(
            by_model,
            HashMap::new(),
            target_prompts,
            routing_answer_target,
            completion_targets,
        )
    }

    /// Build a router with separate LLM and decision mappings, shared across clones.
    /// LLM prompt and completion settings follow [`Self::new_with_completion_targets`].
    pub fn new_with_decision_clients(
        by_model: HashMap<ModelId, Arc<dyn RoutedLlmClient>>,
        decision_clients: HashMap<ModelId, Arc<dyn RoutedDecisionClient>>,
        target_prompts: HashMap<ModelId, String>,
        routing_answer_target: Option<ModelId>,
        completion_targets: &[ModelId],
    ) -> Self {
        let mut clients = completion_targets
            .iter()
            .filter_map(|model| by_model.get(model));
        let spans_providers = clients
            .next()
            .is_some_and(|first| clients.any(|client| !Arc::ptr_eq(first, client)));
        Self {
            rate_limit_fallback_disabled: Arc::default(),
            decision_usage_targets: Arc::default(),
            usage_context: None,
            usage: UsageStats::default(),
            pricing: None,
            inner: Arc::new(ClientRouting {
                routing: Routing::ByModel(by_model),
                decision_clients,
                target_prompts,
                routing_answer_target,
                state_owners: Mutex::default(),
                track_provider_state: spans_providers,
            }),
        }
    }

    /// A router that serves every model with one client — the single-provider case.
    ///
    /// [`TranslatingLlmClient`](crate::TranslatingLlmClient) already maps model names to
    /// backends internally and rejects ones it does not know, so enumerating them here would
    /// only duplicate that.
    pub fn single(client: Arc<dyn RoutedLlmClient>) -> Self {
        Self::single_with_decision_clients(client, HashMap::new())
    }

    /// Use one client for all LLM targets and explicit clients for decision targets.
    pub fn single_with_decision_clients(
        client: Arc<dyn RoutedLlmClient>,
        decision_clients: HashMap<ModelId, Arc<dyn RoutedDecisionClient>>,
    ) -> Self {
        Self {
            rate_limit_fallback_disabled: Arc::default(),
            decision_usage_targets: Arc::default(),
            usage_context: None,
            usage: UsageStats::default(),
            pricing: None,
            inner: Arc::new(ClientRouting {
                routing: Routing::Single(client),
                decision_clients,
                target_prompts: HashMap::new(),
                routing_answer_target: None,
                state_owners: Mutex::default(),
                track_provider_state: false,
            }),
        }
    }

    /// Stop completion fallback on HTTP 429 for the given models.
    ///
    /// For translating clients, also use
    /// [`TranslatingLlmClient::without_rate_limit_cooldown`](crate::TranslatingLlmClient::without_rate_limit_cooldown)
    /// so later calls are not skipped with a generic cooldown error.
    pub fn without_rate_limit_fallback(mut self, models: HashSet<ModelId>) -> Self {
        self.rate_limit_fallback_disabled = Arc::new(models);
        self
    }

    /// Clones of this router share the counters, not the request identity.
    pub fn usage_stats(&self) -> &UsageStats {
        &self.usage
    }

    /// All eligible lanes report to the route's counters and use its pricing.
    pub fn with_usage_stats(mut self, usage: UsageStats, pricing: Option<Arc<Pricing>>) -> Self {
        self.usage = usage;
        self.pricing = pricing;
        self
    }

    fn start_request(mut self, accounting: RequestAccounting) -> (Self, Option<RunObserver>) {
        self.usage_context = accounting
            .attempts
            .map(Arc::new)
            .or(self.usage_context)
            .or_else(|| self.usage.request(self.pricing.take()).map(Arc::new));
        (self, accounting.run)
    }

    /// Attaches reporting to this execution's clone, without changing shared clients.
    pub fn with_usage_observer(mut self, context: RequestUsageContext) -> Self {
        self.usage_context = Some(Arc::new(context));
        self
    }

    /// Supplies configured decision targets separately from their provider dispatch keys.
    /// `None` marks keys shared by several aliases, whose originating target is unknown.
    pub fn with_decision_usage_targets(
        mut self,
        targets: HashMap<ModelId, Option<ModelId>>,
    ) -> Self {
        self.decision_usage_targets = Arc::new(targets);
        self
    }

    fn call_usage_context(
        &self,
        target: &ModelId,
        purpose: CallPurpose,
    ) -> Option<CallUsageContext> {
        let request = self.usage_context.as_ref()?;
        if purpose == CallPurpose::Decision {
            // Decision clients dispatch by provider ID. Multiple aliases can share that ID.
            let mut call = request.call(target.clone(), target.clone(), purpose);
            if let Some(alias) = self.decision_usage_targets.get(target) {
                call.target = alias.clone();
            }
            Some(call)
        } else {
            Some(request.call(target.clone(), self.provider_model(target).clone(), purpose))
        }
    }

    /// Resolves a target for model telemetry, including calls that fail before a response.
    fn provider_model<'a>(&'a self, target: &'a ModelId) -> &'a ModelId {
        self.route(target)
            .map_or(target, |client| client.provider_model(target))
    }

    /// The client that serves `model`.
    ///
    /// Errors with [`LlmClientError::Configuration`] when the router maps models and has no
    /// entry for this one, rather than silently sending the call to another provider.
    pub fn route(
        &self,
        model: &ModelId,
    ) -> std::result::Result<&Arc<dyn RoutedLlmClient>, LlmClientError> {
        match &self.inner.routing {
            Routing::Single(client) => Ok(client),
            Routing::ByModel(by_model) => {
                by_model
                    .get(model)
                    .ok_or_else(|| LlmClientError::Configuration {
                        message: format!("no llm client is configured for model {model:?}"),
                    })
            }
        }
    }

    /// Resolve a decision target without falling back to an LLM client.
    fn route_decision(
        &self,
        model: &ModelId,
    ) -> std::result::Result<&Arc<dyn RoutedDecisionClient>, LlmClientError> {
        self.inner
            .decision_clients
            .get(model)
            .ok_or_else(|| LlmClientError::Configuration {
                message: format!("no decision client is configured for model {model:?}"),
            })
    }

    /// Return the recorded model for the requested response or conversation ID.
    fn stored_state_owner(&self, request: &Request) -> Option<StateOwner> {
        let fields = &request.llm_request.extensions.fields;
        let (trigger, id) = match fields.get("previous_response_id").and_then(Value::as_str) {
            Some(id) => ("previous_response_id", id),
            None => ("conversation", conversation_id(fields)?),
        };
        let state = self.inner.state_owners.lock().owner(id)?.clone();
        Some(StateOwner {
            model: state.model,
            trigger,
            history: state.history,
        })
    }

    fn canonical_input(&self, request: &Request) -> CanonicalInput {
        let parent = request
            .llm_request
            .extensions
            .fields
            .get("previous_response_id")
            .and_then(Value::as_str)
            .and_then(|id| self.inner.state_owners.lock().owner(id)?.history.clone());
        let parent_len = parent.as_ref().map_or(0, |history| history.len);
        let (parent, messages) = match request.llm_request.messages.get(parent_len..) {
            Some(messages) => (parent, messages.to_vec()),
            None => (None, request.llm_request.messages.clone()),
        };
        CanonicalInput {
            parent,
            messages: Arc::from(messages),
        }
    }

    /// Record provider-owned Responses state or canonical history for a cross-format response.
    fn remember_state_owner(&self, request: &Request, mut response: Response) -> Result<Response> {
        let Some(model) = response.served_model().cloned() else {
            return Ok(response);
        };
        let fields = &request.llm_request.extensions.fields;
        let store = fields.get("store").and_then(Value::as_bool) != Some(false);
        let conversation = conversation_id(fields).map(str::to_owned);
        let responses_format = WireFormat::OpenAiResponses.into();
        let responses_request = request
            .llm_request
            .preservation
            .requests
            .contains_key(&responses_format)
            || fields.contains_key("previous_response_id")
            || fields.contains_key("conversation");
        if !responses_request && !self.inner.track_provider_state {
            return Ok(response);
        }
        let canonical_input = responses_request.then(|| self.canonical_input(request));
        response.llm_response = match response.llm_response {
            LlmResponse::Agg(agg) => {
                if let Some(body) = agg.preservation.responses.get(&responses_format) {
                    if self.inner.track_provider_state {
                        self.remember_response(body, &model, store, conversation.as_deref())
                            .map_err(|error| LibsyError::client_call(model.clone(), error))?;
                    }
                } else if let Some(input) = &canonical_input {
                    self.remember_canonical_response(&agg, &model, store, input)
                        .map_err(|error| LibsyError::client_call(model.clone(), error))?;
                }
                LlmResponse::Agg(agg)
            }
            LlmResponse::Stream(stream) => {
                let router = self.clone();
                LlmResponse::Stream(Box::pin(futures_util::stream::try_unfold(
                    (
                        stream,
                        router,
                        model,
                        conversation,
                        canonical_input,
                        ResponseAccumulator::new(),
                        false,
                        true,
                    ),
                    move |(
                        mut stream,
                        router,
                        model,
                        conversation,
                        canonical_input,
                        mut accumulator,
                        mut native_responses,
                        mut valid,
                    )| async move {
                        let Some(event) = stream.next().await else {
                            if let Some(input) = &canonical_input
                                && !native_responses
                                && valid
                            {
                                router.remember_canonical_response(
                                    &accumulator.finish(),
                                    &model,
                                    store,
                                    input,
                                )?;
                            }
                            return Ok(None);
                        };
                        let event = event?;
                        if let Some(preserved) = event.preservation()
                            && preserved.source().as_str() == WireFormat::OpenAiResponses.as_str()
                        {
                            native_responses = true;
                            if router.inner.track_provider_state
                                && let Some(body) = preserved.raw().get("response")
                            {
                                router.remember_response(
                                    body,
                                    &model,
                                    store,
                                    conversation.as_deref(),
                                )?;
                            }
                        }
                        if responses_request {
                            for chunk in event.normalized() {
                                if matches!(
                                    chunk,
                                    LlmResponseChunk::DecodeError { .. }
                                        | LlmResponseChunk::StreamError { .. }
                                ) {
                                    valid = false;
                                } else {
                                    accumulator.push(chunk.clone());
                                }
                            }
                        }
                        Ok(Some((
                            event,
                            (
                                stream,
                                router,
                                model,
                                conversation,
                                canonical_input,
                                accumulator,
                                native_responses,
                                valid,
                            ),
                        )))
                    },
                )))
            }
        };
        Ok(response)
    }

    /// Check both IDs from a response or stream event before recording either. The response's
    /// `store` value overrides the request value; `false` skips only the response ID.
    fn remember_response(
        &self,
        body: &Value,
        model: &ModelId,
        store: bool,
        conversation: Option<&str>,
    ) -> std::result::Result<(), LlmClientError> {
        let mut owners = self.inner.state_owners.lock();
        let response_id = body
            .get("id")
            .and_then(Value::as_str)
            .filter(|_| body.get("store").and_then(Value::as_bool).unwrap_or(store));
        let conversation = body.as_object().and_then(conversation_id).or(conversation);
        if let Err(error) = owners.remember(response_id, conversation, model, None) {
            if matches!(error, LlmClientError::ResponseStateLimitExceeded { .. }) {
                tracing::warn!(%error, "Responses state owner capacity reached; state was not retained");
            } else {
                tracing::error!(%error, "could not record Responses state owner");
                return Err(error);
            }
        }
        Ok(())
    }

    fn remember_canonical_response(
        &self,
        response: &AggLlmResponse,
        model: &ModelId,
        store: bool,
        input: &CanonicalInput,
    ) -> std::result::Result<(), LlmClientError> {
        let response_id = response.id.as_deref().filter(|_| store);
        if response_id.is_none() {
            return Ok(());
        }
        let mut segment = input.messages.to_vec();
        segment.extend(
            response
                .outputs
                .iter()
                .map(|output| Message::new(output.role, output.content.clone())),
        );
        let history = Arc::new(MessageHistory::new(
            input.parent.clone(),
            Arc::from(segment),
        ));
        let result =
            self.inner
                .state_owners
                .lock()
                .remember(response_id, None, model, Some(history));
        if let Err(error) = result {
            if matches!(error, LlmClientError::ResponseStateLimitExceeded { .. }) {
                tracing::warn!(%error, "cross-format Responses state capacity reached; history was not retained");
                return Ok(());
            }
            tracing::error!(%error, "could not record cross-format Responses state");
            return Err(error);
        }
        Ok(())
    }

    /// Prepare a completion candidate with its configured target prompt.
    fn prepare_completion_request(&self, mut request: Request, target: &ModelId) -> Request {
        prepare_request_for_target(&mut request.llm_request, target);
        if let Some(prompt) = self.inner.target_prompts.get(target) {
            prepend_system_prompt(&mut request.llm_request, prompt);
        }
        request
    }

    /// Prepare a routing call, adding a target prompt only when it generates a candidate answer.
    fn prepare_routing_request(&self, mut request: Request, target: &ModelId) -> Request {
        prepare_request_for_target(&mut request.llm_request, target);
        if self.inner.routing_answer_target.as_ref() == Some(target)
            && let Some(prompt) = self.inner.target_prompts.get(target)
        {
            prepend_system_prompt(&mut request.llm_request, prompt);
        }
        request
    }
}

impl FromIterator<(ModelId, Arc<dyn RoutedLlmClient>)> for ClientRouter {
    fn from_iter<I: IntoIterator<Item = (ModelId, Arc<dyn RoutedLlmClient>)>>(iter: I) -> Self {
        Self::new(iter.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use async_trait::async_trait;
    use futures::StreamExt;
    use http::StatusCode;
    use switchyard_libsy::{Driver, RoutingOutcome};
    use switchyard_protocol::{
        ContentBlock, LlmResponse, LlmResponseChunk, LlmResponseStreamEvent, Message, Role,
        ToolResult, completion_text, text_request, text_response,
    };
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::{Backend, HttpBackendConfig, ModelConfig, TranslatingLlmClient};
    use switchyard_protocol::Category;

    struct CandidateAlgorithm {}

    struct AnsweredAlgorithm {
        model: ModelId,
    }

    #[async_trait]
    impl Algorithm for CandidateAlgorithm {
        fn name(&self) -> &str {
            "candidate_test"
        }

        async fn route(
            self: Arc<Self>,
            driver: Driver,
            request: Request,
        ) -> Result<RoutingOutcome> {
            let models = driver.models_for(&Category::Any);
            let selected_model = models.first().cloned().ok_or(LibsyError::NoTargets)?;
            Ok(RoutingOutcome::route_to(
                selected_model,
                models.iter().skip(1).cloned().collect(),
                request,
            ))
        }
    }

    #[async_trait]
    impl Algorithm for AnsweredAlgorithm {
        fn name(&self) -> &str {
            "answered_test"
        }

        async fn route(
            self: Arc<Self>,
            driver: Driver,
            request: Request,
        ) -> Result<RoutingOutcome> {
            let response = driver
                .call_model(request.clone(), vec![self.model.clone()])
                .await?;
            Ok(RoutingOutcome::answered(
                self.model.clone(),
                request,
                response,
            ))
        }
    }

    /// Rewrites the request for its selected model only.
    struct RewritingAlgorithm {}

    #[async_trait]
    impl Algorithm for RewritingAlgorithm {
        fn name(&self) -> &str {
            "rewriting_test"
        }

        async fn route(
            self: Arc<Self>,
            _driver: Driver,
            request: Request,
        ) -> Result<RoutingOutcome> {
            let mut rewritten = request.clone();
            rewritten
                .llm_request
                .messages
                .push(Message::text(Role::User, "for weak only"));
            let mut outcome =
                RoutingOutcome::route_to("weak".into(), vec!["strong".into()], rewritten);
            outcome.fallback_request = Some(request);
            Ok(outcome)
        }
    }

    #[derive(Clone, Copy)]
    enum FirstOutcome {
        ContextWindow,
        ContentPolicy(StatusCode),
        Unauthorized,
        StreamSuccess,
        MidStreamError,
        MidStreamDecodeError,
    }

    struct CandidateClient {
        calls: Mutex<Vec<ModelId>>,
        requests: Mutex<Vec<Request>>,
        first: FirstOutcome,
    }

    #[async_trait]
    impl RoutedLlmClient for CandidateClient {
        async fn call(&self, request: Request) -> std::result::Result<Response, LlmClientError> {
            let model = request.model_id().unwrap_or_default();
            self.calls.lock().push(model.clone());
            self.requests.lock().push(request);
            if model == "weak" {
                return match self.first {
                    FirstOutcome::ContextWindow => Err(LlmClientError::ContextWindowExceeded {
                        model,
                        message: "too long".to_string(),
                    }),
                    FirstOutcome::ContentPolicy(status) => Err(LlmClientError::UpstreamHttp {
                        status,
                        body: r#"{"error":{"code":"content_policy_violation","message":"request blocked by content policy","type":"invalid_request_error"},"metadata":{"documentation_section":"context window"}}"#.to_string(),
                        headers: Box::default(),
                    }),
                    FirstOutcome::Unauthorized => Err(LlmClientError::UpstreamHttp {
                        status: StatusCode::UNAUTHORIZED,
                        body: "unauthorized".to_string(),
                        headers: Box::default(),
                    }),
                    FirstOutcome::StreamSuccess => Ok(stream_response(vec![
                        LlmResponseChunk::TextDelta {
                            index: 0,
                            text: "streamed".to_string(),
                        },
                        LlmResponseChunk::MessageStop {
                            reason: Some("stop".to_string()),
                        },
                    ])),
                    FirstOutcome::MidStreamError => Ok(stream_response(vec![
                        LlmResponseChunk::TextDelta {
                            index: 0,
                            text: "partial".to_string(),
                        },
                        LlmResponseChunk::StreamError {
                            message: "stream failed".to_string(),
                        },
                        LlmResponseChunk::MessageStop {
                            reason: Some("stop".into()),
                        },
                    ])),
                    FirstOutcome::MidStreamDecodeError => Ok(stream_response(vec![
                        LlmResponseChunk::TextDelta {
                            index: 0,
                            text: "partial".to_string(),
                        },
                        LlmResponseChunk::DecodeError {
                            message: "decode failed".to_string(),
                        },
                        LlmResponseChunk::MessageStop {
                            reason: Some("stop".into()),
                        },
                    ])),
                };
            }
            Ok(Response {
                llm_response: LlmResponse::Agg(AggLlmResponse {
                    id: Some("candidate_response".into()),
                    ..text_response(Some(model.to_string()), model)
                }),
                metadata: None,
                upstream_headers: http::HeaderMap::new(),
            })
        }
    }

    fn stream_response(chunks: Vec<LlmResponseChunk>) -> Response {
        Response {
            llm_response: LlmResponse::Stream(
                futures::stream::iter(
                    chunks
                        .into_iter()
                        .map(|chunk| Ok(LlmResponseStreamEvent::from(chunk))),
                )
                .boxed(),
            ),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        }
    }

    fn request() -> Request {
        Request {
            llm_request: text_request(Some("auto".to_string()), "hello".to_string()),
            raw_request: None,
            metadata: None,
        }
    }

    #[tokio::test]
    async fn system_one_serves_decisions_and_returns_failures_to_the_classifier()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use std::time::Duration;
        use switchyard_libsy::{
            CapabilityJudgeConfig, DecisionJudgeConfig, LlmClassifierConfig, LlmTaskClassifier,
            TaskClassifierConfig,
        };
        use switchyard_protocol::{
            BooleanEstimate, DecisionRequest, DecisionValue, Probability, ScoreValue,
        };
        use wiremock::matchers::{body_partial_json, header, path};

        let server = MockServer::start().await;
        let client = Arc::new(crate::SystemOneClient::new(
            format!("{}/v1/systemone", server.uri()).parse()?,
            Some("test-key".into()),
            Duration::from_secs(2),
        )?);
        assert!(matches!(
            crate::SystemOneClient::new(
                format!("{}/v1/systemone", server.uri()).parse()?,
                Some("invalid\nkey".into()),
                Duration::from_secs(2),
            ),
            Err(LlmClientError::Configuration { .. })
        ));
        let mixed: DecisionRequest = serde_json::from_value(json!({
            "model": "judge", "input": [Message::text(Role::User, "A simple task")],
            "questions": {
                "refused": {"instructions": "Is it safe?", "kind": {"type": "boolean", "data": {}}},
                "boolean": {"instructions": "Is it simple?", "kind": {"type": "boolean", "data": {
                    "true_description": ["Simple"], "false_description": null
                }}},
                "route": {"instructions": "Choose", "kind": {"type": "choice", "data": {
                    "options": [{"id": "capable", "description": "A wins"}, {"id": "efficient", "description": "B wins"}]
                }}},
                "score": {"instructions": "Rate difficulty", "kind": {"type": "score", "data": {
                    "levels": ["Easy", {"description": "Hard"}]
                }}}
            }
        }))?;
        let mut body = json!({
            "model": "jev-1.13.0", "usage": {"input_tokens": 42, "output_tokens": 3},
            "answers": {
                "refused": {"type": "refusal"},
                "boolean": {"type": "noul", "noul": 0.9},
                "route": {"type": "choice", "choice": "efficient", "confidence": 0.7,
                    "probabilities": {"capable": 0.2, "efficient": 0.8}},
                "score": {"type": "score", "score": 0.6, "confidence": 0.3,
                    "legend": {"0": "Easy", "1": {"description": "Hard"}},
                    "probabilities": {"1": 0.6, "0": 0.4}}
            }
        });
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .and(header("authorization", "Bearer test-key"))
            .and(body_partial_json(json!({
                "model": "judge", "state": mixed.input,
                "questions": {
                    "boolean": {"type": "noul", "criteria": {"true": ["Simple"]}},
                    "route": {"type": "choice", "instructions": "Choose",
                        "criteria": {"capable": "A wins", "efficient": "B wins"}},
                    "score": {"type": "score", "criteria": ["Easy", {"description": "Hard"}]}
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .expect(1)
            .mount(&server)
            .await;
        let response = client.call(mixed.clone()).await?;
        assert_eq!(response.answers["refused"].value, DecisionValue::Refusal);
        assert_eq!(response.model.as_deref(), Some("jev-1.13.0"));
        assert_eq!(response.id, None);
        assert_eq!(response.usage.input_tokens, Some(42));
        assert_eq!(response.usage.total_tokens, None);
        assert_eq!(
            response.answers["boolean"].value,
            DecisionValue::Boolean(BooleanEstimate::ProbabilityTrue(Probability(0.9)))
        );
        assert_eq!(
            response.answers["score"].value,
            DecisionValue::Score {
                value: ScoreValue(0.6),
                probabilities: Some(vec![Probability(0.4), Probability(0.6)]),
            }
        );
        assert_eq!(
            response.answers["route"].provider_confidence.map(|c| c.0),
            Some(0.7)
        );
        server.verify().await;

        let mut partial = body.clone();
        partial["answers"]
            .as_object_mut()
            .unwrap()
            .remove("boolean");
        let mut invalid_responses = vec![json!({"answers": {}}), partial];
        for (id, answer) in [
            ("unknown-question", json!({"type": "noul", "noul": 0.9})),
            ("boolean", json!({"type": "score", "score": 0.0})),
            (
                "route",
                json!({"type": "choice", "choice": "unknown-option",
                    "probabilities": {"capable": 0.2, "efficient": 0.8}}),
            ),
            ("score", json!({"type": "score", "score": -0.1})),
            (
                "score",
                json!({"type": "score", "score": 1.1,
                "probabilities": {"0": 0.4, "1": 0.6}}),
            ),
        ] {
            let mut invalid = body.clone();
            invalid["answers"][id] = answer;
            if id == "unknown-question" {
                invalid["answers"]
                    .as_object_mut()
                    .unwrap()
                    .remove("boolean");
            }
            invalid_responses.push(invalid);
        }
        for template in invalid_responses
            .into_iter()
            .map(|body| ResponseTemplate::new(200).set_body_json(body))
            .chain([ResponseTemplate::new(200).set_body_string("invalid JSON")])
        {
            server.reset().await;
            Mock::given(method("POST"))
                .respond_with(template)
                .expect(1)
                .mount(&server)
                .await;
            assert!(matches!(
                client.call(mixed.clone()).await,
                Err(LlmClientError::ResponseTranslation(_) | LlmClientError::InvalidResponse { .. })
            ));
            server.verify().await;
        }

        body["answers"].as_object_mut().unwrap().remove("boolean");
        body["answers"].as_object_mut().unwrap().remove("score");
        body["answers"].as_object_mut().unwrap().remove("refused");
        let models = Arc::new(RuntimeModels::new(HashMap::from([
            (Category::Judge, vec!["judge".into()]),
            (Category::Capable, vec!["capable".into()]),
            (Category::Efficient, vec!["efficient".into()]),
            (Category::Any, vec!["efficient".into(), "capable".into()]),
        ])));
        let algorithm = |fail_open| -> Result<Arc<dyn Algorithm>> {
            Ok(Arc::new(LlmTaskClassifier::new(
                LlmClassifierConfig::Capability {
                    config: TaskClassifierConfig {
                        fail_open,
                        judge: CapabilityJudgeConfig::Decision(DecisionJudgeConfig {
                            cutoff: Some(0.4),
                            ..DecisionJudgeConfig::default()
                        }),
                        ..TaskClassifierConfig::default()
                    },
                },
            )?))
        };
        let route_response = |answer| {
            let mut body = body.clone();
            body["answers"]["route"] = answer;
            ResponseTemplate::new(200).set_body_json(body)
        };
        for (template, expected, is_success, strict_error) in [
            (
                ResponseTemplate::new(200).set_body_json(&body),
                "efficient",
                true,
                None,
            ),
            (
                route_response(json!({"type": "refusal"})),
                "capable",
                true,
                Some("route question was refused"),
            ),
            (
                route_response(json!({"type": "choice", "choice": "capable", "confidence": 0.9})),
                "capable",
                true,
                Some("missing probability for capable"),
            ),
            (
                route_response(
                    json!({"type": "choice", "choice": "capable", "probabilities": {"efficient": 0.1}}),
                ),
                "capable",
                true,
                Some("missing probability for capable"),
            ),
            (
                ResponseTemplate::new(503).set_body_string("unavailable"),
                "capable",
                false,
                None,
            ),
        ] {
            server.reset().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(template)
                .expect(if strict_error.is_some() { 3 } else { 2 })
                .mount(&server)
                .await;
            let llm = Arc::new(CandidateClient {
                calls: Mutex::default(),
                requests: Mutex::default(),
                first: FirstOutcome::Unauthorized,
            });
            let clients = ClientRouter::single_with_decision_clients(
                llm.clone(),
                HashMap::from([(
                    ModelId::from("judge"),
                    client.clone() as Arc<dyn RoutedDecisionClient>,
                )]),
            );
            let routing_events = Arc::new(Mutex::new(Vec::new()));
            let captured = Arc::clone(&routing_events);
            let observer: RunObserver = Arc::new(move |event| captured.lock().push(event));
            if let Some(reason) = strict_error {
                let result = decide_with_observer(
                    algorithm(false)?,
                    clients.clone(),
                    request(),
                    models.clone(),
                    Some(Arc::clone(&observer)),
                )
                .await;
                assert!(
                    matches!(result, Err(LibsyError::InvalidDecision { message, .. }) if message == reason)
                );
                // A rejected decision still retains the completed provider call and its usage.
                assert!(matches!(
                    &routing_events.lock()[..],
                    [RunObservation::DecisionCall(call)]
                        if call.selected_model == "judge" && call.is_success
                            && call.usage.as_ref().and_then(|usage| usage.input_tokens) == Some(42)
                ));
                routing_events.lock().clear();
            }
            let outcome = decide_with_observer(
                algorithm(true)?,
                clients.clone(),
                request(),
                models.clone(),
                Some(observer),
            )
            .await?;
            assert_eq!(outcome.selected_model_id()?, expected);
            assert!(llm.calls.lock().is_empty());
            assert!(matches!(
                &routing_events.lock()[..],
                [RunObservation::DecisionCall(call)]
                    if call.selected_model == "judge" && call.is_success == is_success
                        && call.usage.as_ref().and_then(|usage| usage.input_tokens)
                            == is_success.then_some(42)
            ));
            let events = Arc::new(Mutex::new(Vec::new()));
            let captured = events.clone();
            let (selected, _) = run(
                algorithm(true)?,
                clients,
                request(),
                models.clone(),
                Some(Arc::new(move |event| captured.lock().push(event))),
            )
            .await?;
            assert_eq!(selected, expected);
            assert_eq!(&*llm.calls.lock(), &[ModelId::from(expected)]);
            {
                let events = events.lock();
                let RunObservation::DecisionCall(call) = &events[0] else {
                    panic!("missing decision observation")
                };
                assert_eq!(call.selected_model, "judge");
                assert_eq!(call.is_success, is_success);
                assert_eq!(
                    call.usage.as_ref().and_then(|u| u.input_tokens),
                    is_success.then_some(42)
                );
                assert!(
                    events
                        .iter()
                        .any(|event| matches!(event, RunObservation::AnswerCall(_)))
                );
            }
            server.verify().await;
        }
        Ok(())
    }

    fn instruction_text(request: &Request) -> Vec<&str> {
        request
            .llm_request
            .instructions
            .iter()
            .flat_map(|instruction| &instruction.content)
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    async fn run_candidates(
        first: FirstOutcome,
    ) -> (Arc<CandidateClient>, Result<(ModelId, Response)>) {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first,
        });
        let algorithm = Arc::new(CandidateAlgorithm {});
        let models = to_category_map(&["weak", "strong"]);
        let result = run(
            algorithm,
            ClientRouter::single(client.clone()),
            request(),
            models,
            None,
        )
        .await;
        (client, result)
    }

    fn to_category_map(names: &[&str]) -> Arc<RuntimeModels> {
        Arc::new(RuntimeModels::new(
            [(
                Category::Any,
                names.iter().map(|name| ModelId::from(*name)).collect(),
            )]
            .into(),
        ))
    }

    #[tokio::test]
    async fn answered_outcome_does_not_make_a_second_model_call()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let observations = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::clone(&observations);
        let observer: RunObserver = Arc::new(move |event| observed.lock().push(event));
        let session_calls = Arc::new(Mutex::new(Vec::new()));
        let session_observer: SessionCallObserver = {
            let session_calls = Arc::clone(&session_calls);
            Arc::new(move |call| session_calls.lock().push(call))
        };
        let routed_client: Arc<dyn RoutedLlmClient> = client.clone();
        let clients = ClientRouter::new_with_target_prompts(
            HashMap::from([("weak".into(), routed_client)]),
            HashMap::from([("weak".into(), "answer prompt".into())]),
            Some("weak".into()),
        );

        let (selected, response) = run_with_session_observer(
            Arc::new(AnsweredAlgorithm {
                model: "weak".into(),
            }),
            clients,
            request(),
            Arc::new(RuntimeModels::default()),
            Some(observer),
            Some(session_observer),
        )
        .await?;

        assert_eq!(selected, "weak");
        assert_eq!(response.served_model().map(ModelId::as_str), Some("weak"));
        assert!(response.metadata.as_ref().unwrap().extra_metadata.is_none());
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        let LlmResponse::Stream(mut stream) = response.llm_response else {
            panic!("expected stream");
        };
        while stream.try_next().await?.is_some() {}
        let requests = client.requests.lock();
        assert_eq!(instruction_text(&requests[0]), ["answer prompt"]);
        let recorded = session_calls.lock();
        assert_eq!(recorded.len(), 1);
        assert_eq!(*recorded[0].observed.request, requests[0].llm_request);
        assert_eq!(
            recorded[0].sent_prompt_bytes(),
            Some(prompt_bytes(&requests[0].llm_request))
        );
        let observations = observations.lock();
        assert!(
            matches!(&observations[0], RunObservation::AnswerCall(answer)
            if answer.logical_call_id == recorded[0].observed.outcome.logical_call_id)
        );
        assert!(matches!(
            observations[1],
            RunObservation::Outcome(ref metadata) if metadata.algorithm == "answered_test"
        ));
        assert!(matches!(
            observations[2],
            RunObservation::RoutingOverhead(_)
        ));
        assert_eq!(observations.len(), 3);
        Ok(())
    }

    // A response returned between same-target typing and verification calls is the answer.
    #[tokio::test]
    async fn answer_observation_matches_the_returned_call()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use RunObservation::{AnswerCall, LlmCall};

        struct InspectedAnswer;

        #[async_trait]
        impl Algorithm for InspectedAnswer {
            fn name(&self) -> &str {
                "inspected_answer"
            }

            async fn route(
                self: Arc<Self>,
                driver: Driver,
                mut request: Request,
            ) -> Result<RoutingOutcome> {
                let mut answer = None;
                for tokens in [11, 22, 33] {
                    request.llm_request.output.max_output_tokens = Some(tokens);
                    let response = driver
                        .call_model(request.clone(), vec!["shared".into()])
                        .await?;
                    if tokens == 22 {
                        answer = Some(response);
                    }
                }
                Ok(RoutingOutcome::answered(
                    "shared".into(),
                    request,
                    answer.unwrap(),
                ))
            }
        }

        struct SameTargetClient {
            stream: bool,
            response_id: Option<&'static str>,
        }

        #[async_trait]
        impl RoutedLlmClient for SameTargetClient {
            async fn call(
                &self,
                request: Request,
            ) -> std::result::Result<Response, LlmClientError> {
                assert_eq!(request.model_id().as_deref(), Some("shared"));
                let mut response = text_response(Some("shared".into()), "answer");
                response.id = self.response_id.map(str::to_owned);
                response.usage.input_tokens = request.llm_request.output.max_output_tokens;
                Ok(Response {
                    llm_response: if self.stream {
                        LlmResponse::Stream(response.into_stream())
                    } else {
                        LlmResponse::Agg(response)
                    },
                    metadata: Some(Metadata {
                        extra_metadata: Some(BTreeMap::from([("host".into(), "retained".into())])),
                        ..Default::default()
                    }),
                    upstream_headers: Default::default(),
                })
            }
        }

        for decide_only in [false, true] {
            for (stream, response_id) in [(false, None), (true, Some("reused-provider-id"))] {
                let clients = ClientRouter::single(Arc::new(SameTargetClient {
                    stream,
                    response_id,
                }));
                let events = Arc::new(Mutex::new(Vec::new()));
                let captured = Arc::clone(&events);
                let observer: RunObserver = Arc::new(move |event| captured.lock().push(event));
                let models = to_category_map(&["shared"]);
                let algorithm = Arc::new(InspectedAnswer);
                let request = request();
                let observer = Some(observer);
                let response = if decide_only {
                    decide_with_observer(algorithm, clients, request, models, observer)
                        .await?
                        .response
                        .unwrap()
                } else {
                    run(algorithm, clients, request, models, observer).await?.1
                };
                assert_eq!(
                    response.metadata.as_ref().unwrap().extra_metadata,
                    Some(BTreeMap::from([("host".into(), "retained".into())]))
                );
                let answer = response.llm_response.into_agg().await?;
                assert_eq!(answer.usage.input_tokens, Some(22));
                assert_eq!(answer.id.as_deref(), response_id);
                let events = events.lock();
                let [LlmCall(first), AnswerCall(answer), LlmCall(last), ..] = &events[..] else {
                    panic!("unexpected call roles: decide_only={decide_only}, stream={stream}");
                };
                assert!(
                    !events[3..]
                        .iter()
                        .any(|event| matches!(event, LlmCall(_) | AnswerCall(_)))
                );
                assert_eq!(
                    [first, answer, last].map(|call| call.usage.as_ref().unwrap().input_tokens),
                    [Some(11), Some(22), Some(33)],
                    "decide_only={decide_only}, stream={stream}, response_id={response_id:?}"
                );
            }
        }
        Ok(())
    }

    fn feedback_call(model: &str) -> SessionCall {
        let mut call = SessionCall::new(ObservedCall {
            outcome: ModelCallObservation {
                logical_call_id: None,
                selected_model: model.into(),
                is_success: true,
                duration: std::time::Duration::ZERO,
                usage: None,
            },
            request: Default::default(),
            response: None,
        });
        call.request_metadata = Some(switchyard_protocol::Metadata {
            session_id: Some("chat".into()),
            agent_id: Some("agent".into()),
            ..Default::default()
        });
        call
    }

    #[derive(Default)]
    struct UsageRecorder {
        /// The served model and the cache reads of each reported call.
        calls: Mutex<Vec<(ModelId, Option<u64>)>>,
        /// What the host recorded about the request of each reported call.
        requests: Mutex<Vec<std::collections::BTreeMap<String, String>>>,
        /// The turn ID and the served target of each reported call.
        turns: Mutex<Vec<(Option<String>, ModelId)>>,
    }

    #[async_trait]
    impl Algorithm for UsageRecorder {
        fn name(&self) -> &str {
            "usage_test"
        }

        async fn route(
            self: Arc<Self>,
            driver: Driver,
            request: Request,
        ) -> Result<RoutingOutcome> {
            Arc::new(CandidateAlgorithm {}).route(driver, request).await
        }

        fn tracks_calls(&self, _: &Request) -> bool {
            true
        }

        async fn observe_call(&self, session: &SessionKey, call: SessionCall) {
            assert_eq!(session, &SessionKey::new("chat", Some("agent".into())));
            let served = call.served_model().clone();
            let request = call.request_metadata.unwrap_or_default();
            self.turns.lock().push((request.turn_id.clone(), served));
            assert_eq!(request.agent_id.as_deref(), Some("agent"));
            assert!(
                request.http_headers.is_none(),
                "a stored call keeps no headers"
            );
            assert_eq!(
                *call.observed.request,
                LlmRequest::default(),
                "a stored call keeps no prompt text"
            );
            assert!(
                call.observed.response.is_none(),
                "a stored call keeps no response payload"
            );
            let usage = call.observed.outcome.usage.as_ref();
            self.calls.lock().push((
                call.observed.outcome.selected_model,
                usage.and_then(Usage::cached_input_tokens),
            ));
            let extra = request.extra_metadata.unwrap_or_default();
            self.requests.lock().push(extra);
        }
    }

    #[tokio::test]
    async fn usage_feedback_uses_the_served_model_and_trailing_stream_usage()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let recorder = Arc::new(UsageRecorder::default());
        let client = Arc::new(CandidateClient {
            calls: Mutex::default(),
            requests: Mutex::default(),
            first: FirstOutcome::ContextWindow,
        });
        let mut req = request();
        let key = http::HeaderValue::from_static("Bearer secret");
        req.metadata = Some(switchyard_protocol::Metadata {
            session_id: Some("chat".into()),
            agent_id: Some("agent".into()),
            turn_id: Some("turn-1".into()),
            http_headers: Some([(http::header::AUTHORIZATION, key)].into_iter().collect()),
            ..Default::default()
        });
        // The host adds a prompt for `strong`.
        let routed: Arc<dyn RoutedLlmClient> = client.clone();
        let clients = ClientRouter::new_with_target_prompts(
            HashMap::from([
                ("weak".into(), Arc::clone(&routed)),
                ("strong".into(), routed),
            ]),
            HashMap::from([(
                "strong".into(),
                "a prompt for the strong target".to_string(),
            )]),
            None,
        );
        let models =
            RuntimeModels::new([(Category::Any, vec!["weak".into(), "strong".into()])].into());
        run(recorder.clone(), clients, req, Arc::new(models), None).await?;
        assert_eq!(&*recorder.calls.lock(), &[("strong".into(), None)]);
        // The cost API learns which target served the turn.
        assert_eq!(
            &*recorder.turns.lock(),
            &[(Some("turn-1".to_string()), ModelId::from("strong"))]
        );
        // The call records the request that `strong` received, after those changes.
        let sent = prompt_bytes(&client.requests.lock()[1].llm_request);
        assert!(sent > prompt_bytes(&request().llm_request));
        assert_eq!(
            recorder.requests.lock()[0],
            [("kv_prompt_bytes".to_string(), sent.to_string())].into()
        );

        let mut usage = Usage::default();
        usage.set_cached_input_tokens(73);
        let observed = Arc::new(Mutex::new(Vec::new()));
        let observer: SessionCallObserver = {
            let observed = Arc::clone(&observed);
            Arc::new(move |call| observed.lock().push(call))
        };
        for failed in [false, true] {
            let mut chunks = vec![
                LlmResponseChunk::MessageStop {
                    reason: Some("stop".into()),
                },
                LlmResponseChunk::Usage(usage.clone()),
            ];
            if failed {
                chunks.push(LlmResponseChunk::StreamError {
                    message: "interrupted".into(),
                });
            }
            let response = report_call(
                Some((
                    recorder.clone(),
                    SessionKey::new("chat", Some("agent".into())),
                )),
                Some(Arc::clone(&observer)),
                feedback_call("weak"),
                Instant::now(),
                None,
                stream_response(chunks),
            )
            .await;
            let LlmResponse::Stream(stream) = response.llm_response else {
                panic!("expected stream")
            };
            let _ = stream.try_collect::<Vec<_>>().await?;
        }
        assert_eq!(
            &*recorder.calls.lock(),
            &[("strong".into(), None), ("weak".into(), Some(73))]
        );
        let observed = observed.lock();
        assert_eq!(observed.len(), 1);
        assert_eq!(
            observed[0]
                .observed
                .outcome
                .usage
                .as_ref()
                .and_then(Usage::cached_input_tokens),
            Some(73)
        );
        Ok(())
    }

    #[tokio::test]
    async fn session_observer_sees_the_served_answer_on_a_stateless_route() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::default(),
            requests: Mutex::default(),
            first: FirstOutcome::ContextWindow,
        });
        let observed = Arc::new(Mutex::new(Vec::new()));
        let observer: SessionCallObserver = {
            let observed = Arc::clone(&observed);
            Arc::new(move |call| observed.lock().push(call))
        };
        let models =
            RuntimeModels::new([(Category::Any, vec!["weak".into(), "strong".into()])].into());
        run_with_session_observer(
            Arc::new(CandidateAlgorithm {}),
            ClientRouter::single(client),
            request(),
            Arc::new(models),
            None,
            Some(observer),
        )
        .await?;

        let observed = observed.lock();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].served_model().as_str(), "strong");
        assert!(observed[0].sent_prompt_bytes().is_some());
        assert!(observed[0].observed.response.is_some());
        Ok(())
    }

    #[tokio::test]
    async fn session_observer_keeps_full_payload_while_observe_call_is_stripped()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        struct AnsweredRecorder {
            inner: UsageRecorder,
        }

        #[async_trait]
        impl Algorithm for AnsweredRecorder {
            fn name(&self) -> &str {
                "answered_usage_test"
            }

            async fn route(
                self: Arc<Self>,
                driver: Driver,
                request: Request,
            ) -> Result<RoutingOutcome> {
                Arc::new(AnsweredAlgorithm {
                    model: "weak".into(),
                })
                .route(driver, request)
                .await
            }

            fn tracks_calls(&self, request: &Request) -> bool {
                self.inner.tracks_calls(request)
            }

            async fn observe_call(&self, session: &SessionKey, call: SessionCall) {
                self.inner.observe_call(session, call).await;
            }
        }

        let make_request = || {
            let mut req = request();
            req.metadata = Some(switchyard_protocol::Metadata {
                session_id: Some("chat".into()),
                agent_id: Some("agent".into()),
                turn_id: Some("turn-1".into()),
                http_headers: Some(
                    [(
                        http::header::AUTHORIZATION,
                        http::HeaderValue::from_static("Bearer secret"),
                    )]
                    .into_iter()
                    .collect(),
                ),
                ..Default::default()
            });
            req
        };

        // Completion-answered call with both algorithm feedback and host session observer.
        let recorder = Arc::new(UsageRecorder::default());
        let client = Arc::new(CandidateClient {
            calls: Mutex::default(),
            requests: Mutex::default(),
            first: FirstOutcome::ContextWindow,
        });
        let observed = Arc::new(Mutex::new(Vec::new()));
        let observer: SessionCallObserver = {
            let observed = Arc::clone(&observed);
            Arc::new(move |call| observed.lock().push(call))
        };
        let models =
            RuntimeModels::new([(Category::Any, vec!["weak".into(), "strong".into()])].into());
        run_with_session_observer(
            recorder.clone(),
            ClientRouter::single(client.clone()),
            make_request(),
            Arc::new(models),
            None,
            Some(observer),
        )
        .await?;

        let sent = prompt_bytes(&client.requests.lock()[1].llm_request);
        assert_eq!(
            recorder.requests.lock()[0],
            [("kv_prompt_bytes".to_string(), sent.to_string())].into()
        );
        {
            let observed = observed.lock();
            assert_eq!(observed.len(), 1);
            assert_eq!(
                *observed[0].observed.request,
                client.requests.lock()[1].llm_request
            );
            assert!(observed[0].observed.response.is_some());
            assert_eq!(observed[0].sent_prompt_bytes(), Some(sent));
        }

        // Routing-answered streamed call both without and with a host session observer.
        for with_observer in [false, true] {
            let recorder = Arc::new(AnsweredRecorder {
                inner: UsageRecorder::default(),
            });
            let client = Arc::new(CandidateClient {
                calls: Mutex::default(),
                requests: Mutex::default(),
                first: FirstOutcome::StreamSuccess,
            });
            let observed = Arc::new(Mutex::new(Vec::new()));
            let observer = with_observer.then(|| -> SessionCallObserver {
                let observed = Arc::clone(&observed);
                Arc::new(move |call| observed.lock().push(call))
            });
            let routed: Arc<dyn RoutedLlmClient> = client.clone();
            let clients = ClientRouter::new_with_target_prompts(
                HashMap::from([("weak".into(), routed)]),
                HashMap::from([("weak".into(), "answer prompt".into())]),
                Some("weak".into()),
            );
            let (_, response) = run_with_session_observer(
                recorder.clone(),
                clients,
                make_request(),
                Arc::new(RuntimeModels::default()),
                None,
                observer,
            )
            .await?;
            let LlmResponse::Stream(mut stream) = response.llm_response else {
                panic!("expected stream");
            };
            while stream.try_next().await?.is_some() {}

            let sent = prompt_bytes(&client.requests.lock()[0].llm_request);
            assert_eq!(
                recorder.inner.requests.lock()[0],
                [("kv_prompt_bytes".to_string(), sent.to_string())].into()
            );
            let observed = observed.lock();
            if with_observer {
                assert_eq!(observed.len(), 1);
                assert_eq!(
                    *observed[0].observed.request,
                    client.requests.lock()[0].llm_request
                );
                let observed_response = observed[0]
                    .observed
                    .response
                    .as_deref()
                    .expect("observer receives accumulated streamed response");
                assert_eq!(completion_text(observed_response), "streamed");
            } else {
                assert!(observed.is_empty());
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn usage_feedback_is_available_when_the_client_sees_the_native_terminal()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use switchyard_translation::TranslationEngine;

        for (format, frames) in [
            (
                WireFormat::OpenAiResponses,
                vec![json!({
                    "type": "response.completed", "response": {"usage": {
                        "input_tokens": 100, "input_tokens_details": {"cached_tokens": 73}
                    }}
                })],
            ),
            (
                WireFormat::AnthropicMessages,
                vec![
                    json!({"type":"message_start", "message":{"usage": {
                        "input_tokens": 27, "cache_read_input_tokens": 73
                    }}}),
                    json!({"type":"message_delta", "delta":{"stop_reason":"end_turn"}, "usage":{"output_tokens":3}}),
                    json!({"type":"message_stop"}),
                ],
            ),
            (
                WireFormat::OpenAiChat,
                vec![
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                    json!({"choices":[], "usage": {"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":73}}}),
                ],
            ),
            // Some providers send usage and then [DONE] with no finish reason.
            (
                WireFormat::OpenAiChat,
                vec![json!({"choices":[{"index":0,"delta":{"content":"done"}}],
                    "usage": {"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":73}}})],
            ),
        ] {
            let mut bytes = String::new();
            for frame in &frames {
                bytes.push_str(&format!("data: {frame}\n\n"));
            }
            bytes.push_str("data: [DONE]\n\n");
            let upstream = TranslationEngine::default()
                .decode_stream(format, stream::iter([Ok(bytes.into_bytes())]))?;
            let upstream = if format == WireFormat::OpenAiChat {
                upstream
            } else {
                upstream.chain(stream::pending()).boxed()
            };
            let recorder = Arc::new(UsageRecorder::default());
            let response = report_call(
                Some((
                    recorder.clone(),
                    SessionKey::new("chat", Some("agent".into())),
                )),
                None,
                feedback_call("weak"),
                Instant::now(),
                None,
                Response {
                    llm_response: LlmResponse::Stream(upstream),
                    metadata: None,
                    upstream_headers: Default::default(),
                },
            )
            .await;
            let LlmResponse::Stream(mut stream) = response.llm_response else {
                panic!("expected stream")
            };
            for _ in 1..frames.len() {
                assert!(stream.try_next().await?.is_some());
                assert!(recorder.calls.lock().is_empty());
            }
            assert!(
                tokio::time::timeout(std::time::Duration::from_secs(1), stream.try_next())
                    .await??
                    .is_some()
            );
            if format == WireFormat::OpenAiChat {
                // Chat clients receive [DONE] after the encoder consumes EOF.
                assert!(stream.try_next().await?.is_none());
            }
            drop(stream);
            assert_eq!(
                &*recorder.calls.lock(),
                &[("weak".into(), Some(73))],
                "{format}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn served_answer_is_reported_before_the_client_sees_it_end() -> Result<()> {
        #[derive(Default)]
        struct ReportingAlgorithm {
            answers: Mutex<Vec<(SessionKey, bool)>>,
            tracking: bool,
        }

        #[async_trait]
        impl Algorithm for ReportingAlgorithm {
            fn name(&self) -> &str {
                "reporting_test"
            }

            async fn route(
                self: Arc<Self>,
                _driver: Driver,
                request: Request,
            ) -> Result<RoutingOutcome> {
                Ok(RoutingOutcome::route_to("weak".into(), Vec::new(), request))
            }

            fn tracks_answers(&self) -> bool {
                self.tracking
            }

            async fn observe_answer(&self, session_key: &SessionKey, answer: AnswerSummary) {
                self.answers
                    .lock()
                    .push((session_key.clone(), answer.final_reply));
            }
        }

        assert!(!CandidateAlgorithm {}.tracks_answers());
        for (tracking, first, final_reply, cancel) in [
            (false, FirstOutcome::StreamSuccess, true, false),
            (true, FirstOutcome::StreamSuccess, true, false),
            (true, FirstOutcome::MidStreamError, false, false),
            (true, FirstOutcome::MidStreamDecodeError, false, false),
            (true, FirstOutcome::StreamSuccess, false, true),
        ] {
            let algorithm = Arc::new(ReportingAlgorithm {
                tracking,
                ..Default::default()
            });
            let client = Arc::new(CandidateClient {
                calls: Mutex::new(Vec::new()),
                requests: Mutex::new(Vec::new()),
                first,
            });
            let request = Request {
                metadata: Some(switchyard_protocol::Metadata {
                    session_id: Some("session-1".to_string()),
                    ..Default::default()
                }),
                ..request()
            };
            let (_, response) = run(
                algorithm.clone(),
                ClientRouter::single(client),
                request,
                to_category_map(&["weak"]),
                None,
            )
            .await?;
            let LlmResponse::Stream(mut stream) = response.llm_response else {
                panic!("expected a streamed answer");
            };
            if !tracking {
                assert!(algorithm.answers.lock().is_empty());
                while let Some(item) = stream.next().await {
                    assert!(item.is_ok());
                }
                assert!(algorithm.answers.lock().is_empty());
                continue;
            }
            let expected_key = SessionKey::new("session-1", None);
            if cancel {
                stream.next().await;
                drop(stream);
                assert_eq!(*algorithm.answers.lock(), [(expected_key, false)]);
                continue;
            }
            while let Some(item) = stream.next().await {
                let stops = item.as_ref().is_ok_and(|event| {
                    event
                        .normalized()
                        .iter()
                        .any(|chunk| matches!(chunk, LlmResponseChunk::MessageStop { .. }))
                });
                if stops {
                    assert_eq!(algorithm.answers.lock().len(), 2);
                }
            }
            assert_eq!(
                *algorithm.answers.lock(),
                if final_reply {
                    vec![(expected_key.clone(), false), (expected_key, true)]
                } else {
                    vec![(expected_key.clone(), false), (expected_key, false)]
                }
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn session_guard_stays_live_until_reply_is_recorded_or_request_is_cancelled() -> Result<()>
    {
        use tokio::sync::Notify;

        struct GuardedAlgorithm {
            session: Arc<()>,
            tracks_answers: bool,
            tracks_calls: bool,
            answer_counts: Mutex<Vec<usize>>,
            call_counts: Mutex<Vec<usize>>,
        }

        impl GuardedAlgorithm {
            fn new(tracks_answers: bool, tracks_calls: bool) -> Arc<Self> {
                Arc::new(Self {
                    session: Arc::new(()),
                    tracks_answers,
                    tracks_calls,
                    answer_counts: Mutex::new(Vec::new()),
                    call_counts: Mutex::new(Vec::new()),
                })
            }
        }

        #[async_trait]
        impl Algorithm for GuardedAlgorithm {
            fn name(&self) -> &str {
                "guarded_test"
            }

            async fn route(
                self: Arc<Self>,
                _driver: Driver,
                request: Request,
            ) -> Result<RoutingOutcome> {
                Ok(RoutingOutcome::route_to("weak".into(), Vec::new(), request)
                    .with_session_guard(SessionGuard::new(Arc::clone(&self.session))))
            }

            fn tracks_answers(&self) -> bool {
                self.tracks_answers
            }

            async fn observe_answer(&self, _session_key: &SessionKey, _answer: AnswerSummary) {
                self.answer_counts
                    .lock()
                    .push(Arc::strong_count(&self.session));
            }

            fn tracks_calls(&self, _request: &Request) -> bool {
                self.tracks_calls
            }

            async fn observe_call(&self, _session_key: &SessionKey, _call: SessionCall) {
                self.call_counts
                    .lock()
                    .push(Arc::strong_count(&self.session));
            }
        }

        struct BlockingClient {
            started: Arc<Notify>,
            release: Arc<Notify>,
        }

        #[async_trait]
        impl RoutedLlmClient for BlockingClient {
            async fn call(
                &self,
                _request: Request,
            ) -> std::result::Result<Response, LlmClientError> {
                self.started.notify_one();
                self.release.notified().await;
                Ok(Response {
                    llm_response: LlmResponse::Agg(text_response(Some("weak".into()), "ok")),
                    metadata: None,
                    upstream_headers: Default::default(),
                })
            }
        }

        let session_request = || Request {
            metadata: Some(switchyard_protocol::Metadata {
                session_id: Some("session-1".to_string()),
                ..Default::default()
            }),
            ..request()
        };

        // 1. Buffered request: guard stays pinned while the model is answering and during
        //    observe_answer, then drops once the reply is recorded.
        {
            let algorithm = GuardedAlgorithm::new(true, false);
            let started = Arc::new(Notify::new());
            let release = Arc::new(Notify::new());
            let client = Arc::new(BlockingClient {
                started: started.clone(),
                release: release.clone(),
            });
            let handle = tokio::spawn(run(
                algorithm.clone(),
                ClientRouter::single(client),
                session_request(),
                to_category_map(&["weak"]),
                None,
            ));
            started.notified().await;
            assert_eq!(Arc::strong_count(&algorithm.session), 2);
            release.notify_one();
            handle.await.unwrap()?;
            assert_eq!(*algorithm.answer_counts.lock(), [2]);
            assert_eq!(Arc::strong_count(&algorithm.session), 1);
        }

        // 2. Cancelled while the model is still answering: guard drops immediately.
        {
            let algorithm = GuardedAlgorithm::new(true, false);
            let started = Arc::new(Notify::new());
            let release = Arc::new(Notify::new());
            let client = Arc::new(BlockingClient {
                started: started.clone(),
                release,
            });
            let handle = tokio::spawn(run(
                algorithm.clone(),
                ClientRouter::single(client),
                session_request(),
                to_category_map(&["weak"]),
                None,
            ));
            started.notified().await;
            assert_eq!(Arc::strong_count(&algorithm.session), 2);
            handle.abort();
            let _ = handle.await;
            assert!(algorithm.answer_counts.lock().is_empty());
            assert_eq!(Arc::strong_count(&algorithm.session), 1);
        }

        // 3. Streaming with tracks_answers (normal completion, mid-stream error, cancellation).
        for (first, cancel) in [
            (FirstOutcome::StreamSuccess, false),
            (FirstOutcome::MidStreamError, false),
            (FirstOutcome::MidStreamDecodeError, false),
            (FirstOutcome::StreamSuccess, true),
        ] {
            let algorithm = GuardedAlgorithm::new(true, false);
            let client = Arc::new(CandidateClient {
                calls: Mutex::new(Vec::new()),
                requests: Mutex::new(Vec::new()),
                first,
            });
            let (_, response) = run(
                algorithm.clone(),
                ClientRouter::single(client),
                session_request(),
                to_category_map(&["weak"]),
                None,
            )
            .await?;
            let LlmResponse::Stream(mut stream) = response.llm_response else {
                panic!("expected a streamed answer");
            };
            assert_eq!(Arc::strong_count(&algorithm.session), 2);
            if cancel {
                let _ = stream.next().await;
                assert_eq!(Arc::strong_count(&algorithm.session), 2);
                drop(stream);
                assert_eq!(Arc::strong_count(&algorithm.session), 1);
                continue;
            }
            while let Some(item) = stream.next().await {
                let done = item.is_err()
                    || item.as_ref().is_ok_and(|event| {
                        event.normalized().iter().any(|chunk| {
                            matches!(
                                chunk,
                                LlmResponseChunk::MessageStop { .. }
                                    | LlmResponseChunk::StreamError { .. }
                                    | LlmResponseChunk::DecodeError { .. }
                            )
                        })
                    });
                if done {
                    assert_eq!(Arc::strong_count(&algorithm.session), 1);
                }
            }
            assert_eq!(*algorithm.answer_counts.lock(), [2, 2]);
            assert_eq!(Arc::strong_count(&algorithm.session), 1);
        }

        // 4. Streaming with both tracks_calls and tracks_answers (normal, error, cancel).
        for (first, cancel) in [
            (FirstOutcome::StreamSuccess, false),
            (FirstOutcome::MidStreamError, false),
            (FirstOutcome::MidStreamDecodeError, false),
            (FirstOutcome::StreamSuccess, true),
        ] {
            let algorithm = GuardedAlgorithm::new(true, true);
            let client = Arc::new(CandidateClient {
                calls: Mutex::new(Vec::new()),
                requests: Mutex::new(Vec::new()),
                first,
            });
            let (_, response) = run(
                algorithm.clone(),
                ClientRouter::single(client),
                session_request(),
                to_category_map(&["weak"]),
                None,
            )
            .await?;
            let LlmResponse::Stream(mut stream) = response.llm_response else {
                panic!("expected a streamed answer");
            };
            // Both report_call and report_answer hold a guard clone while streaming.
            assert_eq!(Arc::strong_count(&algorithm.session), 3);
            if cancel {
                let _ = stream.next().await;
                drop(stream);
                assert_eq!(Arc::strong_count(&algorithm.session), 1);
                continue;
            }
            while stream.next().await.is_some() {}
            assert!(algorithm.answer_counts.lock().iter().all(|&c| c > 1));
            if matches!(first, FirstOutcome::StreamSuccess) {
                assert_eq!(algorithm.call_counts.lock().len(), 1);
                assert!(algorithm.call_counts.lock()[0] > 1);
            } else {
                assert!(algorithm.call_counts.lock().is_empty());
            }
            assert_eq!(Arc::strong_count(&algorithm.session), 1);
        }
        Ok(())
    }

    #[test]
    fn answer_observation_keeps_call_order() {
        let pending = Some(Arc::new(Mutex::new(
            ["answer", "judge"]
                .map(|model| ModelCallObservation {
                    logical_call_id: None,
                    selected_model: model.into(),
                    is_success: true,
                    duration: std::time::Duration::ZERO,
                    usage: None,
                })
                .map(RunObservation::LlmCall)
                .into(),
        )));
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&emitted);
        let observer: RunObserver = Arc::new(move |event| captured.lock().push(event));
        emit_routing_observations(&Some(observer), &pending, Some(0));

        assert!(matches!(
            &emitted.lock()[..],
            [RunObservation::AnswerCall(answer), RunObservation::LlmCall(judge)]
                if answer.selected_model == "answer" && judge.selected_model == "judge"
        ));
    }

    #[tokio::test]
    async fn responses_state_tracking_uses_upstream_storage_and_format() -> Result<()> {
        for (responses, store, conversation) in [
            (true, true, None),
            (true, false, None),
            (true, false, Some(json!("conv_plain"))),
            (true, false, Some(json!({"id": "conv_object"}))),
            (false, true, None),
        ] {
            for stream in [false, true] {
                let server = MockServer::start().await;
                Mock::given(method("POST"))
                    .respond_with(move |request: &wiremock::Request| {
                        let body: Value = serde_json::from_slice(&request.body).expect("request JSON");
                        let response = if responses {
                            json!({
                                "id": "resp_seed", "object": "response", "model": "weak",
                                "status": "completed", "output": [], "store": body["store"],
                                "conversation": body["conversation"],
                            })
                        } else if stream {
                            json!({"id": "resp_seed", "model": "weak", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]})
                        } else {
                            json!({"id": "resp_seed", "model": "weak", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})
                        };
                        if stream {
                            let event = if responses { json!({"type": "response.completed", "response": response}) } else { response };
                            ResponseTemplate::new(200)
                                .insert_header("content-type", "text/event-stream")
                                .set_body_string(if responses {
                                    format!("event: response.completed\ndata: {event}\n\n")
                                } else {
                                    format!("data: {event}\n\ndata: [DONE]\n\n")
                                })
                        } else {
                            ResponseTemplate::new(200).set_body_json(response)
                        }
                    })
                    .mount(&server).await;
                let mut clients = HashMap::new();
                for model in ["weak", "strong"] {
                    let config = HttpBackendConfig {
                        base_url: server.uri(),
                        api_key: None,
                        forward_auth: false,
                        extra_headers: BTreeMap::new(),
                        extra_body: BTreeMap::from([("store".to_string(), json!(store))]),
                        omit_body_fields: BTreeSet::new(),
                        reasoning_effort: None,
                        max_retries: 0,
                        failure_cooldown: std::time::Duration::ZERO,
                        timeout: None,
                    };
                    let backend = if responses {
                        Backend::OpenAiResponses(config)
                    } else {
                        Backend::OpenAiChat(config)
                    };
                    let client: Arc<dyn RoutedLlmClient> = Arc::new(
                        TranslatingLlmClient::new(&[ModelConfig::new(model, backend, None)])
                            .map_err(|error| LibsyError::external("building test client", error))?,
                    );
                    clients.insert(ModelId::from(model), client);
                }
                let clients = ClientRouter::new(clients);
                let mut seed = request();
                seed.llm_request.stream = stream;
                if let Some(conversation) = &conversation {
                    seed.llm_request
                        .extensions
                        .fields
                        .insert("conversation".to_string(), conversation.clone());
                }
                let (_, response) = run(
                    Arc::new(switchyard_libsy::Passthrough),
                    clients.clone(),
                    seed,
                    to_category_map(&["weak"]),
                    None,
                )
                .await?;
                response
                    .llm_response
                    .into_agg()
                    .await
                    .map_err(|error| LibsyError::client_call("weak", error))?;
                let mut continuations = vec![(
                    "previous_response_id",
                    json!("resp_seed"),
                    responses && store,
                )];
                if let Some(conversation) = conversation.clone() {
                    continuations.push(("conversation", conversation, true));
                }
                for (field, id, pinned) in continuations {
                    let mut follow = request();
                    follow
                        .llm_request
                        .extensions
                        .fields
                        .insert(field.to_string(), id);
                    let outcome = decide(
                        Arc::new(switchyard_libsy::Passthrough),
                        clients.clone(),
                        follow,
                        to_category_map(&["strong"]),
                    )
                    .await?;
                    assert_eq!(
                        outcome.selected_model_id()?.as_str(),
                        if pinned { "weak" } else { "strong" },
                        "responses={responses}, store={store}, stream={stream}, field={field}"
                    );
                }
                let requests = server.received_requests().await.expect("request recording");
                assert_eq!(requests.len(), 1);
                assert_eq!(
                    serde_json::from_slice::<Value>(&requests[0].body).expect("request JSON")["store"],
                    store
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn responses_stored_tool_continuation_materializes_for_anthropic() -> Result<()> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(|request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).expect("request JSON");
                let blocks = body["messages"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|message| message["content"].as_array())
                    .flatten()
                    .collect::<Vec<_>>();
                let has_result = blocks.iter().any(|block| block["type"] == "tool_result");
                let has_call = blocks.iter().any(|block| block["type"] == "tool_use");
                let has_thanks = blocks
                    .iter()
                    .any(|block| block["type"] == "text" && block["text"] == "thanks")
                    || body["messages"].as_array().is_some_and(|messages| {
                        messages
                            .iter()
                            .any(|message| message["content"] == "thanks")
                    });
                if has_result && !has_call {
                    return ResponseTemplate::new(400).set_body_json(json!({
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "tool_result has no corresponding tool_use"
                        }
                    }));
                }
                let response = if has_thanks {
                    json!({
                        "id": "msg_third", "type": "message", "role": "assistant",
                        "model": "weak", "content": [{"type": "text", "text": "done"}],
                        "stop_reason": "end_turn", "usage": {"input_tokens": 6, "output_tokens": 1}
                    })
                } else if has_result {
                    json!({
                        "id": "msg_follow", "type": "message", "role": "assistant",
                        "model": "weak", "content": [{"type": "text", "text": "sunny"}],
                        "stop_reason": "end_turn", "usage": {"input_tokens": 4, "output_tokens": 1}
                    })
                } else {
                    json!({
                        "id": "msg_seed", "type": "message", "role": "assistant",
                        "model": "weak",
                        "content": [{
                            "type": "tool_use", "id": "toolu_weather", "name": "get_weather",
                            "input": {"city": "Paris"}
                        }],
                        "stop_reason": "tool_use", "usage": {"input_tokens": 3, "output_tokens": 1}
                    })
                };
                ResponseTemplate::new(200).set_body_json(response)
            })
            .mount(&server)
            .await;

        let client: Arc<dyn RoutedLlmClient> = Arc::new(
            TranslatingLlmClient::new(&[ModelConfig::new(
                "weak",
                Backend::Anthropic(HttpBackendConfig {
                    base_url: server.uri(),
                    api_key: None,
                    forward_auth: false,
                    extra_headers: BTreeMap::new(),
                    extra_body: BTreeMap::new(),
                    omit_body_fields: BTreeSet::new(),
                    reasoning_effort: None,
                    max_retries: 0,
                    failure_cooldown: std::time::Duration::ZERO,
                    timeout: None,
                }),
                None,
            )
            .with_provider_model("claude-sonnet-4-5")])
            .map_err(|error| LibsyError::external("building test client", error))?,
        );
        let clients = ClientRouter::new(HashMap::from([(ModelId::from("weak"), client)]));
        let models = to_category_map(&["weak"]);

        let seed = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "route",
                    "input": "Call get_weather for Paris",
                    "tools": [{
                        "type": "function", "name": "get_weather",
                        "parameters": {"type": "object"}
                    }],
                    "store": true
                }),
            )
            .map_err(|error| LibsyError::external("decoding seed request", error))?,
            raw_request: None,
            metadata: None,
        };
        let (_, response) = run(
            Arc::new(switchyard_libsy::Passthrough),
            clients.clone(),
            seed,
            models.clone(),
            None,
        )
        .await?;
        assert_eq!(
            response
                .llm_response
                .as_agg()
                .and_then(|agg| agg.id.as_deref()),
            Some("msg_seed")
        );

        let follow = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "route",
                    "previous_response_id": "msg_seed",
                    "input": [{
                        "type": "function_call_output",
                        "call_id": "toolu_weather",
                        "output": "Paris is sunny"
                    }],
                    "tools": [{
                        "type": "function", "name": "get_weather",
                        "parameters": {"type": "object"}
                    }],
                    "store": true
                }),
            )
            .map_err(|error| LibsyError::external("decoding continuation request", error))?,
            raw_request: None,
            metadata: None,
        };
        let (_, response) = run(
            Arc::new(switchyard_libsy::Passthrough),
            clients.clone(),
            follow,
            models.clone(),
            None,
        )
        .await?;
        assert_eq!(
            completion_text(
                response
                    .llm_response
                    .as_agg()
                    .expect("buffered Anthropic response"),
            ),
            "sunny"
        );

        let third = Request {
            llm_request: switchyard_translation::decode_request(
                WireFormat::OpenAiResponses,
                &json!({
                    "model": "route",
                    "previous_response_id": "msg_follow",
                    "input": "thanks",
                    "store": true
                }),
            )
            .map_err(|error| LibsyError::external("decoding chained request", error))?,
            raw_request: None,
            metadata: None,
        };
        let history = clients
            .stored_state_owner(&third)
            .and_then(|owner| owner.history)
            .expect("chained canonical history");
        assert_eq!(history.len, 4);
        assert_eq!(history.segment.len(), 2);
        assert!(history.parent.is_some());
        let (_, response) = run(
            Arc::new(switchyard_libsy::Passthrough),
            clients,
            third,
            models,
            None,
        )
        .await?;
        assert_eq!(
            completion_text(
                response
                    .llm_response
                    .as_agg()
                    .expect("buffered Anthropic response"),
            ),
            "done"
        );

        let requests = server.received_requests().await.expect("request recording");
        assert_eq!(requests.len(), 3);
        let follow: Value = serde_json::from_slice(&requests[1].body)
            .map_err(|error| LibsyError::external("decoding captured request", error))?;
        assert_eq!(follow["messages"][1]["content"][0]["type"], "tool_use");
        assert_eq!(follow["messages"][2]["content"][0]["type"], "tool_result");
        let third: Value = serde_json::from_slice(&requests[2].body)
            .map_err(|error| LibsyError::external("decoding captured request", error))?;
        assert_eq!(third["messages"][1]["content"][0]["type"], "tool_use");
        assert_eq!(third["messages"][2]["content"][0]["type"], "tool_result");
        assert_eq!(third["messages"][3]["content"], "sunny");
        assert_eq!(third["messages"][4]["content"], "thanks");
        assert_eq!(third["cache_control"], json!({"type": "ephemeral"}));
        Ok(())
    }

    #[tokio::test]
    async fn streamed_cross_format_state_is_recorded_only_after_completion() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([(
            ModelId::from("weak"),
            client as Arc<dyn RoutedLlmClient>,
        )]));
        let mut seed = request();
        seed.llm_request.messages = vec![Message::text(Role::User, "inspect")];
        seed.llm_request
            .preservation
            .requests
            .insert(WireFormat::OpenAiResponses.into(), json!({}));
        let mut response = stream_response(vec![
            LlmResponseChunk::MessageStart {
                id: Some("msg_stream".to_string()),
                model: Some("weak".to_string()),
            },
            LlmResponseChunk::ToolCallDelta {
                index: 0,
                id: Some("toolu_stream".to_string()),
                name: Some("lookup".to_string()),
                arguments_delta: Some("{}".to_string()),
            },
            LlmResponseChunk::MessageStop {
                reason: Some("tool_use".to_string()),
            },
        ]);
        response.set_served_model(&ModelId::from("weak"));
        let response = clients.remember_state_owner(&seed, response)?;

        let mut follow = request();
        follow
            .llm_request
            .extensions
            .fields
            .insert("previous_response_id".to_string(), json!("msg_stream"));
        follow.llm_request.messages = vec![Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: "toolu_stream".to_string(),
                content: vec![ContentBlock::Text {
                    text: "ready".to_string(),
                }],
                is_error: None,
            })],
        )];
        assert!(clients.stored_state_owner(&follow).is_none());
        response
            .llm_response
            .into_agg()
            .await
            .map_err(|error| LibsyError::client_call("weak", error))?;

        let outcome = continue_on(
            clients
                .stored_state_owner(&follow)
                .expect("completed stream state"),
            "passthrough",
            follow,
        );
        assert_eq!(outcome.request.llm_request.messages.len(), 3);
        assert!(matches!(
            outcome.request.llm_request.messages[1].content.as_slice(),
            [ContentBlock::ToolCall(call)] if call.id == "toolu_stream"
        ));
        assert!(matches!(
            outcome.request.llm_request.messages[2].content.as_slice(),
            [ContentBlock::ToolResult(result)] if result.tool_call_id == "toolu_stream"
        ));
        Ok(())
    }

    #[test]
    fn cross_format_response_with_store_false_is_not_retained() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([(
            ModelId::from("weak"),
            client as Arc<dyn RoutedLlmClient>,
        )]));
        let mut seed = request();
        seed.llm_request
            .extensions
            .fields
            .insert("store".to_string(), json!(false));
        seed.llm_request
            .preservation
            .requests
            .insert(WireFormat::OpenAiResponses.into(), json!({}));
        let mut agg = text_response(Some("weak".to_string()), "done".to_string());
        agg.id = Some("msg_not_stored".to_string());
        let mut response = Response {
            llm_response: LlmResponse::Agg(agg),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        };
        response.set_served_model(&ModelId::from("weak"));
        clients.remember_state_owner(&seed, response)?;

        let mut follow = request();
        follow
            .llm_request
            .extensions
            .fields
            .insert("previous_response_id".to_string(), json!("msg_not_stored"));
        assert!(clients.stored_state_owner(&follow).is_none());
        Ok(())
    }

    #[tokio::test]
    async fn state_capacity_does_not_fail_completed_responses() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let clients = ClientRouter::new(HashMap::from([(
            ModelId::from("weak"),
            client as Arc<dyn RoutedLlmClient>,
        )]));
        let model = ModelId::from("weak");
        clients.inner.state_owners.lock().by_id = (0..MAX_STATE_OWNERS)
            .map(|id| {
                (
                    format!("existing_{id}"),
                    StoredState {
                        model: model.clone(),
                        history: None,
                    },
                )
            })
            .collect();

        let mut request = request();
        request
            .llm_request
            .preservation
            .requests
            .insert(WireFormat::OpenAiResponses.into(), json!({}));
        let mut agg = text_response(Some("weak".to_string()), "done".to_string());
        agg.id = Some("overflow_buffered".to_string());
        let mut buffered = Response {
            llm_response: LlmResponse::Agg(agg),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        };
        buffered.set_served_model(&model);
        clients.remember_state_owner(&request, buffered)?;

        let mut streamed = stream_response(vec![
            LlmResponseChunk::MessageStart {
                id: Some("overflow_streamed".to_string()),
                model: Some("weak".to_string()),
            },
            LlmResponseChunk::TextDelta {
                index: 0,
                text: "done".to_string(),
            },
            LlmResponseChunk::MessageStop {
                reason: Some("stop".to_string()),
            },
        ]);
        streamed.set_served_model(&model);
        clients
            .remember_state_owner(&request, streamed)?
            .llm_response
            .into_agg()
            .await
            .map_err(|error| LibsyError::client_call("weak", error))?;

        assert_eq!(
            clients.inner.state_owners.lock().by_id.len(),
            MAX_STATE_OWNERS
        );
        Ok(())
    }

    #[test]
    fn state_owners_preserve_existing_records_at_capacity()
    -> std::result::Result<(), LlmClientError> {
        let mut owners = StateOwners::default();
        let model = ModelId::from("model/a");
        for id in 0..MAX_STATE_OWNERS - 1 {
            owners.remember(Some(&format!("resp_{id}")), None, &model, None)?;
        }
        assert!(matches!(
            owners.remember(Some("new_response"), Some("new_conversation"), &model, None,),
            Err(LlmClientError::ResponseStateLimitExceeded {
                limit: MAX_STATE_OWNERS
            })
        ));
        assert!(owners.owner("new_response").is_none());
        assert!(owners.owner("new_conversation").is_none());
        owners.remember(Some("last_id"), Some("last_id"), &model, None)?;
        owners.remember(Some("last_id"), Some("resp_0"), &model, None)?;
        assert!(matches!(
            owners.remember(Some("over_limit"), None, &model, None),
            Err(LlmClientError::ResponseStateLimitExceeded { .. })
        ));
        assert!(matches!(
            owners.remember(Some("resp_0"), None, &ModelId::from("model/b"), None,),
            Err(LlmClientError::ResponseStateConflict)
        ));
        assert_eq!(
            owners.owner("resp_0").map(|state| &state.model),
            Some(&model)
        );
        assert_eq!(owners.by_id.len(), MAX_STATE_OWNERS);
        Ok(())
    }

    #[test]
    fn concurrent_state_owners_do_not_exceed_capacity() {
        let model = ModelId::from("model/a");
        let owners = Arc::new(Mutex::new(StateOwners {
            by_id: (0..MAX_STATE_OWNERS - 16)
                .map(|id| {
                    (
                        format!("existing_{id}"),
                        StoredState {
                            model: model.clone(),
                            history: None,
                        },
                    )
                })
                .collect(),
        }));
        let barrier = Arc::new(std::sync::Barrier::new(32));
        let accepted = std::thread::scope(|scope| {
            let handles = (0..32)
                .map(|id| {
                    let owners = owners.clone();
                    let barrier = barrier.clone();
                    let model = model.clone();
                    scope.spawn(move || {
                        barrier.wait();
                        let result = owners.lock().remember(
                            Some(&format!("resp_{id}")),
                            Some(&format!("conv_{id}")),
                            &model,
                            None,
                        );
                        match result {
                            Ok(()) => Some(id),
                            Err(LlmClientError::ResponseStateLimitExceeded { .. }) => None,
                            other => panic!("unexpected state tracking result: {other:?}"),
                        }
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .filter_map(|handle| handle.join().expect("request thread panicked"))
                .collect::<Vec<_>>()
        });
        let owners = owners.lock();
        assert_eq!(accepted.len(), 8);
        assert_eq!(owners.by_id.len(), MAX_STATE_OWNERS);
        assert_eq!(
            owners.owner("existing_0").map(|state| &state.model),
            Some(&model)
        );
        for id in accepted {
            assert_eq!(
                owners
                    .owner(&format!("resp_{id}"))
                    .map(|state| &state.model),
                Some(&model)
            );
            assert_eq!(
                owners
                    .owner(&format!("conv_{id}"))
                    .map(|state| &state.model),
                Some(&model)
            );
        }
    }

    #[cfg(feature = "media")]
    #[tokio::test]
    async fn fallback_media_is_prepared_from_the_original_request() -> Result<()> {
        use crate::{MediaConfig, VideoMode};
        let server = MockServer::start().await;
        Mock::given(method("POST")).respond_with(|request: &wiremock::Request| {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            if body["model"] == "weak" {
                ResponseTemplate::new(503)
            } else {
                ResponseTemplate::new(200).set_body_json(json!({
                    "id":"r", "model":"strong", "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
                }))
            }
        }).expect(2).mount(&server).await;
        let backend = Backend::OpenAiChat(HttpBackendConfig {
            base_url: format!("{}/v1", server.uri()),
            api_key: None,
            forward_auth: false,
            extra_headers: BTreeMap::new(),
            extra_body: BTreeMap::new(),
            omit_body_fields: BTreeSet::new(),
            reasoning_effort: None,
            max_retries: 0,
            failure_cooldown: std::time::Duration::ZERO,
            timeout: None,
        });
        let client = Arc::new(
            TranslatingLlmClient::new(&[
                ModelConfig::new("weak", backend.clone(), None).with_media(MediaConfig {
                    max_images: Some(0),
                    video: VideoMode::Omit,
                    ..Default::default()
                }),
                ModelConfig::new("strong", backend, None).with_media(MediaConfig {
                    video: VideoMode::File,
                    ..Default::default()
                }),
            ])
            .unwrap(),
        );
        let body = json!({"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"https://example.com/a.png"}},
            {"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}
        ]}]});
        let request = Request {
            llm_request: switchyard_translation::decode_request(WireFormat::OpenAiChat, &body)
                .unwrap(),
            ..Default::default()
        };
        let (model, response) = run(
            Arc::new(CandidateAlgorithm {}),
            ClientRouter::single(client),
            request,
            to_category_map(&["weak", "strong"]),
            None,
        )
        .await?;
        assert_eq!(model, ModelId::from("weak"));
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));
        let calls = server.received_requests().await.unwrap();
        let first: Value = serde_json::from_slice(&calls[0].body).unwrap();
        let second: Value = serde_json::from_slice(&calls[1].body).unwrap();
        assert_eq!(
            first["messages"][0]["content"][0]["text"],
            "[image omitted]"
        );
        assert_eq!(
            second["messages"][0]["content"][0],
            body["messages"][0]["content"][0]
        );
        assert_eq!(
            second["messages"][0]["content"][1]["file"]["file_id"],
            "https://example.com/a.mp4"
        );
        Ok(())
    }

    #[tokio::test]
    async fn each_fallback_candidate_receives_only_its_own_prompt() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::ContextWindow,
        });
        let routed_client: Arc<dyn RoutedLlmClient> = client.clone();
        let clients = ClientRouter::new_with_target_prompts(
            HashMap::from([
                (ModelId::from("weak"), Arc::clone(&routed_client)),
                (ModelId::from("strong"), routed_client),
            ]),
            HashMap::from([
                ("weak".into(), "weak prompt".to_string()),
                ("strong".into(), "strong prompt".to_string()),
            ]),
            None,
        );

        run(
            Arc::new(CandidateAlgorithm {}),
            clients,
            request(),
            to_category_map(&["weak", "strong"]),
            None,
        )
        .await?;

        let calls = client.requests.lock();
        assert_eq!(calls.len(), 2);
        assert_eq!(instruction_text(&calls[0]), ["weak prompt"]);
        assert_eq!(instruction_text(&calls[1]), ["strong prompt"]);
        Ok(())
    }

    #[tokio::test]
    async fn decision_prompts_a_routing_response_target() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let routed_client: Arc<dyn RoutedLlmClient> = client.clone();
        let clients = ClientRouter::new_with_target_prompts(
            HashMap::from([(ModelId::from("answer"), routed_client)]),
            HashMap::from([("answer".into(), "answer prompt".to_string())]),
            Some("answer".into()),
        );
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&events);

        decide_with_observer(
            Arc::new(AnsweredAlgorithm {
                model: "answer".into(),
            }),
            clients,
            request(),
            Arc::new(RuntimeModels::default()),
            Some(Arc::new(move |event| captured.lock().push(event)) as RunObserver),
        )
        .await?;

        // An answer produced during routing must keep its answer role.
        assert!(matches!(
            &events.lock()[..],
            [RunObservation::AnswerCall(call)]
                if call.selected_model == "answer" && call.is_success
        ));
        let calls = client.requests.lock();
        assert_eq!(calls.len(), 1);
        assert_eq!(instruction_text(&calls[0]), ["answer prompt"]);
        Ok(())
    }

    #[tokio::test]
    async fn decision_prepares_only_the_selected_request() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::StreamSuccess,
        });
        let routed_client: Arc<dyn RoutedLlmClient> = client;
        let clients = ClientRouter::new_with_target_prompts(
            HashMap::from([
                (ModelId::from("weak"), Arc::clone(&routed_client)),
                (ModelId::from("strong"), routed_client),
            ]),
            HashMap::from([
                (ModelId::from("weak"), "weak prompt".to_string()),
                (ModelId::from("strong"), "strong prompt".to_string()),
            ]),
            None,
        );

        let outcome = decide(
            Arc::new(CandidateAlgorithm {}),
            clients,
            request(),
            to_category_map(&["weak", "strong"]),
        )
        .await?;

        assert_eq!(
            outcome.selected_model_ids,
            [ModelId::from("weak"), ModelId::from("strong")]
        );
        assert_eq!(instruction_text(&outcome.request), ["weak prompt"]);
        Ok(())
    }

    #[test]
    fn fallback_only_accepts_context_policy_and_unavailable_failures() {
        let error = |source| LibsyError::client_call("target", source);
        assert_eq!(
            fallback_reason(
                &error(LlmClientError::ContextWindowExceeded {
                    model: "target".into(),
                    message: "too long".to_string(),
                }),
                true
            ),
            Some(RoutingFallbackReason::ContextWindow)
        );
        for status in [
            StatusCode::FORBIDDEN,
            StatusCode::REQUEST_TIMEOUT,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::from_u16(599).expect("599 is a valid status"),
        ] {
            assert_eq!(
                fallback_reason(
                    &error(LlmClientError::UpstreamHttp {
                        status,
                        body: "failed".to_string(),
                        headers: Box::default(),
                    }),
                    true
                ),
                Some(RoutingFallbackReason::Unavailable)
            );
        }
        for (body, expected) in [
            (
                r#"{"error":{"code":"content_policy_violation"}}"#,
                Some(RoutingFallbackReason::Unavailable),
            ),
            (
                r#"{"error":{"code":"invalid_request_error"},"metadata":"content_policy_violation"}"#,
                None,
            ),
            (r#"{"error":{"message":"content_policy_violation"}}"#, None),
            ("content_policy_violation", None),
        ] {
            assert_eq!(
                fallback_reason(
                    &error(LlmClientError::UpstreamHttp {
                        status: StatusCode::BAD_REQUEST,
                        body: body.to_string(),
                        headers: Box::default(),
                    }),
                    true
                ),
                expected,
                "{body}"
            );
        }
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::NOT_FOUND,
            StatusCode::CONFLICT,
            StatusCode::from_u16(499).expect("499 is a valid status"),
            StatusCode::from_u16(600).expect("600 is a valid status"),
        ] {
            assert_eq!(
                fallback_reason(
                    &error(LlmClientError::UpstreamHttp {
                        status,
                        body: "failed".to_string(),
                        headers: Box::default(),
                    }),
                    true
                ),
                None
            );
        }
    }

    #[tokio::test]
    async fn candidate_failures_follow_the_fallback_policy() -> Result<()> {
        // Context overflow is retryable across candidates.
        let (client, result) = run_candidates(FirstOutcome::ContextWindow).await;
        let (_, response) = result?;
        assert_eq!(
            &*client.calls.lock(),
            &[ModelId::from("weak"), "strong".into()]
        );
        assert_eq!(
            response
                .llm_response
                .as_agg()
                .map(|response| response.model.as_deref()),
            Some(Some("strong"))
        );
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));

        // A provider-specific policy denial also permits another candidate.
        let (client, result) =
            run_candidates(FirstOutcome::ContentPolicy(StatusCode::BAD_REQUEST)).await;
        let (_, response) = result?;
        assert_eq!(
            &*client.calls.lock(),
            &[ModelId::from("weak"), "strong".into()]
        );
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));

        // Authentication failure is not retryable, so the second candidate is untouched.
        let (client, result) = run_candidates(FirstOutcome::Unauthorized).await;
        assert!(matches!(
            result,
            Err(LibsyError::ClientCall {
                source: LlmClientError::UpstreamHttp {
                    status: StatusCode::UNAUTHORIZED,
                    ..
                },
                ..
            })
        ));
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        Ok(())
    }

    #[tokio::test]
    async fn fallback_candidates_receive_the_fallback_request() -> Result<()> {
        let client = Arc::new(CandidateClient {
            calls: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
            first: FirstOutcome::ContextWindow,
        });
        let clients = ClientRouter::single(client.clone());
        let mut seed = request();
        seed.llm_request
            .preservation
            .requests
            .insert(WireFormat::OpenAiResponses.into(), json!({}));
        run(
            Arc::new(RewritingAlgorithm {}),
            clients.clone(),
            seed,
            to_category_map(&["weak", "strong"]),
            None,
        )
        .await?;
        let sent: Vec<_> = client
            .requests
            .lock()
            .iter()
            .map(|request| request.llm_request.messages.clone())
            .collect();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0].len(), request().llm_request.messages.len() + 1);
        assert_eq!(sent[1], request().llm_request.messages);
        let mut follow = request();
        follow
            .llm_request
            .extensions
            .fields
            .insert("previous_response_id".into(), json!("candidate_response"));
        follow.llm_request.messages = vec![Message::text(Role::User, "continue")];
        let owner = clients
            .stored_state_owner(&follow)
            .expect("fallback Responses state");
        let continued = continue_on(owner, "test", follow);
        let mut expected = sent[1].clone();
        expected.push(Message::text(Role::Assistant, "strong"));
        expected.push(Message::text(Role::User, "continue"));
        assert_eq!(continued.request.llm_request.messages, expected);
        Ok(())
    }

    #[tokio::test]
    async fn fallback_request_does_not_bypass_content_policy() -> Result<()> {
        for status in [StatusCode::BAD_REQUEST, StatusCode::FORBIDDEN] {
            let client = Arc::new(CandidateClient {
                calls: Mutex::new(Vec::new()),
                requests: Mutex::new(Vec::new()),
                first: FirstOutcome::ContentPolicy(status),
            });
            let result = run(
                Arc::new(RewritingAlgorithm {}),
                ClientRouter::single(client.clone()),
                request(),
                to_category_map(&["weak", "strong"]),
                None,
            )
            .await;
            assert!(
                matches!(result, Err(LibsyError::ClientCall { source: LlmClientError::UpstreamHttp { status: actual, .. }, .. }) if actual == status)
            );
            assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        }
        Ok(())
    }

    #[tokio::test]
    async fn retry_exhaustion_falls_back_and_optional_cooldown_skips_failed_backend() -> Result<()>
    {
        let server = MockServer::start().await;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |request: &wiremock::Request| {
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).unwrap_or(serde_json::Value::Null);
                let model = body["model"].as_str().unwrap_or_default().to_string();
                observed_calls.lock().push(model.clone());
                if model == "weak" {
                    ResponseTemplate::new(503)
                        .insert_header("retry-after", "0")
                        .set_body_string("unavailable")
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "id": "answer",
                        "model": "strong",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop"
                        }],
                        "usage": {}
                    }))
                }
            })
            .mount(&server)
            .await;

        let client_with_cooldown = |cooldown| {
            let backend = || {
                Backend::OpenAiChat(HttpBackendConfig {
                    base_url: format!("{}/v1", server.uri()),
                    api_key: None,
                    forward_auth: false,
                    extra_headers: BTreeMap::new(),
                    extra_body: BTreeMap::new(),
                    omit_body_fields: BTreeSet::new(),
                    reasoning_effort: None,
                    max_retries: 2,
                    failure_cooldown: cooldown,
                    timeout: None,
                })
            };
            TranslatingLlmClient::new(&[
                ModelConfig::new("weak", backend(), None),
                ModelConfig::new("strong", backend(), None),
            ])
            .map(Arc::new)
            .map_err(|error| LibsyError::external("building test client", error))
        };
        let call = async |client: Arc<TranslatingLlmClient>| {
            run(
                Arc::new(CandidateAlgorithm {}),
                ClientRouter::single(client),
                request(),
                to_category_map(&["weak", "strong"]),
                None,
            )
            .await?;
            Ok::<_, LibsyError>(std::mem::take(&mut *calls.lock()))
        };

        let client = client_with_cooldown(std::time::Duration::ZERO)?;
        assert_eq!(
            call(client.clone()).await?,
            ["weak", "weak", "weak", "strong"]
        );
        assert_eq!(call(client).await?, ["weak", "weak", "weak", "strong"]);

        let cooldown = std::time::Duration::from_secs(60);
        let client = client_with_cooldown(cooldown)?;
        assert_eq!(
            call(client.clone()).await?,
            ["weak", "weak", "weak", "strong"]
        );
        assert_eq!(call(client.clone()).await?, ["strong"]);

        tokio::time::pause();
        tokio::time::advance(cooldown).await;
        tokio::time::resume();

        assert_eq!(call(client).await?, ["weak", "weak", "weak", "strong"]);
        Ok(())
    }

    #[tokio::test]
    async fn refused_connection_falls_back_to_the_next_candidate() -> Result<()> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "answer",
                "model": "strong",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {}
            })))
            .mount(&server)
            .await;

        let backend = |base_url: String| {
            Backend::OpenAiChat(HttpBackendConfig {
                base_url,
                api_key: None,
                forward_auth: false,
                extra_headers: BTreeMap::new(),
                extra_body: BTreeMap::new(),
                omit_body_fields: BTreeSet::new(),
                reasoning_effort: None,
                max_retries: 0,
                failure_cooldown: std::time::Duration::ZERO,
                timeout: None,
            })
        };
        let client = Arc::new(
            TranslatingLlmClient::new(&[
                // Nothing listens on port 1, so the connection is refused.
                ModelConfig::new("weak", backend("http://127.0.0.1:1/v1".to_string()), None),
                ModelConfig::new("strong", backend(format!("{}/v1", server.uri())), None),
            ])
            .map_err(|error| LibsyError::external("building test client", error))?,
        );
        let (_, response) = run(
            Arc::new(CandidateAlgorithm {}),
            ClientRouter::single(client),
            request(),
            to_category_map(&["weak", "strong"]),
            None,
        )
        .await?;

        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));
        Ok(())
    }

    #[tokio::test]
    async fn streams_are_outside_the_candidate_fallback_boundary() -> Result<()> {
        // Receiving a stream handle is a successful call and ends candidate selection.
        let (client, result) = run_candidates(FirstOutcome::StreamSuccess).await;
        let (_, response) = result?;
        assert_eq!(response.served_model().map(ModelId::as_str), Some("weak"));
        let aggregate = response
            .llm_response
            .into_agg()
            .await
            .map_err(|source| LibsyError::client_call("weak", source))?;
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        assert_eq!(completion_text(&aggregate), "streamed");

        // A later in-stream failure surfaces during aggregation without trying another model.
        let (client, result) = run_candidates(FirstOutcome::MidStreamError).await;
        let (_, response) = result?;
        let error = response
            .llm_response
            .into_agg()
            .await
            .expect_err("the stream should fail during aggregation");
        assert!(error.to_string().contains("stream failed"));
        assert_eq!(&*client.calls.lock(), &[ModelId::from("weak")]);
        Ok(())
    }

    // Verbatim shape of an SGLang admission rejection on a streaming session:
    // HTTP 200, and the overflow arrives as the first SSE event.
    const OVERFLOW_SSE: &str = "data: {\"error\":{\"code\":400,\"message\":\"Input length (600013 tokens) exceeds the maximum allowed length (536826 tokens). Use a shorter input or enable --allow-auto-truncate.\",\"object\":\"error\",\"param\":null,\"type\":\"BAD_REQUEST\"},\"model\":\"weak\"}\n\ndata: [DONE]\n\n";

    // A normal one-turn streamed answer, as the second candidate serves it.
    const STRONG_SSE: &str = "data: {\"id\":\"answer\",\"model\":\"strong\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\ndata: {\"id\":\"answer\",\"model\":\"strong\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

    /// Runs a streaming request through the weak→strong candidate loop, serving
    /// `weak_sse` from the first candidate and [`STRONG_SSE`] from the second.
    /// The server is returned so response streams stay readable after the call.
    async fn run_streaming_candidates(
        weak_sse: &'static str,
    ) -> (
        MockServer,
        Arc<Mutex<Vec<String>>>,
        Result<(ModelId, Response)>,
    ) {
        let server = MockServer::start().await;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |request: &wiremock::Request| {
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).unwrap_or(serde_json::Value::Null);
                let model = body["model"].as_str().unwrap_or_default().to_string();
                observed_calls.lock().push(model.clone());
                let sse = if model == "weak" {
                    weak_sse
                } else {
                    STRONG_SSE
                };
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse)
            })
            .mount(&server)
            .await;

        let backend = || {
            Backend::OpenAiChat(HttpBackendConfig {
                base_url: format!("{}/v1", server.uri()),
                api_key: None,
                forward_auth: false,
                extra_headers: BTreeMap::new(),
                extra_body: BTreeMap::new(),
                omit_body_fields: BTreeSet::new(),
                reasoning_effort: None,
                max_retries: 0,
                failure_cooldown: std::time::Duration::ZERO,
                timeout: None,
            })
        };
        let client = Arc::new(
            TranslatingLlmClient::new(&[
                ModelConfig::new("weak", backend(), None),
                ModelConfig::new("strong", backend(), None),
            ])
            .expect("building test client"),
        );
        let algorithm = Arc::new(CandidateAlgorithm {});
        let mut llm_request = text_request(Some("auto".to_string()), "hello".to_string());
        llm_request.stream = true;
        let request = Request {
            llm_request,
            raw_request: None,
            metadata: None,
        };
        let result = run(
            algorithm,
            ClientRouter::single(client),
            request,
            to_category_map(&["weak", "strong"]),
            None,
        )
        .await;
        (server, calls, result)
    }

    #[tokio::test]
    async fn first_stream_event_overflow_falls_back_to_the_next_candidate() -> Result<()> {
        // Nothing has reached the caller when the first event arrives, so an overflow
        // there falls through to the next candidate exactly as its buffered twin does.
        let (_server, calls, result) = run_streaming_candidates(OVERFLOW_SSE).await;
        let (_, response) = result?;
        assert_eq!(&*calls.lock(), &["weak", "strong"]);
        assert_eq!(response.served_model().map(ModelId::as_str), Some("strong"));
        let aggregate = response
            .llm_response
            .into_agg()
            .await
            .map_err(|source| LibsyError::client_call("strong", source))?;
        assert_eq!(completion_text(&aggregate), "ok");

        // Only a classified overflow re-routes; any other in-band error event still
        // streams through to the consumer without trying another candidate.
        let (_server, calls, result) = run_streaming_candidates(
            "data: {\"error\":{\"code\":500,\"message\":\"engine exploded\",\"object\":\"error\"},\"model\":\"weak\"}\n\ndata: [DONE]\n\n",
        )
        .await;
        let (_, response) = result?;
        assert_eq!(&*calls.lock(), &["weak"]);
        let error = response
            .llm_response
            .into_agg()
            .await
            .expect_err("the in-band error should surface to the consumer");
        assert!(error.to_string().contains("engine exploded"));

        // Once content has streamed, a retry would repeat delivered output, so a later
        // overflow event keeps today's semantics and surfaces during aggregation.
        let (_server, calls, result) = run_streaming_candidates(
            "data: {\"id\":\"turn\",\"model\":\"weak\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"partial\"},\"finish_reason\":null}]}\n\ndata: {\"error\":{\"code\":400,\"message\":\"Input length (600013 tokens) exceeds the maximum allowed length (536826 tokens).\",\"object\":\"error\",\"type\":\"BAD_REQUEST\"},\"model\":\"weak\"}\n\ndata: [DONE]\n\n",
        )
        .await;
        let (_, response) = result?;
        assert_eq!(&*calls.lock(), &["weak"]);
        let error = response
            .llm_response
            .into_agg()
            .await
            .expect_err("the mid-stream overflow should surface to the consumer");
        assert!(
            error
                .to_string()
                .contains("exceeds the maximum allowed length")
        );

        // A stream that ends before any event is not a classified failure; it still
        // aggregates to an empty response.
        let (_server, calls, result) = run_streaming_candidates("data: [DONE]\n\n").await;
        let (_, response) = result?;
        assert_eq!(&*calls.lock(), &["weak"]);
        let aggregate = response
            .llm_response
            .into_agg()
            .await
            .map_err(|source| LibsyError::client_call("weak", source))?;
        assert_eq!(completion_text(&aggregate), "");
        Ok(())
    }
    struct MediaFailureClient {
        fail_efficient: bool,
        status: StatusCode,
        body: String,
        calls: Mutex<Vec<ModelId>>,
    }

    #[async_trait]
    impl RoutedLlmClient for MediaFailureClient {
        async fn call(&self, request: Request) -> std::result::Result<Response, LlmClientError> {
            let target = request.model_id().unwrap();
            self.calls.lock().push(target.clone());
            if (self.fail_efficient && target == "efficient")
                || (!self.fail_efficient && target == "capable")
            {
                return Err(LlmClientError::UpstreamHttp {
                    status: self.status,
                    body: self.body.clone(),
                    headers: Default::default(),
                });
            }
            Ok(Response {
                llm_response: LlmResponse::Agg(switchyard_protocol::text_response(
                    Some(target.to_string()),
                    if target == "judge" { "no" } else { "Red" },
                )),
                metadata: None,
                upstream_headers: Default::default(),
            })
        }
    }

    async fn check_vgr_media_rejections(fail_efficient: bool, has_attachment: bool) -> Result<()> {
        use switchyard_libsy::{ACTIVE_APPROVAL, ServingMode, Vgr, VgrConfig};
        use switchyard_protocol::{ContentBlock, ImageSource};
        for (status, body, succeeds) in [
            (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"unsupported content[].type"}}"#,
                true,
            ),
            (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"The image data you provided does not represent a valid image"}}"#,
                true,
            ),
            (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"code":"content_policy_violation","message":"invalid image"}}"#,
                false,
            ),
            (
                StatusCode::FORBIDDEN,
                r#"{"error":{"code":"content_policy_violation"}}"#,
                false,
            ),
            (
                StatusCode::BAD_REQUEST,
                "injected failure",
                fail_efficient && has_attachment,
            ),
            (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"injected failure"}}"#,
                fail_efficient && has_attachment,
            ),
            (
                StatusCode::BAD_REQUEST,
                "invalid sampling parameter",
                fail_efficient && has_attachment,
            ),
        ] {
            let mut config = VgrConfig::new("efficient".into(), "capable".into());
            config.mode = ServingMode::Active {
                approval: ACTIVE_APPROVAL.into(),
            };
            config.task_typing = false;
            config.efficient_supports_attachments = true;
            config.targets.judge = Some("judge".into());
            let client = Arc::new(MediaFailureClient {
                fail_efficient,
                status,
                body: body.into(),
                calls: Mutex::new(Vec::new()),
            });
            let mut input = request();
            let mut content = vec![ContentBlock::Text {
                text: "What color?".into(),
            }];
            if has_attachment {
                content.push(ContentBlock::Image {
                    source: ImageSource::Url {
                        url: "https://example.test/red.bmp".into(),
                        detail: None,
                    },
                });
            }
            input.llm_request.messages = vec![Message::new(Role::User, content)];
            let result = run(
                Arc::new(Vgr::new(config)?),
                ClientRouter::single(client.clone()),
                input,
                to_category_map(&["efficient", "capable"]),
                None,
            )
            .await;
            if succeeds {
                let (selected, response) = result?;
                assert_eq!(selected.as_str(), "capable");
                assert_eq!(
                    response.served_model().map(ModelId::as_str),
                    Some(if fail_efficient {
                        "capable"
                    } else {
                        "efficient"
                    })
                );
                assert_eq!(
                    completion_text(
                        &response
                            .llm_response
                            .into_agg()
                            .await
                            .map_err(|e| LibsyError::client_call(selected, e))?
                    ),
                    "Red"
                );
                let local_calls = client
                    .calls
                    .lock()
                    .iter()
                    .filter(|m| m.as_str() == "efficient")
                    .count();
                assert_eq!(local_calls, if fail_efficient { 1 } else { 2 });
            } else {
                assert!(result.is_err(), "{fail_efficient}, {status}, {body}");
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn efficient_attachment_bad_requests_escalate_without_bypassing_policy() -> Result<()> {
        check_vgr_media_rejections(true, true).await
    }

    #[tokio::test]
    async fn capable_media_rejections_allow_vgr_stand_in_without_hiding_other_bad_requests()
    -> Result<()> {
        check_vgr_media_rejections(false, true).await
    }

    #[tokio::test]
    async fn efficient_text_bad_requests_remain_terminal() -> Result<()> {
        check_vgr_media_rejections(true, false).await
    }
    #[tokio::test]
    async fn failed_efficient_attachment_is_not_retried_after_capable_rejection() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        use switchyard_libsy::{ACTIVE_APPROVAL, ServingMode, Vgr, VgrConfig};
        use switchyard_protocol::{ContentBlock, ImageSource, Metadata};
        struct Client {
            reject_efficient: AtomicBool,
            calls: Mutex<Vec<ModelId>>,
        }
        #[async_trait]
        impl RoutedLlmClient for Client {
            async fn call(
                &self,
                request: Request,
            ) -> std::result::Result<Response, LlmClientError> {
                let target = request.model_id().unwrap();
                self.calls.lock().push(target.clone());
                if target == "capable"
                    || (target == "efficient" && self.reject_efficient.load(Ordering::Relaxed))
                {
                    return Err(LlmClientError::UpstreamHttp {
                        status: if target == "efficient" {
                            StatusCode::INTERNAL_SERVER_ERROR
                        } else {
                            StatusCode::BAD_REQUEST
                        },
                        body: if target == "efficient" {
                            "cannot make GET request"
                        } else {
                            "invalid image"
                        }
                        .into(),
                        headers: Default::default(),
                    });
                }
                Ok(Response {
                    llm_response: LlmResponse::Agg(switchyard_protocol::text_response(
                        Some(target.to_string()),
                        if target == "judge" { "no" } else { "Red" },
                    )),
                    metadata: None,
                    upstream_headers: Default::default(),
                })
            }
        }
        let mut config = VgrConfig::new("efficient".into(), "capable".into());
        config.mode = ServingMode::Active {
            approval: ACTIVE_APPROVAL.into(),
        };
        config.task_typing = false;
        config.efficient_supports_attachments = true;
        config.targets.judge = Some("judge".into());
        let algorithm: Arc<dyn Algorithm> = Arc::new(Vgr::new(config)?);
        let client = Arc::new(Client {
            reject_efficient: AtomicBool::new(true),
            calls: Mutex::new(Vec::new()),
        });
        let mut input = request();
        input.metadata = Some(Metadata {
            session_id: Some("media-recovery".into()),
            ..Default::default()
        });
        input.llm_request.messages[0]
            .content
            .push(ContentBlock::Image {
                source: ImageSource::Url {
                    url: "https://example.invalid/image.png".into(),
                    detail: None,
                },
            });
        let result = run(
            algorithm.clone(),
            ClientRouter::single(client.clone()),
            input.clone(),
            to_category_map(&["efficient", "capable"]),
            None,
        )
        .await;
        assert!(matches!(result, Err(LibsyError::ClientCall {
            target, source: LlmClientError::UpstreamHttp { status: StatusCode::BAD_REQUEST, .. },
        }) if target == "capable"));
        assert_eq!(
            *client.calls.lock(),
            vec![ModelId::new("efficient"), ModelId::new("capable")]
        );
        client.reject_efficient.store(false, Ordering::Relaxed);
        client.calls.lock().clear();
        run(
            algorithm,
            ClientRouter::single(client.clone()),
            input,
            to_category_map(&["efficient", "capable"]),
            None,
        )
        .await?;
        let calls = client.calls.lock();
        assert_eq!(
            calls.iter().filter(|m| m.as_str() == "efficient").count(),
            2
        );
        Ok(())
    }
}
