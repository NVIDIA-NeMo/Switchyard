// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pull-based C bridge to libsy.

use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, LazyLock};

use futures::{FutureExt, StreamExt};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use switchyard_libsy::{Algorithm, Call, LibsyError, RuntimeModels, State, Step, StepStream};
use switchyard_protocol::{
    AggLlmResponse, Category, DecisionRequest, LlmRequest, LlmResponse, Metadata, ModelId,
    ProviderExtensions, Request, Response, WireFormat,
};
use switchyard_runner::{
    AlgorithmFactory, AlgorithmSpec, ConfiguredAlgorithm, require_target_labels,
};
use switchyard_translation::{StreamToolRestorer, StreamTranslationState, TranslationEngine};
use tokio::runtime::Runtime;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type ModelGroups = HashMap<String, Option<Vec<ModelId>>>;

/// Machine-readable result of delivering a host reply, independent of its diagnostic text.
#[repr(u32)]
pub enum SyRespondStatus {
    /// The reply was accepted; the algorithm may still fail on its next step.
    Ok = 0,
    /// A required run or JSON pointer was null.
    InvalidArgument = 1,
    /// The reply envelope or response payload was invalid.
    InvalidReply = 2,
    /// The call ID is not pending, including a duplicate reply.
    UnknownCallId = 3,
    /// The run already delivered its outcome.
    RunCompleted = 4,
    /// The run was cancelled.
    RunCancelled = 5,
    /// The run had already failed.
    RunFailed = 6,
    /// Delivering the reply failed, including an abort or unrecovered host error.
    CallFailed = 7,
    /// An unwinding Rust panic was caught at the boundary.
    Panicked = 8,
}

struct RespondError {
    status: SyRespondStatus,
    message: String,
}

impl RespondError {
    fn new(status: SyRespondStatus, error: impl std::fmt::Display) -> Self {
        Self {
            status,
            message: error.to_string(),
        }
    }
}

/// Returns the compatibility generation for C signatures and JSON payloads.
#[unsafe(no_mangle)]
pub extern "C" fn sy_abi_version() -> u32 {
    1
}

/// Allocates guest memory for a host-provided buffer.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn sy_alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0_u8; len].into_boxed_slice()).cast()
}

/// Releases a buffer returned by `sy_alloc`.
/// # Safety
/// `ptr` and `len` must identify an allocation returned by `sy_alloc`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) });
    }
}

#[derive(Deserialize)]
struct RouterConfig {
    algorithm: AlgorithmSpec,
    targets: BTreeMap<String, ModelId>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfiguredRouterConfig {
    configured: ConfiguredSource,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfiguredSource {
    toml: String,
    route_id: String,
}

#[derive(Deserialize)]
struct RunInput {
    request: LlmRequest,
    models: Option<ModelGroups>,
    subagent_models: Option<ModelGroups>,
    metadata: Option<RequestMetadata>,
    required_labels: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct RequestMetadata {
    session_id: Option<String>,
    agent_id: Option<String>,
    #[serde(default)]
    is_subagent: bool,
    #[serde(default)]
    is_delegated_work: bool,
    session_final: Option<bool>,
    task_id: Option<String>,
}

#[derive(Deserialize)]
struct DecodeInput {
    format: WireFormat,
    body: serde_json::Value,
}

#[derive(Deserialize)]
struct EncodeInput {
    format: WireFormat,
    request: LlmRequest,
    model: ModelId,
}

#[derive(Deserialize)]
struct EncodeResponseInput {
    format: WireFormat,
    response: AggLlmResponse,
    #[serde(default)]
    request_extensions: ProviderExtensions,
}

#[derive(Deserialize)]
struct StreamInput {
    source: WireFormat,
    target: WireFormat,
    #[serde(default)]
    request_extensions: ProviderExtensions,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CallReply {
    Error {
        error: String,
    },
    Abort {
        abort: String,
    },
    Response {
        response: serde_json::Value,
        served_model: Option<ModelId>,
    },
}

#[derive(Serialize)]
struct OutcomeMetadataRef<'a> {
    outcome_id: &'a str,
    algorithm: &'a str,
    evidence: Option<&'a serde_json::Value>,
}

#[derive(Serialize)]
struct TargetModelRef<'a> {
    client: &'a str,
    id: &'a ModelId,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum RunStep<'a> {
    CallModel {
        id: u64,
        models: &'a [ModelId],
        request: &'a LlmRequest,
    },
    CallDecision {
        id: u64,
        model: &'a ModelId,
        request: &'a DecisionRequest,
    },
    Done {
        selected_model_ids: &'a [ModelId],
        request: &'a LlmRequest,
        fallback_request: Option<&'a LlmRequest>,
        candidate_requests: HashMap<&'a ModelId, &'a LlmRequest>,
        response: Option<&'a AggLlmResponse>,
        metadata: Option<OutcomeMetadataRef<'a>>,
    },
}

enum EngineAlgorithm {
    Bare(Arc<dyn Algorithm>),
    Configured(ConfiguredAlgorithm),
}

struct Engine {
    algorithm: EngineAlgorithm,
    runtime: Runtime,
}

/// Algorithm handle; routing runs retain its engine.
pub struct SyRouter {
    engine: Arc<Engine>,
}

static STREAM_ENGINE: LazyLock<TranslationEngine> = LazyLock::new(TranslationEngine::default);

/// Translation state for one streamed response.
pub struct SyStream {
    source: WireFormat,
    target: WireFormat,
    state: StreamTranslationState,
    /// Restores the client's tool details from the request extensions.
    tools: StreamToolRestorer,
    /// Set once the source sent its final event.
    ended: bool,
}

struct Reader {
    stream: Option<StepStream>,
    next_id: u64,
}

enum RunStatus {
    Active,
    Completed,
    Cancelled,
    Failed,
}

impl RunStatus {
    fn require_active(&self) -> Result<()> {
        match self {
            Self::Active => Ok(()),
            Self::Completed => Err("routing already completed".into()),
            Self::Cancelled => Err("routing cancelled".into()),
            Self::Failed => Err("routing failed".into()),
        }
    }
}

struct Lifecycle {
    status: RunStatus,
    is_reading: bool,
    pending: HashMap<u64, Call>,
}

struct RunState {
    reader: tokio::sync::Mutex<Reader>,
    lifecycle: Mutex<Lifecycle>,
    cancellation: CancellationToken,
}

/// Routing run that owns pending calls and callback cleanup.
pub struct SyRun {
    state: Arc<RunState>,
    tasks: TaskTracker,
    // Tasks retain only run state; free joins them before dropping the runtime.
    engine: Arc<Engine>,
}

impl SyRun {
    fn new(stream: StepStream, engine: Arc<Engine>) -> Self {
        Self {
            state: Arc::new(RunState {
                reader: tokio::sync::Mutex::new(Reader {
                    stream: Some(stream),
                    next_id: 1,
                }),
                lifecycle: Mutex::new(Lifecycle {
                    status: RunStatus::Active,
                    is_reading: false,
                    pending: HashMap::new(),
                }),
                cancellation: CancellationToken::new(),
            }),
            tasks: TaskTracker::new(),
            engine,
        }
    }
}

impl Drop for SyRun {
    fn drop(&mut self) {
        self.state.stop(RunStatus::Cancelled);
        self.tasks.close();
        self.engine.runtime.block_on(self.tasks.wait());
    }
}

struct ReadGuard {
    state: Arc<RunState>,
}

impl Drop for ReadGuard {
    fn drop(&mut self) {
        self.state.lifecycle.lock().is_reading = false;
    }
}

impl RunState {
    fn begin_read(self: &Arc<Self>) -> Result<ReadGuard> {
        let mut lifecycle = self.lifecycle.lock();
        lifecycle.status.require_active()?;
        if lifecycle.is_reading {
            return Err("routing read already in progress".into());
        }
        lifecycle.is_reading = true;
        Ok(ReadGuard {
            state: Arc::clone(self),
        })
    }

    // Serialize cancellation with reply delivery.
    fn stop(&self, status: RunStatus) {
        {
            let mut lifecycle = self.lifecycle.lock();
            if matches!(lifecycle.status, RunStatus::Active) {
                lifecycle.status = status;
            }
            lifecycle.pending.clear();
        }
        self.cancellation.cancel();
        if let Ok(mut reader) = self.reader.try_lock() {
            reader.stream.take();
        }
    }

    async fn next_step(&self, reader: &mut Reader) -> Result<CString> {
        self.lifecycle.lock().status.require_active()?;
        let stream = reader.stream.as_mut().ok_or("routing stream is closed")?;
        let step = tokio::select! {
            biased;
            _ = self.cancellation.cancelled() => None,
            step = stream.next() => step,
        };
        self.lifecycle.lock().status.require_active()?;
        let step = step.ok_or("routing stream ended without an outcome")??;
        let id = reader.next_id;
        reader.next_id += 1;
        match step {
            Step::CallModel(call) => {
                let output = encode_json(&RunStep::CallModel {
                    id,
                    models: &call.models,
                    request: &call.request.llm_request,
                })?;
                let mut lifecycle = self.lifecycle.lock();
                lifecycle.status.require_active()?;
                lifecycle.pending.insert(id, Call::Model(call));
                Ok(output)
            }
            Step::CallDecision(call) => {
                let output = encode_json(&RunStep::CallDecision {
                    id,
                    model: &call.model,
                    request: &call.request,
                })?;
                let mut lifecycle = self.lifecycle.lock();
                lifecycle.status.require_active()?;
                lifecycle.pending.insert(id, Call::Decision(call));
                Ok(output)
            }
            Step::Done(outcome) => {
                let response = match outcome.response {
                    None => None,
                    Some(response) => tokio::select! {
                        biased;
                        _ = self.cancellation.cancelled() => return Err("routing cancelled".into()),
                        response = response.llm_response.into_agg() => Some(response?),
                    },
                };
                let output = encode_json(&RunStep::Done {
                    selected_model_ids: &outcome.selected_model_ids,
                    request: &outcome.request.llm_request,
                    fallback_request: outcome
                        .fallback_request
                        .as_ref()
                        .map(|request| &request.llm_request),
                    candidate_requests: outcome
                        .candidate_requests
                        .iter()
                        .map(|(id, request)| (id, &request.llm_request))
                        .collect(),
                    response: response.as_ref(),
                    metadata: outcome
                        .metadata
                        .as_ref()
                        .map(|metadata| OutcomeMetadataRef {
                            outcome_id: metadata.outcome_id(),
                            algorithm: &metadata.algorithm,
                            evidence: metadata.evidence.as_ref(),
                        }),
                })?;
                let mut lifecycle = self.lifecycle.lock();
                lifecycle.status.require_active()?;
                lifecycle.status = RunStatus::Completed;
                lifecycle.pending.clear();
                reader.stream.take();
                Ok(output)
            }
        }
    }
}

impl ReadGuard {
    async fn next(self) -> Result<CString> {
        let mut reader = self.state.reader.lock().await;
        let result = AssertUnwindSafe(self.state.next_step(&mut reader))
            .catch_unwind()
            .await
            .unwrap_or_else(|_| Err("Switchyard binding panicked".into()));
        if result.is_err() {
            self.state.stop(RunStatus::Failed);
            reader.stream.take();
        }
        result
    }
}

fn error_string(message: String) -> *mut c_char {
    match CString::new(message) {
        Ok(message) => message.into_raw(),
        Err(_) => c"Switchyard error contained a NUL byte"
            .to_owned()
            .into_raw(),
    }
}

// Keep Rust panics and errors inside the C boundary.
fn ffi_call(work: impl FnOnce() -> Result<()>) -> *mut c_char {
    match catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(())) => std::ptr::null_mut(),
        Ok(Err(error)) => error_string(error.to_string()),
        Err(_) => error_string("Switchyard binding panicked".to_string()),
    }
}

// The input must be NUL-terminated; parsed values do not borrow it.
unsafe fn parse_json_input<T: serde::de::DeserializeOwned>(input: *const c_char) -> Result<T> {
    if input.is_null() {
        return Err("missing JSON input".into());
    }
    let input = unsafe { CStr::from_ptr(input) };
    Ok(serde_json::from_slice(input.to_bytes())?)
}

fn encode_json(output: &impl Serialize) -> Result<CString> {
    Ok(CString::new(serde_json::to_vec(output)?)?)
}

/// Decodes provider JSON into a normalized request.
/// # Safety
/// JSON must be NUL-terminated and `out_json` writable. Free the output with `sy_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_decode_request(
    input_json: *const c_char,
    out_json: *mut *mut c_char,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out_json.as_mut() }.ok_or("missing request output")?;
        *out = std::ptr::null_mut();
        let input: DecodeInput = unsafe { parse_json_input(input_json) }?;
        *out = encode_json(&switchyard_translation::decode_request(
            input.format,
            &input.body,
        )?)?
        .into_raw();
        Ok(())
    })
}

/// Applies the selected model and encodes the request.
/// # Safety
/// JSON must be NUL-terminated and `out_json` writable. Free the output with `sy_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_encode_request(
    input_json: *const c_char,
    out_json: *mut *mut c_char,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out_json.as_mut() }.ok_or("missing request output")?;
        *out = std::ptr::null_mut();
        let mut input: EncodeInput = unsafe { parse_json_input(input_json) }?;
        switchyard_translation::prepare_request_for_target(&mut input.request, &input.model);
        *out = encode_json(&switchyard_translation::encode_request(
            &input.request,
            input.format,
        )?)?
        .into_raw();
        Ok(())
    })
}

/// Decodes a buffered provider response.
/// # Safety
/// JSON must be NUL-terminated and `out_json` writable. Free the output with `sy_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_decode_response(
    input_json: *const c_char,
    out_json: *mut *mut c_char,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out_json.as_mut() }.ok_or("missing response output")?;
        *out = std::ptr::null_mut();
        let input: DecodeInput = unsafe { parse_json_input(input_json) }?;
        *out = encode_json(&switchyard_translation::decode_aggregated_response(
            &input.body,
            input.format,
        )?)?
        .into_raw();
        Ok(())
    })
}

/// Encodes a buffered normalized response for the client's wire format.
/// # Safety
/// JSON must be NUL-terminated and `out_json` writable. Free the output with `sy_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_encode_response(
    input_json: *const c_char,
    out_json: *mut *mut c_char,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out_json.as_mut() }.ok_or("missing response output")?;
        *out = std::ptr::null_mut();
        let input: EncodeResponseInput = unsafe { parse_json_input(input_json) }?;
        *out = encode_json(&switchyard_translation::encode_aggregated_response(
            &input.response,
            input.format,
            &input.request_extensions,
        )?)?
        .into_raw();
        Ok(())
    })
}

/// Starts translating one streamed response from `{source, target, request_extensions?}`.
/// # Safety
/// JSON must be NUL-terminated and `out` writable. Free the stream with `sy_stream_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_stream_new(
    input_json: *const c_char,
    out: *mut *mut SyStream,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out.as_mut() }.ok_or("missing stream output")?;
        *out = std::ptr::null_mut();
        let input: StreamInput = unsafe { parse_json_input(input_json) }?;
        *out = Box::into_raw(Box::new(SyStream {
            source: input.source,
            target: input.target,
            state: StreamTranslationState::new(input.source, input.target),
            tools: StreamToolRestorer::new(&input.request_extensions),
            ended: false,
        }));
        Ok(())
    })
}

/// Translates one source event into a JSON array of target events.
/// # Safety
/// `stream` must be live and not used concurrently. JSON must be NUL-terminated and
/// `out_json` writable. Free the output with `sy_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_stream_translate(
    stream: *mut SyStream,
    event_json: *const c_char,
    out_json: *mut *mut c_char,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out_json.as_mut() }.ok_or("missing events output")?;
        *out = std::ptr::null_mut();
        let stream = unsafe { stream.as_mut() }.ok_or("missing stream")?;
        let event: serde_json::Value = unsafe { parse_json_input(event_json) }?;
        stream.ended |= STREAM_ENGINE.is_terminal_stream_event(stream.source, &event)?;
        // Keeping the source event lets a same-format stream replay it exactly.
        let event = STREAM_ENGINE.decode_stream_event(&mut stream.state, stream.source, event)?;
        let mut events =
            STREAM_ENGINE.encode_stream_event(&mut stream.state, stream.target, event)?;
        events.retain_mut(|event| stream.tools.restore(event));
        *out = encode_json(&events)?.into_raw();
        Ok(())
    })
}

/// Writes the closing target events, as a JSON array, after the source stream ends.
/// `saw_done` is 1 when the host read the SSE `[DONE]` marker, which ends the stream for
/// formats whose codec treats it as final, and 0 otherwise. It is an integer, not `bool`,
/// so no value a caller passes is undefined behavior; values other than 0 and 1 fail.
/// Fails when the source ended before its final event and sent no error event.
/// # Safety
/// `stream` must be live and not used concurrently, and `out_json` writable.
/// Free the output with `sy_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_stream_finish(
    stream: *mut SyStream,
    saw_done: u32,
    out_json: *mut *mut c_char,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out_json.as_mut() }.ok_or("missing events output")?;
        *out = std::ptr::null_mut();
        let stream = unsafe { stream.as_mut() }.ok_or("missing stream")?;
        let saw_done = match saw_done {
            0 => false,
            1 => true,
            _ => return Err("saw_done must be 0 or 1".into()),
        };
        let ended =
            stream.ended || (saw_done && STREAM_ENGINE.done_marker_is_terminal(stream.source)?);
        // Closing a cut-off source normally would pass a partial answer off as complete.
        if !ended && !stream.state.errored {
            return Err(format!("{} stream ended before a terminal event", stream.source).into());
        }
        let mut events = STREAM_ENGINE.finish_stream(&mut stream.state, stream.target)?;
        events.retain_mut(|event| stream.tools.restore(event));
        *out = encode_json(&events)?.into_raw();
        Ok(())
    })
}

fn parse_model_groups(groups: ModelGroups) -> Result<HashMap<Category, Vec<ModelId>>> {
    groups
        .into_iter()
        .map(|(name, models)| Ok((name.parse()?, models.unwrap_or_default())))
        .collect()
}

/// Builds an algorithm without provider clients.
/// # Safety
/// JSON must be NUL-terminated and `out` writable. Free the returned handle with `sy_router_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_router_new(
    config_json: *const c_char,
    out: *mut *mut SyRouter,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out.as_mut() }.ok_or("missing router output")?;
        *out = std::ptr::null_mut();
        let config: serde_json::Value = unsafe { parse_json_input(config_json) }?;
        let algorithm = if config.get("configured").is_some() {
            if config.get("algorithm").is_some() || config.get("targets").is_some() {
                return Err("configured routers cannot include raw algorithm settings".into());
            }
            let config: ConfiguredRouterConfig = serde_json::from_value(config)?;
            let route = AlgorithmFactory::from_toml(&config.configured.toml)?
                .build_configured()?
                .remove(&config.configured.route_id)
                .ok_or("unknown configured route ID")?;
            EngineAlgorithm::Configured(route)
        } else {
            let config: RouterConfig = serde_json::from_value(config)?;
            EngineAlgorithm::Bare(config.algorithm.build("embedded", &config.targets)?)
        };
        let runtime = new_runtime()?;
        *out = Box::into_raw(Box::new(SyRouter {
            engine: Arc::new(Engine { algorithm, runtime }),
        }));
        Ok(())
    })
}

/// Returns owned JSON mapping emitted model IDs to their host client and provider model ID.
/// # Safety
/// The router must be live and `out_json` writable. Free the output with `sy_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_router_target_models(
    router: *const SyRouter,
    out_json: *mut *mut c_char,
) -> *mut c_char {
    ffi_call(|| {
        let out = unsafe { out_json.as_mut() }.ok_or("missing target models output")?;
        *out = std::ptr::null_mut();
        let router = unsafe { router.as_ref() }.ok_or("missing router")?;
        match &router.engine.algorithm {
            EngineAlgorithm::Bare(_) => Err("target discovery needs a configured router".into()),
            EngineAlgorithm::Configured(route) => {
                let models: BTreeMap<_, _> = route
                    .target_models()
                    .iter()
                    .map(|(name, model)| {
                        (
                            name,
                            TargetModelRef {
                                client: &model.client,
                                id: &model.id,
                            },
                        )
                    })
                    .collect();
                *out = encode_json(&models)?.into_raw();
                Ok(())
            }
        }
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn new_runtime() -> std::io::Result<Runtime> {
    Runtime::new()
}

#[cfg(target_arch = "wasm32")]
fn new_runtime() -> std::io::Result<Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .on_thread_park(idle::on_park)
        .build()
}

/// Detects when a wasm read cannot make immediate progress.
/// Parking a thread is impossible on wasip1, so the read returns instead of parking.
#[cfg(target_arch = "wasm32")]
mod idle {
    use std::future::Future;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::{Poll, Waker};

    static WATCHING: AtomicBool = AtomicBool::new(false);
    static IDLE: AtomicBool = AtomicBool::new(false);
    static WAKER: Mutex<Option<Waker>> = Mutex::new(None);

    // Tokio calls this when no task is ready; waking the read makes it return.
    pub(super) fn on_park() {
        if WATCHING.load(Ordering::Relaxed) {
            IDLE.store(true, Ordering::Relaxed);
            if let Some(waker) = WAKER.lock().ok().and_then(|mut waker| waker.take()) {
                waker.wake();
            }
        }
    }

    /// Resolves to `None` when the runtime would park before `read` finishes.
    pub(super) async fn until_idle<T>(read: impl Future<Output = T>) -> Option<T> {
        let mut read = std::pin::pin!(read);
        IDLE.store(false, Ordering::Relaxed);
        WATCHING.store(true, Ordering::Relaxed);
        let output = std::future::poll_fn(|cx| {
            if let Poll::Ready(output) = read.as_mut().poll(cx) {
                return Poll::Ready(Some(output));
            }
            if IDLE.swap(false, Ordering::Relaxed) {
                return Poll::Ready(None);
            }
            if let Ok(mut waker) = WAKER.lock() {
                *waker = Some(cx.waker().clone());
            }
            Poll::Pending
        })
        .await;
        WATCHING.store(false, Ordering::Relaxed);
        if let Ok(mut waker) = WAKER.lock() {
            waker.take();
        }
        output
    }
}

/// Starts a run with host-approved model groups.
/// # Safety
/// Handles must be live, JSON NUL-terminated, and `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_run_new(
    router: *const SyRouter,
    input_json: *const c_char,
    out: *mut *mut SyRun,
) -> *mut c_char {
    ffi_call(|| {
        let router = unsafe { router.as_ref() }.ok_or("missing router")?;
        let out = unsafe { out.as_mut() }.ok_or("missing run output")?;
        *out = std::ptr::null_mut();
        let input: RunInput = unsafe { parse_json_input(input_json) }?;
        let mut request = Request {
            llm_request: input.request,
            metadata: input.metadata.map(|metadata| Metadata {
                session_id: metadata.session_id,
                agent_id: metadata.agent_id,
                is_subagent: metadata.is_subagent,
                is_delegated_work: metadata.is_delegated_work,
                session_final: metadata.session_final,
                task_id: metadata.task_id,
                ..Default::default()
            }),
            ..Default::default()
        };
        switchyard_translation::normalize_compaction(&mut request.llm_request, None);
        let _entered = router.engine.runtime.enter();
        let stream = match &router.engine.algorithm {
            EngineAlgorithm::Bare(algorithm) => {
                if input.required_labels.is_some() {
                    return Err("target requirements need a configured router".into());
                }
                let mut models = RuntimeModels::new(parse_model_groups(
                    input.models.ok_or("missing model groups")?,
                )?);
                if let Some(subagent_models) = input.subagent_models {
                    models = models.with_subagent(parse_model_groups(subagent_models)?);
                }
                Arc::clone(algorithm).run_stream(request, Arc::new(models), State::default())
            }
            EngineAlgorithm::Configured(route) => {
                if input.models.is_some() || input.subagent_models.is_some() {
                    return Err("configured routers do not accept host model groups".into());
                }
                if let Some(labels) = input.required_labels {
                    require_target_labels(&mut request, labels)?;
                }
                route.run_stream(request, State::default())?
            }
        };
        *out = Box::into_raw(Box::new(SyRun::new(stream, Arc::clone(&router.engine))));
        Ok(())
    })
}

/// Requests the next step asynchronously. Only one read may be pending per run.
/// NULL accepts the read (one callback); an owned error rejects it (no callback).
/// Other runs, model replies, and cancellation can proceed independently.
/// # Safety
/// Keep the run live during this call and the callback state live until its callback returns.
/// Callbacks may overlap or run before this call returns. Free their strings with `sy_string_free`.
/// Callbacks must return promptly without unwinding, calling `sy_run_respond`, or freeing handles.
#[unsafe(no_mangle)]
#[cfg(not(target_arch = "wasm32"))]
pub unsafe extern "C" fn sy_run_next_async(
    run: *const SyRun,
    callback: Option<unsafe extern "C" fn(usize, *mut c_char, *mut c_char)>,
    user_data: usize,
) -> *mut c_char {
    ffi_call(|| {
        let run = unsafe { run.as_ref() }.ok_or("missing run")?;
        let callback = callback.ok_or("missing completion callback")?;
        let read = run.state.begin_read()?;
        run.tasks.spawn_on(
            async move {
                let (error, output) = match read.next().await {
                    Ok(output) => (std::ptr::null_mut(), output.into_raw()),
                    Err(error) => (error_string(error.to_string()), std::ptr::null_mut()),
                };
                unsafe { callback(user_data, error, output) };
            },
            run.engine.runtime.handle(),
        );
        Ok(())
    })
}

/// Advances a run to its next step or returns NULL output when the runtime goes idle.
/// Retry idle reads to advance timers and work waiting on other runs.
/// Dropping an idle read preserves the stream and assigns no call ID.
/// # Safety
/// `run` must be live and `out_json` writable. Free output with `sy_string_free`.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_run_next(run: *const SyRun, out_json: *mut *mut c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        let run = unsafe { run.as_ref() }.ok_or("missing run")?;
        let out = unsafe { out_json.as_mut() }.ok_or("missing step output")?;
        *out = std::ptr::null_mut();
        let read = run.state.begin_read()?;
        if let Some(output) = run.engine.runtime.block_on(idle::until_idle(read.next())) {
            *out = output?.into_raw();
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => std::ptr::null_mut(),
        Ok(Err(error)) => error_string(error.to_string()),
        Err(_) => error_string("Switchyard binding panicked".to_string()),
    }
}

/// Delivers a buffered host reply to its pending call.
/// An `abort` reply fails the run, even when the algorithm recovers from `error` replies.
/// # Safety
/// The run must remain live and JSON must be NUL-terminated. May overlap an async read.
/// Do not call from a completion callback or Tokio task.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_run_respond(
    run: *const SyRun,
    call_id: u64,
    reply_json: *const c_char,
) -> *mut c_char {
    unsafe { sy_run_respond_with_status(run, call_id, reply_json, std::ptr::null_mut()) }
}

/// Delivers a host reply and optionally writes its machine-readable status.
/// Returns the same owned error string as `sy_run_respond`, or NULL on acceptance.
/// # Safety
/// The run and JSON follow `sy_run_respond`'s rules. A non-null `out_status` must be
/// writable for one `u32` and must not alias the run or JSON input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_run_respond_with_status(
    run: *const SyRun,
    call_id: u64,
    reply_json: *const c_char,
    out_status: *mut u32,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(
        || -> std::result::Result<(), RespondError> {
            let run = unsafe { run.as_ref() }.ok_or_else(|| {
                RespondError::new(SyRespondStatus::InvalidArgument, "missing run")
            })?;
            let reply: CallReply = unsafe { parse_json_input(reply_json) }.map_err(|error| {
                let status = if reply_json.is_null() {
                    SyRespondStatus::InvalidArgument
                } else {
                    SyRespondStatus::InvalidReply
                };
                RespondError::new(status, error)
            })?;
            let mut lifecycle = run.state.lifecycle.lock();
            lifecycle.status.require_active().map_err(|error| {
                let status = match lifecycle.status {
                    RunStatus::Active => SyRespondStatus::Ok,
                    RunStatus::Completed => SyRespondStatus::RunCompleted,
                    RunStatus::Cancelled => SyRespondStatus::RunCancelled,
                    RunStatus::Failed => SyRespondStatus::RunFailed,
                };
                RespondError::new(status, error)
            })?;
            let call = lifecycle.pending.remove(&call_id).ok_or_else(|| {
                RespondError::new(SyRespondStatus::UnknownCallId, "unknown call ID")
            })?;
            let is_abort = matches!(reply, CallReply::Abort { .. });
            let result = match call {
                Call::Model(call) => {
                    let response = match reply {
                        CallReply::Error { error } => Ok(Err(LibsyError::external(
                            "host model call",
                            std::io::Error::other(error),
                        ))),
                        CallReply::Abort { abort } => Ok(Err(LibsyError::external(
                            "host routing",
                            std::io::Error::other(abort),
                        ))),
                        CallReply::Response {
                            response,
                            served_model,
                        } => serde_json::from_value(response).map(|response| {
                            Ok(Response {
                                llm_response: LlmResponse::Agg(response),
                                metadata: served_model.map(|model| Metadata {
                                    served_model: Some(model),
                                    ..Default::default()
                                }),
                                upstream_headers: Default::default(),
                            })
                        }),
                    };
                    let response = match response {
                        Ok(response) => response,
                        Err(error) => {
                            lifecycle.pending.insert(call_id, Call::Model(call));
                            return Err(RespondError::new(SyRespondStatus::InvalidReply, error));
                        }
                    };
                    match response {
                        Err(error) if is_abort => call.fail(error),
                        response => run
                            .engine
                            .runtime
                            .block_on(call.respond(std::future::ready(response))),
                    }
                }
                Call::Decision(call) => {
                    let response = match reply {
                        CallReply::Error { error } => Ok(Err(LibsyError::external(
                            "host decision call",
                            std::io::Error::other(error),
                        ))),
                        CallReply::Abort { abort } => Ok(Err(LibsyError::external(
                            "host routing",
                            std::io::Error::other(abort),
                        ))),
                        CallReply::Response { response, .. } => {
                            serde_json::from_value(response).map(Ok)
                        }
                    };
                    let response = match response {
                        Ok(response) => response,
                        Err(error) => {
                            lifecycle.pending.insert(call_id, Call::Decision(call));
                            return Err(RespondError::new(SyRespondStatus::InvalidReply, error));
                        }
                    };
                    match response {
                        Err(error) if is_abort => call.fail(error),
                        response => run
                            .engine
                            .runtime
                            .block_on(call.respond(std::future::ready(response))),
                    }
                }
            };
            if result.is_err() {
                lifecycle.status = RunStatus::Failed;
                lifecycle.pending.clear();
            }
            drop(lifecycle);
            if result.is_err() {
                run.state.stop(RunStatus::Failed);
            }
            result.map_err(|error| RespondError::new(SyRespondStatus::CallFailed, error))
        },
    ));
    let (status, error) = match result {
        Ok(Ok(())) => (SyRespondStatus::Ok, std::ptr::null_mut()),
        Ok(Err(error)) => (error.status, error_string(error.message)),
        Err(_) => (
            SyRespondStatus::Panicked,
            error_string("Switchyard binding panicked".to_owned()),
        ),
    };
    if !out_status.is_null() {
        unsafe { out_status.write(status as u32) };
    }
    error
}

/// Signals cancellation without waiting for callbacks.
/// # Safety
/// The run must remain live for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_run_cancel(run: *const SyRun) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(run) = unsafe { run.as_ref() } {
            run.state.stop(RunStatus::Cancelled);
        }
    }));
}

/// Cancels a run, waits for accepted callbacks to return, and frees it.
/// # Safety
/// Pass a handle from `sy_run_new` once, or NULL. Other calls using it must have returned.
/// Accepted callbacks may still be active; keep their state live until they return.
/// Do not call from a completion callback or Tokio task.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_run_free(run: *mut SyRun) {
    if !run.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(run) })));
    }
}

/// Frees the router handle; existing runs retain its engine.
/// # Safety
/// Pass a handle from `sy_router_new` once, with no concurrent calls using it, or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_router_free(router: *mut SyRouter) {
    if !router.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(router) })));
    }
}

/// Frees a stream once.
/// # Safety
/// Pass a stream from `sy_stream_new` once, with no other calls using it, or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_stream_free(stream: *mut SyStream) {
    if !stream.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(stream) })));
    }
}

/// Frees a library-owned error or JSON string.
/// # Safety
/// Pass a returned string once, with no remaining readers, or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sy_string_free(string: *mut c_char) {
    if !string.is_null() {
        drop(unsafe { CString::from_raw(string) });
    }
}

#[cfg(test)]
mod tests;
