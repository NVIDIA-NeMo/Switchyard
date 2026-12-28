// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef SWITCHYARD_H
#define SWITCHYARD_H

#include <stdint.h>

// Compatibility generation for C signatures and JSON payloads.
#define SY_ABI_VERSION 1
uint32_t sy_abi_version(void);

typedef struct SyRouter SyRouter;
typedef struct SyRun SyRun;
typedef struct SyStream SyStream;
typedef void (*SyNextCallback)(uintptr_t user_data, char *error, char *step_json);

#if defined(__wasm32__)
uint8_t *sy_alloc(uint32_t len);
void sy_free(uint8_t *ptr, uint32_t len);
// Writes the next step to *out_json, or NULL when the runtime is idle.
// Retry idle reads to advance timers and work waiting on other runs.
char *sy_run_next(const SyRun *run, char **out_json);
#endif

// Fallible calls return NULL on success or an owned error string.
// JSON inputs are borrowed for the call and must be NUL-terminated.
// Free all output strings, including callback strings, with sy_string_free.
char *sy_router_new(const char *config_json, SyRouter **out);
// Owned JSON target-to-{client,id} map; only configured routers support discovery.
char *sy_router_target_models(const SyRouter *router, char **out_json);
char *sy_run_new(const SyRouter *router, const char *input_json, SyRun **out);

#if !defined(__wasm32__)
// One pending read per run; other runs execute independently. Replies and cancellation may overlap.
// NULL accepts one read (one callback, even if cancelled); errors reject it (no callback).
// Callbacks may overlap or run before return. Keep callback state alive until they return.
// Callbacks must return promptly, not unwind, and not call sy_run_respond or free handles.
char *sy_run_next_async(const SyRun *run, SyNextCallback callback, uintptr_t user_data);
#endif
// reply_json is {"response": ...}, {"error": "..."} for the algorithm's error policy,
// or {"abort": "..."} to fail the run.
char *sy_run_respond(const SyRun *run, uint64_t call_id, const char *reply_json);

typedef uint32_t SyRespondStatus;
enum {
    SY_RESPOND_OK = 0,
    SY_RESPOND_INVALID_ARGUMENT = 1,
    SY_RESPOND_INVALID_REPLY = 2,
    SY_RESPOND_UNKNOWN_CALL_ID = 3,
    SY_RESPOND_RUN_COMPLETED = 4,
    SY_RESPOND_RUN_CANCELLED = 5,
    SY_RESPOND_RUN_FAILED = 6,
    SY_RESPOND_CALL_FAILED = 7,
    SY_RESPOND_PANICKED = 8
};
// Same reply, error ownership, and concurrency rules as sy_run_respond.
// out_status may be NULL; otherwise it must be writable and not alias the inputs.
// OK means accepted, not necessarily a successful routing outcome. Handle unknown future codes.
char *sy_run_respond_with_status(const SyRun *run, uint64_t call_id,
                               const char *reply_json, SyRespondStatus *out_status);

char *sy_decode_request(const char *input_json, char **out_json);
char *sy_encode_request(const char *input_json, char **out_json);
char *sy_decode_response(const char *input_json, char **out_json);
char *sy_encode_response(const char *input_json, char **out_json);
// Streamed response translation. Calls on one stream must not overlap.
// Translate and finish write a JSON array of target events. saw_done is 1 when the host
// read the SSE [DONE] marker, else 0; other values fail. Finish fails when the source
// ended before its final event (or a [DONE] marker its format accepts as final) and sent
// no error event.
char *sy_stream_new(const char *input_json, SyStream **out);
char *sy_stream_translate(SyStream *stream, const char *event_json, char **out_json);
char *sy_stream_finish(SyStream *stream, uint32_t saw_done, char **out_json);
void sy_stream_free(SyStream *stream);

// Signals cancellation without waiting for callbacks.
void sy_run_cancel(const SyRun *run);
// Free a run once, after other calls using it return; accepted callbacks may still be active.
// Cancels and waits for those callbacks. Do not call from a callback or Tokio task.
void sy_run_free(SyRun *run);
// Free a router once, with no calls using it. Existing runs retain their engine.
void sy_router_free(SyRouter *router);
void sy_string_free(char *string);

#endif
