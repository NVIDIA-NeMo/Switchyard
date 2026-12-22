# LLM Requests

This reference covers request fields and the built-in provider mappings. For the
integration flow and a construction example, read **[LLM-Related Protocols](../../protocols/llm.md)**.
For the reply, continue to **[Responses and Streams](llm_responses.md)**.

## Request envelope

An algorithm receives <a href="../../../rust/switchyard_protocol/envelope/struct.Request.html"><code>Request</code></a>. Its `llm_request` contains the conversation;
the remaining envelope data belongs to the application.

| Field and type | Meaning |
|---|---|
| <a href="../../../rust/switchyard_protocol/envelope/struct.Request.html#structfield.llm_request"><code>Request.llm_request: LlmRequest</code></a> | The conversation and settings used by the algorithm and model client. |
| <a href="../../../rust/switchyard_protocol/envelope/struct.Request.html#structfield.metadata"><code>Request.metadata: Option&lt;Metadata&gt;</code></a> | Optional session, correlation, and routing metadata. |
| <a href="../../../rust/switchyard_protocol/envelope/struct.Request.html#structfield.raw_request"><code>Request.raw_request: Option&lt;Value&gt;</code></a> | An optional original body retained by the host. Translation codecs do not read this field. |

Codec replay uses <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.preservation"><code>LlmRequest.preservation</code></a>, separately from the envelope's raw
body. See **[preservation and edits](translation.md#preservation-and-edits)**
before changing a decoded request.

## Conversation fields

These mappings describe the built-in codecs. Supported features also depend on
the destination model. Select a Rust field or type for its full crate definition.

| Protocol field and type | Meaning | Anthropic Messages | OpenAI Responses | Chat Completions | Amazon Bedrock Converse |
|---|---|---|---|---|---|
| <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.model"><code>LlmRequest.model: Option&lt;String&gt;</code></a> | Addressed model; the host can replace it with the selected target. | `model` | `model` | `model` | `modelId` in the request URL |
| <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.instructions"><code>LlmRequest.instructions: Vec&lt;InstructionBlock&gt;</code></a> | Top-level system and developer instructions. | Top-level `system`; no distinct developer authority | `instructions` | Leading system/developer messages in `messages` | `system[]` |
| <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.messages"><code>LlmRequest.messages: Vec&lt;Message&gt;</code></a> | Ordered turns, each with a role and content blocks. | `messages[]`; inline system/developer messages are added to top-level `system` on encode | Messages, including system/developer messages, and tool items in `input` | `messages[]`, including later system/developer messages | `messages[]` |
| <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.tools"><code>LlmRequest.tools: Vec&lt;Tool&gt;</code></a> | Available functions, MCP toolsets, or retained provider definitions. | `tools[]` | `tools[]` | `tools[]`; function definitions are nested in `function` | `toolConfig.tools[]` |
| <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.tool_choice"><code>LlmRequest.tool_choice: Option&lt;ToolChoice&gt;</code></a> | Let the model choose, require a call, forbid calls, or select a named tool. | `auto`, `any`, `none`, or `tool` | `auto`, `required`, `none`, or `function` | `auto`, `required`, `none`, or `function` | `toolConfig.toolChoice` (`auto`, `any`, or `tool`) |
| <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.stream"><code>LlmRequest.stream: bool</code></a> | Request incremental output. | `stream` | `stream` | `stream` | Selected by the HTTP operation |
| <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.extensions"><code>LlmRequest.extensions: ProviderExtensions</code></a> | Provider fields without a first-class neutral field. | Source fields retained by the codec | Source fields retained by the codec | Source fields retained by the codec | Source fields retained by the codec |
| <a href="../../../rust/switchyard_protocol/llm/struct.LlmRequest.html#structfield.preservation"><code>LlmRequest.preservation: PreservationMetadata</code></a> | Original JSON used for same-format replay. | Original parsed body | Original parsed body | Original parsed body | Original parsed body |

### Messages and tool content

<a href="../../../rust/switchyard_protocol/llm/struct.Message.html#structfield.role"><code>Message.role</code></a> is a <a href="../../../rust/switchyard_protocol/llm/enum.Role.html"><code>Role</code></a>; <a href="../../../rust/switchyard_protocol/llm/struct.Message.html#structfield.content"><code>Message.content</code></a> is an ordered <a href="../../../rust/switchyard_protocol/llm/enum.ContentBlock.html"><code>Vec&lt;ContentBlock&gt;</code></a>.
The content variants cover text, reasoning, media, tools, MCP activity, refusals,
and unknown provider blocks. An unknown block retains its source format and raw
JSON. Its retention does not make it usable in a different API.

`ImageSource::Url` and `ImageSource::Base64` retain provider-specific fields
in `extensions`. Decoders reject Base64 images that lack a MIME type or Converse
`format`. For S3 URLs, the Converse encoder infers the image format from the file
extension when `media_type` is absent.

| Protocol field and type | Meaning | Anthropic Messages | OpenAI Responses | Chat Completions | Amazon Bedrock Converse |
|---|---|---|---|---|---|
| <a href="../../../rust/switchyard_protocol/llm/struct.ToolDefinition.html#structfield.parameters"><code>ToolDefinition.parameters: Value</code></a> | JSON Schema for function arguments. | `input_schema` | Function `parameters` | `tools[].function.parameters` | `toolSpec.inputSchema.json` |
| <a href="../../../rust/switchyard_protocol/llm/struct.ToolCall.html#structfield.id"><code>ToolCall.id: String</code></a> | Identifier that pairs a call with its result. | `tool_use.id` | `function_call.call_id` | `tool_calls[].id` | `toolUse.toolUseId` |
| <a href="../../../rust/switchyard_protocol/llm/struct.ToolCall.html#structfield.name"><code>ToolCall.name: String</code></a> | Function name. | `tool_use.name` | `function_call.name` | `tool_calls[].function.name` | `toolUse.name` |
| <a href="../../../rust/switchyard_protocol/llm/struct.ToolCall.html#structfield.arguments"><code>ToolCall.arguments: Value</code></a> | Parsed argument value. | JSON-valued `input` | `arguments`, commonly a JSON-encoded string | `function.arguments`, commonly a JSON-encoded string | `toolUse.input` |
| <a href="../../../rust/switchyard_protocol/llm/struct.ToolResult.html#structfield.tool_call_id"><code>ToolResult.tool_call_id: String</code></a> | Identifier of the call being answered. | `tool_result.tool_use_id` | `function_call_output.call_id` | Tool message `tool_call_id` | `toolResult.toolUseId` |
| <a href="../../../rust/switchyard_protocol/llm/struct.ToolResult.html#structfield.content"><code>ToolResult.content: Vec&lt;ContentBlock&gt;</code></a> | Ordered tool output. | `tool_result.content` | `function_call_output.output` | Tool message `content` | `toolResult.content[]` |
| <a href="../../../rust/switchyard_protocol/llm/struct.ToolResult.html#structfield.is_error"><code>ToolResult.is_error: Option&lt;bool&gt;</code></a> | Whether tool execution failed, if reported. | `tool_result.is_error` | No dedicated error flag | No standard error flag | `toolResult.status` |

Tool definitions describe available work. A <a href="../../../rust/switchyard_protocol/llm/struct.ToolCall.html"><code>ToolCall</code></a> records a model's request
to execute that work; it does not execute the tool. Keep call IDs and content
order intact when writing an adapter.

<a href="../../../rust/switchyard_protocol/llm/enum.Tool.html#variant.Provider"><code>Tool::Provider</code></a> retains an unsupported tool definition for its source format.
Built-in provider tools and reasoning signatures may have no valid counterpart
in another API. Consult the [translation limits](translation.md#conversion-limits)
instead of assuming a successful parse implies cross-provider support.

## Generation settings

The request groups these fields in <a href="../../../rust/switchyard_protocol/llm/struct.SamplingParams.html"><code>SamplingParams</code></a>, <a href="../../../rust/switchyard_protocol/llm/struct.OutputParams.html"><code>OutputParams</code></a>, and
<a href="../../../rust/switchyard_protocol/llm/struct.ReasoningParams.html"><code>ReasoningParams</code></a>. Optional values remain unspecified when absent; individual
providers apply their own defaults and accepted ranges.

| Protocol field and type | Meaning | Anthropic Messages | OpenAI Responses | Chat Completions | Amazon Bedrock Converse |
|---|---|---|---|---|---|
| <a href="../../../rust/switchyard_protocol/llm/struct.SamplingParams.html#structfield.temperature"><code>SamplingParams.temperature: Option&lt;f64&gt;</code></a> | Sampling temperature. | (omitted; refer to the note below) | `temperature` | `temperature` | `inferenceConfig.temperature` |
| <a href="../../../rust/switchyard_protocol/llm/struct.SamplingParams.html#structfield.top_p"><code>SamplingParams.top_p: Option&lt;f64&gt;</code></a> | Nucleus-sampling probability mass. | (omitted; refer to the note below) | `top_p` | `top_p` | `inferenceConfig.topP` |
| <a href="../../../rust/switchyard_protocol/llm/struct.SamplingParams.html#structfield.top_k"><code>SamplingParams.top_k: Option&lt;i64&gt;</code></a> | Maximum candidate-token count. | (omitted; refer to the note below) | No standard field | No standard field | No standard field |
| <a href="../../../rust/switchyard_protocol/llm/struct.OutputParams.html#structfield.max_output_tokens"><code>OutputParams.max_output_tokens: Option&lt;u64&gt;</code></a> | Output token budget. | `max_tokens` | `max_output_tokens` | `max_completion_tokens`, or legacy `max_tokens` | `inferenceConfig.maxTokens` |
| <a href="../../../rust/switchyard_protocol/llm/struct.OutputParams.html#structfield.stop_sequences"><code>OutputParams.stop_sequences: Option&lt;Vec&lt;String&gt;&gt;</code></a> | Text sequences that stop generation. | `stop_sequences` | Nonstandard `stop` (decode only) | `stop` | `inferenceConfig.stopSequences` |
| <a href="../../../rust/switchyard_protocol/llm/struct.OutputParams.html#structfield.response_format"><code>OutputParams.response_format: Option&lt;Value&gt;</code></a> | Requested structured-output shape. | `output_config.format` | `text.format` | `response_format` | `outputConfig.textFormat` |
| <a href="../../../rust/switchyard_protocol/llm/struct.OutputParams.html#structfield.is_schema_enforced"><code>OutputParams.is_schema_enforced: Option&lt;bool&gt;</code></a> | Override whether the provider must enforce the schema; absence retains native behavior. | Schema-backed output configuration | Schema strictness in `text.format` | Schema strictness in `response_format` | JSON schema is enforced |
| <a href="../../../rust/switchyard_protocol/llm/struct.ReasoningParams.html#structfield.effort"><code>ReasoningParams.effort: Option&lt;String&gt;</code></a> | Requested reasoning effort. | `output_config.effort` | `reasoning.effort` | `reasoning_effort` | `outputConfig.effort` |
| <a href="../../../rust/switchyard_protocol/llm/struct.ReasoningParams.html#structfield.raw"><code>ReasoningParams.raw: Option&lt;Value&gt;</code></a> | Provider-specific reasoning configuration. | `thinking` controls | `reasoning` object | No standard equivalent for the whole object | No standard field |

**Stop sequences.** Switchyard decodes the nonstandard `stop` field in Responses
requests for compatibility with [vLLM](https://docs.vllm.ai/en/v0.22.0/api/vllm/entrypoints/openai/responses/protocol/).
As with Chat Completions, it accepts a string or a list of strings.
When rebuilding requests, Switchyard omits `stop` for Responses, keeps the first
four sequences for Chat Completions, and keeps the first 2,500 for Converse.
Dropping any sequences triggers a warning or an error under the
[lossy-conversion policy](translation.md#policies).

**Anthropic sampling parameters:** Switchyard omits `temperature`, `top_p`, and `top_k` parameters
when rebuilding Anthropic requests. Exact preserved Anthropic requests retain these fields.
Under API version `2023-06-01`, models released after Claude Opus 4.6 accept only
`1.0` for `temperature` and values from `0.99` through `1.0` for `top_p`.
They reject every explicit `top_k`. For model restrictions, refer to the
[Anthropic parameter documentation](https://platform.claude.com/docs/en/api/messages/create?version=2023-06-01).
API version `2026-10-21` removes all three parameters. See [Anthropic's migration guide](https://platform.claude.com/docs/en/api/migration-2026-10-21#sampling-parameters-are-removed).

Switchyard scales OpenAI temperatures from the `0.0–2.0` range to Anthropic's
`0.0–1.0` range before comparing with the default. An OpenAI temperature of `2.0`
scales to Anthropic's default of `1.0` and is omitted without diagnostics or rejection.
Omitting a non-default value after scaling to Anthropic's range follows the
[lossy-conversion policy](translation.md#policies).

A `top_p` of exactly `1.0` allows the full probability mass in all three
formats, so Switchyard omits it silently. Omitting any other explicit `top_p`
or any explicit `top_k` (including `0`) is lossy. By default, Switchyard
reports each loss. With strict rejection, translation fails.

For older Anthropic models that support these settings under API version
`2023-06-01`, set the desired parameters in the target's TOML configuration.
For example, to set a fixed sampling temperature:

```toml
omit_body_fields = ["temperature"]
extra_body = { temperature = 0.5 }
```

After translation, Switchyard removes any existing `temperature` and sets it to
`0.5` in Anthropic's units, without further scaling. This also overrides temperature
in preserved requests. Refer to the [target configuration reference](../toml_schema.md#targetsname)
for these settings. To set a fixed `top_k` instead, use
`omit_body_fields = ["top_k"]` and `extra_body = { top_k = 40 }`. The same
pattern applies to `top_p`. Target overrides apply only after translation succeeds.

Preserved same-format bodies take precedence over edits to these settings,
including schema enforcement. See **[encoding an edited request](translation.md#preservation-and-edits)**.

## Provider contracts

For complete provider schemas, see [Anthropic Messages](https://platform.claude.com/docs/en/api/messages/create),
[OpenAI Responses](https://developers.openai.com/api/reference/resources/responses/methods/create),
[Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
and [Amazon Bedrock Converse](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html).
For response fields and event ownership, continue to **[Responses and Streams](llm_responses.md)**.
