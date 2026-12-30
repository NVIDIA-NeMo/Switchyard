# Media settings

Configure `[targets.<name>.media]` to prepare images and videos for an endpoint.
Each judge, answer, and fallback call is prepared separately from the original
request. Without a media table, media is sent unchanged.

Omit the media table for targets whose client format is `amazon_converse`.
With the table present, requests fail before reaching the provider, even if
they contain only text.

## Build with media processing

The `media` Cargo feature is off by default. Default builds do not include
Dynamo or image/video decoders. They still forward images and native video
through the translation layer. Configuring a target's `media` table without
this feature returns a startup error.

```bash
cargo build -p switchyard-server --locked --features media
```

Rust applications enable `features = ["media"]` on `switchyard-llm-client`
or `switchyard-runner`. For Python, build from source with
`maturin build --features media`. For Docker, use
`docker build --build-arg MEDIA=true -t switchyard-media .`.
The default Docker build omits the extra media packages.

## Configure judge and answer inputs

This example gives the judge one small video frame and the answer up to eight.
The judge also gets still images shrunk to fit 384 pixels. It rejects requests
with more than one image or video, so pick the input before routing.

```toml
[targets.judge.media]
image_max_edge = 384
max_images = 1
video = "frames"
video_max_frames = 1
frame_max_edge = 384

[targets.answer.media]
video = "frames"
video_max_frames = 8
frame_max_edge = 768
```

For a text-only target that supports media preparation, set `max_images = 0`
and `video = "omit"`. The route setting `judge_max_images` limits only images;
use these target settings for video.

| Setting | Default | Behavior |
|---|---|---|
| `image_max_edge` | unset | Shrink still images so neither side is longer than this many pixels (1–4096). Keeps the aspect ratio and never enlarges. |
| `max_images` | unset | Maximum images and video frames per call (0–128). Unset allows any number. `0` replaces them with text. More than a positive limit fails with HTTP 400. |
| `video` | `passthrough` | How to send video. See [Video modes](#video-modes). |
| `video_max_frames` | 4 | Maximum frames taken from each video (1–64). |
| `frame_max_edge` | 640 | Shrink frames so neither side is longer than this many pixels (1–4096). Keeps the aspect ratio and never enlarges. |
| `max_input_bytes` | 33554432 | Maximum bytes for each source that is downloaded or decoded from base64 (1 byte–256 MiB). |
| `max_output_bytes` | 33554432 | Maximum total bytes of prepared images per call, before base64 (1 byte–256 MiB). |
| `timeout_ms` | 30000 | Maximum time to prepare media, including downloads and waiting for a decoder (1–300000 ms). |

`max_images` counts images in every message, including tool results. In `frames`
mode, it counts `video_max_frames` for each video before downloading it, even if
the clip has fewer frames. It never picks or reorders images. On a judge
target, a rejected request counts as a judge failure, so `fail_open` routes it
without a verdict.

## Video modes

| Mode | Outgoing content |
|---|---|
| `passthrough` | The video block from translation, unchanged. |
| `frames` | JPEG frames with timestamps in place of each video. |
| `video_url` | A Chat Completions `video_url` block. Needs an `openai_chat` target. |
| `file` | The video `file` block used by Gemini on Inference Hub. Needs an `openai_chat` target. |
| `omit` | A text marker in place of each video. Nothing is downloaded. |

`passthrough`, `video_url`, and `file` send the video URL or data as is. They do
not download or convert it, and they do not count toward `max_images`. The
endpoint must accept that block. Responses `input_video` and Anthropic `video`
blocks are internal formats that endpoints may not accept. For endpoints that
accept only images, use `frames`.

`frames` takes evenly spaced frames, including the first and last. With one
frame, it takes the first. A short clip gives at most the frames it has. Brief
events between frames can be missed.

## Sources and limits

- For resizing and frame extraction, sources must be public HTTP(S) URLs or
  base64 data URIs. Local paths, provider file IDs, and private addresses are
  rejected, including private addresses reached through DNS or a redirect.
  Downloads do not send your API keys or use proxy settings from the environment.
  Native forwarding does not fetch media or apply these fetch checks.
- Still images can be PNG, JPEG, or WebP. Resizing turns photos upright using
  their EXIF data, keeps transparency, and keeps fields such as `detail`.
- Each call can process up to 64 sources. Two shared worker slots per client
  limit loading and decoding together. After a timeout, a decode that already
  started keeps its slot until it finishes and can delay later requests.
- The server limits each JSON body to 32 MiB by default, including base64 data.
  Raise it with `--max-request-body-bytes`; see the
  [CLI reference](../../docs/cli_reference.md).

## Requirements

Video decoding needs 64-bit Linux. H.264, HEVC, VP9, and AV1 decode on an NVIDIA
GPU when the GPU and driver support them. VP8 and VP9 can also decode on the CPU
with libvpx, which the media-enabled server image includes. Other formats, or a missing
decoder, return an error. Building from source needs CMake and a C/C++ compiler.
