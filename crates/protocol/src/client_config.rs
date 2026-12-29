// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-independent target settings shared by configuration and HTTP clients.

use serde::{Deserialize, Serialize};

/// Controls which Responses reasoning items are replayed to an upstream.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesReasoningPolicy {
    /// Choose from the target on each request.
    ///
    /// OpenAI-hosted targets use [`Self::PreserveEncrypted`]. Every other target uses
    /// [`Self::PreservePlaintext`].
    #[default]
    Auto,
    /// Keep encrypted reasoning and stored IDs. Remove plaintext reasoning.
    ///
    /// OpenAI rejects plaintext reasoning `content` and unresolvable stored IDs.
    PreserveEncrypted,
    /// Keep plaintext reasoning. Remove opaque encrypted payloads.
    ///
    /// Switchyard cannot tell which provider issued an encrypted payload, so it
    /// removes the payload and keeps any `summary` or `content` beside it.
    PreservePlaintext,
    /// Drop all reasoning items while preserving messages and tool-call history.
    ///
    /// Use this for local Responses-compatible servers that cannot consume
    /// another provider's reasoning representation.
    Drop,
}

/// The OpenAI Chat field a target expects assistant reasoning under.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningFormat {
    /// The `reasoning` field.
    OpenAi,
    /// The `reasoning_content` field.
    Deepseek,
}

/// Representation expected by the target endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoMode {
    /// Leave the encoded video block unchanged.
    #[default]
    Passthrough,
    /// Replace video with timestamped JPEG frames.
    Frames,
    /// Emit a Chat Completions `video_url` block.
    VideoUrl,
    /// Emit a Gemini-on-Hub Chat `file` block with a video MIME type.
    File,
    /// Replace videos with a text marker, without downloading them.
    Omit,
}

/// Optional per-target media settings. All limits apply independently to each call.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MediaConfig {
    /// Downscale still images to fit this edge, preserving aspect ratio. Never upscale.
    pub image_max_edge: Option<u32>,
    /// Maximum images and extracted frames per call; excess input is rejected.
    /// Unset is unlimited; zero omits images and extracted frames.
    pub max_images: Option<usize>,
    /// Target video representation.
    pub video: VideoMode,
    /// Maximum uniform samples per video, including clip endpoints; one sample uses the first frame.
    pub video_max_frames: usize,
    /// Maximum edge for extracted video frames. Never upscale.
    pub frame_max_edge: u32,
    /// Maximum downloaded or decoded inline bytes per locally processed media source.
    pub max_input_bytes: usize,
    /// Maximum combined bytes of locally prepared images before base64 encoding.
    pub max_output_bytes: usize,
    /// Maximum wait for preparation, including downloads and decoder queueing.
    /// An active decode retains its worker slot until it finishes, even after timeout.
    pub timeout_ms: u64,
}

impl Default for MediaConfig {
    fn default() -> Self {
        Self {
            image_max_edge: None,
            max_images: None,
            video: VideoMode::Passthrough,
            video_max_frames: 4,
            frame_max_edge: 640,
            max_input_bytes: 32 * 1024 * 1024,
            max_output_bytes: 32 * 1024 * 1024,
            timeout_ms: 30_000,
        }
    }
}
