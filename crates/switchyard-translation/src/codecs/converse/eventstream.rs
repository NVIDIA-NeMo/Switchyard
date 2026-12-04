// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binary framing for Amazon EventStream messages.

use std::collections::VecDeque;

use async_stream::try_stream;
use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder, write_message_to};
use aws_smithy_types::event_stream;
use futures::{Stream, StreamExt};
use switchyard_protocol::LlmClientError;

/// Reads complete messages from arbitrarily chunked response bytes.
#[expect(
    dead_code,
    reason = "Converse stream decoding is not yet wired into the engine"
)]
pub(crate) fn decode_frames(
    chunks: impl Stream<Item = Result<Vec<u8>, LlmClientError>> + Send,
) -> impl Stream<Item = Result<event_stream::Message, LlmClientError>> + Send {
    try_stream! {
        futures::pin_mut!(chunks);
        let mut decoder = MessageFrameDecoder::new();
        let mut buffer = VecDeque::new();
        // The decoder can consume the prelude and leave the buffer empty mid-frame.
        let mut incomplete = false;
        while let Some(chunk) = chunks.next().await {
            buffer.extend(chunk?);
            while !buffer.is_empty() {
                match decoder.decode_frame(&mut buffer)
                    .map_err(|err| LlmClientError::ResponseTranslation(err.to_string()))?
                {
                    DecodedFrame::Complete(message) => {
                        incomplete = false;
                        yield message;
                    }
                    DecodedFrame::Incomplete => {
                        incomplete = true;
                        break;
                    }
                }
            }
        }
        if incomplete {
            Err(LlmClientError::ResponseTranslation("truncated AWS EventStream frame".into()))?;
        }
    }
}

/// Encodes a message with its typed headers, payload, and checksums.
#[expect(
    dead_code,
    reason = "Converse stream encoding is not yet wired into the engine"
)]
pub(crate) fn encode_frame(message: &event_stream::Message) -> Result<Vec<u8>, LlmClientError> {
    let mut bytes = Vec::new();
    write_message_to(message, &mut bytes)
        .map_err(|err| LlmClientError::ResponseTranslation(err.to_string()))?;
    Ok(bytes)
}
