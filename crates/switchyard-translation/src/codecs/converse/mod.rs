// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Translation for the Amazon Bedrock Runtime Converse operation (2023-09-30).

mod buffered;
pub(crate) mod eventstream;

pub(super) use buffered::inline_image_part;
pub use buffered::{
    AmazonConverseCodec, decode_request, decode_response, encode_request, encode_response,
};

pub(crate) const CONVERSE_NATIVE_FIELDS_KEY: &str = "switchyard_converse_fields";

// Temperature range: 0.0..=1.0.
// https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InferenceConfiguration.html#bedrock-Type-runtime_InferenceConfiguration-temperature
pub(crate) const MAX_TEMPERATURE: f64 = 1.0;
