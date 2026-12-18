// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded image preparation and Dynamo video frame decoding.

use std::io::Cursor;

use dynamo_multimodal::image::{
    decode::{DecodeLimits, decode_rgb_exif_transposed},
    resize::{Filter, Resample, resize_lanczos_rgb},
};
use dynamo_multimodal::{
    MmError,
    frames::encode_jpeg_frames,
    video_decode::{FrameResize, VideoDecodeLimits, decode_frames, probe},
};
use image::{
    DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage, metadata::Orientation,
};
use tokio::sync::OwnedSemaphorePermit;

use super::{MediaError, Result};

const MAX_DIMENSION: u32 = 16_384;
const MAX_ALLOC: u64 = 128 * 1024 * 1024;

type EncodedFrames = Vec<(f64, Vec<u8>)>;

pub(crate) async fn resize(
    bytes: Vec<u8>,
    edge: u32,
    permit: OwnedSemaphorePermit,
) -> Result<(&'static str, Vec<u8>)> {
    run_blocking(permit, move || {
        // ImageReader limits adapted from Dynamo (Apache-2.0):
        // https://github.com/ai-dynamo/dynamo/blob/c3deae7507717409d4d1ff0d6f7e575180bd03d7/lib/llm/src/preprocessor/media/decoders/image/backends/image_reader.rs
        let mut reader = ImageReader::new(Cursor::new(&bytes))
            .with_guessed_format()
            .map_err(image::ImageError::IoError)?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_DIMENSION);
        limits.max_image_height = Some(MAX_DIMENSION);
        limits.max_alloc = Some(MAX_ALLOC);
        reader.limits(limits);
        let format = reader
            .format()
            .ok_or(MediaError::Invalid("unsupported image format"))?;
        let mut decoder = reader.into_decoder()?;
        if decoder.total_bytes() > MAX_ALLOC {
            return Err(MediaError::Invalid("image exceeds decode allocation limit"));
        }
        let orientation = decoder.orientation()?;
        let (width, height) = decoder.dimensions();
        if width <= edge && height <= edge && orientation == Orientation::NoTransforms {
            drop(decoder);
            return Ok((format.to_mime_type(), bytes));
        }
        let decoded = if format == ImageFormat::Jpeg {
            drop(decoder);
            let (rgb, height, width) = decode_rgb_exif_transposed(
                &bytes,
                &DecodeLimits {
                    max_width: Some(MAX_DIMENSION as usize),
                    max_height: Some(MAX_DIMENSION as usize),
                    max_pixels: Some(MAX_ALLOC as usize / 3),
                },
            )
            .map_err(|_| MediaError::Invalid("image decoding failed"))?;
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(width as u32, height as u32, rgb)
                    .ok_or(MediaError::Invalid("invalid decoded image dimensions"))?,
            )
        } else {
            // Retain transparency and higher bit depths supported by the image crate.
            let mut decoded = DynamicImage::from_decoder(decoder)?;
            decoded.apply_orientation(orientation);
            decoded
        };
        let resized = if decoded.width() > edge || decoded.height() > edge {
            if decoded.color().has_alpha() {
                // Dynamo's RGB resampler cannot preserve transparency.
                decoded.resize(edge, edge, image::imageops::FilterType::Triangle)
            } else {
                let rgb = decoded.into_rgb8();
                let (width, height) = rgb.dimensions();
                let scale = f64::from(edge) / f64::from(width.max(height));
                let out_width = (f64::from(width) * scale).round().max(1.0) as u32;
                let out_height = (f64::from(height) * scale).round().max(1.0) as u32;
                let pixels = resize_lanczos_rgb(
                    rgb.as_raw(),
                    height as usize,
                    width as usize,
                    out_height as usize,
                    out_width as usize,
                );
                DynamicImage::ImageRgb8(
                    RgbImage::from_raw(out_width, out_height, pixels)
                        .ok_or(MediaError::Invalid("invalid resized image dimensions"))?,
                )
            }
        } else {
            decoded
        };
        let mut output = Cursor::new(Vec::new());
        let mime = if resized.color().has_alpha() {
            resized.write_to(&mut output, ImageFormat::Png)?;
            "image/png"
        } else {
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut output, 85)
                .encode_image(&resized.into_rgb8())?;
            "image/jpeg"
        };
        Ok((mime, output.into_inner()))
    })
    .await
}

pub(crate) async fn frames(
    bytes: Vec<u8>,
    count: usize,
    edge: u32,
    permit: OwnedSemaphorePermit,
    remaining_bytes: usize,
) -> Result<EncodedFrames> {
    run_blocking(permit, move || {
        decode_video_frames(&bytes, count, edge, remaining_bytes)
    })
    .await
}

async fn run_blocking<T: Send + 'static>(
    permit: OwnedSemaphorePermit,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(move || {
        // Keep the permit in the worker even if the caller cancels its wait.
        let _permit = permit;
        work()
    })
    .await
    .map_err(|_| MediaError::Invalid("media worker failed"))?
}

fn decode_video_frames(
    bytes: &[u8],
    count: usize,
    edge: u32,
    mut remaining_bytes: usize,
) -> Result<EncodedFrames> {
    let mut limits = VideoDecodeLimits::default();
    limits.max_width = MAX_DIMENSION;
    limits.max_height = MAX_DIMENSION;
    limits.max_output_bytes = MAX_ALLOC as usize;
    let decoded = match probe(bytes).and_then(|info| {
        // Dynamo's output limit applies after resizing; bound its full-size RGB scratch too.
        if u64::from(info.width) * u64::from(info.height) > MAX_ALLOC / 3 {
            return Err(MmError::limit_exceeded(
                "video frame exceeds decode allocation limit",
            ));
        }
        let indices = sample_indices(info.frame_count, count);
        let scale = (f64::from(edge) / f64::from(info.width.max(info.height))).min(1.0);
        let fit = FrameResize {
            width: (f64::from(info.width) * scale).round().max(1.0) as u32,
            height: (f64::from(info.height) * scale).round().max(1.0) as u32,
            filter: Resample::Pil(Filter::Lanczos),
        };
        decode_frames(bytes, &indices, Some(&fit), &limits)
    }) {
        Ok(frames) => frames,
        Err(MmError::Unsupported { .. }) => {
            return Err(MediaError::Invalid(
                "video codec, format, or decoder is unsupported",
            ));
        }
        Err(MmError::LimitExceeded { .. }) => {
            return Err(MediaError::Invalid("video exceeds decode allocation limit"));
        }
        Err(_) => return Err(MediaError::Invalid("video decoding failed")),
    };
    let frames = encode_jpeg_frames(&decoded, 85)
        .map_err(|_| MediaError::Invalid("video frame encoding failed"))?;
    frames
        .into_iter()
        .map(|frame| {
            remaining_bytes =
                remaining_bytes
                    .checked_sub(frame.bytes.len())
                    .ok_or(MediaError::Invalid(
                        "prepared media exceeds max_output_bytes",
                    ))?;
            Ok((frame.timestamp_secs, frame.bytes))
        })
        .collect::<Result<Vec<_>>>()
}

fn sample_indices(total: u64, count: usize) -> Vec<u64> {
    let count = (count as u64).min(total);
    (0..count)
        .map(|i| {
            ((total - 1) as f64 * i as f64 / count.saturating_sub(1).max(1) as f64)
                .round_ties_even() as u64
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio::sync::Semaphore;

    use super::*;

    #[test]
    fn uniform_samples_preserve_endpoints_and_clamp_to_available_frames() {
        assert_eq!(sample_indices(10, 1), [0]);
        assert_eq!(sample_indices(10, 3), [0, 4, 9]);
        assert_eq!(sample_indices(2, 4), [0, 1]);
    }

    #[tokio::test]
    async fn rgb_resize_keeps_thin_images_nonempty_and_does_not_upscale() {
        let slots = Arc::new(Semaphore::new(1));
        for (format, width, height, expected) in [ImageFormat::Png, ImageFormat::Jpeg]
            .into_iter()
            .flat_map(|format| {
                [(80, 1, (20, 1)), (1, 80, (1, 20)), (8, 4, (8, 4))]
                    .into_iter()
                    .map(move |(w, h, expected)| (format, w, h, expected))
            })
        {
            let image = RgbImage::from_pixel(width, height, image::Rgb([210, 40, 20]));
            let mut input = Cursor::new(Vec::new());
            image.write_to(&mut input, format).unwrap();
            let original = input.into_inner();
            let (_, output) = resize(
                original.clone(),
                20,
                slots.clone().acquire_owned().await.unwrap(),
            )
            .await
            .unwrap();
            let resized = image::load_from_memory(&output).unwrap();
            assert_eq!((resized.width(), resized.height()), expected);
            let pixel = resized.to_rgb8().get_pixel(0, 0).0;
            assert!(pixel[0] > 190 && pixel[1] < 60 && pixel[2] < 40);
            if width <= 20 && height <= 20 {
                assert_eq!(output, original);
            }
        }
    }

    #[tokio::test]
    async fn image_resize_applies_exif() {
        let slots = Arc::new(Semaphore::new(1));
        let image = image::RgbImage::from_pixel(80, 40, image::Rgb([255, 0, 0]));
        let mut jpeg = Cursor::new(Vec::new());
        image.write_to(&mut jpeg, ImageFormat::Jpeg).unwrap();
        let mut jpeg = jpeg.into_inner();
        // EXIF orientation 6: rotate 90 degrees clockwise.
        jpeg.splice(
            2..2,
            [
                0xff, 0xe1, 0, 34, b'E', b'x', b'i', b'f', 0, 0, b'I', b'I', 42, 0, 8, 0, 0, 0, 1,
                0, 0x12, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
            ],
        );
        let (_, bytes) = resize(jpeg, 40, slots.acquire_owned().await.unwrap())
            .await
            .unwrap();
        let rotated = image::load_from_memory(&bytes).unwrap();
        assert_eq!((rotated.width(), rotated.height()), (20, 40));
    }

    #[test]
    fn malformed_videos_are_rejected() {
        for bytes in [
            b"not a video".as_slice(),
            b"\0\0\0\x18ftypisom\0\0\0\0isom".as_slice(),
        ] {
            let result = decode_video_frames(bytes, 1, 32, 1024);
            assert!(
                matches!(&result, Err(MediaError::Invalid("video decoding failed"))),
                "{result:?}"
            );
        }
    }
}
