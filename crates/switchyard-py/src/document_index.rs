// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use pyo3::prelude::*;
use switchyard_libsy::request_processors::document_reuse::{DocumentIndex, DocumentSpan};

type Match = (usize, String, String, usize, usize);

#[pyclass(name = "_DocumentIndex")]
pub(crate) struct PyDocumentIndex(DocumentIndex);

#[pymethods]
impl PyDocumentIndex {
    #[new]
    fn new() -> Self {
        Self(DocumentIndex::default())
    }

    fn matches(
        &mut self,
        text: &str,
        result: usize,
        fields: Vec<(String, String, isize, isize)>,
    ) -> Vec<Match> {
        if fields.is_empty() {
            return Vec::new();
        }
        // Python parsers report Unicode character offsets. Rust slices use UTF-8 bytes.
        let boundaries: Vec<_> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain([text.len()])
            .collect();
        let mut spans = Vec::with_capacity(fields.len());
        for (id, title, start, end) in fields {
            let (Some(&start), Some(&end)) =
                (boundaries.get(start as usize), boundaries.get(end as usize))
            else {
                return Vec::new();
            };
            spans.push(DocumentSpan {
                id,
                title,
                body: start..end,
            });
        }
        self.0
            .matches(text, result, &spans)
            .into_iter()
            .map(|(rank, s)| (rank, s.id, s.sha256, s.result, s.rank))
            .collect()
    }
}
