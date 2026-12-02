// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Blocking, decision-only execution with native deployment clients.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use switchyard_protocol::Category;
use switchyard_runner::{ClassifierMode, Route, Runner};

use crate::libsy_bindings::{PyRoutingOutcome, outcome_to_python, request_from_python};

#[pyclass(name = "Runner", module = "switchyard.runner", frozen)]
struct PyRunner {
    route: Route,
    #[pyo3(get)]
    model: String,
}

#[pymethods]
impl PyRunner {
    /// Load one task-classifier route. Multiple routes require an explicit public ID.
    #[staticmethod]
    #[pyo3(signature = (path, *, model=None))]
    fn load(py: Python<'_>, path: PathBuf, model: Option<String>) -> PyResult<Self> {
        py.detach(|| {
            let _guard = pyo3_async_runtimes::tokio::get_runtime().enter();
            // Parser diagnostics can include TOML source, including credentials.
            let runner = Runner::load(path).map_err(|_| {
                PyValueError::new_err(
                    "could not load routing TOML; check path, configuration and credentials",
                )
            })?;
            let model = match model {
                Some(model) => model,
                None => {
                    let ids: Vec<_> = runner.models().map(|m| m.id.to_string()).collect();
                    if ids.len() != 1 {
                        return Err(PyValueError::new_err(
                            "specify a route when the TOML contains multiple routes",
                        ));
                    }
                    ids[0].clone()
                }
            };
            let route = runner
                .route(&model)
                .ok_or_else(|| PyValueError::new_err("unknown route"))?;
            if route.algorithm_name() != "llm_task_classifier" {
                return Err(PyValueError::new_err(
                    "evaluation requires an LLM classifier route",
                ));
            }
            if route.caller_auth().is_some() {
                return Err(PyValueError::new_err(
                    "evaluation requires configured provider credentials",
                ));
            }
            Ok(Self {
                route: route.clone(),
                model,
            })
        })
    }

    /// Completion target keys exposed by the loaded route.
    #[getter]
    fn targets(&self) -> Vec<String> {
        self.route
            .models()
            .models_for(&Category::Any)
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// Classifier mode resolved from deployment TOML.
    #[getter]
    fn classifier_mode(&self) -> Option<&'static str> {
        self.route.classifier_mode().map(|mode| match mode {
            ClassifierMode::Capability => "capability",
            ClassifierMode::Escalation => "escalation",
            ClassifierMode::Custom => "custom",
            ClassifierMode::Direct => "direct",
        })
    }

    /// Make routing calls only; release the GIL while native execution runs.
    #[pyo3(signature = (request, *, headers=None, timeout=60.0))]
    fn decide(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
        headers: Option<HashMap<String, String>>,
        timeout: f64,
    ) -> PyResult<Py<PyRoutingOutcome>> {
        let timeout = Duration::try_from_secs_f64(timeout)
            .ok()
            .filter(|duration| !duration.is_zero())
            .ok_or_else(|| PyValueError::new_err("timeout must be finite and positive"))?;
        let request = request_from_python(request, headers)?;
        let outcome = py.detach(|| {
            pyo3_async_runtimes::tokio::get_runtime().block_on(async {
                tokio::time::timeout(timeout, self.route.decide(request))
                    .await
                    .map_err(|_| PyTimeoutError::new_err("routing timed out"))?
                    .map_err(|error| {
                        PyRuntimeError::new_err(format!(
                            "routing failed: {}",
                            error.execution_error_summary().kind.as_str()
                        ))
                    })
            })
        })?;
        outcome_to_python(py, outcome)
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let runner = PyModule::new(module.py(), "runner")?;
    runner.add_class::<PyRunner>()?;
    module.add_submodule(&runner)
}
