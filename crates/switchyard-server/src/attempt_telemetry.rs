// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exports terminal accounting records through the server's existing trace provider.

use std::time::{Duration, SystemTime};

use opentelemetry::trace::{Span as _, SpanKind, Status, TraceContextExt as _, Tracer as _};
use opentelemetry::{Context, KeyValue};
use switchyard_costs::CostSource;
use switchyard_protocol::{AttemptOutcome, CallPurpose};
use tracing_opentelemetry::OpenTelemetrySpanExt as _;

use crate::routing_log::ProviderAttemptRecord;

/// Retains the original request context when a stream finishes on another task.
pub(crate) struct AttemptTelemetry {
    tracer: opentelemetry_sdk::trace::Tracer,
    parent: Context,
}

impl AttemptTelemetry {
    /// Captures an enabled request trace before dispatching model calls.
    pub(crate) fn current() -> Option<Self> {
        let tracer = crate::observability::attempt_tracer()?;
        let parent = tracing::Span::current().context();
        parent
            .span()
            .span_context()
            .is_valid()
            .then_some(Self { tracer, parent })
    }

    /// Accounting spans are distinct from model-call spans and do not increment token metrics.
    pub(crate) fn report(&self, record: &ProviderAttemptRecord) {
        let attempt = &record.attempt;
        let mut attributes = vec![
            KeyValue::new("switchyard.request_id", attempt.request_id.clone()),
            KeyValue::new(
                "switchyard.logical_call_id",
                attempt.logical_call_id.clone(),
            ),
            KeyValue::new("switchyard.attempt_id", attempt.attempt_id.clone()),
            KeyValue::new(
                "switchyard.provider_model",
                attempt.provider_model.to_string(),
            ),
            KeyValue::new("switchyard.route_id", record.context.route_id.clone()),
            KeyValue::new("switchyard.algorithm", record.context.algorithm.clone()),
            KeyValue::new(
                "switchyard.call_purpose",
                match attempt.purpose {
                    CallPurpose::Answer => "answer",
                    CallPurpose::Routing => "routing",
                    CallPurpose::Decision => "decision",
                    CallPurpose::Auxiliary => "auxiliary",
                },
            ),
            KeyValue::new(
                "switchyard.attempt_outcome",
                match attempt.outcome {
                    AttemptOutcome::Success => "success",
                    AttemptOutcome::Error => "error",
                    AttemptOutcome::Cancelled => "cancelled",
                },
            ),
            KeyValue::new("switchyard.usage_final", attempt.usage_final),
            KeyValue::new("switchyard.attempt_duration_ms", attempt.duration_ms),
        ];
        for (key, value) in [
            (
                "switchyard.target",
                attempt.target.as_ref().map(|target| target.as_str()),
            ),
            (
                "switchyard.session_id",
                record.context.session_id.as_deref(),
            ),
            ("switchyard.turn_id", record.context.turn_id.as_deref()),
        ] {
            if let Some(value) = value {
                attributes.push(KeyValue::new(key, value.to_owned()));
            }
        }
        if let Some(status) = attempt.status_code {
            attributes.push(KeyValue::new(
                "http.response.status_code",
                i64::from(status),
            ));
        }
        if let Some(usage) = &attempt.usage {
            for (key, count) in [
                ("switchyard.usage.input_tokens", usage.input_tokens),
                ("switchyard.usage.output_tokens", usage.output_tokens),
                (
                    "switchyard.usage.cached_input_tokens",
                    usage.cached_input_tokens(),
                ),
                (
                    "switchyard.usage.cache_creation_input_tokens",
                    usage.cache_creation_input_tokens(),
                ),
                (
                    "switchyard.usage.cache_creation_1h_input_tokens",
                    usage
                        .cache
                        .as_ref()
                        .and_then(|cache| cache.cache_creation_1h_input_tokens),
                ),
                ("switchyard.usage.reasoning_tokens", usage.reasoning_tokens),
                ("switchyard.usage.total_tokens", usage.total_tokens),
            ] {
                if let Some(count) = count.and_then(|count| i64::try_from(count).ok()) {
                    attributes.push(KeyValue::new(key, count));
                }
            }
        }
        if let Some(cost) = record.cost {
            attributes.push(KeyValue::new("switchyard.cost.usd", cost.usd));
            attributes.push(KeyValue::new(
                "switchyard.cost.source",
                match cost.source {
                    CostSource::ProviderReported => "provider_reported",
                    CostSource::Estimated => "estimated",
                },
            ));
        }
        // Reports arrive at termination; reconstruct the interval from the measured duration.
        let end = SystemTime::now();
        let start = Duration::try_from_secs_f64(attempt.duration_ms / 1_000.0)
            .ok()
            .and_then(|duration| end.checked_sub(duration))
            .unwrap_or(end);
        let mut span = self
            .tracer
            .span_builder("switchyard.provider_attempt")
            .with_kind(SpanKind::Internal)
            .with_start_time(start)
            .with_attributes(attributes)
            .start_with_context(&self.tracer, &self.parent);
        if attempt.outcome != AttemptOutcome::Success {
            span.set_status(Status::error(
                "provider attempt did not complete successfully",
            ));
        }
        span.end_with_timestamp(end);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use opentelemetry::Value;
    use opentelemetry::trace::TracerProvider as _;
    use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider};
    use switchyard_costs::Pricing;
    use switchyard_protocol::{Metadata, RequestUsageContext, Usage};

    use super::*;
    use crate::routing_log::RoutingLogContext;

    /// Late reports retain their parent, explicit zeroes, partial usage, and pricing source.
    #[test]
    fn terminal_reports_keep_the_original_trace_and_usage_semantics() {
        let exporter = InMemorySpanExporter::default();
        let provider = SdkTracerProvider::builder()
            .with_simple_exporter(exporter.clone())
            .build();
        let tracer = provider.tracer("attempt-test");
        let parent = Context::new().with_span(tracer.start("request"));
        let parent_id = parent.span().span_context().clone();
        let telemetry = AttemptTelemetry {
            tracer,
            parent: parent.clone(),
        };
        parent.span().end();
        let pricing =
            Pricing::parse(br#"{"model":{"input":1,"output":1,"cache_read":1,"cache_write":1}}"#)
                .expect("pricing");
        let call = RequestUsageContext::new(Arc::new(|_| {})).call(
            "target".into(),
            "model".into(),
            CallPurpose::Answer,
        );
        let context = RoutingLogContext::from_metadata(&Metadata {
            session_id: Some("session".into()),
            turn_id: Some("turn".into()),
            ..Default::default()
        })
        .with_route("route", "passthrough");
        for (outcome, final_usage, charge) in [
            (AttemptOutcome::Success, true, None),
            (AttemptOutcome::Error, false, Some(0.0)),
            (AttemptOutcome::Cancelled, false, None),
        ] {
            let mut attempt = call.attempt();
            attempt.outcome = outcome;
            attempt.status_code = Some(200);
            attempt.duration_ms = 4.0;
            attempt.usage_final = final_usage;
            attempt.usage = Some(Usage {
                input_tokens: Some(10),
                output_tokens: final_usage.then_some(5),
                provider_cost: charge,
                ..Default::default()
            });
            telemetry.report(&ProviderAttemptRecord::new(
                context.clone(),
                attempt,
                &pricing,
            ));
        }
        let spans = exporter.get_finished_spans().expect("spans");
        let attempts = spans
            .iter()
            .filter(|span| span.name == "switchyard.provider_attempt")
            .collect::<Vec<_>>();
        assert_eq!(attempts.len(), 3);
        let attribute = |index: usize, key: &str| {
            attempts[index]
                .attributes
                .iter()
                .find(|attr| attr.key.as_str() == key)
                .map(|attr| attr.value.clone())
        };
        for (index, span) in attempts.iter().enumerate() {
            assert_eq!(span.parent_span_id, parent_id.span_id());
            assert_eq!(span.span_context.trace_id(), parent_id.trace_id());
            assert_eq!(span.span_kind, SpanKind::Internal);
            assert_eq!(
                span.end_time
                    .duration_since(span.start_time)
                    .expect("duration"),
                Duration::from_millis(4)
            );
            assert_eq!(
                attribute(index, "switchyard.logical_call_id"),
                Some(call.logical_call_id.clone().into())
            );
            assert_eq!(
                attribute(index, "switchyard.session_id"),
                Some("session".into())
            );
            assert_eq!(
                attribute(index, "switchyard.usage.input_tokens"),
                Some(Value::I64(10))
            );
            assert_eq!(attribute(index, "openinference.span.kind"), None);
        }
        assert_eq!(
            attribute(0, "switchyard.cost.usd"),
            Some(Value::F64(0.000015))
        );
        assert_eq!(
            attribute(0, "switchyard.cost.source"),
            Some("estimated".into())
        );
        assert_eq!(attribute(1, "switchyard.cost.usd"), Some(Value::F64(0.0)));
        assert_eq!(
            attribute(1, "switchyard.cost.source"),
            Some("provider_reported".into())
        );
        assert_eq!(attribute(1, "switchyard.usage.output_tokens"), None);
        assert_eq!(attribute(2, "switchyard.cost.usd"), None);
        assert_eq!(attribute(2, "switchyard.cost.source"), None);
    }
}
