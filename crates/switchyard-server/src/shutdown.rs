// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Platform-specific process shutdown and reload signals.

/// Waits for the platform's normal process termination signal.
pub(crate) async fn signal() {
    platform::signal().await;
}

pub(crate) use platform::ReloadSignal;

async fn ctrl_c() {
    if let Err(error) = tokio::signal::ctrl_c().await {
        tracing::warn!(
            error = %error,
            "ctrl-c shutdown signal unavailable; continuing without shutdown trigger"
        );
        std::future::pending::<()>().await;
    }
}

#[cfg(unix)]
mod platform {
    pub(super) async fn signal() {
        tokio::select! {
            _ = super::ctrl_c() => {},
            _ = terminate() => {},
        }
    }

    async fn terminate() {
        let mut signal =
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(signal) => signal,
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        "SIGTERM shutdown signal unavailable; continuing without SIGTERM trigger"
                    );
                    std::future::pending::<()>().await;
                    return;
                }
            };
        signal.recv().await;
    }

    /// Listens for `SIGHUP`. Creating it replaces the default action, which ends the process.
    pub(crate) struct ReloadSignal(Option<tokio::signal::unix::Signal>);

    impl ReloadSignal {
        pub(crate) fn new() -> Self {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()) {
                Ok(signal) => Self(Some(signal)),
                Err(error) => {
                    tracing::warn!(error = %error, "SIGHUP reload signal unavailable");
                    Self(None)
                }
            }
        }

        /// Resolves once per `SIGHUP`.
        pub(crate) async fn recv(&mut self) {
            if let Some(signal) = &mut self.0
                && signal.recv().await.is_some()
            {
                return;
            }
            std::future::pending().await
        }
    }
}

#[cfg(not(unix))]
mod platform {
    pub(super) async fn signal() {
        super::ctrl_c().await;
    }

    /// Platforms without `SIGHUP` never reload.
    pub(crate) struct ReloadSignal;

    impl ReloadSignal {
        pub(crate) fn new() -> Self {
            Self
        }

        pub(crate) async fn recv(&mut self) {
            std::future::pending().await
        }
    }
}
