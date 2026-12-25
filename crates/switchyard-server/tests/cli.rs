// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-level regression coverage for the server CLI.

use std::fs;
use std::process::Command;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[test]
fn version_flags_include_the_build_git_sha() -> TestResult {
    let sha = env!("SWITCHYARD_GIT_SHA");
    if sha != "unknown" {
        assert_eq!(sha.len(), 40, "expected a full Git SHA, got {sha:?}");
        assert!(sha.bytes().all(|byte| byte.is_ascii_hexdigit()), "{sha:?}");
    }
    let expected = format!(
        "switchyard-server {} (git {sha})",
        env!("CARGO_PKG_VERSION")
    );
    for flag in ["--version", "-V"] {
        let output = Command::new(env!("CARGO_BIN_EXE_switchyard-server"))
            .arg(flag)
            .output()?;
        assert!(output.status.success());
        assert_eq!(String::from_utf8(output.stdout)?.trim(), expected);
    }
    Ok(())
}

fn dry_run_error(client_config: &str, env: Option<(&str, &str)>) -> TestResult<String> {
    let directory = tempfile::tempdir()?;
    let config = directory.path().join("routes.toml");
    fs::write(
        &config,
        format!(
            r#"
schema_version = 1

[llm_clients.invalid]
format = "openai_chat"
timeout_ms = 5000
{client_config}

[targets.invalid]
id = "upstream-model"
llm_client = "invalid"

[routes.invalid]
id = "test-route"
type = "passthrough"
target = "invalid"
"#
        ),
    )?;
    let mut command = Command::new(env!("CARGO_BIN_EXE_switchyard-server"));
    command.args(["--config", config.to_string_lossy().as_ref(), "--dry-run"]);
    if let Some((name, value)) = env {
        command.env(name, value);
    }
    let output = command.output()?;
    assert!(!output.status.success());
    Ok(String::from_utf8(output.stderr)?)
}

#[test]
fn dry_run_rejects_invalid_base_url() -> TestResult {
    let stderr = dry_run_error("base_url = \"not a url\"", None)?;
    assert!(
        stderr.contains("base_url must be an absolute HTTP(S) URL"),
        "{stderr}"
    );
    Ok(())
}

// A judge adds no routing choice when every completion category names the same target.
#[test]
fn dry_run_warns_when_custom_classifier_has_one_target() -> TestResult {
    let directory = tempfile::tempdir()?;
    let config = directory.path().join("routes.toml");
    for (targets, warning_count) in [("[\"answer\"]", 1), ("[\"answer\", \"second\"]", 0)] {
        fs::write(
            &config,
            format!(
                r#"
schema_version = 1
[llm_clients.upstream]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
timeout_ms = 5000
[targets]
judge = {{ id = "judge", llm_client = "upstream" }}
answer = {{ id = "answer", llm_client = "upstream" }}
second = {{ id = "second", llm_client = "upstream" }}
[routes.custom]
id = "custom"
type = "llm_classifier"
mode = "custom"
models = {{ judge = ["judge"], any = {targets}, efficient = ["answer"] }}
default_target = "efficient"
prompt = "Choose efficient."
response_schema = '{{"type":"object","properties":{{"target":{{"type":"string"}}}},"required":["target"],"additionalProperties":false}}'
policy = {{ type = "target_selector", selector = "/target" }}
"#
            ),
        )?;
        let output = Command::new(env!("CARGO_BIN_EXE_switchyard-server"))
            .args(["--config", config.to_string_lossy().as_ref(), "--dry-run"])
            .env("RUST_LOG", "warn")
            .output()?;
        assert!(output.status.success());
        let stdout = String::from_utf8(output.stdout)?;
        let stderr = String::from_utf8(output.stderr)?;
        assert!(stdout.contains("server OK: custom"));
        let logs = format!("{stdout}{stderr}");
        assert_eq!(
            logs.matches("only one routing target").count(),
            warning_count,
            "{logs}"
        );
    }
    Ok(())
}

// Dry-run rejects unsendable headers before startup without exposing credentials.
#[test]
fn dry_run_rejects_unsendable_configured_headers() -> TestResult {
    const INVALID_KEY_ENV: &str = "SWITCHYARD_CLI_TEST_INVALID_HEADER_KEY";
    const INVALID_KEY: &str = "canary\nsecret";
    let cases = [
        (
            "base_url = \"https://example.test/v1\"\n\
             extra_headers = { \"bad header\" = \"value\" }"
                .to_string(),
            None,
            "invalid HTTP header name \"bad header\"",
        ),
        (
            format!("base_url = \"https://example.test/v1\"\napi_key_env = \"{INVALID_KEY_ENV}\""),
            Some((INVALID_KEY_ENV, INVALID_KEY)),
            "api_key cannot be encoded as an HTTP header",
        ),
    ];

    for (client_config, env, expected) in cases {
        let stderr = dry_run_error(&client_config, env)?;
        assert!(stderr.contains(expected), "{stderr}");
        assert!(!stderr.contains(INVALID_KEY), "API key leaked in: {stderr}");
    }
    Ok(())
}

#[test]
fn request_body_limit_cli_validation() -> TestResult {
    let directory = tempfile::tempdir()?;
    let config = directory.path().join("routes.toml");
    let deployment = r#"
schema_version = 1
[llm_clients.mock]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
timeout_ms = 5000
[targets.answer]
id = "answer"
llm_client = "mock"
[routes.demo]
id = "demo"
type = "passthrough"
target = "answer"
"#;
    fs::write(&config, deployment)?;
    for (limit, expected_error) in [
        (None, None),
        (Some("134217728"), None),
        (Some("0"), Some("must be greater than zero")),
        (Some("-1"), Some("--max-request-body-bytes")),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_switchyard-server"));
        command.arg("--config").arg(&config).arg("--dry-run");
        if let Some(limit) = limit {
            command.arg(format!("--max-request-body-bytes={limit}"));
        }
        let output = command.output()?;
        let stderr = String::from_utf8(output.stderr)?;
        assert_eq!(
            output.status.success(),
            expected_error.is_none(),
            "{stderr}"
        );
        if let Some(expected) = expected_error {
            assert!(stderr.contains(expected), "{stderr}");
        }
    }
    Ok(())
}

fn write_cli_config(api_key_env: bool) -> TestResult<(tempfile::TempDir, std::path::PathBuf)> {
    write_cli_config_with_headers(api_key_env, "")
}

fn write_cli_config_with_headers(
    api_key_env: bool,
    extra_headers: &str,
) -> TestResult<(tempfile::TempDir, std::path::PathBuf)> {
    let directory = tempfile::tempdir()?;
    let config = directory.path().join("routes.toml");
    let key_line = if api_key_env {
        "api_key_env = \"PATH\"\n"
    } else {
        ""
    };
    let extra_line = if extra_headers.is_empty() {
        String::new()
    } else {
        format!("extra_headers = {{ {extra_headers} }}\n")
    };
    fs::write(
        &config,
        format!(
            r#"
schema_version = 1
[llm_clients.mock]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
timeout_ms = 5000
{key_line}{extra_line}[targets.answer]
id = "answer"
llm_client = "mock"
[routes.demo]
id = "demo"
type = "passthrough"
target = "answer"
"#
        ),
    )?;
    Ok((directory, config))
}

fn dry_run_command(config: &std::path::Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_switchyard-server"));
    command
        .arg("--config")
        .arg(config)
        .arg("--dry-run")
        .env_remove("SWITCHYARD_SERVER_API_KEY");
    command
}

#[test]
fn dry_run_refuses_non_loopback_listen_with_provider_keys_and_no_server_key() -> TestResult {
    let (_directory, config) = write_cli_config(true)?;
    let output = dry_run_command(&config)
        .args(["--host", "0.0.0.0"])
        .output()?;
    let stderr = String::from_utf8(output.stderr)?;
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("non-loopback listen"), "{stderr}");
    Ok(())
}

#[test]
fn dry_run_allows_loopback_listen_with_provider_keys_and_no_server_key() -> TestResult {
    let (_directory, config) = write_cli_config(true)?;
    let output = dry_run_command(&config)
        .args(["--host", "127.0.0.1"])
        .output()?;
    let stdout = String::from_utf8(output.stdout)?;
    let stderr = String::from_utf8(output.stderr)?;
    assert!(output.status.success(), "{stdout}{stderr}");
    assert!(stdout.contains("server OK:"), "{stdout}");
    Ok(())
}

#[test]
fn dry_run_refuses_non_loopback_listen_when_a_server_key_is_set_without_tls() -> TestResult {
    let (_directory, config) = write_cli_config(true)?;
    let output = dry_run_command(&config)
        .args(["--host", "0.0.0.0", "--server-api-key", "server-secret"])
        .output()?;
    let stderr = String::from_utf8(output.stderr)?;
    assert!(!output.status.success(), "{stderr}");
    assert!(
        stderr.contains("non-loopback listen requires TLS"),
        "{stderr}"
    );
    Ok(())
}

#[test]
fn dry_run_refuses_non_loopback_listen_without_tls() -> TestResult {
    let (_directory, config) = write_cli_config(false)?;
    let output = dry_run_command(&config)
        .args(["--host", "0.0.0.0"])
        .output()?;
    let stderr = String::from_utf8(output.stderr)?;
    assert!(!output.status.success(), "{stderr}");
    assert!(
        stderr.contains("non-loopback listen requires TLS"),
        "{stderr}"
    );
    Ok(())
}

#[test]
fn dry_run_refuses_non_loopback_listen_with_extra_header_credentials_and_no_server_key()
-> TestResult {
    let (_directory, config) =
        write_cli_config_with_headers(false, "x-goog-api-key = \"goog-secret\"")?;
    let output = dry_run_command(&config)
        .args(["--host", "0.0.0.0"])
        .output()?;
    let stderr = String::from_utf8(output.stderr)?;
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("non-loopback listen"), "{stderr}");
    Ok(())
}

#[test]
fn empty_server_api_key_is_a_start_error() -> TestResult {
    let (_directory, config) = write_cli_config(false)?;
    let flag = dry_run_command(&config)
        .args(["--server-api-key", ""])
        .output()?;
    let flag_stderr = String::from_utf8(flag.stderr)?;
    assert!(!flag.status.success(), "{flag_stderr}");
    assert!(
        flag_stderr.contains("must not be empty") || flag_stderr.contains("server API key"),
        "{flag_stderr}"
    );

    let env = dry_run_command(&config)
        .env("SWITCHYARD_SERVER_API_KEY", "")
        .output()?;
    let env_stderr = String::from_utf8(env.stderr)?;
    assert!(!env.status.success(), "{env_stderr}");
    assert!(
        env_stderr.contains("must not be empty") || env_stderr.contains("server API key"),
        "{env_stderr}"
    );
    Ok(())
}
