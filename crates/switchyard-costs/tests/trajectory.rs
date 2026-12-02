// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};
use switchyard_costs::trajectory::{
    Category, EventKind, ToolResult, codex_tool, extract, shell_operations, tool_result,
};

// Expected events and categories were captured from the Python reference extractor.
#[test]
fn reference_events() {
    for (input, expected) in [
        (
            include_str!("fixtures/trajectory/codex.jsonl"),
            include_str!("fixtures/trajectory/codex.events.json"),
        ),
        (
            include_str!("fixtures/trajectory/claude.jsonl"),
            include_str!("fixtures/trajectory/claude.events.json"),
        ),
    ] {
        let result = extract(input.as_bytes()).unwrap();
        assert_eq!(result.skipped_lines, 0);
        assert_eq!(
            serde_json::to_value(result.events).unwrap(),
            serde_json::from_str::<Value>(expected).unwrap()
        );
    }
}

#[test]
fn reference_categories() {
    let rows: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/trajectory/shell.categories.json")).unwrap();
    let mut failures = Vec::new();
    for row in rows {
        let command = row["command"].as_str().unwrap();
        let tool = codex_tool(
            &json!({"name":"exec_command", "arguments":{"cmd": command}}),
            "",
        );
        let actual = serde_json::to_value(tool.category()).unwrap();
        if actual != row["category"] {
            failures.push(format!("{command:?}: {actual} != {}", row["category"]));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn operations_keep_order_and_group_pipelines() {
    let ops = shell_operations("rg foo src && cargo test | head -10; git add src");
    assert_eq!(
        ops.iter().map(|op| op.category).collect::<Vec<_>>(),
        vec![
            Some(Category::Exploration),
            Some(Category::Verification),
            Some(Category::Submission)
        ]
    );
    assert_eq!(ops[1].command, "cargo test | head -10");
}

#[test]
fn malformed_jsonl_and_redaction() {
    let input = concat!(
        "\nnot json\n",
        "{\"type\":\"user\",\"message\":{\"content\":\"token = <redacted>\" value\"}}\n"
    );
    let result = extract(input.as_bytes()).unwrap();
    assert_eq!(result.skipped_lines, 1);
    assert_eq!(result.events[0].kind, EventKind::Prompt);
    assert_eq!(result.events[0].text, "token = <redacted>\" value");
    assert!(
        extract(b"{\"type\":\"metadata\"}\n".as_slice())
            .unwrap()
            .events
            .is_empty()
    );
}

#[test]
fn result_headers_and_errors() {
    for (output, status, body) in [
        (
            "Process exited with code 0\nOutput:\nhello",
            "Success",
            "hello",
        ),
        (
            "Exit code: -1\nOutput:\nfailed",
            "Failure, exit code -1",
            "failed",
        ),
        (
            "apply_patch verification failed: missing file",
            "Failure",
            "apply_patch verification failed: missing file",
        ),
        (
            "Process running with session ID 42\nOutput:\n",
            "Running",
            "",
        ),
        (
            "plain output\nExit code: 0",
            "Unknown",
            "plain output\nExit code: 0",
        ),
    ] {
        assert_eq!(
            tool_result(&json!(output)),
            ToolResult(status.into(), body.into())
        );
    }
    assert_eq!(tool_result(&json!({"ok": true})).0, "Unknown");
}

#[test]
fn working_directory_controls_scratch_classification() {
    let tool = |cmd: &str, workdir: &str, root: &str| {
        codex_tool(
            &json!({"name": "exec_command", "arguments": {"cmd": cmd, "workdir": workdir}}),
            root,
        )
    };
    assert_eq!(
        tool("touch /tmp/project/x.rs", "/tmp/project", "/tmp/project").category(),
        Some(Category::ArtifactEditing)
    );
    assert_eq!(
        tool("touch x.rs", "/tmp/scratch", "/repo").category(),
        Some(Category::ExperimentMeasurement)
    );
    assert_eq!(
        tool("touch x.rs", "/repo", "/repo").category(),
        Some(Category::ArtifactEditing)
    );
    assert_eq!(
        tool("touch .venv/x.py", "/repo", "/repo").category(),
        Some(Category::EnvironmentSetupRepair)
    );
    for (path, root, expected) in [
        ("/tmp/script.py", "/repo", Category::ExperimentMeasurement),
        (
            "/tmp/project/script.py",
            "/tmp/project",
            Category::ArtifactEditing,
        ),
    ] {
        let call = switchyard_costs::trajectory::claude_tool(
            &json!({"name":"Write", "input":{"file_path":path}}),
            root,
        );
        assert_eq!(call.category(), Some(expected));
    }
}

#[test]
fn unicode_and_quoted_shell_syntax_are_data() {
    for cmd in [
        r"rg \é src",
        r#"rg "a;b|c" src"#,
        "rg '$(touch x)' src",
        "rg '日本語' src",
    ] {
        assert_eq!(
            shell_operations(cmd)[0].category,
            Some(Category::Exploration)
        );
    }
}

#[test]
fn extraction_and_classification_match_python() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/trajectory/parity.json")).unwrap();
    for case in cases {
        let request = &case["request"];
        let expected = &case["expected"];
        let actual = if let Some(records) = request["records"].as_array() {
            serde_json::to_value(switchyard_costs::trajectory::transcript_events(records)).unwrap()
        } else {
            let cwd = request["cwd"].as_str().unwrap_or("");
            let tool = if let Some(block) = request.get("claude") {
                switchyard_costs::trajectory::claude_tool(block, cwd)
            } else if let Some(payload) = request.get("codex") {
                codex_tool(payload, cwd)
            } else {
                codex_tool(
                    &json!({"name":"exec_command", "arguments":{"cmd":request["cmd"], "cwd":request["workdir"]}}),
                    cwd,
                )
            };
            let mut value = json!({"category":tool.category(), "operations":tool.operations()});
            if expected.get("tool").is_some() {
                value["tool"] = serde_json::to_value(tool).unwrap();
            }
            value
        };
        assert_eq!(actual, *expected, "request: {request}");
    }
}
