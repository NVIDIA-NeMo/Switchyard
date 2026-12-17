// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::{
    Category::{self, *},
    FileAccess, FileAccessKind, ParsedInstruction,
};

/// One shell operation and the activity determined from its instructions.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Operation {
    pub command: String,
    pub category: Option<Category>,
    /// Shell instructions in the operation's pipeline, in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instructions: Vec<ParsedInstruction>,
    /// Explicit paths inferred from this operation's arguments and redirects.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_accesses: Vec<FileAccess>,
}

macro_rules! regex {
    ($pattern:literal) => {{
        // Only classifier-owned literal patterns reach this macro.
        static PATTERN: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new($pattern)
                .unwrap_or_else(|error| panic!("invalid classifier regex: {error}"))
        });
        &*PATTERN
    }};
}
pub(super) use regex;

fn contains(words: &[String], options: &str) -> bool {
    words.iter().any(|word| member(word, options))
}
fn member(word: &str, options: &str) -> bool {
    options.split_whitespace().any(|s| word == s)
}
fn assignment(word: &str) -> bool {
    regex!(r"^[A-Za-z_][A-Za-z_0-9]*=").is_match(word)
}
fn check_task(word: &str) -> bool {
    regex!(r"(^|[:_-])(test|tests|lint|check|typecheck|type-check|build|grammar|compile|format|types|tnt|perf)([:_-]|$)").is_match(word)
}
fn check_script(word: &str) -> bool {
    regex!(r"(^|/)(runtests|test_[^/]*|check[_-][^/]*|check|lint[_-][^/]*|import_check|quick_validate|astpath_lint|verify-build|tests/index)(\.[\w]+)?$").is_match(word)
}
fn generate_script(word: &str) -> bool {
    regex!(r"(^|/)(generate-tests|docgen|copy-readme|copy-react-files|build\.ts)(\.[\w]+)?$")
        .is_match(word)
}
const CHECKERS: &str = "pytest py.test jest vitest mocha ruff mypy flake8 black isort eslint prettier tsc oxlint golangci-lint stestr coverage markdownlint-cli pyright xmllint staticcheck stylelint standard xo ava tstyche tsd bandit vulture pyink pylint pre-commit sphinx-build mkdocs towncrier publint attw groff biome tsup tsdown unbuild obuild rollup esbuild babel microbundle compileall py_compile unittest doctest sphinx build goyacc";
const EDITORS: &str = "apply_patch patch cp mv rm unlink mkdir rmdir touch ln install chmod chown truncate tee sponge premove";
const READERS: &str = "cat sed awk rg grep find fd ls nl head tail wc pwd stat file du which type diff cmp jq sort uniq cut readlink realpath less tree basename dirname printenv env echo printf test [ [[ ps pgrep pkg-config strings declare uname od xxd date read true false : cd set export unset shopt exit return break continue compgen alias functions pstree sha256sum sha1sum md5sum lsof tr free id namei whoami paste ss getent";
const PACKAGE_OPTIONS: &str = "-C --dir --cwd --directory --prefix -w --workspace --filter -F --group --only-group --project --with --extra --package -p --from";

fn wrapper_options(base: &str) -> Option<&'static str> {
    match base {
        "sudo" => Some("-u -g -h -p -C -T --user --group --host"),
        "env" => Some("-u --unset -C --chdir"),
        "command" | "nohup" => Some(""),
        "exec" => Some("-a"),
        "xargs" => Some(
            "-n --max-args -P --max-procs -I --replace -d --delimiter -L --max-lines -s --max-chars",
        ),
        "time" => Some("-f --format -o --output"),
        "timeout" => Some("-s --signal -k --kill-after"),
        "xvfb-run" => Some(
            "-e --error-file -f --auth-file -n --server-num -s --server-args -p --xauth-protocol",
        ),
        _ => None,
    }
}

fn skip_options<'a>(args: &'a [String], takes_value: &str) -> &'a [String] {
    let mut i = 0;
    while i < args.len() && args[i].starts_with('-') && args[i] != "-" {
        let arg = &args[i];
        i += 1;
        if arg == "--" {
            break;
        }
        if member(arg, takes_value) {
            i = (i + 1).min(args.len());
        }
    }
    &args[i..]
}

// env -S uses shlex words: punctuation and substitutions remain literal data.
fn split_words(text: &str) -> Option<Vec<String>> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let mut quote = None;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (None, '\'' | '"') => {
                quote = Some(c);
                started = true;
            }
            (None | Some('"'), '\\') => {
                let next = chars.next()?;
                if quote.is_some() && !matches!(next, '\\' | '"') {
                    word.push('\\');
                }
                word.push(next);
                started = true;
            }
            (None, ' ' | '\t' | '\r' | '\n') => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            _ => {
                word.push(c);
                started = true;
            }
        }
    }
    if quote.is_some() {
        return None;
    }
    if started {
        words.push(word);
    }
    Some(words)
}

fn git(args: &[String]) -> Category {
    if args.first().is_some_and(|s| member(s, "--version --help")) {
        return Exploration;
    }
    let args = skip_options(args, "-C -c --git-dir --work-tree --namespace");
    let sub = args.first().map(String::as_str).unwrap_or("");
    match sub {
        "rm" | "mv" => ArtifactEditing,
        "add" | "commit" | "push" => Submission,
        "branch" => {
            if args.len() == 1
                || contains(
                    args,
                    "-a -r --all --list -l --show-current -v -vv --verbose --contains --no-contains --merged --no-merged --points-at --color --no-color --column --no-column",
                )
                || args
                    .iter()
                    .any(|s| s.starts_with("--sort") || s.starts_with("--format"))
            {
                Exploration
            } else {
                EnvironmentSetupRepair
            }
        }
        "switch" | "clone" | "init" => EnvironmentSetupRepair,
        "apply"
            if !contains(args, "--apply")
                && contains(args, "--check --stat --numstat --summary") =>
        {
            Exploration
        }
        "apply" | "restore" | "checkout" | "reset" | "clean" | "revert" | "cherry-pick"
        | "merge" | "rebase" | "stash" => ArtifactEditing,
        "worktree" => match args.get(1).map(String::as_str).unwrap_or("") {
            "list" => Exploration,
            "add" | "create" | "remove" | "prune" => EnvironmentSetupRepair,
            _ => UnclassifiedTool,
        },
        "config" | "symbolic-ref" => {
            if contains(
                args,
                "--unset --unset-all --add --replace-all --remove-section --rename-section --edit -e --delete -d",
            ) {
                return ArtifactEditing;
            }
            if args.iter().any(|s| s.starts_with("--get"))
                || contains(args, "--list -l")
                || skip_options(&args[1..], "--file -f").len() == 1
            {
                Exploration
            } else {
                ArtifactEditing
            }
        }
        "fsck" => {
            if contains(args, "--unreachable") {
                Exploration
            } else {
                Verification
            }
        }
        "diff" if contains(args, "--check") => Verification,
        "submodule" if args.get(1).is_some_and(|s| s == "status") => Exploration,
        _ if member(
            sub,
            "fetch diff status log show blame ls-files ls-remote remote tag rev-parse merge-base grep describe hash-object show-ref check-ignore reflog rev-list ls-tree diff-tree version",
        ) =>
        {
            Exploration
        }
        _ => UnclassifiedTool,
    }
}

fn package(base: &str, args: &[String], depth: usize) -> Option<Category> {
    let original = args;
    let mut args = skip_options(args, PACKAGE_OPTIONS);
    let Some(first) = args.first() else {
        return Some(if contains(original, "--version --help") {
            Exploration
        } else {
            UnclassifiedTool
        });
    };
    let mut sub = first.as_str();
    if member(sub, "install ci add remove update upgrade sync") {
        return Some(EnvironmentSetupRepair);
    }
    if member(sub, "codegen docgen") {
        return Some(ArtifactEditing);
    }
    if sub == "pip" && base == "uv" {
        return command(args, depth + 1);
    }
    if member(sub, "run exec dlx x") {
        if args.get(1).is_some_and(|s| s == "--help") {
            return Some(Exploration);
        }
        args = skip_options(&args[1..], PACKAGE_OPTIONS);
        sub = args.first().map(String::as_str).unwrap_or("");
    }
    if member(sub, "config ls list view info show")
        || matches!(
            args.get(..2).map(|s| (s[0].as_str(), s[1].as_str())),
            Some(
                ("env", "info") | ("tool", "list" | "dir") | ("cache", "dir") | ("python", "list")
            )
        )
    {
        return Some(Exploration);
    }
    if sub == "pack" && contains(args, "--dry-run") {
        return Some(Verification);
    }
    if !args.is_empty() && (member(sub, CHECKERS) || sub.contains('/')) {
        return command(args, depth + 1);
    }
    if generate_script(sub) {
        return Some(ArtifactEditing);
    }
    if check_task(sub) {
        return Some(Verification);
    }
    if !args.is_empty() && sub != base {
        command(args, depth + 1)
    } else {
        Some(UnclassifiedTool)
    }
}

fn command(words: &[String], depth: usize) -> Option<Category> {
    let words = &words[words.iter().take_while(|w| assignment(w)).count()..];
    let first = words.first()?;
    if depth > 20 {
        return Some(UnclassifiedTool);
    }
    let base = first.rsplit('/').next().unwrap_or(first);
    let args = &words[1..];
    let sub = args.first().map(String::as_str).unwrap_or("");
    if member(base, "printf true set echo cd mktemp trap")
        || base == "export" && !args.is_empty() && args.iter().all(|s| assignment(s))
    {
        return None;
    }
    if let Some(options) = wrapper_options(base) {
        let mut rest = skip_options(args, options);
        if base == "command"
            && args[..args.len() - rest.len()]
                .iter()
                .any(|s| regex!(r"^-[pvV]*[vV][pvV]*$").is_match(s))
        {
            return Some(EnvironmentSetupRepair);
        }
        if base == "env"
            && let Some(i) = args.iter().position(|s| s == "-S")
        {
            let Some(value) = args.get(i + 1) else {
                return Some(UnclassifiedTool);
            };
            let Some(mut words) = split_words(value) else {
                return Some(UnclassifiedTool);
            };
            words.extend_from_slice(&args[i + 2..]);
            return command(&words, depth + 1);
        }
        if base == "timeout" {
            rest = rest.get(1..).unwrap_or_default();
        }
        return if rest.is_empty() {
            Some(if member(base, "env xargs") {
                Exploration
            } else {
                UnclassifiedTool
            })
        } else {
            command(rest, depth + 1)
        };
    }
    if member(base, "bash sh dash zsh ksh") {
        let mut rest = args;
        while let Some(arg) = rest.first().filter(|s| s.starts_with('-')) {
            rest = &rest[1..];
            if arg == "--" {
                break;
            }
            if regex!(r"^-[a-zA-Z]*c[a-zA-Z]*$").is_match(arg) {
                return match rest.first() {
                    Some(body) => instructions(body, depth + 1)
                        .iter()
                        .filter_map(|r| r.category)
                        .min(),
                    None => Some(UnclassifiedTool),
                };
            }
            if member(arg, "-o -O") {
                rest = rest.get(1..).unwrap_or_default();
            }
        }
        return if rest.is_empty() {
            Some(if member(sub, "--help --version") {
                Exploration
            } else {
                UnclassifiedTool
            })
        } else {
            command(rest, depth + 1)
        };
    }
    if base == "mise"
        && member(sub, "exec x")
        && let Some(i) = args.iter().position(|s| s == "--")
    {
        return command(&args[i + 1..], depth + 1);
    }
    if base == "corepack" {
        return if sub == "--version" {
            Some(Exploration)
        } else if args.is_empty() {
            Some(UnclassifiedTool)
        } else {
            command(args, depth + 1)
        };
    }
    if member(base, "npx uvx") {
        let mut rest = skip_options(args, PACKAGE_OPTIONS).to_vec();
        if let Some(first) = rest.first_mut()
            && let Some(i) = first
                .rfind('@')
                .filter(|i| *i > 0 && !first[*i..].contains('/'))
        {
            first.truncate(i);
        }
        return if rest.is_empty() {
            Some(UnclassifiedTool)
        } else {
            command(&rest, depth + 1)
        };
    }
    if member(sub, "--help --version -h") {
        return Some(Exploration);
    }
    if member(base, "which type") {
        return Some(EnvironmentSetupRepair);
    }
    if member(base, "sleep wait kill pkill") {
        return Some(Orchestration);
    }
    if member(base, "npm pnpm yarn bun uv poetry") {
        return package(base, args, depth);
    }
    if regex!(r"^python(?:\d+(?:\.\d+)*)?$").is_match(base) {
        let mut rest = args;
        while let Some(arg) = rest.first().filter(|s| s.starts_with('-')) {
            if arg == "-m" {
                return if rest.len() > 1 {
                    command(&rest[1..], depth + 1)
                } else {
                    Some(UnclassifiedTool)
                };
            }
            if member(arg, "-c -") {
                return Some(UnclassifiedTool);
            }
            if member(arg, "--version -V --help") {
                return Some(Exploration);
            }
            rest = rest
                .get(if member(arg, "-W -X") { 2 } else { 1 }..)
                .unwrap_or_default();
        }
        return Some(
            if rest
                .first()
                .is_some_and(|s| check_script(s) || s == "setup.py" && contains(rest, "check"))
            {
                Verification
            } else {
                UnclassifiedTool
            },
        );
    }
    if member(base, "node tsx vite-node") {
        if contains(args, "--check --test")
            || base != "node"
                && (contains(args, "-e --eval")
                    || args
                        .iter()
                        .any(|s| s.starts_with("/tmp/") && s.ends_with(".ts")))
        {
            return Some(Verification);
        }
        if base == "node"
            && (sub == "-p"
                || contains(args, "-e")
                    && args.iter().any(|s| {
                        s.contains("package.json")
                            || s.contains("require.resolve(")
                            || s.contains("process.env.")
                    }))
        {
            return Some(Exploration);
        }
        if contains(args, "-e --eval") {
            return Some(UnclassifiedTool);
        }
        let rest = skip_options(
            args,
            "-r --require --import --loader --conditions --input-type",
        );
        return Some(if rest.first().is_some_and(|s| generate_script(s)) {
            ArtifactEditing
        } else if rest.first().is_some_and(|s| {
            check_script(s)
                || std::path::Path::new(s)
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .is_some_and(|stem| member(stem, CHECKERS))
        }) {
            Verification
        } else if contains(args, "--help") || sub == "--version" {
            Exploration
        } else {
            UnclassifiedTool
        });
    }
    if base == "git" {
        return Some(git(args));
    }
    if base == "go" {
        let pair = args.get(..2).map(|s| (s[0].as_str(), s[1].as_str()));
        return Some(match sub {
            "get" | "install" => EnvironmentSetupRepair,
            "mod" if matches!(pair, Some((_, "tidy" | "download"))) => EnvironmentSetupRepair,
            "generate" | "fmt" => ArtifactEditing,
            "test" | "vet" | "check" | "build" => Verification,
            "tool" => {
                return if args.len() > 1 {
                    command(&args[1..], depth + 1)
                } else {
                    Some(Exploration)
                };
            }
            "list" | "doc" | "env" | "version" => Exploration,
            "mod" if matches!(pair, Some((_, "why" | "download"))) => Exploration,
            "run" if contains(args, "help -h --help") => Exploration,
            "run" if args.iter().any(|s| s == "-o" || s.starts_with("-o=")) => ArtifactEditing,
            "run"
                if contains(args, "eval --by-file --graph --duplicates")
                    || args.iter().any(|s| {
                        regex!(r"golangci-lint|goimports|gofumpt|/gci@|check[_-]|repro").is_match(s)
                    }) =>
            {
                Verification
            }
            _ => UnclassifiedTool,
        });
    }
    if base == "rustup" && member(sub, "toolchain component") {
        return Some(EnvironmentSetupRepair);
    }
    if base == "apt-cache" || base == "dpkg" && member(sub, "-L -l -s") {
        return Some(Exploration);
    }
    if base == "cargo" {
        let args = if sub.starts_with('+') {
            &args[1..]
        } else {
            args
        };
        let sub = args.first().map(String::as_str).unwrap_or("");
        return Some(match sub {
            "install" | "add" | "remove" | "update" => EnvironmentSetupRepair,
            "fmt" => {
                if contains(args, "--check") {
                    Verification
                } else {
                    ArtifactEditing
                }
            }
            "test" | "check" | "build" | "clippy" => Verification,
            "--version" | "--help" => Exploration,
            _ => UnclassifiedTool,
        });
    }
    if member(base, "venv virtualenv") {
        return Some(EnvironmentSetupRepair);
    }
    if member(base, "pip pip3") {
        return Some(match sub {
            "install" | "uninstall" | "download" => EnvironmentSetupRepair,
            "check" => Verification,
            "list" | "show" | "index" | "cache" | "config" => Exploration,
            _ => UnclassifiedTool,
        });
    }
    if base == "deno" {
        return Some(match sub {
            "fmt" => {
                if contains(args, "--check") {
                    Verification
                } else {
                    ArtifactEditing
                }
            }
            "test" | "check" | "lint" => Verification,
            "eval" if args.iter().any(|s| s.contains(".parse(")) => Verification,
            "help" | "--version" => Exploration,
            "eval"
                if args
                    .iter()
                    .any(|s| s == "--help" || s.contains("parseFlags.toString()")) =>
            {
                Exploration
            }
            "task" => return command(&args[1..], depth + 1),
            _ => UnclassifiedTool,
        });
    }
    if member(base, "sed perl") {
        let mut skip = false;
        for arg in args {
            if skip {
                skip = false;
            } else if arg == "--" {
                break;
            } else if arg.starts_with("--in-place") || regex!(r"^-[a-zA-Z0-9]*i").is_match(arg) {
                return Some(ArtifactEditing);
            } else if member(arg, "-e -f --expression --file")
                || base == "perl" && regex!(r"^-[0-9pnlwa]*[eE]$").is_match(arg)
            {
                skip = true;
            }
        }
    }
    if base == "gofmt" {
        return Some(if contains(args, "-w") {
            ArtifactEditing
        } else {
            Verification
        });
    }
    if member(base, "gcc g++ cc clang clang++") {
        return Some(Verification);
    }
    if member(base, "gofumpt goimports rustfmt gci dprint") {
        return Some(
            if contains(args, "-w -w=true")
                || base == "rustfmt" && !contains(args, "--check")
                || member(sub, "write fmt")
            {
                ArtifactEditing
            } else if contains(args, "-d -l --check check diff") {
                Verification
            } else {
                UnclassifiedTool
            },
        );
    }
    if member(base, "eslint biome black isort ruff clang-format prettier")
        && (contains(args, "--write --fix --apply -w -i")
            || (sub == "format" || member(base, "black isort"))
                && !contains(args, "--check --diff --check-only"))
    {
        return Some(ArtifactEditing);
    }
    if base == "xmllint" && contains(args, "--output")
        || base == "esbuild" && args.iter().any(|s| s.starts_with("--outfile="))
    {
        return Some(ArtifactEditing);
    }
    if base == "patch" && contains(args, "--dry-run") {
        return Some(Exploration);
    }
    if member(base, EDITORS) {
        return Some(ArtifactEditing);
    }
    if member(base, CHECKERS)
        || member(base.strip_suffix(".mjs").unwrap_or(base), CHECKERS)
        || check_script(first)
    {
        return Some(Verification);
    }
    if member(base, "make gradle mvn") {
        return Some(if contains(args, "install clean") {
            UnclassifiedTool
        } else {
            Verification
        });
    }
    if base == "just" {
        return Some(if check_task(sub) {
            Verification
        } else {
            UnclassifiedTool
        });
    }
    if base == "find" {
        if contains(args, "-delete") {
            return Some(ArtifactEditing);
        }
        let mut category = Some(Exploration);
        let mut start = None;
        for (i, arg) in args.iter().enumerate() {
            if start.is_none() && member(arg, "-exec -execdir -ok -okdir") {
                start = Some(i + 1);
            } else if let Some(begin) = start
                && member(arg, "; +")
            {
                category = priority(category, command(&args[begin..i], depth + 1));
                start = None;
            }
        }
        return priority(category, start.map(|_| UnclassifiedTool));
    }
    if member(base, "curl wget") {
        let flags = if base == "curl" {
            "-o --output -D --dump-header"
        } else {
            "-O --output-document"
        };
        for (i, arg) in args.iter().enumerate() {
            let attached = flags
                .split_whitespace()
                .filter(|flag| flag.len() == 2)
                .find_map(|flag| {
                    arg.strip_prefix(flag)
                        .filter(|value| !value.is_empty())
                        .map(|value| (flag, value))
                });
            let (flag, value) = attached
                .or_else(|| arg.split_once('='))
                .unwrap_or((arg, ""));
            if member(flag, flags)
                && let Some(target) = if value.is_empty() {
                    args.get(i + 1).map(String::as_str)
                } else {
                    Some(value)
                }
                && file_target(target)
                && target != "-"
            {
                return Some(ArtifactEditing);
            }
        }
        if base == "curl" && contains(args, "-O --remote-name") {
            return Some(ArtifactEditing);
        }
        if args
            .iter()
            .any(|s| s == "--get" || regex!(r"^-[a-zA-Z]*G").is_match(s))
        {
            return Some(Exploration);
        }
        return Some(
            if args.iter().any(|s| {
                ["--data", "--form", "--request", "--post-"]
                    .iter()
                    .any(|p| s.starts_with(p))
                    || regex!(r"^-[XdF]").is_match(s)
            }) {
                UnclassifiedTool
            } else {
                Exploration
            },
        );
    }
    if base == "tar" {
        return Some(
            if sub == "--list" || regex!(r"^-?[a-zA-Z]+$").is_match(sub) && sub.contains('t') {
                Exploration
            } else {
                ArtifactEditing
            },
        );
    }
    if member(base, "docker podman") {
        return Some(
            if member(sub, "ps version")
                || sub == "compose" && args.get(1).is_some_and(|s| s == "version")
            {
                Exploration
            } else {
                UnclassifiedTool
            },
        );
    }
    Some(if member(base, READERS) {
        Exploration
    } else {
        UnclassifiedTool
    })
}

fn priority(a: Option<Category>, b: Option<Category>) -> Option<Category> {
    a.into_iter().chain(b).min()
}
fn file_target(path: &str) -> bool {
    !member(path, "/dev/null /dev/stdout /dev/stderr") && !path.starts_with("/dev/fd/")
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Word,
    Op,
    Sub,
    Heredoc,
}
struct Token {
    kind: Kind,
    value: String,
    start: usize,
    end: usize,
}

fn balanced(bytes: &[u8], start: usize) -> Result<usize, ()> {
    let (mut level, mut quote, mut i) = (1, 0, start);
    let mut word_start = true;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'\\' && quote != b'\'' {
            word_start = false;
            i += 2;
            continue;
        }
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'#' && word_start {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        } else if c == b'\'' || c == b'"' {
            quote = c;
        } else if c == b'(' {
            level += 1;
        } else if c == b')' {
            level -= 1;
            if level == 0 {
                return Ok(i);
            }
        }
        word_start = quote == 0 && (c.is_ascii_whitespace() || b";&|()<>".contains(&c));
        i += 1;
    }
    Err(())
}

fn tokenize(text: &str) -> Result<Vec<Token>, ()> {
    tokens(text, 0, true)
}
fn tokens(text: &str, depth: usize, heredocs: bool) -> Result<Vec<Token>, ()> {
    let mut result = Vec::new();
    scan_tokens(text, depth, heredocs, &mut result)?;
    Ok(result)
}

fn scan_tokens(
    text: &str,
    depth: usize,
    heredocs: bool,
    result: &mut Vec<Token>,
) -> Result<(), ()> {
    if depth > 20 {
        return Err(());
    }
    let operator =
        regex!(r"^(?:\d*(?:<<<|<<-|<<|>>|>\||>&|<&|<>|[<>])|&>>|&>|&&|\|\||;;|[;&|()\n])");
    let bytes = text.as_bytes();
    let (mut i, mut pending, mut heredoc) = (0, Vec::<(String, bool)>::new(), None);
    while i < bytes.len() {
        if b" \t\r".contains(&bytes[i]) {
            i += 1;
            continue;
        }
        if bytes[i] == b'#' {
            i += text[i..].find('\n').unwrap_or(bytes.len() - i);
            continue;
        }
        if text[i..].starts_with("\\\n") {
            i += 2;
            continue;
        }
        if !text[i..].starts_with("<(")
            && !text[i..].starts_with(">(")
            && let Some(op) = operator.find(&text[i..])
        {
            let start = i;
            i += op.end();
            let value = op.as_str();
            let redirect = value.trim_start_matches(|c: char| c.is_ascii_digit());
            if heredocs && member(redirect, "<< <<-") {
                heredoc = Some(redirect == "<<-");
            }
            result.push(Token {
                kind: Kind::Op,
                value: value.into(),
                start,
                end: i,
            });
            if value == "\n" && !pending.is_empty() {
                let body_start = i - 1;
                for (delimiter, strip_tabs) in pending.drain(..) {
                    let mut closed = false;
                    while i < bytes.len() {
                        let end = text[i..]
                            .find('\n')
                            .map(|n| i + n + 1)
                            .unwrap_or(bytes.len());
                        let line = text[i..end].trim_end_matches('\n');
                        i = end;
                        if (if strip_tabs {
                            line.trim_start_matches('\t')
                        } else {
                            line
                        }) == delimiter
                        {
                            closed = true;
                            break;
                        }
                    }
                    if !closed {
                        return Err(());
                    }
                }
                result.push(Token {
                    kind: Kind::Heredoc,
                    value: text[body_start..i].into(),
                    start: body_start,
                    end: i,
                });
            }
            continue;
        }
        let (start, mut word, mut quote) = (i, Vec::new(), 0);
        while i < bytes.len() {
            let c = bytes[i];
            if c == b'\\' && quote != b'\'' {
                let next = text
                    .get(i + 1..)
                    .and_then(|tail| tail.chars().next())
                    .ok_or(())?;
                if next != '\n' {
                    if quote == b'"' && !"\\$`\"".contains(next) {
                        word.push(b'\\');
                    }
                    word.extend_from_slice(&bytes[i + 1..i + 1 + next.len_utf8()]);
                }
                i += 1 + next.len_utf8();
            } else if quote != 0 && c == quote {
                quote = 0;
                i += 1;
            } else if quote == 0 && (c == b'\'' || c == b'"') {
                quote = c;
                i += 1;
            } else if heredoc.is_none()
                && quote != b'\''
                && (text[i..].starts_with("$(")
                    || quote == 0 && (text[i..].starts_with("<(") || text[i..].starts_with(">(")))
            {
                let end = balanced(bytes, i + 2)?;
                let body = &text[i + 2..end];
                if text[i..].starts_with("$((") {
                    if body.len() >= 2 {
                        result.extend(
                            tokens(&body[1..body.len() - 1], depth + 1, false)?
                                .into_iter()
                                .filter(|t| t.kind == Kind::Sub),
                        );
                    }
                } else {
                    result.push(Token {
                        kind: Kind::Sub,
                        value: body.into(),
                        start: i,
                        end: end + 1,
                    });
                }
                word.extend_from_slice(if c == b'<' || c == b'>' {
                    b"/dev/fd/$SUB"
                } else {
                    b"$SUB"
                });
                i = end + 1;
            } else if heredoc.is_none() && quote != b'\'' && c == b'`' {
                let mut end = i + 1;
                while end < bytes.len() && bytes[end] != b'`' {
                    end += if bytes[end] == b'\\' { 2 } else { 1 };
                }
                if end >= bytes.len() {
                    return Err(());
                }
                result.push(Token {
                    kind: Kind::Sub,
                    value: text[i + 1..end].into(),
                    start: i,
                    end: end + 1,
                });
                word.extend_from_slice(b"$SUB");
                i = end + 1;
            } else if quote == 0 && b" \t\r\n;&|<>()".contains(&c) {
                break;
            } else {
                let len = text[i..].chars().next().ok_or(())?.len_utf8();
                word.extend_from_slice(&bytes[i..i + len]);
                i += len;
            }
        }
        if quote != 0 {
            return Err(());
        }
        let value = String::from_utf8(word).map_err(|_| ())?;
        if let Some(strip_tabs) = heredoc.take() {
            pending.push((value.clone(), strip_tabs));
        }
        result.push(Token {
            kind: Kind::Word,
            value,
            start,
            end: i,
        });
    }
    if !pending.is_empty() || heredoc.is_some() {
        return Err(());
    }
    Ok(())
}

/// Determine activities without executing commands. Pipelines form one operation.
pub fn shell_operations(text: &str) -> Vec<Operation> {
    operations_in(text, "", "")
}

pub(super) fn is_git_diff(instruction: &ParsedInstruction) -> bool {
    let words = executable_words(&instruction.words);
    words.first().is_some_and(|word| word == "git")
        && skip_options(&words[1..], "-C -c --git-dir --work-tree --namespace")
            .first()
            .is_some_and(|word| word == "diff")
        && !contains(&words, "--check --quiet --name-only --name-status")
}

pub(super) fn applies_patch(instruction: &ParsedInstruction) -> bool {
    executable_words(&instruction.words)
        .first()
        .is_some_and(|word| word == "apply_patch")
}

#[derive(Default)]
struct Instruction {
    command: String,
    category: Option<Category>,
    words: Vec<String>,
    outputs: Vec<String>,
    inputs: Vec<String>,
    function: Option<String>,
    separator: String,
    compound_input: bool,
    cwd: String,
    file_accesses: Vec<FileAccess>,
}

struct Shell<'a> {
    text: &'a str,
    depth: usize,
    records: Vec<Instruction>,
    current: Instruction,
    start: Option<usize>,
    opens_heredoc: bool,
    owners: Vec<usize>,
    functions: HashMap<String, String>,
    compound_pipe: bool,
}

impl Shell<'_> {
    fn flush(&mut self, end: usize, separator: &str) {
        let mut record = std::mem::take(&mut self.current);
        record.function = record
            .words
            .first()
            .and_then(|w| self.functions.get(w))
            .cloned();
        let category = match &record.function {
            Some(body) => instructions(body, self.depth + 1)
                .iter()
                .filter_map(|r| r.category)
                .min(),
            None => command(&record.words, self.depth),
        };
        record.category = priority(record.category, category);
        if !record.outputs.is_empty() {
            record.category = priority(record.category, Some(ArtifactEditing));
        }
        if let Some(begin) = self.start.take() {
            record.command = self.text[begin..end].trim().into();
            record.separator = separator.into();
            record.compound_input = self.compound_pipe;
            self.records.push(record);
            if self.opens_heredoc {
                self.owners.push(self.records.len() - 1);
            }
            self.compound_pipe = false;
        } else if separator == "|" {
            self.compound_pipe = true;
        }
        self.opens_heredoc = false;
    }
}

fn instructions(text: &str, depth: usize) -> Vec<Instruction> {
    if depth > 20 {
        return vec![Instruction {
            command: text.into(),
            category: Some(UnclassifiedTool),
            ..Instruction::default()
        }];
    }
    let mut tokens = Vec::new();
    let failed = scan_tokens(text, 0, true, &mut tokens).is_err();
    let mut shell = Shell {
        text,
        depth,
        records: Vec::new(),
        current: Instruction::default(),
        start: None,
        opens_heredoc: false,
        owners: Vec::new(),
        functions: HashMap::new(),
        compound_pipe: false,
    };
    let mut redirect: Option<&str> = None;
    let mut skip_header = false;
    let mut cases: Vec<bool> = Vec::new();
    let mut definition: Option<(String, usize, usize)> = None;
    let mut function_header: Option<String> = None;
    let mut i = 0;
    while let Some(t) = tokens.get(i) {
        i += 1;
        if function_header.is_some() && t.kind == Kind::Op && t.value == "\n" {
            continue;
        }
        if let Some(name) = function_header.take()
            && t.kind == Kind::Word
            && t.value == "{"
        {
            definition = Some((name, 1, t.end));
            continue;
        }
        if let Some((name, level, begin)) = definition.as_mut() {
            if t.kind == Kind::Word && t.value == "{" {
                *level += 1;
            }
            if t.kind == Kind::Word && t.value == "}" {
                *level -= 1;
            }
            if *level == 0 {
                shell
                    .functions
                    .insert(name.clone(), text[*begin..t.start].into());
                definition = None;
            }
            continue;
        }
        if t.kind == Kind::Heredoc {
            if let Some(owner) = shell
                .owners
                .first()
                .and_then(|index| shell.records.get_mut(*index))
            {
                owner.command.push_str(&t.value);
            }
            shell.owners.clear();
        } else if t.kind == Kind::Sub {
            // Substitutions use executable categories before file and script refinement.
            shell.current.category = priority(
                shell.current.category,
                instructions(&t.value, depth + 1)
                    .iter()
                    .filter_map(|r| r.category)
                    .min(),
            );
        } else if shell.current.words.first().is_some_and(|w| w == "[[") {
            shell.current.words.push(t.value.clone());
            if t.value == "]]" {
                shell.flush(t.end, "");
            }
        } else if !cases.is_empty() && t.value == "esac" && shell.current.words.is_empty() {
            cases.pop();
        } else if cases.last() == Some(&false) {
            if t.kind == Kind::Op
                && t.value == ")"
                && let Some(state) = cases.last_mut()
            {
                *state = true;
            }
        } else if t.kind == Kind::Op {
            if regex!(r"^(?:\d*(?:<<<|<<-|<<|>>|>\||>&|<&|<>|[<>])|&>>|&>)$").is_match(&t.value) {
                redirect = Some(&t.value);
                shell.opens_heredoc |= member(
                    t.value.trim_start_matches(|c: char| c.is_ascii_digit()),
                    "<< <<-",
                );
                shell.start.get_or_insert(t.start);
            } else if t.value == "("
                && shell.current.words.len() == 1
                && shell.current.outputs.is_empty()
                && regex!(r"^[A-Za-z_][\w.-]*$").is_match(&shell.current.words[0])
                && tokens.get(i).is_some_and(|next| next.value == ")")
            {
                function_header = shell.current.words.pop();
                shell.current = Instruction::default();
                shell.start = None;
                shell.opens_heredoc = false;
                i += 1;
            } else {
                shell.flush(t.start, &t.value);
                skip_header = false;
                if t.value == ";;"
                    && let Some(state) = cases.last_mut()
                {
                    *state = false;
                }
            }
        } else if let Some(op) = redirect.take() {
            let duplicate = (op.ends_with(">&") || op.ends_with("<&"))
                && regex!(r"^(?:\d+-?|\-)$").is_match(&t.value);
            if op.contains('>') && !duplicate && file_target(&t.value) {
                shell.current.outputs.push(t.value.clone());
            } else if op.trim_start_matches(|c: char| c.is_ascii_digit()) == "<"
                && file_target(&t.value)
            {
                shell.current.inputs.push(t.value.clone());
            }
        } else if shell.current.words.is_empty() && t.value == "case" {
            cases.push(false);
        } else if shell.current.words.is_empty() && member(&t.value, "for select") {
            skip_header = true;
        } else if skip_header
            || shell.current.words.is_empty()
                && member(
                    &t.value,
                    "if then elif else do done fi esac while until ! { }",
                )
        {
        } else {
            shell.start.get_or_insert(t.start);
            shell.current.words.push(t.value.clone());
        }
    }
    if failed {
        shell.current.words.clear();
        shell.current.category = priority(shell.current.category, Some(UnclassifiedTool));
        shell.start.get_or_insert(0);
    } else if redirect.is_some() {
        shell.current.category = priority(shell.current.category, Some(UnclassifiedTool));
    }
    shell.flush(text.len(), "");
    shell.records
}

pub(super) fn operations_in(text: &str, cwd: &str, root: &str) -> Vec<Operation> {
    // A wrapped shell contains a new sequence of operations.
    let words = tokenize(text)
        .ok()
        .filter(|tokens| tokens.iter().all(|t| t.kind == Kind::Word))
        .map(|tokens| executable_words(&tokens.into_iter().map(|t| t.value).collect::<Vec<_>>()))
        .unwrap_or_default();
    let text = if words
        .first()
        .is_some_and(|w| member(w, "bash sh dash zsh ksh"))
    {
        words
            .iter()
            .enumerate()
            .skip(1)
            .take_while(|(_, w)| w.starts_with('-') && *w != "--")
            .find(|(_, w)| regex!(r"^-[a-zA-Z]*c[a-zA-Z]*$").is_match(w))
            .and_then(|(i, _)| words.get(i + 1))
            .map(String::as_str)
            .unwrap_or(text)
    } else {
        text
    };
    let mut records = instructions(text, 0);
    let mut cwd = cwd.to_owned();
    let mut scripts = HashMap::new();
    let mut variables = HashMap::new();
    for record in &mut records {
        refine(record, &cwd, root, &variables, &mut scripts);
        if record.words.first().is_some_and(|w| w == "cd")
            && let Some(path) = record.words.get(1)
        {
            cwd = resolve(&expand(path, &variables), &cwd);
        }
        assign_variables(record, &mut variables);
    }
    let mut result = Vec::new();
    for pipeline in records.split_inclusive(|r| r.separator != "|") {
        let category = pipeline
            .iter()
            .enumerate()
            .filter(|(i, r)| {
                !((*i > 0 || r.compound_input)
                    && r.category == Some(Exploration)
                    && r.words.first().is_some_and(|w| {
                        member(w, "head tail sort uniq cut wc xxd od tr sed awk rg grep jq")
                    }))
            })
            .filter_map(|(_, r)| r.category)
            .min();
        if let Some(category) = category {
            let size_check = ["gzip", "wc"].iter().all(|name| {
                pipeline
                    .iter()
                    .any(|r| r.words.first().is_some_and(|w| w == name))
            });
            let mut file_accesses = Vec::new();
            for access in pipeline.iter().flat_map(|record| &record.file_accesses) {
                if !file_accesses.contains(access) {
                    file_accesses.push(access.clone());
                }
            }
            result.push(Operation {
                command: pipeline
                    .iter()
                    .map(|r| {
                        format!(
                            "{}{}",
                            r.command,
                            if r.separator == "|" { " |" } else { "" }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
                    .trim_end_matches([' ', '|'])
                    .into(),
                category: Some(if size_check {
                    ExperimentMeasurement
                } else {
                    category
                }),
                instructions: pipeline
                    .iter()
                    .map(|record| ParsedInstruction {
                        text: record.command.clone(),
                        words: record.words.clone(),
                        cwd: record.cwd.clone(),
                        separator: record.separator.clone(),
                    })
                    .collect(),
                file_accesses,
            });
        }
    }
    result
}

fn expand(path: &str, variables: &HashMap<String, String>) -> String {
    regex!(r"\$\{?(\w+)\}?")
        .replace_all(path, |capture: &regex::Captures<'_>| {
            variables
                .get(&capture[1])
                .cloned()
                .unwrap_or_else(|| capture[0].into())
        })
        .into_owned()
}

fn assign_variables(record: &Instruction, variables: &mut HashMap<String, String>) {
    if record.words.is_empty() || !record.words.iter().all(|w| assignment(w)) {
        return;
    }
    for capture in
        regex!(r#"(?:^|\s)(\w+)=(\$\([^)]*\)|"[^"]*"|'[^']*'|\S+)"#).captures_iter(&record.command)
    {
        let name = &capture[1];
        let value = capture[2].trim_matches(['\'', '"']);
        let value = if let Some(capture) = regex!(r"^\$\(\s*mktemp\b([^)]*)\)$").captures(value) {
            (!capture[1]
                .split_whitespace()
                .filter(|arg| !arg.starts_with('-'))
                .any(|arg| arg.contains('/') && !scratch(arg)))
            .then(|| format!("/tmp/mktemp-{name}"))
        } else {
            (!value.contains(['$', '`'])).then(|| value.to_owned())
        };
        if let Some(value) = value {
            variables.insert(name.into(), value);
        } else {
            variables.remove(name);
        }
    }
}

fn path_argument(arg: &str) -> bool {
    regex!(r"\.(py|go|c|h|cc|cpp|hpp|rs|js|jsx|ts|tsx|java|kt|rb|sh|y|ank|json|toml|md|rst|ppm|png|log|yaml|yml|txt|mod|sum|sql|html|css|xml|proto|cfg|ini|patch|diff)(?::|$)|(^|/)(Makefile|Dockerfile)$").is_match(arg) || arg.starts_with('/') || arg.starts_with("./") || arg.starts_with("../")
}

fn copy_paths(args: &[String]) -> (Vec<String>, Option<String>) {
    let mut sources = Vec::new();
    let mut destination = None;
    let mut args = args.iter().cloned();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--" => {
                sources.extend(args);
                break;
            }
            "-t" | "--target-directory" => {
                destination = args.next();
                if destination.is_none() {
                    return (sources, None);
                }
            }
            "-S" | "--suffix" | "-m" | "--mode" | "-o" | "--owner" | "-g" | "--group"
            | "--strip-program" => {
                args.next();
            }
            _ => {
                if let Some(path) = arg
                    .strip_prefix("--target-directory=")
                    .or_else(|| arg.strip_prefix("-t"))
                {
                    destination = Some(path.to_owned());
                } else if !arg.starts_with('-') {
                    sources.push(arg);
                }
            }
        }
    }
    let destination = destination.or_else(|| sources.pop());
    (sources, destination)
}

fn refine(
    record: &mut Instruction,
    cwd: &str,
    root: &str,
    variables: &HashMap<String, String>,
    scripts: &mut HashMap<String, String>,
) {
    let words = executable_words(&record.words);
    let base = words.first().map(String::as_str).unwrap_or("");
    let mut args = words.get(1..).unwrap_or_default();
    let mut cwd = cwd.to_owned();
    let mut sub = "";
    if base == "git" {
        if let Some(path) = args
            .iter()
            .position(|a| a == "-C")
            .and_then(|i| args.get(i + 1))
        {
            cwd = resolve(path, &cwd);
        }
        args = skip_options(args, "-C -c --git-dir --work-tree --namespace");
        sub = args.first().map(String::as_str).unwrap_or("");
    }
    let mut category = record.category;
    if category == Some(Verification) && (record.words.iter().any(|w| regex!(r"(?i)^(?:(REFRESH|UPDATE|REGENERATE)_?(GOLDEN|SNAPSHOTS?|EXPECT\w*|FIXTURES?)=|(GOLDEN|SNAPSHOTS?)_?(UPDATE|REFRESH)=)").is_match(w)) || contains(args, "-update -update-golden --update-snapshots --snapshot-update") || member(base, "jest vitest") && contains(args, "-u --update")) { category = Some(ArtifactEditing); }
    let mut paths = record.outputs.clone();
    let mut writes = record.outputs.clone();
    let mut reads = record.inputs.clone();
    if regex!(r"^python[\d.]*$").is_match(base) {
        let source = if let Some(source) = args
            .iter()
            .position(|a| a == "-c")
            .and_then(|i| args.get(i + 1))
        {
            source.clone()
        } else if record.command.contains("<<")
            && let Some((_, body)) = record.command.split_once('\n')
        {
            let body = body.strip_suffix('\n').unwrap_or(body);
            body.rsplit_once('\n')
                .map(|(source, _)| source)
                .unwrap_or(body)
                .into()
        } else {
            args.iter()
                .find(|a| a.ends_with(".py"))
                .and_then(|p| scripts.get(&resolve(p, &cwd)))
                .cloned()
                .unwrap_or_default()
        };
        let facts = super::python::facts(&source);
        if facts.measurement {
            category = Some(ExperimentMeasurement);
        } else if !facts.writes.is_empty() {
            category = Some(ArtifactEditing);
        } else if !facts.reads.is_empty() || category == Some(UnclassifiedTool) {
            category = Some(ExperimentMeasurement);
        }
        paths.extend(facts.reads.iter().cloned());
        reads.extend(facts.reads);
        paths.extend(facts.writes.iter().cloned());
        writes.extend(facts.writes);
    } else if category == Some(UnclassifiedTool) && member(base, "node tsx go perl ruby deno") {
        category = Some(ExperimentMeasurement);
    }
    if category == Some(UnclassifiedTool)
        && record.words.first().is_some_and(|launcher| {
            launcher.contains('/')
                || launcher.starts_with('$')
                || member(launcher, "npm pnpm yarn bun") && record.words.len() > 1
        })
    {
        category = Some(ExperimentMeasurement);
    }
    let patching = member(base, "apply_patch patch")
        || sub == "apply" && category == Some(ArtifactEditing)
        || record
            .function
            .as_ref()
            .is_some_and(|body| regex!(r"\b(?:patch|git\s+apply)\b").is_match(body));
    if patching {
        let mut inputs = record.inputs.clone();
        if base == "git" {
            inputs.extend(
                skip_options(
                    args.get(1..).unwrap_or_default(),
                    "-p -C --directory --exclude --include",
                )
                .iter()
                .filter(|a| !a.starts_with('-'))
                .cloned(),
            );
        } else if base == "patch" {
            let positional = skip_options(args, "-i -o -d -r -F -p -D -B -z -V -Y");
            inputs.extend(
                args.windows(2)
                    .filter(|pair| pair[0] == "-i")
                    .map(|pair| pair[1].clone()),
            );
            inputs.extend(
                args.iter()
                    .filter_map(|a| a.strip_prefix("--input=").map(str::to_owned)),
            );
            inputs.extend(positional.get(1).cloned());
            writes.extend(positional.first().cloned());
        }
        let texts = std::iter::once(record.command.as_str()).chain(inputs.iter().filter_map(|p| {
            scripts
                .get(&resolve(&expand(p, variables), &cwd))
                .map(String::as_str)
        }));
        for text in texts {
            let targets = super::patch_targets(text);
            paths.extend(targets.iter().cloned());
            writes.extend(targets);
        }
    }
    let redirect_only =
        !record.outputs.is_empty() && command(&record.words, 0) != Some(ArtifactEditing);
    for arg in args {
        let candidate = expand(arg, variables);
        if !arg.contains(['\n', '*'])
            && !candidate.contains('$')
            && !arg.starts_with('-')
            && path_argument(&candidate)
        {
            paths.push(arg.clone());
            if (member(base, READERS) || base == "git" && sub == "diff")
                && !member(base, "cd echo printf test [ [[")
            {
                reads.push(arg.clone());
            }
            if category == Some(ArtifactEditing)
                && !patching
                && !redirect_only
                && !member(base, "cp mv ln install")
                && !regex!(r"^python[\d.]*$").is_match(base)
            {
                writes.push(arg.clone());
            }
        }
    }
    if category == Some(ArtifactEditing) && member(base, "cp mv ln install") {
        let (sources, destination) = copy_paths(args);
        writes.extend(destination);
        if base == "mv" {
            writes.extend_from_slice(&sources);
        }
        reads.extend(sources);
    }
    let resolved = |items: &[String]| {
        items
            .iter()
            .map(|p| resolve(&expand(p, variables), &cwd))
            .filter(|p| file_target(p))
            .collect::<Vec<_>>()
    };
    let paths = resolved(&paths);
    let writes = resolved(&writes);
    record.cwd = cwd.clone();
    for (kind, paths) in [
        (FileAccessKind::Read, resolved(&reads)),
        (FileAccessKind::Write, writes.clone()),
    ] {
        for path in paths {
            if !path.is_empty() && !path.contains(['$', '*', '?', '\n']) {
                let access = FileAccess { path, kind };
                if !record.file_accesses.contains(&access) {
                    record.file_accesses.push(access);
                }
            }
        }
    }
    if category == Some(ArtifactEditing)
        && !paths.is_empty()
        && paths.iter().all(|p| environment(p))
    {
        category = Some(EnvironmentSetupRepair);
    }
    record.category = scratch_category(category, &writes, root);
    remember_script(record, &writes, scripts);
}

fn remember_script(
    record: &Instruction,
    targets: &[String],
    scripts: &mut HashMap<String, String>,
) {
    if record.words.first().is_some_and(|w| w == "diff") && !targets.is_empty() {
        let args = &record.words[1..];
        let mut labels: Vec<_> = args
            .windows(2)
            .filter(|pair| member(&pair[0], "--label -L"))
            .map(|pair| pair[1].as_str())
            .collect();
        labels.extend(args.iter().filter_map(|a| a.strip_prefix("--label=")));
        let files: Vec<_> = args
            .iter()
            .enumerate()
            .filter(|(i, a)| {
                !a.starts_with('-') && (*i == 0 || !member(&args[i - 1], "--label -L"))
            })
            .map(|(_, a)| a.as_str())
            .collect();
        let (old, new) = if labels.len() >= 2 {
            (labels[0], labels[1])
        } else if files.len() >= 2 {
            let target = if files[0] == "/dev/null" {
                files[1]
            } else {
                files[0]
            };
            (target, target)
        } else {
            return;
        };
        for target in targets {
            scripts.insert(target.clone(), format!("--- {old}\n+++ {new}\n"));
        }
    } else if record.words.first().is_some_and(|w| w == "cat")
        && let Some((header, body)) = record.command.split_once('\n')
        && header.contains("<<")
    {
        let body = body.strip_suffix('\n').unwrap_or(body);
        let content = format!(
            "{}\n",
            body.rsplit_once('\n')
                .map(|(content, _)| content)
                .unwrap_or("")
        );
        for target in targets {
            if !header.contains(">>") {
                scripts.insert(target.clone(), content.clone());
            } else if let Some(previous) = scripts.get_mut(target) {
                previous.push_str(&content);
            }
        }
    } else {
        for target in targets {
            scripts.remove(target);
        }
    }
}

fn environment(path: &str) -> bool {
    regex!(r"(?i)(^|/)(node_modules|\.venv|venv|gopath|gocache|\.cache)(/|$)|/pkg/mod")
        .is_match(path)
}
fn scratch(path: &str) -> bool {
    path.starts_with("/tmp/") || path.starts_with("/var/tmp/")
}

pub(super) fn scratch_category(
    category: Option<Category>,
    writes: &[String],
    root: &str,
) -> Option<Category> {
    if category == Some(ArtifactEditing)
        && !writes.is_empty()
        && writes.iter().all(|path| {
            let lower = path.to_lowercase();
            !environment(path)
                && !lower.ends_with(".log")
                && !lower.ends_with(".out")
                && scratch(&lower)
                && !(scratch(root)
                    && (path.to_owned() + "/")
                        .starts_with(&(root.trim_end_matches('/').to_owned() + "/")))
        })
    {
        Some(ExperimentMeasurement)
    } else {
        category
    }
}

pub(super) fn resolve(path: &str, cwd: &str) -> String {
    if path.is_empty() || member(path, "- /dev/null /dev/stdout /dev/stderr") || path.contains('$')
    {
        return path.into();
    }
    let joined = if path.starts_with('/') || cwd.is_empty() {
        path.to_owned()
    } else {
        format!("{cwd}/{path}")
    };
    let mut parts = Vec::new();
    for part in joined.split('/') {
        match part {
            "" | "." => {}
            ".." if parts.last().is_some_and(|p| *p != "..") => {
                parts.pop();
            }
            ".." if !joined.starts_with('/') => parts.push(part),
            ".." => {}
            _ => parts.push(part),
        }
    }
    let prefix = if joined.starts_with("//") && !joined.starts_with("///") {
        "//"
    } else if joined.starts_with('/') {
        "/"
    } else {
        ""
    };
    let normalized = format!("{prefix}{}", parts.join("/"));
    if normalized.is_empty() {
        ".".into()
    } else {
        normalized
    }
}

fn executable_words(words: &[String]) -> Vec<String> {
    let mut words = words.to_vec();
    for _ in 0..20 {
        words.drain(..words.iter().take_while(|w| assignment(w)).count());
        let Some(first) = words.first() else {
            break;
        };
        let base = first.rsplit('/').next().unwrap_or(first).to_owned();
        words[0] = base.clone();
        let args = &words[1..];
        let options = wrapper_options(&base).filter(|_| {
            base != "command"
                || !args
                    .iter()
                    .filter(|s| s.starts_with('-'))
                    .any(|s| s.to_lowercase().contains('v'))
        });
        if let Some(options) = options {
            if base == "env"
                && let Some(i) = args.iter().position(|s| s == "-S")
            {
                let Some(value) = args.get(i + 1) else {
                    break;
                };
                let Some(mut next) = split_words(value) else {
                    break;
                };
                next.extend_from_slice(&args[i + 2..]);
                words = next;
            } else {
                words = skip_options(args, options).to_vec();
                if base == "timeout" && !words.is_empty() {
                    words.remove(0);
                }
            }
        } else if member(&base, "npx uvx") {
            words = skip_options(args, PACKAGE_OPTIONS).to_vec();
            if let Some(first) = words.first_mut()
                && let Some(i) = first
                    .rfind('@')
                    .filter(|i| *i > 0 && !first[*i..].contains('/'))
            {
                first.truncate(i);
            }
        } else if base == "corepack" {
            words = args.to_vec();
        } else if member(&base, "npm pnpm yarn uv poetry")
            && skip_options(args, PACKAGE_OPTIONS)
                .first()
                .is_some_and(|s| member(s, "run exec"))
        {
            words =
                skip_options(&skip_options(args, PACKAGE_OPTIONS)[1..], PACKAGE_OPTIONS).to_vec();
        } else if regex!(r"^python[\d.]*$").is_match(&base)
            && args.first().is_some_and(|s| s == "-m")
        {
            words = args[1..].to_vec();
        } else {
            break;
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::balanced;

    #[test]
    fn substitution_comments_start_at_word_boundaries() {
        for source in [
            "ls # )\ngit status\n)",
            "echo '#)'\n)",
            "echo word#)",
            "echo ''#)",
        ] {
            assert_eq!(
                balanced(source.as_bytes(), 0),
                Ok(source.len() - 1),
                "{source}"
            );
        }
    }
}
