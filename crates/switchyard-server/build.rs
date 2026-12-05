// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn main() {
    println!("cargo:rerun-if-env-changed=SWITCHYARD_GIT_SHA");

    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from);
    let sha = env::var("SWITCHYARD_GIT_SHA")
        .ok()
        .map(|sha| sha.trim().to_owned())
        .filter(|sha| !sha.is_empty())
        .or_else(|| manifest_dir.as_deref().and_then(package_sha))
        .or_else(|| manifest_dir.as_deref().and_then(checkout_sha))
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=SWITCHYARD_GIT_SHA={sha}");
}

fn package_sha(manifest_dir: &Path) -> Option<String> {
    let path = manifest_dir.join(".cargo_vcs_info.json");
    let metadata = fs::read_to_string(&path).ok()?;
    println!("cargo:rerun-if-changed={}", path.display());
    let sha = metadata.split("\"sha1\"").nth(1)?.split_once(':')?.1.trim();
    let sha = sha.strip_prefix('\"')?.split_once('\"')?.0.trim();
    (!sha.is_empty()).then(|| sha.to_owned())
}

fn checkout_sha(manifest_dir: &Path) -> Option<String> {
    // Git resolves these paths even when .git points to a linked worktree.
    let reference = git(manifest_dir, &["symbolic-ref", "-q", "HEAD"]);
    for name in [Some("HEAD"), Some("packed-refs"), reference.as_deref()]
        .into_iter()
        .flatten()
    {
        if let Some(path) = git(
            manifest_dir,
            &["rev-parse", "--path-format=absolute", "--git-path", name],
        ) {
            let path = Path::new(&path);
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            } else if Some(name) == reference.as_deref()
                && let Some(parent) = path.ancestors().skip(1).find(|parent| parent.is_dir())
            {
                // A commit on a packed branch creates a loose ref.
                println!("cargo:rerun-if-changed={}", parent.display());
            }
        }
    }
    git(manifest_dir, &["rev-parse", "HEAD"])
}

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    (!value.is_empty()).then_some(value)
}
