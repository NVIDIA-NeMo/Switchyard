// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

const { version } = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));

function load(t, { platform = "linux", glibcVersionRuntime, packages = {} }) {
  const directory = mkdtempSync(join(tmpdir(), "switchyard-loader-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  mkdirSync(join(directory, "dist"));
  copyFileSync(new URL("../dist/native.js", import.meta.url), join(directory, "dist/native.js"));
  writeFileSync(join(directory, "package.json"), JSON.stringify({ type: "module", version }));
  for (const [platform, options] of Object.entries(packages)) {
    const native = join(directory, "node_modules/@switchyard", `libsy-${platform}`);
    mkdirSync(native, { recursive: true });
    writeFileSync(join(native, "package.json"), JSON.stringify({
      version: options.version ?? version, main: "index.cjs",
    }));
    writeFileSync(join(native, "index.cjs"), options.source ?? `module.exports = ${JSON.stringify(platform)};`);
  }
  return spawnSync(process.execPath, ["--input-type=module", "--eval", `
    Object.defineProperty(process, "platform", { value: ${JSON.stringify(platform)} });
    Object.defineProperty(process, "arch", { value: "x64" });
    process.report.getReport = () => ({ header: ${JSON.stringify({ glibcVersionRuntime })} });
    const { loadNative } = await import(${JSON.stringify(pathToFileURL(join(directory, "dist/native.js")).href)});
    console.log(loadNative());
  `], { encoding: "utf8", env: { ...process.env, NODE_PATH: "" } });
}

for (const [libc, glibcVersionRuntime] of [["gnu", "2.36"], ["musl", undefined]]) {
  test(`loads the ${libc} addon when both Linux packages are installed`, t => {
    const result = load(t, {
      glibcVersionRuntime, packages: { "linux-x64-gnu": {}, "linux-x64-musl": {} },
    });
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stdout.trim(), `linux-x64-${libc}`);
  });
}

test("loads the macOS package without a libc suffix", t => {
  const result = load(t, { platform: "darwin", packages: { "darwin-x64": {} } });
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout.trim(), "darwin-x64");
});

test("rejects a mismatched version before executing the addon", t => {
  const result = load(t, {
    packages: { "linux-x64-musl": { version: "0.0.0", source: 'throw new Error("addon executed");' } },
  });
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /version 0\.0\.0 does not match/);
  assert.doesNotMatch(result.stderr, /addon executed/);
});

test("reports a missing package instead of loading the wrong libc", t => {
  const result = load(t, { packages: { "linux-x64-gnu": {} } });
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /optional dependencies enabled/);
});

test("preserves an addon load error instead of falling back to the wrong libc", t => {
  const result = load(t, { packages: {
    "linux-x64-musl": { source: 'throw new Error("broken addon");' }, "linux-x64-gnu": {},
  } });
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /broken addon/);
});
