// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { execFile, execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, lstatSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const archives = readdirSync(process.argv[2]).filter(file => file.endsWith(".tgz"))
  .map(file => resolve(process.argv[2], file));
assert.equal(archives.length, 2, "expected wrapper and native tarballs");
const manifests = archives.map(file => JSON.parse(execFileSync("tar", ["-xOf", file, "package/package.json"])));
const wrapper = manifests.find(item => item.name === "@switchyard/libsy");
const native = manifests.find(item => item.name !== "@switchyard/libsy");
assert.ok(wrapper && native);
assert.equal(wrapper.private, undefined);
assert.equal(wrapper.scripts, undefined, "install must not build or download a native addon");
assert.equal(wrapper.devDependencies, undefined);
assert.equal(Object.keys(wrapper.optionalDependencies).length, 6);
assert.ok(Object.values(wrapper.optionalDependencies).every(version => version === wrapper.version));
assert.equal(wrapper.optionalDependencies[native.name], native.version);
assert.deepEqual(native.os, [process.platform]);
assert.deepEqual(native.cpu, [process.arch]);

const consumer = mkdtempSync(join(tmpdir(), "switchyard-npm-consumer-"));
const npm = process.platform === "win32" ? "npm.cmd" : "npm";
const env = { ...process.env, NODE_PATH: "", npm_config_cache: join(consumer, "cache"), npm_config_userconfig: join(consumer, ".npmrc") };
const run = promisify(execFile);
const unexpectedDownloads = [];
// Serve the unpublished tarballs through npm's normal dependency resolution.
const registry = createServer((request, response) => {
  const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname).slice(1);
  const index = manifests.findIndex(item => item.name === path);
  const archive = archives.find(file => basename(file) === path);
  if (archive) {
    response.end(readFileSync(archive));
  } else if (index !== -1) {
    const manifest = manifests[index];
    response.setHeader("Content-Type", "application/json");
    response.end(JSON.stringify({
      name: manifest.name, "dist-tags": { latest: manifest.version },
      versions: { [manifest.version]: { ...manifest, dist: {
        tarball: `http://127.0.0.1:${registry.address().port}/${basename(archives[index])}`,
        integrity: `sha512-${createHash("sha512").update(readFileSync(archives[index])).digest("base64")}`,
      } } },
    }));
  } else if (Object.hasOwn(wrapper.optionalDependencies, path)) {
    const [os, cpu, abi] = path.slice(`${wrapper.name}-`.length).split("-");
    response.setHeader("Content-Type", "application/json");
    response.end(JSON.stringify({
      name: path, "dist-tags": { latest: wrapper.version },
      versions: { [wrapper.version]: {
        name: path, version: wrapper.version, os: [os], cpu: [cpu],
        ...(abi ? { libc: [abi === "gnu" ? "glibc" : "musl"] } : {}),
        dist: { tarball: `http://127.0.0.1:${registry.address().port}/unsupported-${path.slice(1).replaceAll("/", "-")}.tgz` },
      } },
    }));
  } else {
    if (path.startsWith("unsupported-")) unexpectedDownloads.push(path);
    response.writeHead(404).end();
  }
});
try {
  await new Promise(resolve => registry.listen(0, "127.0.0.1", resolve));
  writeFileSync(join(consumer, ".npmrc"), "");
  writeFileSync(join(consumer, "package.json"), JSON.stringify({
    name: "switchyard-consumer", version: "0.0.0", private: true, type: "module",
    dependencies: { [wrapper.name]: wrapper.version },
  }));
  for (const command of ["install", "ci"]) {
    const { stdout } = await run(npm, [
      command, ...(command === "ci" ? ["--offline"] : []),
      `--registry=http://127.0.0.1:${registry.address().port}`, "--fetch-retries=0",
      "--omit=dev", "--ignore-scripts", "--no-audit", "--no-fund",
    ], { cwd: consumer, env });
    process.stdout.write(stdout);
  }
  assert.deepEqual(unexpectedDownloads, [], "npm must skip incompatible platform binaries");
  const installed = join(consumer, "node_modules/@switchyard/libsy");
  assert.equal(lstatSync(installed).isSymbolicLink(), false);
  assert.equal(existsSync(join(installed, "dist/switchyard.node")), false);
  for (const file of ["LICENSE", "NOTICE", "README.md", "dist/index.d.ts"]) {
    assert.ok(existsSync(join(installed, file)), `missing ${file}`);
  }
  execFileSync(process.execPath, ["--input-type=module", "--eval", `
    import assert from "node:assert/strict";
    import { AlgorithmFactory, CompositeRouter, Step, TranslationEngine, WireFormat } from "@switchyard/libsy";
    assert.equal(typeof CompositeRouter.create, "function");
    const { request } = new TranslationEngine().decodeRequest(WireFormat.OPENAI_CHAT, {
      messages: [{ role: "user", content: "Hello" }],
    });
    assert.equal(request.messages[0].content[0].text, "Hello");
    const routes = AlgorithmFactory.fromToml(\`
      schema_version = 1
      [llm_clients.answers]
      format = "openai_chat"
      base_url = "https://example.test/v1"
      [targets.fast]
      id = "upstream/fast"
      llm_client = "answers"
      [routes.main]
      id = "main"
      type = "passthrough"
      target = "fast"
    \`).build();
    const steps = await Array.fromAsync(routes.main.runStream(request));
    assert.equal(steps.length, 1);
    assert.ok(steps[0] instanceof Step.Done);
    assert.deepEqual(steps[0].outcome.selected_model_ids, ["fast"]);
  `], { cwd: consumer, env, stdio: "inherit" });

  const fixture = join(consumer, "consumer.mts");
  writeFileSync(fixture, `
    import { AlgorithmFactory, Step, TranslationEngine } from "@switchyard/libsy";
    const { request } = new TranslationEngine().decodeRequest("openai_chat", {});
    for await (const step of AlgorithmFactory.fromToml("").build().main.runStream(request)) {
      if (step instanceof Step.Done) console.log(step.outcome.selected_model_ids);
    }
  `);
  const compiler = fileURLToPath(new URL("../node_modules/typescript/bin/tsc", import.meta.url));
  execFileSync(process.execPath, [compiler, "--module", "NodeNext", "--target", "ES2023", "--strict", "--skipLibCheck", "--noEmit", fixture], {
    cwd: consumer, env, stdio: "inherit",
  });

  const nativeDirectory = join(consumer, "node_modules", native.name);
  const importFailure = () => spawnSync(process.execPath, ["--input-type=module", "--eval", 'await import("@switchyard/libsy")'], {
    cwd: consumer, env, encoding: "utf8",
  });
  renameSync(nativeDirectory, `${nativeDirectory}.disabled`);
  let failure = importFailure();
  assert.notEqual(failure.status, 0);
  assert.match(failure.stderr, /optional dependencies enabled/);
  renameSync(`${nativeDirectory}.disabled`, nativeDirectory);
  writeFileSync(join(nativeDirectory, "switchyard.node"), "invalid native addon");
  failure = importFailure();
  assert.notEqual(failure.status, 0);
  assert.match(failure.stderr, /ERR_DLOPEN_FAILED/);
  console.log(`Clean npm install, routing, translation, and types passed for ${native.name}`);
} finally {
  await new Promise(resolve => registry.close(resolve));
  rmSync(consumer, { recursive: true, force: true });
}
