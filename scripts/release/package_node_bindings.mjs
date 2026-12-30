// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

const platforms = [
  "linux-x64-gnu", "linux-arm64-gnu", "linux-x64-musl", "linux-arm64-musl",
  "darwin-x64", "darwin-arm64",
];
const [platform, destination = "dist/node"] = process.argv.slice(2);
if (!platforms.includes(platform)) throw new Error(`Expected a platform: ${platforms.join(", ")}`);

const root = fileURLToPath(new URL("../../", import.meta.url));
const source = join(root, "bindings/typescript");
const metadata = JSON.parse(readFileSync(join(source, "package.json"), "utf8"));
const output = resolve(destination, platform);
const staging = mkdtempSync(join(tmpdir(), "switchyard-npm-"));
const npm = process.platform === "win32" ? "npm.cmd" : "npm";

function pack(directory, manifest) {
  mkdirSync(directory, { recursive: true });
  writeFileSync(join(directory, "package.json"), `${JSON.stringify(manifest, null, 2)}\n`);
  for (const file of ["LICENSE", "NOTICE"]) copyFileSync(join(root, file), join(directory, file));
  execFileSync(npm, ["pack", "--ignore-scripts", "--pack-destination", output], {
    cwd: directory, stdio: "inherit",
  });
}

try {
  mkdirSync(output, { recursive: true });
  const native = join(staging, "native");
  mkdirSync(native);
  copyFileSync(join(source, "dist/switchyard.node"), join(native, "switchyard.node"));
  const [os, cpu, abi] = platform.split("-");
  pack(native, {
    name: `${metadata.name}-${platform}`, version: metadata.version,
    description: `${metadata.description} (${platform})`, license: metadata.license,
    repository: metadata.repository, engines: metadata.engines,
    main: "switchyard.node", files: ["switchyard.node", "LICENSE", "NOTICE"],
    os: [os], cpu: [cpu], ...(abi ? { libc: [abi === "gnu" ? "glibc" : "musl"] } : {}),
    publishConfig: { access: "public" },
  });

  const wrapper = join(staging, "wrapper");
  mkdirSync(join(wrapper, "dist"), { recursive: true });
  for (const file of readdirSync(join(source, "dist"))) {
    if (file.endsWith(".js") || file.endsWith(".d.ts")) {
      copyFileSync(join(source, "dist", file), join(wrapper, "dist", file));
    }
  }
  copyFileSync(join(source, "README.md"), join(wrapper, "README.md"));
  const { private: _, scripts, devDependencies, ...published } = metadata;
  pack(wrapper, {
    ...published,
    optionalDependencies: Object.fromEntries(platforms.map(name => [`${metadata.name}-${name}`, metadata.version])),
    publishConfig: { access: "public" },
  });
} finally {
  rmSync(staging, { recursive: true, force: true });
}
