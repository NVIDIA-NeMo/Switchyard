// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);

/** Load a source-built addon or the platform package selected by npm. */
export function loadNative(): unknown {
  const local = fileURLToPath(new URL("./switchyard.node", import.meta.url));
  if (existsSync(local)) return require(local);

  const base = `@switchyard/libsy-${process.platform}-${process.arch}`;
  let name = base;
  if (process.platform === "linux") {
    const { header } = process.report.getReport() as { header: { glibcVersionRuntime?: string } };
    name += header.glibcVersionRuntime ? "-gnu" : "-musl";
  }
  let path: string;
  try {
    path = require.resolve(name);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "MODULE_NOT_FOUND") throw error;
    throw new Error(`No Switchyard addon for ${process.platform}/${process.arch}. Install @switchyard/libsy with optional dependencies enabled.`);
  }
  const { version } = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
  const native = JSON.parse(readFileSync(join(dirname(path), "package.json"), "utf8"));
  if (native.version !== version) {
    throw new Error(`${name} version ${native.version} does not match @switchyard/libsy ${version}. Reinstall with optional dependencies enabled.`);
  }
  return require(path);
}
