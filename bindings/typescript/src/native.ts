// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);

/** Load a source-built addon or the platform package selected by npm. */
export function loadNative(): unknown {
  const local = fileURLToPath(new URL("./switchyard.node", import.meta.url));
  if (existsSync(local)) return require(local);

  const base = `@switchyard/libsy-${process.platform}-${process.arch}`;
  const candidates = process.platform === "linux" ? [`${base}-gnu`, `${base}-musl`] : [base];
  for (const name of candidates) {
    let path: string;
    try {
      path = require.resolve(name);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "MODULE_NOT_FOUND") continue;
      throw error;
    }
    return require(path);
  }
  throw new Error(`No Switchyard addon for ${process.platform}/${process.arch}. Install @switchyard/libsy with optional dependencies enabled.`);
}
