// The vendored ui-kit copy is pinned to its source. `npm run sync:kit` (from
// extensions/) rewrites ui-kit.ts; this test is what makes a forgotten sync a
// failing test instead of two divergent copies. ui-kit/README.md: vendoring.
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const here = dirname(fileURLToPath(import.meta.url));
const vendored = join(here, "..", "ui-kit.ts");
const source = join(here, "..", "..", "ui-kit", "kit.ts");

const sha = (path: string) => createHash("sha256").update(readFileSync(path)).digest("hex");

describe("vendored ui-kit copy", () => {
  it("matches the kit source byte for byte", () => {
    if (!existsSync(source)) return; // a published clone of this extension: the copy is the source
    expect(existsSync(vendored), "ui-kit.ts is missing — run npm run sync:kit").toBe(true);
    expect(sha(vendored), "ui-kit.ts is stale — run npm run sync:kit").toBe(sha(source));
  });
});
