import assert from "node:assert/strict";
import { test } from "node:test";

import { compareVersions, latest, sortVersions } from "../src/versions.ts";

test("equal versions compare as 0", () => {
  assert.equal(compareVersions("1.2.3", "1.2.3"), 0);
});

test("sorts from oldest to newest", () => {
  assert.deepEqual(sortVersions(["2.0.0", "1.0.0", "1.5.0"]), ["1.0.0", "1.5.0", "2.0.0"]);
});

test("an empty list has no latest version", () => {
  assert.equal(latest([]), undefined);
});
