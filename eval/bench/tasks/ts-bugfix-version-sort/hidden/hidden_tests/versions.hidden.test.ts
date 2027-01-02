import assert from "node:assert/strict";
import { test } from "node:test";

import { compareVersions, latest, sortVersions } from "../src/versions.ts";

test("10 is newer than 9 in every part", () => {
  assert.equal(latest(["1.9.0", "1.10.0"]), "1.10.0");
  assert.equal(latest(["9.0.0", "10.0.0"]), "10.0.0");
  assert.equal(latest(["1.0.10", "1.0.9"]), "1.0.10");
});

test("compares in both directions", () => {
  assert.ok(compareVersions("1.9.0", "1.10.0") < 0);
  assert.ok(compareVersions("1.10.0", "1.9.0") > 0);
});

test("earlier parts matter more", () => {
  assert.ok(compareVersions("2.0.0", "1.99.99") > 0);
});

test("missing parts count as 0", () => {
  assert.equal(compareVersions("1.2", "1.2.0"), 0);
  assert.equal(compareVersions("1.0.0", "1"), 0);
  assert.ok(compareVersions("1.2.1", "1.2") > 0);
  assert.ok(compareVersions("1.2", "1.2.1") < 0);
});

test("sorts a mixed list", () => {
  const sorted = sortVersions(["1.10.0", "1.2", "1.9.3", "0.20.0"]);
  assert.deepEqual(sorted, ["0.20.0", "1.2", "1.9.3", "1.10.0"]);
});

test("does not change the given list", () => {
  const versions = ["2.0.0", "1.0.0"];
  sortVersions(versions);
  assert.deepEqual(versions, ["2.0.0", "1.0.0"]);
});
