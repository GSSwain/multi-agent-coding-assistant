import assert from "node:assert/strict";
import { test } from "node:test";

import { parseCsv } from "../src/csv.ts";

test("splits rows and fields", () => {
  assert.deepEqual(parseCsv("a,b\n1,2"), [["a", "b"], ["1", "2"]]);
});

test("accepts Windows line breaks", () => {
  assert.deepEqual(parseCsv("a,b\r\n1,2\r\n"), [["a", "b"], ["1", "2"]]);
});

test("keeps empty fields and blank lines", () => {
  assert.deepEqual(parseCsv(",a,\n\nb"), [["", "a", ""], [""], ["b"]]);
});

test("empty text has no rows", () => {
  assert.deepEqual(parseCsv(""), []);
});
