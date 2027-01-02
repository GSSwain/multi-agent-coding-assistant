import assert from "node:assert/strict";
import { test } from "node:test";

import { parseCsv } from "../src/csv.ts";

test("removes the surrounding quotes", () => {
  assert.deepEqual(parseCsv('"a","b"\n"",c'), [["a", "b"], ["", "c"]]);
});

test("keeps commas inside quotes", () => {
  assert.deepEqual(parseCsv('"Smith, Ann",42'), [["Smith, Ann", "42"]]);
});

test("keeps line breaks inside quotes", () => {
  assert.deepEqual(parseCsv('"a\nb",c\n"d\r\ne",f\r\n'), [["a\nb", "c"], ["d\r\ne", "f"]]);
});

test("doubled quotes become one quote", () => {
  assert.deepEqual(parseCsv('"say ""hi""",""""'), [['say "hi"', '"']]);
});

test("quotes inside an unquoted field are ordinary characters", () => {
  assert.deepEqual(parseCsv('5" pipe,a"b"'), [['5" pipe', 'a"b"']]);
});

test("a field that is never closed is an error", () => {
  assert.throws(() => parseCsv('a,"b\nc'), Error);
  assert.throws(() => parseCsv('"'), Error);
  assert.throws(() => parseCsv('"a""'), Error);
});

test("text after a closing quote is an error", () => {
  assert.throws(() => parseCsv('"a"b,c'), Error);
  assert.throws(() => parseCsv('"a" ,c'), Error);
});

test("quoted fields work at the end of rows and text", () => {
  assert.deepEqual(parseCsv('a,"b"\n\n"c",\n'), [["a", "b"], [""], ["c", ""]]);
  assert.deepEqual(parseCsv('"a",'), [["a", ""]]);
});
