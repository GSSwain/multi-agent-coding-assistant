import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, test } from "node:test";

import { main } from "../src/cli.ts";
import { Store } from "../src/store.ts";

let folder: string;
let path: string;

beforeEach(() => {
  folder = mkdtempSync(join(tmpdir(), "notes-"));
  path = join(folder, "notes.json");
});

afterEach(() => {
  rmSync(folder, { recursive: true });
});

function run(...args: string[]): { code: number; lines: string[] } {
  const lines: string[] = [];
  const code = main(["--file", path, ...args], (line) => lines.push(line));
  return { code, lines };
}

test("a missing file has no notes", () => {
  assert.deepEqual(new Store(path).load(), []);
});

test("ids increase", () => {
  const store = new Store(path);
  assert.deepEqual([store.add("a").id, store.add("b").id], [1, 2]);
});

test("add prints the note", () => {
  assert.deepEqual(run("add", "Buy milk"), { code: 0, lines: ["Added 1: Buy milk"] });
});

test("list prints every note", () => {
  run("add", "one");
  run("add", "two");
  assert.deepEqual(run("list"), { code: 0, lines: ["1: one", "2: two"] });
});

test("wrong use gives exit code 2", () => {
  assert.equal(run("remove").code, 2);
  assert.equal(run("list", "--unknown").code, 2);
});
