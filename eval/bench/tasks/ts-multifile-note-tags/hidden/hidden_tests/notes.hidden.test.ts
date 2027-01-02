import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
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

test("tags are saved and loaded", () => {
  new Store(path).add("a", ["home", "shop"]);
  assert.deepEqual(JSON.parse(readFileSync(path, "utf8"))[0].tags, ["home", "shop"]);
  assert.deepEqual(new Store(path).load()[0].tags, ["home", "shop"]);
});

test("tags are empty by default", () => {
  assert.deepEqual(new Store(path).add("a").tags, []);
});

test("tags are cleaned and keep their order", () => {
  const note = new Store(path).add("a", [" Work ", "home", "WORK", "Home "]);
  assert.deepEqual(note.tags, ["work", "home"]);
});

test("an empty tag is rejected and nothing is saved", () => {
  const store = new Store(path);
  assert.throws(() => store.add("a", ["home", "  "]), Error);
  assert.deepEqual(store.load(), []);
});

test("old files still load", () => {
  writeFileSync(path, '[{"id": 1, "text": "old"}]');
  assert.deepEqual(new Store(path).load()[0].tags, []);
  assert.deepEqual(run("list").lines, ["1: old"]);
  assert.deepEqual(run("list", "--tag", "home"), { code: 0, lines: [] });
});

test("add accepts several tags and list shows them", () => {
  const added = run("add", "Buy milk", "--tag", "home", "--tag", "Shop");
  assert.deepEqual(added, { code: 0, lines: ["Added 1: Buy milk"] });
  run("add", "Call Ann");
  assert.deepEqual(run("list").lines, ["1: Buy milk [home, shop]", "2: Call Ann"]);
});

test("list shows only notes with the tag", () => {
  run("add", "one", "--tag", "home");
  run("add", "two", "--tag", "homework");
  run("add", "three", "--tag", "work", "--tag", "home");
  const expected = { code: 0, lines: ["1: one [home]", "3: three [work, home]"] };
  assert.deepEqual(run("list", "--tag", "home"), expected);
  assert.deepEqual(run("list", "--tag", " HOME "), expected);
});

test("list with several tags needs all of them", () => {
  run("add", "one", "--tag", "home");
  run("add", "two", "--tag", "work", "--tag", "home");
  assert.deepEqual(run("list", "--tag", "home", "--tag", "work").lines, ["2: two [work, home]"]);
});

test("the command line rejects an empty tag", () => {
  // Checks the option itself first, so this fails before the option exists.
  assert.equal(run("add", "a", "--tag", "home").code, 0);
  assert.equal(run("add", "b", "--tag", " ").code, 2);
  assert.deepEqual(new Store(path).load().map((note) => note.text), ["a"]);
});
