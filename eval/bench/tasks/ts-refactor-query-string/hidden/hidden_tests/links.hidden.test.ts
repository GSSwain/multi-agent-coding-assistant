import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { ordersUrl } from "../src/orders.ts";
import { searchUrl } from "../src/search.ts";
import { usersUrl } from "../src/users.ts";

async function buildQuery(params: Record<string, string | number | undefined>): Promise<string> {
  // Imported here so the other tests still run when the file is missing.
  const path = "../src/query.ts";
  return (await import(path)).buildQuery(params);
}

test("builds a query in the order given", async () => {
  assert.equal(await buildQuery({ b: "x", a: 2 }), "?b=x&a=2");
});

test("skips undefined but keeps empty text and 0", async () => {
  assert.equal(await buildQuery({ a: undefined, b: "", c: 0 }), "?b=&c=0");
});

test("returns empty text when nothing is left", async () => {
  assert.equal(await buildQuery({}), "");
  assert.equal(await buildQuery({ a: undefined }), "");
});

test("encodes names and values", async () => {
  assert.equal(await buildQuery({ "a b": "c&d=é" }), "?a%20b=c%26d%3D%C3%A9");
});

for (const name of ["users", "orders", "search"]) {
  test(`${name}.ts uses the shared function`, () => {
    const source = readFileSync(new URL(`../src/${name}.ts`, import.meta.url), "utf8");
    assert.match(source, /\bbuildQuery\(/);
    assert.match(source, /from\s+["']\.\/query\.ts["']/);
    assert.doesNotMatch(source, /encodeURIComponent|URLSearchParams/);
  });
}

test("addresses are unchanged", () => {
  assert.equal(usersUrl({ name: "Ann Lee" }), "/users?name=Ann%20Lee");
  assert.equal(ordersUrl(1, { page: 0 }), "/customers/1/orders?page=0");
  assert.equal(searchUrl("a+b", { sort: "new" }), "/search?q=a%2Bb&sort=new");
});
