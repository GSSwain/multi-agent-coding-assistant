import assert from "node:assert/strict";
import { test } from "node:test";

import { ordersUrl } from "../src/orders.ts";
import { searchUrl } from "../src/search.ts";
import { usersUrl } from "../src/users.ts";

test("no filter gives a plain address", () => {
  assert.equal(usersUrl(), "/users");
  assert.equal(ordersUrl(7), "/customers/7/orders");
});

test("filters are added in order", () => {
  assert.equal(usersUrl({ role: "admin", name: "Ann" }), "/users?name=Ann&role=admin");
  assert.equal(ordersUrl(7, { status: "open", page: 2 }), "/customers/7/orders?status=open&page=2");
});

test("special characters are encoded", () => {
  assert.equal(searchUrl("salt & pepper"), "/search?q=salt%20%26%20pepper");
});

test("empty text and 0 are kept", () => {
  assert.equal(searchUrl("", { limit: 0 }), "/search?q=&limit=0");
});
