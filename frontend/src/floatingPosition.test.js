import test from "node:test";
import assert from "node:assert/strict";
import { floatingPosition } from "./floatingPosition.js";

const bounds = { left: 20, top: 100, right: 1000, bottom: 800 };
test("places a suggestion below a visible word without moving the document", () => {
  const position = floatingPosition({ left: 200, top: 220, bottom: 250 }, { width: 396, height: 300 }, bounds);
  assert.equal(position.top, 260);
  assert.equal(position.left, 200);
  assert.equal(position.placement, "bottom");
});
test("flips above a word near the bottom of the reader", () => {
  const position = floatingPosition({ left: 200, top: 700, bottom: 730 }, { width: 396, height: 300 }, bounds);
  assert.equal(position.top, 390);
  assert.equal(position.placement, "top");
});
test("keeps a popup inside the right edge of the document", () => {
  const position = floatingPosition({ left: 950, top: 220, bottom: 250 }, { width: 396, height: 300 }, bounds);
  assert.equal(position.left + position.width, bounds.right);
});
test("fits a short viewport and oversized content without hiding footer controls", () => {
  const shortBounds = { left: 12, top: 140, right: 800, bottom: 340 };
  const position = floatingPosition({ left: 0, top: 200, bottom: 230 }, { width: 396, height: 600 }, shortBounds);
  assert.equal(position.top, shortBounds.top);
  assert.equal(position.left, shortBounds.left);
  assert.equal(position.maxHeight, 200);
});
