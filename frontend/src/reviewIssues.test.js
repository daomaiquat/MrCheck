import assert from "node:assert/strict";
import { test } from "node:test";
import { applyIssues } from "./applyIssues.js";
import { chooseAlternative, grammarStatusText, mergeReviewIssues, spansConflict } from "./reviewIssues.js";

const spell = { id: "s", category: "spelling", span: [4, 6], wrong: "đã", right: "đang", application: "verbatim" };
const grammar = { id: "g", category: "grammar", span: [4, 9], wrong: "đã đã", right: "đã", application: "verbatim" };

test("initial suggestions are applied and competing spans stay separate", () => {
  const review = mergeReviewIssues([], [spell], [grammar]);
  assert.deepEqual(review.issues.map((issue) => issue.id), ["s"]);
  assert.deepEqual(review.alternatives.map((issue) => issue.id), ["g"]);
  assert.equal(review.issues[0].applied, true);
  assert.equal(review.alternatives[0].applied, false);
  assert.equal(applyIssues("Tôi đã đã học.", review.issues, { isApplied: (issue) => issue.applied }), "Tôi đang đã học.");
});

test("late results preserve accepted edits and custom replacements", () => {
  const previous = [{ ...grammar, applied: true, customRight: "vừa" }];
  const review = mergeReviewIssues(previous, [spell], [grammar]);
  assert.equal(review.issues[0].id, "g");
  assert.equal(review.issues[0].customRight, "vừa");
  assert.equal(review.alternatives[0].id, "s");
});

test("explicit undo is preserved instead of applying the same suggestion again", () => {
  const review = mergeReviewIssues([{ ...spell, applied: false, customRight: null }], [spell], []);
  assert.equal(review.issues[0].applied, false);
  assert.equal(applyIssues("Tôi đã đã học.", review.issues, { isApplied: (issue) => issue.applied }), "Tôi đã đã học.");
});

test("switching alternatives removes the whole dependent spelling group", () => {
  const second = { ...spell, id: "s2", span: [10, 13] };
  const decisions = [{ issue_groups: [["s", "s2"]] }];
  const review = mergeReviewIssues([], [spell, second], [grammar], decisions);
  const chosen = chooseAlternative(review, "g", decisions);
  assert.deepEqual(chosen.issues.map((issue) => issue.id), ["g"]);
  assert.equal(chosen.issues[0].applied, true);
  assert.deepEqual(chosen.alternatives.map((issue) => issue.id), ["s", "s2"]);
  const restored = chooseAlternative(chosen, "s", decisions);
  assert.deepEqual(restored.issues.map((issue) => issue.id), ["s", "s2"]);
});

test("late conflicting grammar preserves a complete spelling group as alternatives", () => {
  const second = { ...spell, id: "s2", span: [10, 13] };
  const decisions = [{ issue_groups: [["s", "s2"]] }];
  const review = mergeReviewIssues([{ ...grammar, applied: true }], [spell, second], [grammar], decisions);
  assert.deepEqual(review.issues.map((issue) => issue.id), ["g"]);
  assert.deepEqual(review.alternatives.map((issue) => issue.id), ["s", "s2"]);
});

test("insertions at edit edges conflict; adjacent replacements do not", () => {
  assert.equal(spansConflict([2, 4], [4, 4]), true);
  assert.equal(spansConflict([4, 4], [2, 4]), true);
  assert.equal(spansConflict([2, 4], [4, 6]), false);
});

test("token deletion includes the whitespace it consumes when checking conflicts", () => {
  const deletion = { id: "d", category: "spelling", span: [0, 1], right: "" };
  const replacement = { id: "r", category: "grammar", span: [1, 3], right: " c", application: "verbatim" };
  const review = mergeReviewIssues([], [deletion], [replacement]);
  assert.deepEqual(review.issues.map((issue) => issue.id), ["d"]);
  assert.deepEqual(review.alternatives.map((issue) => issue.id), ["r"]);
});

test("missing key, partial results and timeout remain explicit states", () => {
  assert.match(grammarStatusText(null), /Đang kiểm tra/);
  assert.equal(grammarStatusText({ status: "not_applicable" }), null);
  for (const status of ["partial", "unavailable", "timeout"]) {
    assert.equal(grammarStatusText({ status, message: "Chưa kiểm tra đầy đủ." }), "Chưa kiểm tra đầy đủ.");
  }
});

test("completed review with filtered proposals keeps the completed status message", () => {
  const meta = { status: "complete", chunks_checked: 1, chunks_total: 1, rejected_edits: 1,
    message: "Đã kiểm tra ngữ pháp tiếng Việt. Đã bỏ qua 1 đề xuất không phù hợp." };
  assert.equal(grammarStatusText(meta), meta.message);
  assert.equal(meta.status, "complete");
});
