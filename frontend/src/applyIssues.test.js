import assert from "node:assert/strict";
import { test } from "node:test";
import { applyIssues, segmentize, toggleIssueGroup } from "./applyIssues.js";

test("H1 verbatim insert/delete preserve whitespace and Unicode code point offsets", () => {
  const text = "😀 Tôi  học.  ";
  const issue = { span: [5, 5], right: " đi", application: "verbatim" };
  assert.equal(applyIssues(text, [issue]), "😀 Tôi đi  học.  ");
  assert.equal(applyIssues(text, [issue], { isApplied: () => false }), text);
  const deletion = { span: [5, 7], right: "", application: "verbatim" };
  assert.equal(applyIssues(text, [deletion]), "😀 Tôihọc.  ");
  assert.equal(segmentize(text, [deletion])[1].text, "  ");
});

test("legacy token insertion still supplies spaces", () => {
  assert.equal(applyIssues("I saw movie.", [{ span: [6, 6], right: "a" }]), "I saw a movie.");
  assert.equal(applyIssues("I saw the the movie.", [{ span: [10, 13], right: "" }]), "I saw the movie.");
});

test("MVP undo toggles a dependent group together and preserves the original paragraph", () => {
  const text = "😀 em  đoc sach.";
  const issues = [
    { id: "first", applied: true, span: [6, 9], right: "đọc", application: "verbatim" },
    { id: "second", applied: true, span: [10, 14], right: "sách", application: "verbatim" },
  ];
  const decisions = [{ issue_groups: [["first", "second"]] }];
  const apply = (current) => applyIssues(text, current, { isApplied: (issue) => issue.applied });
  assert.equal(apply(issues), "😀 em  đọc sách.");
  const undone = toggleIssueGroup(issues, "second", decisions);
  assert.equal(apply(undone), text);
  assert.equal(apply(toggleIssueGroup(undone, "first", decisions)), "😀 em  đọc sách.");
});
