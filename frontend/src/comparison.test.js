import test from "node:test";
import assert from "node:assert/strict";
import { applyIssues } from "./applyIssues.js";
import { comparisonRows, comparisonSegments } from "./comparison.js";

const edit = (span, right, extra = {}) => ({ id: "one", span, right, applied: true, ...extra });
for (const [name, source, issues] of [
  ["Unicode code points", "😀 Tôi đọc xách.", [edit([10, 14], "sách", { application: "verbatim" })]],
  ["token insertion", "I saw movie.", [edit([6, 6], "a")]],
  ["token deletion", "I saw the the movie.", [edit([10, 13], "")]],
  ["verbatim whitespace", "  xai \n\n câu.", [edit([2, 5], "sai", { application: "verbatim" })]],
  ["undone insertion", "I saw movie.", [edit([6, 6], "a", { applied: false })]],
  ["custom replacement", "a b", [edit([2, 3], "c", { customRight: "d" })]],
  ["empty custom replacement", "a b", [edit([2, 3], "c", { customRight: "" })]],
  ["cross paragraph replacement", "one\n\ntwo", [edit([0, 8], "three", { application: "verbatim" })]],
]) {
  test(`comparison preserves original and correction: ${name}`, () => {
    const segments = comparisonSegments(source, issues);
    assert.equal(segments.map((segment) => segment.before).join(""), source);
    const expected = applyIssues(source, issues, {
      isApplied: (issue) => issue.applied, rightOf: (issue) => issue.customRight ?? issue.right,
    });
    assert.equal(segments.map((segment) => segment.after).join(""), expected);
    const rows = comparisonRows(source, issues).flat();
    assert.equal(rows.map((segment) => segment.before).join(""), source);
    assert.equal(rows.map((segment) => segment.after).join(""), expected);
  });
}
test("paragraphs remain aligned after a deletion next to the separator", () => {
  const rows = comparisonRows("one bad\n\ntwo", [edit([4, 7], "")]);
  assert.equal(rows.flat().map((part) => part.after).join(""), "one \ntwo");
});
