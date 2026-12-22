/** All issue spans refer to the same unchanged original, in Unicode code points. */
export function spansConflict([a, b], [c, d]) {
  if (a === b || c === d) return c === d ? a <= c && c <= b : c <= a && a <= d;
  return a < d && c < b;
}

function groupFor(id, decisions) {
  return decisions.flatMap((decision) => decision.issue_groups ?? []).find((group) => group.includes(id)) ?? [id];
}

function footprint(issue) {
  const [start, end] = issue.span;
  const consumesSpace = issue.application !== "verbatim" && !issue.right && start < end;
  return [start, end + Number(consumesSpace)];
}

export function mergeReviewIssues(previous, spelling, grammar, decisions = []) {
  const existing = new Map(previous.map((issue) => [issue.id, issue]));
  const proposals = [...spelling, ...grammar].map((issue) => existing.get(issue.id)
    ?? { ...issue, applied: true, customRight: null });
  // Preserve explicit undo/custom choices when reconciling an existing review.
  proposals.sort((a, b) => Number(existing.get(b.id)?.applied === true) - Number(existing.get(a.id)?.applied === true));
  const issues = [], alternatives = [], seen = new Set();
  for (const issue of proposals) {
    if (seen.has(issue.id)) continue;
    const ids = groupFor(issue.id, decisions);
    const group = proposals.filter((item) => ids.includes(item.id));
    const conflicts = group.some((item) => issues.some((kept) => spansConflict(footprint(item), footprint(kept))));
    (conflicts ? alternatives : issues).push(...group.map((item) => conflicts ? { ...item, applied: false } : item));
    group.forEach((item) => seen.add(item.id));
  }
  return { issues: issues.sort((a, b) => a.span[0] - b.span[0] || a.span[1] - b.span[1]), alternatives };
}

export function chooseAlternative(review, id, decisions = []) {
  const selectedIds = groupFor(id, decisions);
  const selected = review.alternatives.filter((issue) => selectedIds.includes(issue.id));
  const removedIds = new Set(review.issues
    .filter((issue) => selected.some((other) => spansConflict(footprint(issue), footprint(other))))
    .flatMap((issue) => groupFor(issue.id, decisions)));
  return {
    issues: [...review.issues.filter((issue) => !removedIds.has(issue.id)),
      ...selected.map((issue) => ({ ...issue, applied: true }))]
      .sort((a, b) => a.span[0] - b.span[0] || a.span[1] - b.span[1]),
    alternatives: [...review.alternatives.filter((issue) => !selectedIds.includes(issue.id)),
      ...review.issues.filter((issue) => removedIds.has(issue.id)).map((issue) => ({ ...issue, applied: false }))],
  };
}

export function grammarStatusText(meta) {
  if (!meta) return "Đang kiểm tra ngữ pháp tiếng Việt…";
  if (meta.status === "not_applicable") return null;
  return meta.message;
}
