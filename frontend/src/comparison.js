/** Paired segments using Python code-point spans and applyIssues spacing rules. */
export function comparisonSegments(text, issues) {
  const chars = Array.from(text);
  const segments = [];
  let cursor = 0;
  for (const issue of [...issues].sort((a, b) => a.span[0] - b.span[0] || a.span[1] - b.span[1])) {
    let [start, end] = issue.span;
    if (start < cursor) continue;
    if (start > cursor) {
      const content = chars.slice(cursor, start).join("");
      segments.push({ before: content, after: content, issue: null });
    }
    let replacement = issue.customRight ?? issue.right;
    if (issue.applied === false) replacement = chars.slice(start, end).join("");
    else if (issue.application !== "verbatim") {
      if (!replacement && start < end && end < chars.length && /\s/.test(chars[end])) end += 1;
      if (start === end && replacement) {
        replacement = (start > 0 && !/\s/.test(chars[start - 1]) ? " " : "") + replacement
          + (start < chars.length && !/\s/.test(chars[start]) ? " " : "");
      }
    }
    segments.push({ before: chars.slice(start, end).join(""), after: replacement, issue });
    cursor = end;
  }
  const tail = chars.slice(cursor).join("");
  segments.push({ before: tail, after: tail, issue: null });
  return segments;
}

/** Keep edits crossing a paragraph boundary intact in one aligned row. */
export function comparisonRows(text, issues) {
  const rows = [[]];
  for (const segment of comparisonSegments(text, issues)) {
    if (segment.issue) { rows.at(-1).push(segment); continue; }
    const pieces = segment.before.split(/(\n\s*\n)/u);
    for (let index = 0; index < pieces.length; index += 1) {
      const content = pieces[index];
      if (content) rows.at(-1).push({ before: content, after: content, issue: null, paragraphBreak: index % 2 === 1 });
      if (index % 2 === 1) rows.push([]);
    }
  }
  return rows.filter((row) => row.length > 0);
}
