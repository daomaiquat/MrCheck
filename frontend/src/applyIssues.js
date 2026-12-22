/**
 * Bản JS của `api.text_diff.apply_issues`: áp danh sách issue theo span
 * `[start, end)` vào đoạn gốc, tái dựng bản kết quả người dùng thấy.
 * - Issue bị hoàn tác giữ nguyên văn gốc.
 * - Phép xóa (right rỗng) bỏ thêm một dấu cách theo sau nếu có.
 * - Phép chèn (span rỗng) tự thêm dấu cách hai bên khi cần.
 */
export function applyIssues(text, issues, options = {}) {
  // API spans count Unicode code points, including characters outside the BMP.
  text = Array.from(text);
  const isApplied = options.isApplied || (() => true);
  const rightOf = options.rightOf || ((issue) => issue.right);
  const sorted = [...issues].sort(
    (a, b) => a.span[0] - b.span[0] || a.span[1] - b.span[1]
  );

  const parts = [];
  let cursor = 0;
  for (const issue of sorted) {
    let [start, end] = issue.span;
    if (start < cursor) continue;

    if (!isApplied(issue)) {
      parts.push(text.slice(cursor, end).join(""));
      cursor = end;
      continue;
    }

    const replacement = rightOf(issue);
    const verbatim = issue.application === "verbatim";
    if (!verbatim && !replacement && start < end && end < text.length && /\s/.test(text[end])) {
      end += 1;
    }
    parts.push(text.slice(cursor, start).join(""));
    if (!verbatim && start === end && replacement) {
      const prefix = start > 0 && !/\s/.test(text[start - 1]) ? " " : "";
      const suffix = start < text.length && !/\s/.test(text[start]) ? " " : "";
      parts.push(prefix + replacement + suffix);
    } else {
      parts.push(replacement);
    }
    cursor = end;
  }
  parts.push(text.slice(cursor).join(""));
  return parts.join("");
}

export function toggleIssueGroup(issues, id, sentenceDecisions = []) {
  const clicked = issues.find((issue) => issue.id === id);
  if (!clicked) return issues;
  const groups = sentenceDecisions.flatMap((decision) => decision.issue_groups ?? []);
  const group = groups.find((members) => members.includes(id)) ?? [id];
  return issues.map((issue) =>
    group.includes(issue.id) ? { ...issue, applied: !clicked.applied } : issue
  );
}

/**
 * Chia đoạn gốc thành các segment để render hai khung: đoạn văn thường và
 * đoạn ứng với issue (kèm vị trí chèn khi span rỗng).
 */
export function segmentize(text, issues) {
  text = Array.from(text);
  const sorted = [...issues].sort(
    (a, b) => a.span[0] - b.span[0] || a.span[1] - b.span[1]
  );
  const segments = [];
  let cursor = 0;
  for (const issue of sorted) {
    const [start, end] = issue.span;
    if (start < cursor) continue;
    if (start > cursor) {
      segments.push({ issue: null, text: text.slice(cursor, start).join("") });
    }
    if (end > start) {
      segments.push({ issue, text: text.slice(start, end).join("") });
    } else {
      segments.push({ issue, text: "", insert: true });
    }
    cursor = Math.max(cursor, end);
  }
  segments.push({ issue: null, text: text.slice(cursor).join("") });
  return segments;
}
