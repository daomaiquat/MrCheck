const API_BASE = import.meta.env.VITE_API_BASE || "";

async function postJson(path, body, signal) {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data && data.detail ? data.detail : `Lỗi HTTP ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

export function detectLanguage(text, signal) {
  return postJson("/api/detect", { text }, signal);
}

export function checkText(text, lang = null, signal, viMode = "edit_qwen", viGrammar = true) {
  return postJson("/api/check", { text, ...(lang ? { lang } : {}), vi_mode: viMode, vi_grammar: viGrammar }, signal);
}

export function checkGrammar(text, lang = null, signal) {
  return postJson("/api/check/grammar", { text, ...(lang ? { lang } : {}) }, signal);
}

export async function importWord(file, signal) {
  const body = new FormData();
  body.append("file", file);
  const response = await fetch(`${API_BASE}/api/import/word`, { method: "POST", body, signal });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(data?.detail || `Không đọc được tệp Word (HTTP ${response.status}).`);
  return data;
}
