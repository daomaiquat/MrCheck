import { mergeReviewIssues } from "./reviewIssues.js";

function checkCancelled(signal) {
  if (signal?.aborted) throw new DOMException("Document processing cancelled", "AbortError");
}

/** One processing job; results are handed to the result route without re-fetching. */
export async function processDocument({ text, lang, mode }, services) {
  const { detect, fallbackDetect, checkSpelling, checkGrammar, onProgress = () => {}, signal } = services;
  const progress = { language: "running", spelling: "waiting", grammar: "waiting" };
  const report = (update) => {
    checkCancelled(signal);
    Object.assign(progress, update);
    onProgress({ ...progress });
  };
  checkCancelled(signal);
  report({});
  if (!["vi", "en"].includes(lang)) {
    try { lang = (await detect(text, signal)).lang; }
    catch (error) {
      checkCancelled(signal);
      lang = fallbackDetect(text);
    }
  }
  checkCancelled(signal);
  report({ language: "complete", lang, spelling: "running", grammar: lang === "vi" ? "running" : "skipped" });
  let spelling = null;
  let grammar = { issues: [], meta: { status: "not_applicable", message: "" } };
  let spellingError = "";
  await Promise.all([
    Promise.resolve().then(() => checkSpelling(text, lang, signal, mode, false)).then((result) => {
      checkCancelled(signal);
      spelling = result;
      report({ spelling: "complete" });
    }).catch((error) => {
      checkCancelled(signal);
      spellingError = error.message || "Chưa kiểm tra được văn bản.";
      report({ spelling: "unavailable" });
    }),
    lang === "vi" ? Promise.resolve().then(() => checkGrammar(text, lang, signal)).then((result) => {
      checkCancelled(signal);
      grammar = result;
      report({ grammar: result.meta.status });
    }).catch(() => {
      checkCancelled(signal);
      grammar = { issues: [], meta: { status: "unavailable", message: "Chưa kiểm tra được ngữ pháp tiếng Việt. Bạn có thể thử lại." } };
      report({ grammar: "unavailable" });
    }) : Promise.resolve(),
  ]);
  checkCancelled(signal);
  const data = spelling ?? {
    original_text: text, word_count: text.trim().split(/\s+/u).length,
    lang, lang_label: lang === "en" ? "English" : "Tiếng Việt", meta: { sentence_decisions: [] },
  };
  return {
    inputText: text, mode, data,
    review: mergeReviewIssues([], spelling?.issues ?? [], grammar.issues, data.meta.sentence_decisions ?? []),
    grammarMeta: grammar.meta, spellingStatus: spelling ? "complete" : "unavailable", spellingError,
    hasResult: Boolean(spelling) || ["complete", "partial"].includes(grammar.meta.status),
  };
}
