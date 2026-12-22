import assert from "node:assert/strict";
import { test } from "node:test";
import { processDocument } from "./processDocument.js";
import { applyIssues } from "./applyIssues.js";

const text = "Tôi đã đã học.";
const source = { text, mode: "edit_qwen" };
const spelling = { original_text: text, lang: "vi", meta: { sentence_decisions: [] }, issues: [] };
const grammar = { original_text: text, meta: { status: "complete", message: "Done" }, issues: [
  { id: "g", category: "grammar", wrong: "đã đã", right: "đã", span: [4, 9], application: "verbatim" },
] };
function services(overrides = {}) {
  return { detect: async () => ({ lang: "vi" }), fallbackDetect: () => "vi",
    checkSpelling: async () => spelling, checkGrammar: async () => grammar, ...overrides };
}

test("processing waits for both parallel checks and returns an already corrected document", async () => {
  let spellingStarted = false, grammarStarted = false, release;
  const barrier = new Promise((resolve) => { release = resolve; });
  const progress = [];
  const job = processDocument(source, services({
    checkSpelling: async (...args) => { spellingStarted = true; assert.equal(args[4], false); await barrier; return spelling; },
    checkGrammar: async () => { grammarStarted = true; await barrier; return grammar; },
    onProgress: (value) => progress.push(value),
  }));
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(spellingStarted && grammarStarted, true);
  let finished = false;
  job.then(() => { finished = true; });
  assert.equal(finished, false);
  release();
  const result = await job;
  assert.equal(result.hasResult, true);
  assert.equal(result.review.issues[0].applied, true);
  assert.equal(applyIssues(text, result.review.issues, { isApplied: (issue) => issue.applied }), "Tôi đã học.");
  assert.equal(progress.at(-1).spelling, "complete");
  assert.equal(progress.at(-1).grammar, "complete");
});

test("unavailable grammar does not discard a completed spelling result", async () => {
  const result = await processDocument(source, services({ checkGrammar: async () => ({ issues: [],
    meta: { status: "unavailable", message: "No key" } }) }));
  assert.equal(result.hasResult, true);
  assert.equal(result.spellingStatus, "complete");
  assert.equal(result.grammarMeta.status, "unavailable");
});

test("grammar can provide a result when the local model is unavailable", async () => {
  const result = await processDocument(source, services({ checkSpelling: async () => { throw Error("Local unavailable"); } }));
  assert.equal(result.hasResult, true);
  assert.equal(result.spellingStatus, "unavailable");
  assert.equal(result.data.original_text, text);
  assert.equal(result.review.issues[0].applied, true);
});

test("both branches unavailable leaves the user on the processing error screen", async () => {
  const unavailable = async () => { throw Error("Unavailable"); };
  const result = await processDocument(source, services({ checkSpelling: unavailable, checkGrammar: unavailable }));
  assert.equal(result.hasResult, false);
});

test("English uses one correction request and skips the Vietnamese grammar API", async () => {
  const result = await processDocument({ ...source, lang: "en" }, services({
    detect: () => assert.fail("Language already known"),
    checkGrammar: () => assert.fail("English must not call Vietnamese LLM"),
    checkSpelling: async () => ({ ...spelling, lang: "en" }),
  }));
  assert.equal(result.grammarMeta.status, "not_applicable");
});

test("language detection failure uses the local fallback", async () => {
  const result = await processDocument(source, services({ detect: async () => { throw Error("Offline"); } }));
  assert.equal(result.data.lang, "vi");
  assert.equal(result.hasResult, true);
});

test("cancelling during detection does not start correction requests", async () => {
  const controller = new AbortController();
  await assert.rejects(processDocument(source, services({ signal: controller.signal,
    detect: async () => { controller.abort(); throw new DOMException("Cancelled", "AbortError"); },
    checkSpelling: () => assert.fail("Cancelled"), checkGrammar: () => assert.fail("Cancelled"),
  })), { name: "AbortError" });
});

test("late results after cancellation cannot complete or update progress", async () => {
  const controller = new AbortController();
  const progress = [];
  let finish;
  const pending = new Promise((resolve) => { finish = resolve; });
  const job = processDocument(source, services({ signal: controller.signal,
    onProgress: (value) => progress.push(value), checkSpelling: async () => { await pending; return spelling; },
    checkGrammar: async () => { await pending; return grammar; },
  }));
  await new Promise((resolve) => setImmediate(resolve));
  const updates = progress.length;
  controller.abort(); finish();
  await assert.rejects(job, { name: "AbortError" });
  assert.equal(progress.length, updates);
});
