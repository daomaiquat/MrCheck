import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { applyIssues, toggleIssueGroup } from "../applyIssues.js";
import { comparisonRows } from "../comparison.js";
import { chooseAlternative, grammarStatusText } from "../reviewIssues.js";
import AppearancePanel from "../components/AppearancePanel.jsx";
import { Icon } from "../components/Brand.jsx";
import CorrectionPopover from "../components/CorrectionPopover.jsx";
import Dialog from "../components/Dialog.jsx";
import { readingStyle, useDisplay } from "../displaySettings.jsx";

const FILTERS = [["all", "Tất cả"], ["spelling", "Chính tả"], ["grammar", "Ngữ pháp"]];
const CATEGORY_LABELS = { spelling: "Chính tả", grammar: "Ngữ pháp" };
function stored(key) { try { return sessionStorage.getItem(key); } catch { return null; } }

export default function FixResult() {
  const [params] = useSearchParams();
  const location = useLocation();
  const navigate = useNavigate();
  const { settings } = useDisplay();
  const [status, setStatus] = useState("loading");
  const [data, setData] = useState(null);
  const [review, setReview] = useState({ issues: [], alternatives: [] });
  const { issues, alternatives } = review;
  const [grammarMeta, setGrammarMeta] = useState(null);
  const [spellingStatus, setSpellingStatus] = useState("loading");
  const [spellingError, setSpellingError] = useState("");
  const [filter, setFilter] = useState("all");
  const [selectedId, setSelectedId] = useState(null);
  const [appearanceOpen, setAppearanceOpen] = useState(false);
  const [highlight, setHighlight] = useState(true);
  const [feedback, setFeedback] = useState(null);
  const canvasRef = useRef(null);
  const lastTokenRef = useRef(null);
  const text = location.state?.text ?? stored("mrcheck_text");
  const title = location.state?.title ?? stored("mrcheck_title") ?? "Văn bản của bạn";
  const lang = params.get("lang") ?? location.state?.lang ?? stored("mrcheck_lang");
  const requestedMode = params.get("vi_mode");
  const mode = ["gector", "rerank8", "edit_logistic", "edit_qwen", "edit_llm_context"].includes(requestedMode) ? requestedMode : "edit_qwen";
  const processed = location.state?.processed;

  function setIssues(update) {
    setReview((current) => ({ ...current, issues: typeof update === "function" ? update(current.issues) : update }));
  }

  useEffect(() => {
    if (!text) { setStatus("empty"); return; }
    if (!processed || processed.inputText !== text || processed.mode !== mode
        || (["vi", "en"].includes(lang) && processed.data.lang !== lang)) {
      const query = new URLSearchParams({ vi_mode: mode });
      if (["vi", "en"].includes(lang)) query.set("lang", lang);
      navigate(`/processing?${query}`, { replace: true, state: { text, title, lang } });
      return;
    }
    setSelectedId(null); setFilter("all");
    setData(processed.data); setReview(processed.review);
    setGrammarMeta(processed.grammarMeta);
    setSpellingStatus(processed.spellingStatus); setSpellingError(processed.spellingError);
    setStatus("ready");
  }, [text, title, lang, mode, processed, navigate]);
  useEffect(() => {
    if (!feedback) return;
    const timer = setTimeout(() => setFeedback(null), 4200);
    return () => clearTimeout(timer);
  }, [feedback]);

  const selected = issues.find((issue) => issue.id === selectedId);
  const visible = useMemo(() => issues.filter((issue) => filter === "all" || issue.category === filter), [issues, filter]);
  const counts = { all: issues.length, spelling: issues.filter((issue) => issue.category === "spelling").length,
    grammar: issues.filter((issue) => issue.category === "grammar").length };
  const appliedCount = issues.filter((issue) => issue.applied).length;
  const pending = issues.filter((issue) => !issue.applied).length;
  const checking = spellingStatus === "loading" || !grammarMeta;
  const showSpellingStatus = spellingStatus !== "complete";
  const contextStatus = data?.meta?.llm_review?.status;
  const showContextFallback = ["fallback", "partial"].includes(contextStatus);
  const showGrammarStatus = !grammarMeta || !["complete", "not_applicable"].includes(grammarMeta.status);
  const selectedIndex = visible.findIndex((issue) => issue.id === selectedId);
  const ready = status === "ready";
  const resultText = useMemo(() => data ? applyIssues(data.original_text, issues, {
    isApplied: (issue) => issue.applied, rightOf: (issue) => issue.customRight ?? issue.right,
  }) : "", [data, issues]);
  const rows = useMemo(() => data ? comparisonRows(data.original_text, issues) : [], [data, issues]);

  const closeSuggestion = useCallback((restoreFocus = false) => {
    setSelectedId(null);
    if (restoreFocus && lastTokenRef.current?.isConnected) lastTokenRef.current.focus({ preventScroll: true });
  }, []);
  const selectIssue = useCallback((id, element) => {
    const token = element ?? canvasRef.current?.querySelector(`[data-issue-id="${CSS.escape(id)}"]`);
    if (!token) return;
    const area = canvasRef.current.getBoundingClientRect();
    const rect = token.getBoundingClientRect();
    // Keep the reading position stable when a visible word is clicked.
    if (rect.top < area.top + 80 || rect.bottom > area.bottom - 24) token.scrollIntoView({ block: "center", behavior: "instant" });
    lastTokenRef.current = token;
    setSelectedId(id);
  }, []);
  const step = useCallback((direction) => {
    if (!visible.length) return;
    const current = visible.findIndex((issue) => issue.id === selectedId);
    const index = current < 0 ? (direction > 0 ? 0 : visible.length - 1) : (current + direction + visible.length) % visible.length;
    selectIssue(visible[index].id);
  }, [visible, selectedId, selectIssue]);
  useEffect(() => {
    function navigate(event) {
      if (!event.altKey || event.ctrlKey || event.metaKey || appearanceOpen || event.target.closest("input, textarea, [contenteditable=true]")) return;
      if (["ArrowDown", "ArrowUp"].includes(event.key)) {
        event.preventDefault(); step(event.key === "ArrowDown" ? 1 : -1);
      }
    }
    document.addEventListener("keydown", navigate);
    return () => document.removeEventListener("keydown", navigate);
  }, [step, appearanceOpen]);

  function toggleIssue(id) {
    setIssues((current) => toggleIssueGroup(current, id, data?.meta.sentence_decisions));
  }
  function recheck() {
    navigate(`/processing?lang=${data.lang}&vi_mode=${mode}`, { replace: true, state: { text, title, lang: data.lang } });
  }
  function saveReplacement(value) {
    setIssues((current) => {
      const clicked = current.find((issue) => issue.id === selectedId);
      const applied = clicked && !clicked.applied ? toggleIssueGroup(current, selectedId, data?.meta.sentence_decisions) : current;
      return applied.map((issue) => issue.id === selectedId ? { ...issue, customRight: value, applied: true } : issue);
    });
    setFeedback({ text: "Đã lưu thay đổi của bạn.", error: false });
  }
  async function copyResult() {
    try { await navigator.clipboard.writeText(resultText); setFeedback({ text: "Đã sao chép bản đã sửa.", error: false }); }
    catch { setFeedback({ text: "Chưa sao chép được. Bạn có thể tải bản đã sửa.", error: true }); }
  }
  function download() {
    const url = URL.createObjectURL(new Blob([resultText], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a"); link.href = url; link.download = "mrcheck-da-sua.txt"; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <div className="proofreader-shell">
    <a className="skip-link" href="#reading-canvas">Đến văn bản</a>
    <header className="proofreader-header">
      <div className="workspace-breadcrumb"><Link to="/" className="back-link"><Icon>arrow_back</Icon><span>Chọn văn bản</span></Link><span className="header-divider" /><span>Trình sửa lỗi</span></div>
      <div className="workspace-actions" role="group" aria-label="Thao tác tài liệu">
        <button className="workspace-button" onClick={() => { closeSuggestion(); setAppearanceOpen(true); }} aria-label="Giao diện" aria-haspopup="dialog" aria-expanded={appearanceOpen}><Icon>palette</Icon><span>Giao diện</span></button>
        <span className="action-divider" />
        <button className="icon-button" disabled={!ready} onClick={download} aria-label="Tải bản đã sửa" title="Tải bản đã sửa (.txt)"><Icon>download</Icon></button>
        <button className="primary-button copy-result-button" aria-label="Sao chép bản đã sửa" disabled={!ready} onClick={copyResult}><Icon>content_copy</Icon><span>Sao chép bản đã sửa</span></button>
      </div>
    </header>
    <div className="proofreader-body">
      <div className="workspace-content">
        {ready && <div className="review-toolbar">
          <div className="category-filters" role="group" aria-label="Lọc theo loại lỗi">{FILTERS.map(([key, label]) => <button key={key} className={`category-filter category-${key}`} aria-pressed={filter === key}
            onClick={() => { closeSuggestion(); setFilter(key); }}>{key !== "all" && <span className="category-dot" aria-hidden="true" />}<span>{label}</span><span className="filter-count">{counts[key]}</span></button>)}</div>
          <div className="review-toolbar-end">
            {pending > 0 && <button className="apply-suggestions-button" onClick={() => setIssues((current) => current.map((issue) => ({ ...issue, applied: true })))}><Icon>done_all</Icon>Áp dụng {pending} gợi ý</button>}
            <div className="issue-stepper" role="group" aria-label="Chuyển giữa các gợi ý">
              <span className="stepper-label">Gợi ý</span>
              <span className="stepper-count" aria-live="polite">{visible.length ? selectedIndex >= 0 ? selectedIndex + 1 : "—" : 0}<span> / {visible.length}</span></span>
              <button className="icon-button" aria-label="Gợi ý trước" title="Gợi ý trước (Alt + ↑)" disabled={!visible.length} onClick={() => step(-1)}><Icon>keyboard_arrow_up</Icon></button>
              <button className="icon-button" aria-label="Gợi ý tiếp theo" title="Gợi ý tiếp theo (Alt + ↓)" disabled={!visible.length} onClick={() => step(1)}><Icon>keyboard_arrow_down</Icon></button>
            </div>
          </div>
        </div>}
        <main id="reading-canvas" ref={canvasRef} className="reading-canvas" tabIndex={-1}>
          {!ready ? <div className="workspace-state" role="status">
            <div className={`state-icon ${status === "loading" ? "state-loading" : ""}`}><Icon>{status === "loading" ? "progress_activity" : "description"}</Icon></div>
            <h1>{status === "loading" ? "Đang kiểm tra văn bản" : "Bắt đầu với văn bản của bạn"}</h1>
            <p>{status === "loading" ? "MrCheck đang rà soát và chuẩn bị các gợi ý cho bạn." : "Dán văn bản hoặc tải tệp Word để bắt đầu kiểm tra."}</p>
            {status === "empty" && <Link className="primary-button" to="/">Chọn văn bản<Icon>arrow_forward</Icon></Link>}
          </div> : <div className="comparison-document" style={{ maxWidth: `${settings.columnWidth * 2}px` }}>
            <div className="comparison-title"><div><h1>{title}</h1>
              <div className="document-details"><span>{data.word_count} từ</span><span>{data.lang_label}</span>
                {issues.length > 0 && <span className="document-applied"><Icon>check_circle</Icon>{appliedCount}/{issues.length} gợi ý đã áp dụng</span>}
              </div></div>
              <label className="highlight-switch"><span>Đánh dấu lỗi</span><input type="checkbox" role="switch" aria-label="Đánh dấu lỗi" checked={highlight} onChange={(event) => setHighlight(event.target.checked)} /><span className="switch-track" aria-hidden="true" /></label>
            </div>
            {(filter !== "all" && !visible.length || !issues.length) && <div className="document-context" role="status">
              {filter !== "all" && !visible.length ? <><Icon>filter_alt_off</Icon><span>Chưa có gợi ý thuộc nhóm {CATEGORY_LABELS[filter].toLowerCase()}. <button className="inline-link" onClick={() => setFilter("all")}>Xem tất cả</button></span></>
                : <><Icon>info</Icon><span>Chưa có gợi ý sửa trong phần văn bản đã kiểm tra.</span></>}
            </div>}
            {(showSpellingStatus || showContextFallback || showGrammarStatus) && <div className="check-statuses" aria-live="polite">
              {showSpellingStatus && <p><Icon>{spellingStatus === "loading" ? "hourglass_top" : "info"}</Icon><span>{spellingStatus === "loading" ? (data.lang === "en" ? "Đang kiểm tra tiếng Anh…" : "Đang kiểm tra chính tả…") : spellingError}</span></p>}
              {showContextFallback && <p><Icon>info</Icon><span>{contextStatus === "partial" ? "Một số gợi ý chính tả giữ kết quả của mô hình cục bộ." : "Gợi ý chính tả đang dùng kết quả của mô hình cục bộ."}</span></p>}
              {showGrammarStatus && <p><Icon>{!grammarMeta ? "hourglass_top" : "info"}</Icon><span>{grammarStatusText(grammarMeta)}</span></p>}
              {!checking && (showSpellingStatus || showContextFallback || showGrammarStatus) && <button className="inline-link" onClick={recheck}>Kiểm tra lại</button>}
            </div>}
            <div className="comparison-column-headings"><div><span className="column-heading-icon"><Icon>description</Icon></span><h2>Bản gốc</h2><span>Văn bản ban đầu</span></div><div><span className="column-heading-icon result-heading-icon"><Icon>spellcheck</Icon></span><h2>Bản đã sửa</h2><span>Có thể hoàn tác từng thay đổi</span></div></div>
            <div className="paragraph-rows" style={readingStyle(settings)}>{rows.map((row, index) => <section key={index} className={`paragraph-row ${row.some((part) => part.issue?.id === selectedId) ? "row-focused" : ""}`} aria-label={`Đoạn ${index + 1}`}>
              <span className="paragraph-number" aria-hidden="true">{String(index + 1).padStart(2, "0")}</span>
              {["before", "after"].map((side) => <p key={side} className={`paragraph-column column-${side}`}><span className="mobile-column-label">{side === "before" ? "Bản gốc" : "Bản đã sửa"}</span>{row.map((part, partIndex) => {
                if (part.paragraphBreak) return null;
                const issue = part.issue;
                if (!issue) return <span key={partIndex}>{part[side]}</span>;
                const matches = filter === "all" || issue.category === filter;
                const tokenClass = !highlight || !matches ? "token-plain" : side === "after" && issue.applied ? "token-corrected" : `token-${issue.category}`;
                return <button key={partIndex} data-issue-id={issue.id} className={`issue-token ${tokenClass} ${selectedId === issue.id ? "token-selected" : ""}`} onClick={(event) => selectIssue(issue.id, event.currentTarget)}
                  aria-label={`${CATEGORY_LABELS[issue.category]}: ${issue.wrong || "chèn"} → ${(issue.customRight ?? issue.right) || "xóa"}`} aria-expanded={selectedId === issue.id} aria-haspopup="dialog">{part[side] || <span className="empty-edit">{side === "before" ? "+" : "−"}</span>}</button>;
              })}</p>)}
            </section>)}</div>
            {alternatives.length > 0 && <aside className="conflicting-suggestions" aria-label="Phương án sửa khác"><h2>Phương án sửa khác ({alternatives.length})</h2><p>Các gợi ý này trùng vị trí với phương án đang hiển thị. Áp dụng một phương án để thay thế.</p>{alternatives.map((issue) => <article key={issue.id}><strong>{CATEGORY_LABELS[issue.category]}</strong><p><del>{issue.wrong || "(chèn thêm)"}</del> → <span>{issue.right || "(xóa)"}</span></p><p>{issue.reason}</p><button className="secondary-button" disabled={checking} onClick={() => { closeSuggestion(); setReview((current) => chooseAlternative(current, issue.id, data.meta.sentence_decisions)); }}>Áp dụng phương án này</button></article>)}</aside>}
            <footer className="comparison-footer"><div className="error-legend" aria-label="Chú thích đánh dấu"><span><i className="legend-spelling" />Chính tả</span><span><i className="legend-grammar" />Ngữ pháp</span><span><i className="legend-corrected" />Đã áp dụng</span></div>
              <button className="text-button undo-all-button" disabled={!appliedCount} onClick={() => { closeSuggestion(); setIssues((current) => current.map((issue) => ({ ...issue, applied: false }))); }}><Icon>undo</Icon>Hoàn tác tất cả</button>
            </footer>
          </div>}
        </main>
      </div>
    </div>
    {selected && <CorrectionPopover key={selected.id} issue={selected} anchor={lastTokenRef.current} readingAreaRef={canvasRef} onClose={closeSuggestion} onToggle={() => toggleIssue(selected.id)} onSave={saveReplacement} />}
    {appearanceOpen && <Dialog title="Giao diện đọc" description="Tùy chỉnh cho vừa mắt bạn. Cài đặt được lưu tự động." className="display-dialog" onClose={() => setAppearanceOpen(false)}>
      <div className="display-dialog-body"><AppearancePanel embedded /><section className="display-live-preview" aria-label="Xem trước giao diện"><span>Xem trước</span><article style={readingStyle(settings)}><h3>{title}</h3><p>{(data?.original_text ?? "Mỗi người đọc có một nhịp riêng. Chữ to hơn một chút, dòng thưa hơn một chút giúp việc đọc bớt mệt và dễ theo dõi hơn.").slice(0, 450)}</p></article></section></div>
      <footer className="display-dialog-footer"><span><Icon>check_circle</Icon>Đã lưu cài đặt</span><button className="primary-button" onClick={() => setAppearanceOpen(false)}>Xong<Icon>check</Icon></button></footer>
    </Dialog>}
    {feedback && <div className={`workspace-toast ${feedback.error ? "toast-error" : ""}`} role="status"><Icon>{feedback.error ? "info" : "check_circle"}</Icon><span>{feedback.text}</span><button className="icon-button" aria-label="Đóng thông báo" onClick={() => setFeedback(null)}><Icon>close</Icon></button></div>}
  </div>;
}
