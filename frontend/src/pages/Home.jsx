import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { importWord } from "../api.js";
import { PRESETS, SAMPLE_KEY } from "../presets.js";
import AppearancePanel from "../components/AppearancePanel.jsx";
import Brand, { Icon } from "../components/Brand.jsx";
import { readingStyle, useDisplay } from "../displaySettings.jsx";

export default function Home() {
  const navigate = useNavigate();
  const location = useLocation();
  const { settings } = useDisplay();
  const [text, setText] = useState(location.state?.text ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [documentTitle, setDocumentTitle] = useState(location.state?.title ?? "Văn bản của bạn");
  const [importing, setImporting] = useState(false);
  const importController = useRef(null);
  const fileRef = useRef(null);
  const inputRef = useRef(null);
  useEffect(() => () => importController.current?.abort(), []);

  function submit(event) {
    event?.preventDefault();
    if (!text.trim()) { setError("Dán hoặc nhập văn bản cần kiểm tra."); inputRef.current?.focus(); return; }
    if (Array.from(text).length > 6000) { setError("Văn bản tối đa 6.000 ký tự."); return; }
    setError(""); setBusy(true);
    try {
      sessionStorage.setItem("mrcheck_text", text);
      sessionStorage.removeItem("mrcheck_lang");
      sessionStorage.setItem("mrcheck_title", documentTitle);
    } catch { /* Navigation state carries the document if storage is unavailable. */ }
    navigate("/processing?vi_mode=edit_llm_context", { state: { text, title: documentTitle } });
  }
  async function importFile(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (!/\.docx$/i.test(file.name)) { setError("Chỉ hỗ trợ tệp Word .docx."); return; }
    if (file.size > 10 * 1024 * 1024) { setError("Tệp Word tối đa 10 MB."); return; }
    const controller = new AbortController();
    importController.current?.abort(); importController.current = controller;
    setImporting(true); setError("");
    try {
      const result = await importWord(file, controller.signal);
      if (controller.signal.aborted) return;
      setText(result.text); setDocumentTitle(result.title);
    } catch (err) { if (err.name !== "AbortError") setError(err.message || "Không đọc được tệp Word."); }
    finally { if (importController.current === controller) { setImporting(false); importController.current = null; } }
  }
  return <div className="home-page">
    <a className="skip-link" href="#main-content">Đến nội dung chính</a>
    <header className="home-header"><div><Brand /></div></header>
    <main id="main-content">
      <section className="home-hero" aria-labelledby="home-title" data-enter>
        <div className="hero-content">
          <h1 id="home-title">MrCheck</h1>
          <p className="hero-tagline">Kiểm tra chính tả, đọc dễ hơn.</p>
          <p className="hero-description">Dán văn bản hoặc tải tệp Word để kiểm tra lỗi tiếng Việt, tiếng Anh và tùy chỉnh trang đọc cho vừa mắt bạn.</p>
          <form className="document-input" onSubmit={submit}>
            <label htmlFor="source-text" className="source-label">{documentTitle}</label>
            <textarea id="source-text" ref={inputRef} value={text} disabled={importing || busy} onChange={(event) => { setText(event.target.value); setError(""); }}
              placeholder="Dán văn bản của bạn vào đây…" rows={4} aria-describedby={error ? "input-error" : "input-limit"} aria-invalid={Boolean(error)} />
            <div className="input-actions"><div className="input-secondary-actions">
              <button type="button" className="text-button" disabled={importing || busy} aria-label="Tải tệp Word .docx" title="Tải tệp Word .docx" onClick={() => fileRef.current?.click()}><Icon>attach_file</Icon>{importing ? "Đang đọc Word…" : "Tải Word"}</button>
              <input type="file" accept=".docx,application/vnd.openxmlformats-officedocument.wordprocessingml.document" ref={fileRef} onChange={importFile} hidden />
              <button type="button" className="text-button" disabled={importing || busy} onClick={() => { setText(PRESETS[SAMPLE_KEY].text); setDocumentTitle("Văn bản mẫu"); setError(""); }}>Thử mẫu</button>
            </div><button className="primary-button" type="submit" disabled={busy || importing}>{busy ? "Đang mở…" : "Kiểm tra văn bản"}<Icon>arrow_forward</Icon></button></div>
          </form>
          {error && <p className="input-error" id="input-error" role="alert">{error}</p>}
          <p className="input-hint" id="input-limit">Tiếng Việt & tiếng Anh <span>·</span> Tối đa 6.000 ký tự</p>
        </div>
      </section>
      <section className="home-preview" aria-labelledby="preview-title">
        <h2 id="preview-title">Chỉnh trang đọc cho vừa mắt bạn.</h2>
        <div className="preview-grid">
          <AppearancePanel preview />
          <div className="preview-paper-wrap"><article className="preview-paper" style={readingStyle(settings)} tabIndex={0} aria-label="Trang đọc xem trước">
            <h3>Văn bản sẽ trông như thế này</h3>
            <p>Mỗi người đọc có một nhịp riêng. Chữ to hơn một chút, dòng thưa hơn một chút, nền dịu mắt hơn một chút là đủ để việc đọc bớt mệt và dễ theo dõi hơn.</p>
          </article></div>
        </div>
      </section>
      <section className="home-cta"><h2>Hãy để đôi mắt được nghỉ ngơi chiều nay</h2><button className="primary-button" onClick={() => { inputRef.current?.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth", block: "center" }); inputRef.current?.focus({ preventScroll: true }); }}>Kiểm tra văn bản<Icon>arrow_forward</Icon></button></section>
    </main>
    <footer className="home-footer">MrCheck <span>Chính tả · Ngữ pháp · Việt & Anh</span></footer>
  </div>;
}
