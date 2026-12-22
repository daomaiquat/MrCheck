import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { checkGrammar, checkText, detectLanguage } from "../api.js";
import { fallbackDetectLanguage } from "../presets.js";
import { processDocument } from "../processDocument.js";
import Brand, { Icon } from "../components/Brand.jsx";

function stored(key) { try { return sessionStorage.getItem(key); } catch { return null; } }
const VALID_MODES = ["gector", "rerank8", "edit_logistic", "edit_qwen", "edit_llm_context"];

function Step({ state, number, title, detail }) {
  const complete = state === "complete" || state === "skipped";
  const failed = ["partial", "unavailable", "timeout", "disabled"].includes(state);
  return <li className={`processing-step step-${state}`} aria-current={state === "running" ? "step" : undefined}>
    <span className="processing-step-marker" aria-hidden="true">{complete ? <Icon>check</Icon> : failed ? <Icon>info</Icon> : number}</span>
    <div><h2>{title}</h2><p>{detail}</p></div>
    <span className="processing-step-state">{complete ? "Hoàn tất" : failed ? "Chưa đầy đủ" : state === "running" ? "Đang xử lý" : "Đang chờ"}</span>
  </li>;
}

export default function Processing() {
  const navigate = useNavigate();
  const location = useLocation();
  const [params] = useSearchParams();
  const text = location.state?.text ?? stored("mrcheck_text");
  const title = location.state?.title ?? stored("mrcheck_title") ?? "Văn bản của bạn";
  const lang = params.get("lang") ?? location.state?.lang ?? null;
  const requestedMode = params.get("vi_mode");
  const mode = VALID_MODES.includes(requestedMode) ? requestedMode : "edit_qwen";
  const [progress, setProgress] = useState({ language: "running", spelling: "waiting", grammar: "waiting" });
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const controllerRef = useRef(null);

  useEffect(() => {
    if (!text?.trim()) { navigate("/", { replace: true }); return; }
    const controller = new AbortController();
    controllerRef.current = controller;
    let active = true;
    setError("");
    // StrictMode's setup/cleanup cycle must not launch duplicate paid requests.
    const timer = setTimeout(() => {
      processDocument({ text, lang, mode }, {
        detect: detectLanguage, fallbackDetect: fallbackDetectLanguage,
        checkSpelling: checkText, checkGrammar, signal: controller.signal,
        onProgress: (value) => { if (active) setProgress(value); },
      }).then((processed) => {
        if (!active || controller.signal.aborted) return;
        if (!processed.hasResult) {
          setError("Chưa xử lý được tài liệu. Bạn có thể thử lại hoặc quay về chỉnh sửa văn bản.");
          return;
        }
        try { sessionStorage.setItem("mrcheck_lang", processed.data.lang); } catch { /* State carries the result. */ }
        navigate(`/fix?lang=${processed.data.lang}&vi_mode=${mode}`, {
          replace: true, state: { text, title, lang: processed.data.lang, processed },
        });
      }).catch((failure) => {
        if (!active || controller.signal.aborted) return;
        setError(failure.message || "Chưa xử lý được tài liệu. Bạn có thể thử lại.");
      });
    }, 0);
    return () => { active = false; clearTimeout(timer); controller.abort(); };
  }, [text, title, lang, mode, attempt, navigate]);

  function cancel() {
    controllerRef.current?.abort();
    navigate("/", { replace: true, state: { text, title } });
  }
  return <ProcessingView title={title} progress={progress} error={error} onCancel={cancel}
    onRetry={() => setAttempt((value) => value + 1)} />;
}

export function ProcessingView({ title, progress, error = "", onCancel, onRetry }) {
  const english = progress.lang === "en";
  return <div className="processing-page">
    <a className="skip-link" href="#processing-content">Đến trạng thái xử lý</a>
    <header className="processing-header"><Brand /><span>Xử lý tài liệu</span></header>
    <main id="processing-content" className="processing-main" tabIndex={-1}>
      <section className="processing-workspace" aria-labelledby="processing-title" data-enter>
        <div className={`processing-document-icon ${error ? "processing-has-error" : ""}`} aria-hidden="true"><Icon>{error ? "description" : "spellcheck"}</Icon>{!error && <span className="processing-orbit" />}</div>
        <p className="processing-eyebrow">{title}</p>
        <h1 id="processing-title">{error ? "Tài liệu chưa xử lý xong" : "Đang xử lý tài liệu"}</h1>
        <p className="processing-description">{error ? "Văn bản của bạn vẫn được giữ nguyên." : "Đang kiểm tra chính tả và ngữ pháp trong tài liệu của bạn."}</p>
        <ol className="processing-steps" aria-live="polite" aria-atomic="true">
          <Step number="01" state={progress.language} title="Nhận diện ngôn ngữ" detail={progress.language === "complete" ? (english ? "Tiếng Anh" : "Tiếng Việt") : "Chuẩn bị văn bản để kiểm tra."} />
          <Step number="02" state={progress.spelling} title={english ? "Kiểm tra tiếng Anh" : "Kiểm tra chính tả"} detail={english ? "Rà soát và tạo các đề xuất sửa." : "Rà soát từ ngữ và các vị trí viết sai."} />
          {!english && <Step number="03" state={progress.grammar} title="Kiểm tra ngữ pháp" detail="Xem xét cấu trúc câu trong ngữ cảnh." />}
        </ol>
        {error && <p className="processing-error" role="alert">{error}</p>}
        <div className="processing-actions">{error && <button className="primary-button" onClick={onRetry}><Icon>refresh</Icon>Thử xử lý lại</button>}<button className="text-button" onClick={onCancel}><Icon>arrow_back</Icon>Quay lại văn bản</button></div>
        {!error && <p className="processing-note">Các đề xuất sẽ được áp dụng sẵn. Bạn có thể hoàn tác trong bản sửa.</p>}
      </section>
    </main>
    <footer className="processing-footer"><span>MrCheck</span><span>Chính tả · Ngữ pháp · Việt & Anh</span></footer>
  </div>;
}
