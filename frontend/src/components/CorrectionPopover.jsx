import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { floatingPosition } from "../floatingPosition.js";
import { Icon } from "./Brand.jsx";
import Dialog from "./Dialog.jsx";

const LABELS = { spelling: "Chính tả", grammar: "Ngữ pháp" };

export default function CorrectionPopover({ issue, anchor, readingAreaRef, onClose, onToggle, onSave }) {
  const surfaceRef = useRef(null);
  const closeRef = useRef(null);
  const editRef = useRef(null);
  const editToggleRef = useRef(null);
  const wasEditing = useRef(false);
  const hasFocused = useRef(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(issue.customRight ?? issue.right);
  const [mobile, setMobile] = useState(() => window.matchMedia("(max-width: 640px)").matches);
  const replacement = issue.customRight ?? issue.right;
  const category = issue.category;

  useEffect(() => {
    const query = window.matchMedia("(max-width: 640px)");
    const change = () => setMobile(query.matches);
    query.addEventListener("change", change);
    return () => query.removeEventListener("change", change);
  }, []);
  useLayoutEffect(() => {
    if (editing) { editRef.current?.focus({ preventScroll: true }); editRef.current?.select(); }
    else if (wasEditing.current) editToggleRef.current?.focus({ preventScroll: true });
    wasEditing.current = editing;
  }, [editing]);

  useLayoutEffect(() => {
    if (mobile) { hasFocused.current = false; return; }
    const surface = surfaceRef.current;
    if (!surface || !anchor) return;
    let frame = 0;
    function measure() {
      const viewport = window.visualViewport;
      const left = viewport?.offsetLeft ?? 0;
      const top = viewport?.offsetTop ?? 0;
      const right = left + (viewport?.width ?? window.innerWidth);
      const bottom = top + (viewport?.height ?? window.innerHeight);
      const area = readingAreaRef.current?.getBoundingClientRect();
      let bounds = { left: Math.max(left + 16, (area?.left ?? left) + 12), right: Math.min(right - 16, (area?.right ?? right) - 12),
        top: Math.max(top + 16, (area?.top ?? top) + 12), bottom: Math.min(bottom - 16, (area?.bottom ?? bottom) - 12) };
      surface.style.width = `${Math.min(396, bounds.right - bounds.left)}px`;
      const body = surface.querySelector(".correction-content");
      const chromeHeight = surface.offsetHeight - body.offsetHeight;
      const naturalHeight = chromeHeight + body.scrollHeight;
      // HCI falls back to the viewport when a short reader cannot hold the content.
      if (bounds.bottom - bounds.top < Math.min(naturalHeight, chromeHeight + 160)) {
        bounds = { left: left + 16, right: right - 16, top: top + 16, bottom: bottom - 16 };
        surface.style.width = `${Math.min(396, bounds.right - bounds.left)}px`;
      }
      surface.style.maxHeight = `${bounds.bottom - bounds.top}px`;
      const rect = surface.getBoundingClientRect();
      const position = floatingPosition(anchor.getBoundingClientRect(), rect, bounds);
      surface.style.left = `${position.left}px`;
      surface.style.top = `${position.top}px`;
      surface.style.visibility = "visible";
      surface.dataset.placement = position.placement;
    }
    const schedule = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(measure); };
    measure();
    if (!hasFocused.current) {
      closeRef.current?.focus({ preventScroll: true });
      hasFocused.current = true;
    }
    const observer = new ResizeObserver(schedule);
    observer.observe(surface);
    if (readingAreaRef.current) observer.observe(readingAreaRef.current);
    window.addEventListener("resize", schedule);
    document.addEventListener("scroll", schedule, true);
    viewportEvents("addEventListener", schedule);
    return () => {
      observer.disconnect(); cancelAnimationFrame(frame);
      window.removeEventListener("resize", schedule);
      document.removeEventListener("scroll", schedule, true);
      viewportEvents("removeEventListener", schedule);
    };
  }, [mobile, anchor, readingAreaRef, editing, replacement]);
  useEffect(() => {
    if (mobile) return;
    function key(event) {
      if (event.key === "Escape") { event.preventDefault(); onClose(true); }
    }
    function outside(event) {
      if (!surfaceRef.current?.contains(event.target) && !event.target.closest("[data-issue-id]")) onClose(false);
    }
    document.addEventListener("keydown", key);
    document.addEventListener("pointerdown", outside);
    return () => { document.removeEventListener("keydown", key); document.removeEventListener("pointerdown", outside); };
  }, [mobile, onClose]);

  const content = <>
    <div className="correction-content">
      <div className="correction-meta"><span className={`correction-category correction-category-${category}`}><Icon>{category === "spelling" ? "spellcheck" : "edit_note"}</Icon>{LABELS[category]}</span>
        <span className={`correction-state ${issue.applied ? "is-applied" : ""}`}><Icon>{issue.applied ? "check_circle" : "radio_button_unchecked"}</Icon>{issue.applied ? "Đã áp dụng" : "Chưa áp dụng"}</span></div>
      <div className="replacement-preview"><div><span>Bản gốc</span><del>{issue.wrong || "(chèn thêm)"}</del></div><Icon>arrow_forward</Icon><div><span>Đề xuất</span><strong>{replacement || "(xóa)"}</strong></div></div>
      <p className="correction-reason">{issue.reason}</p>
      {!editing ? <button ref={editToggleRef} type="button" className="edit-suggestion" onClick={() => setEditing(true)}><Icon>edit</Icon>Chỉnh sửa đề xuất</button>
        : <form id="custom-correction" className="correction-edit" onSubmit={(event) => { event.preventDefault(); onSave(draft); setEditing(false); }}>
          <label htmlFor="replacement-input">Từ hoặc cụm từ thay thế</label>
          <input id="replacement-input" ref={editRef} value={draft} onChange={(event) => setDraft(event.target.value)} />
          <p>Để trống nếu muốn xóa phần này.</p>
        </form>}
    </div>
    <footer className="correction-actions">{editing ? <>
      <button type="button" className="secondary-button" onClick={() => { setEditing(false); setDraft(replacement); }}>Hủy</button>
      <button type="submit" form="custom-correction" className="primary-button"><Icon>check</Icon>Lưu thay đổi</button>
    </> : <>
      <button type="button" className={issue.applied ? "secondary-button" : "primary-button"} onClick={onToggle}><Icon>{issue.applied ? "undo" : "check"}</Icon>{issue.applied ? "Hoàn tác" : "Áp dụng"}</button>
      <button type="button" className={issue.applied ? "primary-button" : "text-button"} onClick={() => onClose(true)}>Xong<Icon>check</Icon></button>
    </>}</footer>
  </>;
  if (mobile) return <Dialog title="Gợi ý sửa" className="correction-sheet" onClose={() => onClose(true)}>{content}</Dialog>;
  return createPortal(<section id="issue-popover" ref={surfaceRef} className="correction-popover" role="dialog" aria-label="Gợi ý sửa">
    <header className="correction-heading"><div className="correction-heading-icon"><Icon>spellcheck</Icon></div><div><h2>Gợi ý sửa</h2><span>{issue.category_label}</span></div>
      <button ref={closeRef} className="icon-button" onClick={() => onClose(true)} aria-label="Đóng gợi ý"><Icon>close</Icon></button></header>{content}
  </section>, document.body);
}

function viewportEvents(method, listener) {
  window.visualViewport?.[method]("resize", listener);
  window.visualViewport?.[method]("scroll", listener);
}
