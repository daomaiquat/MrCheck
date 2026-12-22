import { useId } from "react";
import { FONTS, THEMES, useDisplay } from "../displaySettings.jsx";

export function ThemePicker() {
  const { settings, update } = useDisplay();
  return <fieldset className="theme-picker"><legend>Màu nền</legend><div className="theme-options">
    {THEMES.map((theme) => <button key={theme.key} type="button" aria-label={theme.label}
      title={theme.label} aria-pressed={settings.theme === theme.key} onClick={() => update({ theme: theme.key })}
      style={{ "--swatch-bg": theme.bg, "--swatch-fg": theme.fg }}>
      <span aria-hidden="true">Aa</span><span className="theme-label">{theme.label}</span>
    </button>)}
  </div></fieldset>;
}
export default function AppearancePanel({ onClose, preview = false, embedded = false }) {
  const { settings, update, reset } = useDisplay();
  const inputPrefix = useId();
  const sliders = [
    ["fontSize", "Cỡ chữ", 16, 30, 1, `${settings.fontSize}px`],
    ["lineHeight", "Giãn dòng", 1.5, 2.6, 0.1, settings.lineHeight.toFixed(1)],
    ["letterSpacing", "Giãn chữ", 0, 0.12, 0.005, `${Number(settings.letterSpacing.toFixed(3))}em`],
    ["wordSpacing", "Giãn từ", 0, 0.4, 0.02, `${settings.wordSpacing}em`],
    ["columnWidth", "Độ rộng trang", 560, 960, 40, `${settings.columnWidth}px`],
  ];
  return <div className={`appearance-panel ${preview ? "appearance-preview" : ""} ${embedded ? "appearance-embedded" : ""}`} role="region" aria-label="Tùy chỉnh giao diện">
    {!preview && !embedded && <div className="panel-heading"><h2>Giao diện</h2>{onClose && <button className="icon-button" onClick={onClose} aria-label="Đóng bảng giao diện"><span className="material-symbols-outlined" aria-hidden="true">close</span></button>}</div>}
    <ThemePicker />
    <fieldset className="font-picker"><legend>Phông chữ</legend><div>
      {Object.entries(FONTS).map(([key, font]) => <button key={key} type="button" aria-pressed={settings.fontFamily === key}
        onClick={() => update({ fontFamily: key })}><span style={{ fontFamily: font.stack }} aria-hidden="true">Ag</span>{font.label}</button>)}
    </div></fieldset>
    <div className="display-sliders">{(preview ? sliders.slice(0, 3) : sliders).map(([key, label, min, max, step, display]) => <label key={key} htmlFor={`${inputPrefix}-${key}`}>
      <span>{label}<output>{display}</output></span>
      <input id={`${inputPrefix}-${key}`} type="range" min={min} max={max} step={step} value={settings[key]} aria-valuetext={String(display)}
        onChange={(event) => update({ [key]: Number(event.target.value) })}
        style={{ "--fill": `${((settings[key] - min) / (max - min)) * 100}%` }} />
    </label>)}</div>
    {!preview && <button type="button" className="secondary-button reset-display" onClick={reset}>Đặt lại mặc định</button>}
  </div>;
}
