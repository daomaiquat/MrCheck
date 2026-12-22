import { createContext, useContext, useEffect, useState } from "react";

export const THEMES = [
  { key: "white", label: "Trắng", bg: "#FFFFFF", fg: "#191919" },
  { key: "cream", label: "Kem ấm", bg: "#FBF6EA", fg: "#2A2118" },
  { key: "mint", label: "Bạc hà", bg: "#E8F3EB", fg: "#17211A" },
  { key: "blue", label: "Xanh êm", bg: "#E6F1FA", fg: "#14202B" },
  { key: "dark", label: "Tối", bg: "#262624", fg: "#F5F4EF" },
  { key: "navy", label: "Đen", bg: "#08090A", fg: "#F7F8F8" },
];
export const FONTS = {
  inter: { label: "Inter", stack: "'Inter', sans-serif" },
  lexend: { label: "Lexend", stack: "'Lexend', sans-serif" },
  verdana: { label: "Verdana", stack: "Verdana, sans-serif" },
  arial: { label: "Arial", stack: "Arial, sans-serif" },
  merriweather: { label: "Merriweather", stack: "'Merriweather', serif" },
  opendyslexic: { label: "OpenDyslexic", stack: "'OpenDyslexic', sans-serif" },
};
export const DEFAULT_DISPLAY = {
  theme: "white", fontFamily: "inter", fontSize: 19, lineHeight: 2.1,
  letterSpacing: 0.035, wordSpacing: 0.08, columnWidth: 960,
};
const RANGES = {
  fontSize: [16, 30], lineHeight: [1.5, 2.6], letterSpacing: [0, 0.12],
  wordSpacing: [0, 0.4], columnWidth: [560, 960],
};
function readSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem("mrcheck_display") || "{}");
    const result = { ...DEFAULT_DISPLAY };
    if (THEMES.some(({ key }) => key === saved.theme)) result.theme = saved.theme;
    if (Object.hasOwn(FONTS, saved.fontFamily)) result.fontFamily = saved.fontFamily;
    for (const [key, [min, max]] of Object.entries(RANGES)) {
      if (typeof saved[key] === "number" && Number.isFinite(saved[key])) {
        result[key] = Math.max(min, Math.min(max, saved[key]));
      }
    }
    return result;
  } catch { return { ...DEFAULT_DISPLAY }; }
}
const DisplayContext = createContext(null);
export function DisplayProvider({ children }) {
  const [settings, setSettings] = useState(readSettings);
  useEffect(() => {
    document.documentElement.dataset.theme = settings.theme;
    document.documentElement.classList.toggle("dark", ["dark", "navy"].includes(settings.theme));
    try { localStorage.setItem("mrcheck_display", JSON.stringify(settings)); } catch { /* Optional persistence. */ }
  }, [settings]);
  function update(patch) { setSettings((current) => ({ ...current, ...patch })); }
  return <DisplayContext.Provider value={{ settings, update, reset: () => setSettings({ ...DEFAULT_DISPLAY }) }}>{children}</DisplayContext.Provider>;
}
export function useDisplay() { return useContext(DisplayContext); }
export function readingStyle(settings) {
  return {
    fontFamily: FONTS[settings.fontFamily].stack, fontSize: `${settings.fontSize}px`,
    lineHeight: settings.lineHeight, letterSpacing: `${settings.letterSpacing}em`,
    wordSpacing: `${settings.wordSpacing}em`,
  };
}
