import { Routes, Route, Navigate } from "react-router-dom";
import Home from "./pages/Home.jsx";
import FixResult from "./pages/FixResult.jsx";
import Processing from "./pages/Processing.jsx";
import { DisplayProvider } from "./displaySettings.jsx";

export default function App() {
  return (
    <DisplayProvider><Routes>
      <Route path="/" element={<Home />} />
      <Route path="/processing" element={<Processing />} />
      <Route path="/fix" element={<FixResult />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes></DisplayProvider>
  );
}
