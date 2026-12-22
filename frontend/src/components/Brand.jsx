import { Link } from "react-router-dom";
export function Icon({ children, ...props }) {
  return <span className="material-symbols-outlined" aria-hidden="true" {...props}>{children}</span>;
}
export default function Brand() {
  return <Link to="/" className="brand" aria-label="MrCheck — Trang chủ"><span className="brand-mark"><Icon>spellcheck</Icon></span><span>MrCheck</span></Link>;
}
