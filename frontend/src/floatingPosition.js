/** HCI-style anchoring: prefer below, flip above, then constrain to the reader. */
export function floatingPosition(anchor, surface, bounds, gap = 10) {
  const width = Math.max(0, Math.min(surface.width, bounds.right - bounds.left));
  const height = Math.max(0, Math.min(surface.height, bounds.bottom - bounds.top));
  const clamp = (value, min, max) => Math.max(min, Math.min(value, Math.max(min, max)));
  const below = bounds.bottom - anchor.bottom - gap;
  const above = anchor.top - bounds.top - gap;
  const placement = below >= height ? "bottom" : above >= height ? "top" : below >= above ? "bottom" : "top";
  const top = placement === "bottom" ? anchor.bottom + gap : anchor.top - gap - height;
  return {
    left: clamp(anchor.left, bounds.left, bounds.right - width),
    top: clamp(top, bounds.top, bounds.bottom - height),
    width, maxHeight: bounds.bottom - bounds.top, placement,
  };
}
