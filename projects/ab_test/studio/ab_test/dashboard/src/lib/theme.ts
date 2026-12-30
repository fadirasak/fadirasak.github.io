/**
 * Chart colours, mirroring the custom properties in `style.css`. Charts are
 * drawn in JavaScript, so they cannot read a CSS variable that changes with the
 * colour scheme; they read the matching entry here instead.
 */
export type Scheme = "light" | "dark";

export type Palette = {
  mens: string;
  womens: string;
  none: string;
  ink: string;
  inkSoft: string;
  inkFaint: string;
  rule: string;
  ruleSoft: string;
  paper: string;
  panel: string;
  real: string;
  unproven: string;
  /** Used for a false win in the peeking lab, never for a group. */
  warn: string;
};

export const PALETTE: Record<Scheme, Palette> = {
  light: {
    mens: "#c2410c",
    womens: "#1d4ed8",
    none: "#5b636d",
    ink: "#14161a",
    inkSoft: "#464d57",
    inkFaint: "#6b7280",
    rule: "#dde1e6",
    ruleSoft: "#eef0f3",
    paper: "#ffffff",
    panel: "#ffffff",
    real: "#15803d",
    unproven: "#92620a",
    warn: "#9f1239",
  },
  dark: {
    mens: "#fb9a4f",
    womens: "#7fa9ff",
    none: "#9aa2ad",
    ink: "#e9ebee",
    inkSoft: "#b4bac2",
    inkFaint: "#8b929c",
    rule: "#2b313a",
    ruleSoft: "#1c2026",
    paper: "#0e1014",
    panel: "#15181e",
    real: "#5fd08a",
    unproven: "#e0b33d",
    warn: "#fb7185",
  },
};

export const FONT =
  '"Inter Variable", Inter, ui-sans-serif, system-ui, -apple-system, sans-serif';

export const MONO =
  'ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace';

/** Shared Plot options: transparent, tabular figures, no clipping. */
export const plotStyle = (palette: Palette) => ({
  background: "transparent",
  color: palette.ink,
  fontFamily: FONT,
  fontVariantNumeric: "tabular-nums",
  overflow: "visible",
});
