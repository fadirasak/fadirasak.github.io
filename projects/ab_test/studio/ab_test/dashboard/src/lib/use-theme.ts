// @deno-types="npm:@types/react@19.3.0"
import { useCallback, useEffect, useState } from "react";

import { PALETTE, type Palette, type Scheme } from "./theme.ts";

const DARK_QUERY = "(prefers-color-scheme: dark)";

/** The scheme the document is currently showing. */
const currentScheme = (): Scheme =>
  document.documentElement.dataset.scheme === "dark" ? "dark" : "light";

/**
 * Apply a colour scheme to the document and return it with its chart palette.
 * The scheme starts from the operating system and can be overridden on the
 * page; once overridden it stops following the system.
 */
export const useTheme = (): {
  scheme: Scheme;
  palette: Palette;
  toggle: () => void;
} => {
  const [scheme, setScheme] = useState<Scheme>(currentScheme);
  const [pinned, setPinned] = useState(false);

  useEffect(() => {
    document.documentElement.dataset.scheme = scheme;
  }, [scheme]);

  useEffect(() => {
    if (pinned) {
      return;
    }
    const media = globalThis.matchMedia(DARK_QUERY);
    const follow = () => setScheme(media.matches ? "dark" : "light");
    media.addEventListener("change", follow);
    return () => media.removeEventListener("change", follow);
  }, [pinned]);

  const toggle = useCallback(() => {
    setPinned(true);
    setScheme((current) => (current === "dark" ? "light" : "dark"));
  }, []);

  return { palette: PALETTE[scheme], scheme, toggle };
};
