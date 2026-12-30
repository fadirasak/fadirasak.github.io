// @deno-types="npm:@types/react@19.3.0"
import type { ReactNode } from "react";

/** A closed disclosure holding formulas and technical detail. */
export const Method = ({ children }: { children: ReactNode }) => (
  <details className="method">
    <summary className="method__summary">How I tested this</summary>
    <div className="method__body">{children}</div>
  </details>
);
