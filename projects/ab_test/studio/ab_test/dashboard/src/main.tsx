import { createRoot } from "react-dom/client";

import { App } from "./App.tsx";
import "./fonts/inter.css";
import "./style.css";

const root = document.getElementById("app-shell");

if (root === null) {
  throw new Error("React view requires #app-shell");
}

// Set before the first paint so the page does not flash the wrong scheme.
document.documentElement.dataset.scheme =
  globalThis.matchMedia?.("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";

createRoot(root).render(<App />);
