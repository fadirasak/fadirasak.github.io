/** Replace with the project's own repository before publishing. */
export const GITHUB_URL =
  "https://github.com/fadirasak/fadirasak.github.io/tree/main/projects/ab_test";

/** A static export of the notebook with its code, written next to this page. */
export const NOTEBOOK_URL = "./notebook.html";

type TopBarProps = {
  scheme: "light" | "dark";
  onToggleScheme: () => void;
};

/**
 * Stays at the top of the window. The audience control is marimo's own
 * dropdown, projected from the notebook: changing it re-runs Python, which
 * nothing in this view could do on its own.
 */
export const TopBar = ({ scheme, onToggleScheme }: TopBarProps) => (
  <header className="topbar">
    <div className="topbar__inner shell">
      <div className="topbar__brand">
        <span className="topbar__name">Email A/B test</span>
        <span className="topbar__sub">
          MineThatData &middot; 64,000 customers
        </span>
      </div>

      <div className="topbar__filter">
        <marimo-cell name="audience"></marimo-cell>
      </div>

      <nav className="topbar__actions" aria-label="Project links">
        <a className="button button--primary" href={NOTEBOOK_URL}>
          View full notebook
        </a>
        <a className="button" href={GITHUB_URL}>
          GitHub
        </a>
        <button
          className="button button--quiet"
          type="button"
          onClick={onToggleScheme}
          aria-pressed={scheme === "dark"}
        >
          {scheme === "dark" ? "Light" : "Dark"}
        </button>
      </nav>
    </div>
  </header>
);
