import { GITHUB_URL, NOTEBOOK_URL } from "./TopBar.tsx";

export const Colophon = () => (
  <footer className="colophon">
    <div className="colophon__grid">
      <div>
        <p className="colophon__term">Methods</p>
        <ul>
          <li>Chi-square goodness-of-fit, for the split</li>
          <li>Two-proportion z-tests, for visits and purchases</li>
          <li>Two-sample t-test, for spend per customer</li>
          <li>Bonferroni correction across three comparisons</li>
          <li>Wald 95% intervals</li>
          <li>
            Sequential testing simulation, O&rsquo;Brien&ndash;Fleming bounds
          </li>
          <li>CUPED variance reduction</li>
        </ul>
      </div>
      <div>
        <p className="colophon__term">Data</p>
        <ul>
          <li>
            Kevin Hillstrom&rsquo;s MineThatData E-Mail Analytics And Data
            Mining Challenge
          </li>
          <li>64,000 customers, two weeks of follow-up</li>
          <li>Public dataset, used as published</li>
        </ul>
      </div>
      <div>
        <p className="colophon__term">Built with</p>
        <ul>
          <li>marimo notebook, Polars and DuckDB</li>
          <li>marimo Studio, React and TypeScript</li>
          <li>Observable Plot, D3, React Flow, Motion, Radix UI</li>
          <li>
            <a href={NOTEBOOK_URL}>The notebook, with its code</a>
          </li>
          <li>
            <a href={GITHUB_URL}>Source on GitHub</a>
          </li>
        </ul>
      </div>
    </div>
    <p className="colophon__end">
      Every figure on this page is computed in the notebook and read from it
      directly; none is typed in by hand.
    </p>
  </footer>
);
