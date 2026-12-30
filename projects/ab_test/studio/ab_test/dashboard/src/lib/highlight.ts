import hljs from "highlight.js/lib/core";
import python from "highlight.js/lib/languages/python";
import sql from "highlight.js/lib/languages/sql";

hljs.registerLanguage("python", python);
hljs.registerLanguage("sql", sql);

const escapeHtml = (text: string): string =>
  text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

const highlightAs = (code: string, language: string): string => {
  if (code === "") {
    return "";
  }
  try {
    return hljs.highlight(code, { language, ignoreIllegals: true }).value;
  } catch {
    return escapeHtml(code);
  }
};

/** The SQL inside a `mo.sql(f"""...""")` call, so it is not one long string. */
const SQL_BLOCK = /f"""([\s\S]*?)"""/g;

/**
 * Highlight one notebook cell. marimo's SQL cells are Python that wraps a
 * triple-quoted query, so the query is highlighted as SQL and everything
 * around it as Python.
 */
export const highlightCell = (code: string): string => {
  let cursor = 0;
  let html = "";
  for (const match of code.matchAll(SQL_BLOCK)) {
    const start = match.index ?? 0;
    html += highlightAs(code.slice(cursor, start), "python");
    html += '<span class="hljs-string">f&quot;&quot;&quot;</span>';
    html += highlightAs(match[1], "sql");
    html += '<span class="hljs-string">&quot;&quot;&quot;</span>';
    cursor = start + match[0].length;
  }
  html += highlightAs(code.slice(cursor), "python");
  return html;
};
