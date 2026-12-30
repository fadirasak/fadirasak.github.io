// @deno-types="npm:@types/react@19.3.0"
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
} from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";

import { useDialog } from "../lib/use-dialog.ts";
import { useMarimoValue } from "../lib/use-marimo-value.ts";
import {
  type CellPreview,
  type NotebookCode,
  type NotebookGraph,
  type NotebookOutputs,
} from "../lib/notebook.ts";
import { highlightCell } from "../lib/highlight.ts";
import { formatInteger } from "../lib/data.ts";

type Target =
  | { kind: "cell"; name: string }
  | { kind: "table"; name: string }
  | null;

type NotebookContextValue = {
  graph: NotebookGraph | undefined;
  code: NotebookCode | undefined;
  outputs: NotebookOutputs | undefined;
  tables: Record<string, CellPreview> | undefined;
  openCell: (name: string) => void;
  openTable: (name: string) => void;
};

const NotebookContext = createContext<NotebookContextValue | null>(null);

export const useNotebook = (): NotebookContextValue => {
  const value = useContext(NotebookContext);
  if (value === null) {
    throw new Error("useNotebook requires NotebookProvider");
  }
  return value;
};

const PreviewTable = ({ preview }: { preview: CellPreview }) => (
  <div className="preview">
    <div className="preview__scroll">
      <table className="preview__table">
        <thead>
          <tr>
            {preview.columns.map((column, index) => (
              <th key={column} scope="col">
                {column}
                <span className="preview__dtype">{preview.dtypes[index]}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {preview.rows.map((row, rowIndex) => (
            // Row order is the frame's own order, so the index is the identity.
            <tr key={rowIndex}>
              {row.map((cell, cellIndex) => (
                <td key={preview.columns[cellIndex]}>
                  {cell === null ? "\u2014" : String(cell)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    <p className="preview__shape">
      {formatInteger(preview.shape[0])}{" "}
      {preview.shape[0] === 1 ? "row" : "rows"} &times; {preview.shape[1]}{" "}
      columns, first {preview.rows.length} shown
    </p>
  </div>
);

/**
 * Holds everything the notebook publishes about itself and opens one cell or
 * one table in a side panel. Every result on the page links in here.
 */
export const NotebookProvider = ({ children }: { children: ReactNode }) => {
  const graph = useMarimoValue<NotebookGraph>("notebook_graph");
  const code = useMarimoValue<NotebookCode>("notebook_code");
  const outputs = useMarimoValue<NotebookOutputs>("notebook_outputs");
  const tables = useMarimoValue<Record<string, CellPreview>>("table_details");
  const [target, setTarget] = useState<Target>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const reduceMotion = useReducedMotion();
  const close = useCallback(() => setTarget(null), []);

  useDialog(target !== null, panelRef, close);

  const value = useMemo<NotebookContextValue>(
    () => ({
      code: code.value,
      graph: graph.value,
      openCell: (name: string) => setTarget({ kind: "cell", name }),
      openTable: (name: string) => setTarget({ kind: "table", name }),
      outputs: outputs.value,
      tables: tables.value,
    }),
    [code.value, graph.value, outputs.value, tables.value],
  );

  const node = target?.kind === "cell"
    ? graph.value?.nodes.find((entry) => entry.name === target.name)
    : undefined;
  const cellCode = target?.kind === "cell"
    ? code.value?.[target.name]
    : undefined;
  const cellOutput = target?.kind === "cell"
    ? outputs.value?.[target.name]
    : undefined;
  const tablePreview = target?.kind === "table"
    ? tables.value?.[target.name]
    : undefined;

  return (
    <NotebookContext.Provider value={value}>
      <span ref={graph.hostRef} hidden mo-value="notebook_graph" />
      <span ref={code.hostRef} hidden mo-value="notebook_code" />
      <span ref={outputs.hostRef} hidden mo-value="notebook_outputs" />
      <span ref={tables.hostRef} hidden mo-value="table_details" />

      {children}

      <AnimatePresence>
        {target === null ? null : (
          <>
            <motion.div
              animate={{ opacity: 1 }}
              className="panel__overlay"
              exit={{ opacity: 0 }}
              initial={reduceMotion ? false : { opacity: 0 }}
              onClick={close}
              transition={{ duration: 0.18 }}
            />
            <motion.div
              animate={{ x: 0 }}
              aria-labelledby="panel-title"
              aria-modal="true"
              className="panel"
              exit={reduceMotion ? undefined : { x: "100%" }}
              initial={reduceMotion ? false : { x: "100%" }}
              ref={panelRef}
              role="dialog"
              tabIndex={-1}
              transition={{ duration: 0.28, ease: [0.22, 0.61, 0.36, 1] }}
            >
              <div className="panel__head">
                <div>
                  <h2 className="panel__title" id="panel-title">
                    {target.name}
                  </h2>
                  <p className="panel__kicker">
                    {target.kind === "cell"
                      ? `${node?.group ?? "Notebook"} \u00b7 notebook cell`
                      : "Table in the star schema"}
                  </p>
                </div>
                <button
                  className="panel__close"
                  onClick={close}
                  type="button"
                >
                  Close
                </button>
              </div>

              <div className="panel__body">
                {node === undefined ? null : (
                  <dl className="panel__meta">
                    <dt>Defines</dt>
                    <dd>
                      {node.defines.length === 0
                        ? "\u2014"
                        : node.defines.join(", ")}
                    </dd>
                    <dt>Reads</dt>
                    <dd>
                      {node.reads.length === 0
                        ? "\u2014"
                        : node.reads.join(", ")}
                    </dd>
                  </dl>
                )}

                {cellCode === undefined
                  ? null
                  : (
                    <pre className="code" tabIndex={0}>
                    <code
                      className="hljs"
                      dangerouslySetInnerHTML={{
                        __html: highlightCell(cellCode),
                      }}
                    />
                    </pre>
                  )}

                {cellOutput === undefined
                  ? null
                  : <PreviewTable preview={cellOutput} />}

                {tablePreview === undefined
                  ? null
                  : <PreviewTable preview={tablePreview} />}

                {cellCode === undefined && tablePreview === undefined
                  ? (
                    <p className="panel__empty">
                      This cell has no saved source.
                    </p>
                  )
                  : null}
              </div>
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </NotebookContext.Provider>
  );
};

/** The small "from cell: name" link printed under a result. */
export const CellLink = ({ name }: { name: string }) => {
  const { openCell } = useNotebook();
  return (
    <button
      className="cell-link"
      type="button"
      onClick={() => openCell(name)}
    >
      from cell: <span className="cell-link__name">{name}</span>
    </button>
  );
};
