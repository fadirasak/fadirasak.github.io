import { Handle, type Node, type NodeProps, Position } from "@xyflow/react";

import { formatInteger } from "../lib/data.ts";

export type TableData = {
  table: string;
  rows: number;
  isFact: boolean;
  keys: { name: string; primary: boolean }[];
  /** Measure columns, listed under the keys on the fact table. */
  measures?: string[];
  handles: { id: string; type: "source" | "target"; position: Position }[];
};

export type TableNodeType = Node<TableData, "table">;

/** One table in the star schema: its name, row count, and key columns. */
export const TableNode = ({ data }: NodeProps<TableNodeType>) => (
  <div
    className={data.isFact
      ? "node node--fact node--button"
      : "node node--button"}
  >
    <p className="node__name">{data.table}</p>
    <p className="node__rows">{formatInteger(data.rows)} rows</p>
    <p className="node__keys">
      {data.keys.map((key) => (
        <span
          className={key.primary ? "node__key node__key--pk" : "node__key"}
          key={key.name}
        >
          {key.name}
          <br />
        </span>
      ))}
      {(data.measures ?? []).map((measure, index) => (
        <span
          className={index === 0
            ? "node__key node__key--measure node__key--measure-first"
            : "node__key node__key--measure"}
          key={measure}
        >
          {measure}
          <br />
        </span>
      ))}
    </p>
    {data.handles.map((handle) => (
      <Handle
        id={handle.id}
        key={handle.id}
        isConnectable={false}
        position={handle.position}
        style={{ opacity: 0, pointerEvents: "none" }}
        type={handle.type}
      />
    ))}
  </div>
);
