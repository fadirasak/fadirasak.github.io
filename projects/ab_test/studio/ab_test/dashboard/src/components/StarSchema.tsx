// @deno-types="npm:@types/react@19.3.0"
import { useMemo } from "react";
import { type Edge, Position, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";

import { useMarimoValue } from "../lib/use-marimo-value.ts";
import { formatInteger } from "../lib/data.ts";
import { useElementWidth } from "../lib/use-element-width.ts";
import type { Palette } from "../lib/theme.ts";
import { CellLink, useNotebook } from "./Inspector.tsx";
import { Method } from "./Method.tsx";
import { TableNode, type TableNodeType } from "./TableNode.tsx";

type Dimension = {
  table: string;
  key: string;
  attribute: string;
  rows: number;
};

type DataModel = {
  fact: { table: string; rows: number; columns: number; measures: string[] };
  dimensions: Dimension[];
};

const NODE_TYPES = { table: TableNode };

/**
 * Two dimensions to the left of the fact table, two to its right. Nodes are
 * 190px wide; the 150px gaps are what the join-key labels need to sit on the
 * line rather than on top of a table.
 */
const SLOTS = [
  { x: 0, y: 0, side: Position.Right, factHandle: "left" },
  { x: 680, y: 0, side: Position.Left, factHandle: "right" },
  { x: 0, y: 236, side: Position.Right, factHandle: "left" },
  { x: 680, y: 236, side: Position.Left, factHandle: "right" },
];

export const StarSchema = ({ palette }: { palette: Palette }) => {
  const { hostRef, value } = useMarimoValue<DataModel>("data_model");
  const { openTable } = useNotebook();
  const { ref, width } = useElementWidth();
  const stacked = width > 0 && width < 680;

  const { edges, nodes } = useMemo(() => {
    if (value === undefined) {
      return { edges: [] as Edge[], nodes: [] as TableNodeType[] };
    }

    const dimensionNodes: TableNodeType[] = value.dimensions.map(
      (dimension, index) => {
        const slot = SLOTS[index % SLOTS.length];
        return {
          data: {
            handles: [{ id: "out", position: slot.side, type: "source" }],
            isFact: false,
            keys: [
              { name: dimension.key, primary: true },
              { name: dimension.attribute, primary: false },
            ],
            rows: dimension.rows,
            table: dimension.table,
          },
          id: dimension.table,
          position: { x: slot.x, y: slot.y },
          type: "table",
        };
      },
    );

    const factNode: TableNodeType = {
      data: {
        handles: [
          { id: "left", position: Position.Left, type: "target" },
          { id: "right", position: Position.Right, type: "target" },
        ],
        isFact: true,
        keys: value.dimensions.map((dimension) => ({
          name: dimension.key,
          primary: false,
        })),
        measures: value.fact.measures,
        rows: value.fact.rows,
        table: value.fact.table,
      },
      id: value.fact.table,
      position: { x: 340, y: 112 },
      type: "table",
    };

    const factEdges: Edge[] = value.dimensions.map((dimension, index) => {
      const slot = SLOTS[index % SLOTS.length];
      return {
        id: `${dimension.table}-${value.fact.table}`,
        label: dimension.key,
        labelBgPadding: [6, 3],
        labelBgStyle: { fill: palette.panel, stroke: palette.rule },
        labelStyle: { fill: palette.inkSoft, fontSize: 11 },
        source: dimension.table,
        sourceHandle: "out",
        style: { stroke: palette.inkFaint, strokeWidth: 1 },
        target: value.fact.table,
        targetHandle: slot.factHandle,
        type: "smoothstep",
      };
    });

    return { edges: factEdges, nodes: [...dimensionNodes, factNode] };
  }, [palette, value]);

  const alt = value === undefined
    ? "Star schema diagram, loading."
    : `Star schema. The fact table ${value.fact.table} holds ${
      formatInteger(value.fact.rows)
    } rows and joins to ${value.dimensions.length} dimension tables: ${
      value.dimensions
        .map(
          (dimension) =>
            `${dimension.table} on ${dimension.key}, ${
              formatInteger(dimension.rows)
            } rows`,
        )
        .join("; ")
    }.`;

  return (
    <div ref={ref}>
      <span ref={hostRef} hidden mo-value="data_model" />

      {value === undefined ? <div className="pending" /> : (
        <>
          <p className="panel-block__note">
            Select a table to read its columns and a few example rows.
          </p>

          {stacked
            ? (
              <div className="schema-stack">
                <button
                  className="node node--fact node--button"
                  onClick={() => openTable(value.fact.table)}
                  type="button"
                >
                  <span className="node__name">{value.fact.table}</span>
                  <span className="node__rows">
                    {formatInteger(value.fact.rows)} rows &middot;{" "}
                    {value.fact.columns} columns
                  </span>
                  <span className="node__keys">
                    {value.fact.measures.join(", ")}
                  </span>
                </button>
                {value.dimensions.map((dimension) => (
                  <div key={dimension.table}>
                    <p className="schema-stack__join">
                      joined on {dimension.key}
                    </p>
                    <button
                      className="node node--button"
                      onClick={() => openTable(dimension.table)}
                      type="button"
                    >
                      <span className="node__name">{dimension.table}</span>
                      <span className="node__rows">
                        {formatInteger(dimension.rows)} rows
                      </span>
                      <span className="node__keys">
                        <span className="node__key node__key--pk">
                          {dimension.key}
                        </span>
                        <br />
                        <span className="node__key">{dimension.attribute}</span>
                      </span>
                    </button>
                  </div>
                ))}
              </div>
            )
            : (
              <div className="schema" role="img" aria-label={alt}>
                <ReactFlow
                  edges={edges}
                  edgesFocusable={false}
                  fitView
                  fitViewOptions={{ padding: 0.14 }}
                  nodes={nodes}
                  nodesConnectable={false}
                  nodesDraggable={false}
                  nodeTypes={NODE_TYPES}
                  onNodeClick={(_, node) => openTable(node.id)}
                  panOnDrag={false}
                  panOnScroll={false}
                  preventScrolling={false}
                  proOptions={{ hideAttribution: true }}
                  zoomOnDoubleClick={false}
                  zoomOnPinch={false}
                  zoomOnScroll={false}
                />
              </div>
            )}

          <CellLink name="gold_customers" />

          <Method>
            <p>
              One row per customer in{" "}
              <code>{value.fact.table}</code>, with the test assignment and the
              three measures (<code>
                {value.fact.measures.join("</code>, <code>")}
              </code>) kept on the fact table. Each dimension is built by taking
              the distinct values of its attribute, sorting them, and numbering
              them, so the surrogate key is stable across runs.
            </p>
            <p>
              The joins are inner joins on the surrogate keys, which is why the
              fact table still holds all {formatInteger(value.fact.rows)}{" "}
              customers: every customer matches exactly one row in each
              dimension. The audience filter joins <code>dim_segment</code> and
              {" "}
              <code>dim_channel</code>{" "}
              back on, then filters on the column the audience names.
            </p>
          </Method>
        </>
      )}
    </div>
  );
};
