// @deno-types="npm:@types/react@19.3.0"
import { createContext, useContext } from "react";
import { Handle, type Node, type NodeProps, Position } from "@xyflow/react";

export type CellNodeData = {
  name: string;
  group: string;
  lines: number;
  reactive: boolean;
  onOpen: (name: string) => void;
};

/**
 * Hover and pulse state lives here rather than in each node's `data`, so that
 * highlighting never rebuilds React Flow's node array. Rebuilding it swaps the
 * element under the pointer and the first click after a hover gets lost.
 */
export type MapHighlight = {
  /** Names that stay lit: the hovered cell and whatever it is wired to. */
  connected: Set<string> | null;
  /** Set briefly after the audience changes, for the cells that re-ran. */
  pulsing: Set<string>;
};

export const MapHighlightContext = createContext<MapHighlight>({
  connected: null,
  pulsing: new Set<string>(),
});

export type CellNodeType = Node<CellNodeData, "cell">;

export type GroupNodeData = { group: string; count: number };
export type GroupNodeType = Node<GroupNodeData, "group">;

/** One named notebook cell. The box itself is the button that opens it. */
export const CellNode = ({ data, selected }: NodeProps<CellNodeType>) => {
  const highlight = useContext(MapHighlightContext);
  const dimmed = highlight.connected !== null &&
    !highlight.connected.has(data.name);
  return (
    <div
      className={[
        "cell-node",
        selected ? "cell-node--selected" : "",
        highlight.pulsing.has(data.name) ? "cell-node--pulsing" : "",
        dimmed ? "cell-node--dimmed" : "",
      ].join(" ").trim()}
    >
      <Handle
        id="left"
        isConnectable={false}
        position={Position.Left}
        style={{ opacity: 0, pointerEvents: "none" }}
        type="target"
      />
      <button
        className="cell-node__button nodrag nopan"
        onClick={() => data.onOpen(data.name)}
        title={`${data.name} \u00b7 ${data.lines} lines`}
        type="button"
      >
        <span className="cell-node__name">{data.name}</span>
      </button>
      <Handle
        id="right"
        isConnectable={false}
        position={Position.Right}
        style={{ opacity: 0, pointerEvents: "none" }}
        type="source"
      />
    </div>
  );
};

/** The frame and label around one section of the notebook. */
export const GroupNode = ({ data }: NodeProps<GroupNodeType>) => (
  <div className="group-node">
    <p className="group-node__title">{data.group}</p>
    <p className="group-node__count">
      {data.count} {data.count === 1 ? "cell" : "cells"}
    </p>
  </div>
);
