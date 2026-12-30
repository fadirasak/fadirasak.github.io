// @deno-types="npm:@types/react@19.3.0"
import { useEffect, useMemo, useRef, useState } from "react";
import { type Edge, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";

import { useElementWidth } from "../lib/use-element-width.ts";
import { useMarimoValue } from "../lib/use-marimo-value.ts";
import {
  GROUP_BLURB,
  layoutGraph,
  type NotebookGraph,
} from "../lib/notebook.ts";
import type { Palette } from "../lib/theme.ts";
import {
  CellNode,
  GroupNode,
  type MapHighlight,
  MapHighlightContext,
} from "./CellNode.tsx";
import { useNotebook } from "./Inspector.tsx";

const NODE_TYPES = { cell: CellNode, group: GroupNode };
const PULSE_MS = 1500;

type CanvasProps = {
  graph: NotebookGraph;
  layout: ReturnType<typeof layoutGraph>;
  palette: Palette;
  pulsing: boolean;
  onOpen: (name: string) => void;
};

const Canvas = ({ graph, layout, palette, pulsing, onOpen }: CanvasProps) => {
  const [hovered, setHovered] = useState<string | null>(null);

  const connected = useMemo(() => {
    if (hovered === null) {
      return null;
    }
    const names = new Set<string>([hovered]);
    for (const edge of graph.edges) {
      if (edge.source === hovered) {
        names.add(edge.target);
      }
      if (edge.target === hovered) {
        names.add(edge.source);
      }
    }
    return names;
  }, [graph.edges, hovered]);

  const nodes = useMemo(
    () => [
      ...layout.groups.map((group) => ({
        data: { count: group.cells.length, group: group.group },
        draggable: false,
        id: `group:${group.group}`,
        position: { x: group.x, y: 0 },
        selectable: false,
        style: { height: group.height, width: group.width },
        type: "group" as const,
      })),
      ...graph.nodes.map((node) => ({
        data: {
          group: node.group,
          lines: node.lines,
          name: node.name,
          onOpen,
          reactive: node.reactive,
        },
        id: node.name,
        position: layout.positions[node.name],
        type: "cell" as const,
      })),
    ],
    // Deliberately free of hover and pulse state: see MapHighlightContext.
    [graph.nodes, layout, onOpen],
  );

  const highlight = useMemo<MapHighlight>(
    () => ({
      connected,
      pulsing: new Set(
        pulsing
          ? graph.nodes.filter((node) => node.reactive).map((node) => node.name)
          : [],
      ),
    }),
    [connected, graph.nodes, pulsing],
  );

  const edges = useMemo<Edge[]>(
    () =>
      graph.edges.map((edge) => {
        const lit = connected !== null &&
          (edge.source === hovered || edge.target === hovered);
        return {
          id: `${edge.source}->${edge.target}`,
          source: edge.source,
          sourceHandle: "right",
          style: {
            opacity: connected === null ? 0.3 : lit ? 0.95 : 0.06,
            stroke: lit ? palette.mens : palette.inkFaint,
            strokeWidth: lit ? 1.5 : 1,
          },
          target: edge.target,
          targetHandle: "left",
          type: "smoothstep",
          zIndex: lit ? 2 : 0,
        };
      }),
    [connected, graph.edges, hovered, palette],
  );

  return (
    <MapHighlightContext.Provider value={highlight}>
      <ReactFlow
        edges={edges}
        edgesFocusable={false}
        fitView
        fitViewOptions={{ padding: 0.08 }}
        maxZoom={1.6}
        minZoom={0.3}
        nodes={nodes}
        nodesConnectable={false}
        nodesFocusable={false}
        nodesDraggable={false}
        nodeTypes={NODE_TYPES}
        onNodeMouseEnter={(_, node) => setHovered(node.id)}
        onNodeMouseLeave={() => setHovered(null)}
        panOnScroll={false}
        preventScrolling={false}
        proOptions={{ hideAttribution: true }}
        zoomOnDoubleClick={false}
        zoomOnScroll={false}
      />
    </MapHighlightContext.Provider>
  );
};

/**
 * The notebook's own cell graph: one box per named cell, arrows for the values
 * one cell passes to another, grouped by what the section does. Everything
 * here is read out of the notebook, not written by hand.
 */
export const NotebookMap = ({ palette }: { palette: Palette }) => {
  const { graph, openCell } = useNotebook();
  const { ref, width } = useElementWidth();
  const [pulsing, setPulsing] = useState(false);
  const summary = useMarimoValue<{ audience: string }>("audience_summary");
  const audience = summary.value?.audience;
  const first = useRef(true);
  const layout = useMemo(
    () => (graph === undefined ? null : layoutGraph(graph)),
    [graph],
  );

  useEffect(() => {
    if (audience === undefined) {
      return;
    }
    // The first value is the page loading, not the reader changing anything.
    if (first.current) {
      first.current = false;
      return;
    }
    setPulsing(true);
    const timer = globalThis.setTimeout(() => setPulsing(false), PULSE_MS);
    return () => globalThis.clearTimeout(timer);
  }, [audience]);

  const asList = width > 0 && width < 720;

  return (
    <div ref={ref}>
      <span ref={summary.hostRef} hidden mo-value="audience_summary" />
      {graph === undefined || layout === null
        ? <div className="pending" />
        : asList
        ? (
          <div className="map-list">
            {graph.groups.map((group) => (
              <section key={group}>
                <h3 className="map-list__group">{group}</h3>
                <p className="map-list__blurb">{GROUP_BLURB[group]}</p>
                <ul>
                  {graph.nodes
                    .filter((node) => node.group === group)
                    .map((node) => (
                      <li key={node.name}>
                        <button
                          className={node.reactive && pulsing
                            ? "map-list__cell map-list__cell--pulsing"
                            : "map-list__cell"}
                          onClick={() => openCell(node.name)}
                          type="button"
                        >
                          <span className="map-list__name">{node.name}</span>
                          <span className="map-list__meta">
                            {node.lines} lines &middot; reads{" "}
                            {node.reads.length}
                          </span>
                        </button>
                      </li>
                    ))}
                </ul>
              </section>
            ))}
          </div>
        )
        : (
          <>
            <div
              className="map"
              style={{
                height: `${
                  Math.min(640, Math.max(380, layout.height * 0.82))
                }px`,
              }}
            >
              <Canvas
                graph={graph}
                layout={layout}
                onOpen={openCell}
                palette={palette}
                pulsing={pulsing}
              />
            </div>
            <ul className="map-legend">
              {graph.groups.map((group) => (
                <li key={group}>
                  <strong>{group}</strong> {GROUP_BLURB[group]}
                </li>
              ))}
            </ul>
          </>
        )}
    </div>
  );
};
