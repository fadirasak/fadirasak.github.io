/** Shapes the notebook publishes about itself, and the cell-map layout. */

export type CellNode = {
  name: string;
  group: string;
  defines: string[];
  reads: string[];
  lines: number;
  /** True when the cell re-runs because the audience dropdown changed. */
  reactive: boolean;
};

export type NotebookGraph = {
  groups: string[];
  nodes: CellNode[];
  edges: { source: string; target: string }[];
};

export type CellPreview = {
  columns: string[];
  dtypes: string[];
  rows: (string | number | null)[][];
  shape: [number, number];
};

export type NotebookCode = Record<string, string>;
export type NotebookOutputs = Record<string, CellPreview>;

export const GROUP_BLURB: Record<string, string> = {
  "Load": "Reads the published CSV once.",
  "Data model":
    "Builds the dimensions and the one-row-per-customer fact table.",
  "Tests":
    "The z-tests, t-tests and intervals behind every number on this page.",
  "Peeking": "The simulation that prices the cost of checking a test early.",
  "CUPED": "Variance reduction, tried and reported either way.",
  "App": "Everything this dashboard reads, including the audience filter.",
};

export const COLUMN_WIDTH = 228;
export const NODE_HEIGHT = 38;
export const NODE_GAP = 10;
export const GROUP_HEADER = 44;
export const GROUP_PADDING = 12;

export type MapLayout = {
  groups: {
    group: string;
    x: number;
    width: number;
    height: number;
    cells: string[];
  }[];
  positions: Record<string, { x: number; y: number }>;
  width: number;
  height: number;
};

/**
 * Lay the cell map out as one column per group, in notebook order. React Flow
 * needs absolute positions, and a column keeps a 17-cell group readable.
 */
export const layoutGraph = (graph: NotebookGraph): MapLayout => {
  const positions: Record<string, { x: number; y: number }> = {};
  const groups = graph.groups.map((group, index) => {
    const cells = graph.nodes
      .filter((node) => node.group === group)
      .map((node) => node.name);
    const x = index * COLUMN_WIDTH;
    cells.forEach((name, row) => {
      positions[name] = {
        x: x + GROUP_PADDING,
        y: GROUP_HEADER + row * (NODE_HEIGHT + NODE_GAP),
      };
    });
    return {
      cells,
      group,
      height: GROUP_HEADER + cells.length * (NODE_HEIGHT + NODE_GAP) +
        GROUP_PADDING,
      width: COLUMN_WIDTH - 16,
      x,
    };
  });

  return {
    groups,
    height: Math.max(...groups.map((group) => group.height)),
    positions,
    width: graph.groups.length * COLUMN_WIDTH,
  };
};
