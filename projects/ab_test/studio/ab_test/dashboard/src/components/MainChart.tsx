// @deno-types="npm:@types/react@19.3.0"
import { useMemo, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { scaleLinear } from "d3";

import { useElementWidth } from "../lib/use-element-width.ts";
import {
  formatInteger,
  type MetricSpec,
  segmentColor,
  segmentLabel,
} from "../lib/data.ts";
import type { Palette } from "../lib/theme.ts";

export type ChartRow = {
  segment: string;
  customers: number;
  value: number;
  low: number;
  high: number;
};

type MainChartProps = {
  rows: ChartRow[];
  metric: MetricSpec;
  palette: Palette;
};

const ROW_HEIGHT = 74;
const BAR_HEIGHT = 20;
const MARGIN = { bottom: 52, left: 132, right: 92, top: 14 };
const EASE = [0.22, 0.61, 0.36, 1] as const;

/**
 * The main chart: one bar per group with its 95% range. Values move to their
 * new position rather than being redrawn, so a change of audience or metric
 * reads as the same bars moving.
 */
export const MainChart = ({ rows, metric, palette }: MainChartProps) => {
  const { ref, width } = useElementWidth();
  const reduceMotion = useReducedMotion();
  const [active, setActive] = useState<string | null>(null);

  const narrow = width > 0 && width < 560;
  const margin = narrow ? { bottom: 52, left: 96, right: 58, top: 14 } : MARGIN;
  const height = rows.length * ROW_HEIGHT + margin.top + margin.bottom;
  const plotWidth = Math.max(80, width - margin.left - margin.right);

  const scale = useMemo(() => {
    const top = Math.max(0.0001, ...rows.map((row) => row.high)) * 1.08;
    return scaleLinear().domain([0, top]).range([0, plotWidth]);
  }, [plotWidth, rows]);

  const ticks = useMemo(() => scale.ticks(narrow ? 3 : 5), [narrow, scale]);

  const transition = reduceMotion
    ? { duration: 0 }
    : { duration: 0.6, ease: EASE };

  const activeRow = rows.find((row) => row.segment === active) ?? null;
  const activeIndex = activeRow === null ? -1 : rows.indexOf(activeRow);

  if (width === 0) {
    return <div className="chart" ref={ref} />;
  }

  return (
    <div className="chart" ref={ref}>
      <svg
        aria-label={`${metric.axis} for each group, with 95% ranges.`}
        className="chart__svg"
        height={height}
        role="img"
        viewBox={`0 0 ${width} ${height}`}
        width={width}
      >
        <g transform={`translate(${margin.left},${margin.top})`}>
          {ticks.map((tick: number) => (
            <g key={tick} transform={`translate(${scale(tick)},0)`}>
              <line
                stroke={palette.ruleSoft}
                y1={0}
                y2={rows.length * ROW_HEIGHT}
              />
              <text
                className="chart__tick"
                fill={palette.inkFaint}
                textAnchor="middle"
                y={rows.length * ROW_HEIGHT + 22}
              >
                {metric.format(tick)}
              </text>
            </g>
          ))}
          <line
            stroke={palette.rule}
            y1={0}
            y2={rows.length * ROW_HEIGHT}
          />

          {rows.map((row, index) => {
            const colour = segmentColor(row.segment, palette);
            const centre = index * ROW_HEIGHT + ROW_HEIGHT / 2;
            const isActive = row.segment === active;
            return (
              <g key={row.segment}>
                <text
                  className="chart__group"
                  fill={isActive ? palette.ink : palette.inkSoft}
                  textAnchor="end"
                  x={-16}
                  y={centre - 5}
                >
                  {segmentLabel(row.segment)}
                </text>
                <text
                  className="chart__count"
                  fill={palette.inkFaint}
                  textAnchor="end"
                  x={-16}
                  y={centre + 13}
                >
                  {formatInteger(row.customers)}
                </text>

                <motion.rect
                  animate={{ width: Math.max(0, scale(row.value)) }}
                  fill={colour}
                  height={BAR_HEIGHT}
                  initial={false}
                  opacity={active === null || isActive ? 1 : 0.45}
                  rx={2}
                  transition={transition}
                  y={centre - BAR_HEIGHT / 2}
                />

                {
                  /* The low half of the range sits on top of the bar, so it
                    is drawn in the panel colour; the high half extends past
                    the bar and is drawn in the group's own colour. */
                }
                <motion.line
                  animate={{ x1: scale(row.low), x2: scale(row.value) }}
                  initial={false}
                  stroke={palette.panel}
                  strokeWidth={1.5}
                  transition={transition}
                  y1={centre}
                  y2={centre}
                />
                <motion.line
                  animate={{ x1: scale(row.low), x2: scale(row.low) }}
                  initial={false}
                  stroke={palette.panel}
                  strokeWidth={1.5}
                  transition={transition}
                  y1={centre - 6}
                  y2={centre + 6}
                />
                <motion.line
                  animate={{ x1: scale(row.value), x2: scale(row.high) }}
                  initial={false}
                  stroke={colour}
                  strokeWidth={1.5}
                  transition={transition}
                  y1={centre}
                  y2={centre}
                />
                <motion.line
                  animate={{ x1: scale(row.high), x2: scale(row.high) }}
                  initial={false}
                  stroke={colour}
                  strokeWidth={1.5}
                  transition={transition}
                  y1={centre - 6}
                  y2={centre + 6}
                />

                <motion.text
                  animate={{ x: scale(row.high) + 12 }}
                  className="chart__value"
                  fill={colour}
                  initial={false}
                  textAnchor="start"
                  transition={transition}
                  y={centre + 5}
                >
                  {metric.format(row.value)}
                </motion.text>

                <rect
                  aria-label={`${segmentLabel(row.segment)}: ${
                    metric.format(row.value)
                  }, 95% range ${metric.format(row.low)} to ${
                    metric.format(row.high)
                  }, ${formatInteger(row.customers)} customers.`}
                  className="chart__hit"
                  height={ROW_HEIGHT}
                  onBlur={() => setActive(null)}
                  onFocus={() => setActive(row.segment)}
                  onPointerEnter={() => setActive(row.segment)}
                  onPointerLeave={() => setActive(null)}
                  tabIndex={0}
                  width={plotWidth + margin.right - 8}
                  x={-margin.left + 4}
                  y={index * ROW_HEIGHT}
                />
              </g>
            );
          })}
        </g>
        <text
          className="chart__axis"
          fill={palette.inkFaint}
          x={margin.left}
          y={height - 6}
        >
          {metric.axis}
        </text>
      </svg>

      {activeRow === null ? null : (
        <div
          className="chart__tip"
          style={{
            left: `${margin.left}px`,
            top: `${
              margin.top + activeIndex * ROW_HEIGHT + ROW_HEIGHT / 2 - 4
            }px`,
          }}
        >
          <p className="chart__tip-name">{segmentLabel(activeRow.segment)}</p>
          <dl>
            <dt>Customers</dt>
            <dd>{formatInteger(activeRow.customers)}</dd>
            <dt>{metric.label}</dt>
            <dd>{metric.format(activeRow.value)}</dd>
            <dt>95% range</dt>
            <dd>
              {metric.format(activeRow.low)} to {metric.format(activeRow.high)}
            </dd>
          </dl>
        </div>
      )}
    </div>
  );
};
