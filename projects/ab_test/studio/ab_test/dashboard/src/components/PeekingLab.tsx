// @deno-types="npm:@types/react@19.3.0"
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { line as d3line, scaleLinear } from "d3";
import * as Switch from "@radix-ui/react-switch";

import { useMarimoValue } from "../lib/use-marimo-value.ts";
import { useElementWidth } from "../lib/use-element-width.ts";
import { formatInteger, formatPercent, formatScore } from "../lib/data.ts";
import type { Palette } from "../lib/theme.ts";
import { CellLink } from "./Inspector.tsx";

export type PeekingLabValue = {
  plain_cutoff: number;
  strict_cutoffs: number[];
  looks_per_test: number;
  customers_per_look: number;
  drawn_from: number;
  sample_size: number;
  tests: number[][];
  false_win_rate_plain: number;
  false_win_rate_strict: number;
  false_win_rate_once: number;
};

type Run = { id: number; scores: number[] };

const STEP_MS = 120;
const MARGIN = { bottom: 42, left: 44, right: 108, top: 18 };

/** The look at which a test would first be called a win, or null. */
const crossingLook = (scores: number[], cutoffs: number[]): number | null => {
  for (let index = 0; index < scores.length; index += 1) {
    if (Math.abs(scores[index]) > cutoffs[index]) {
      return index + 1;
    }
  }
  return null;
};

export const PeekingLab = ({ palette }: { palette: Palette }) => {
  const { hostRef, value } = useMarimoValue<PeekingLabValue>("peeking_lab");
  const { ref, width } = useElementWidth();
  const reduceMotion = useReducedMotion();

  const [runs, setRuns] = useState<Run[]>([]);
  const [revealed, setRevealed] = useState(0);
  const [strict, setStrict] = useState(false);
  const nextIndex = useRef(0);
  const timer = useRef<number | undefined>(undefined);

  const looks = value?.looks_per_test ?? 10;

  const cutoffs = useMemo(
    () =>
      value === undefined
        ? []
        : strict
        ? value.strict_cutoffs
        : Array.from({ length: looks }, () => value.plain_cutoff),
    [looks, strict, value],
  );

  const current = runs[runs.length - 1];

  const runTest = useCallback(() => {
    if (value === undefined) {
      return;
    }
    const scores = value.tests[nextIndex.current % value.tests.length];
    nextIndex.current += 1;
    setRuns((previous) => [...previous, { id: nextIndex.current, scores }]);
    setRevealed(reduceMotion ? looks : 1);
  }, [looks, reduceMotion, value]);

  useEffect(() => {
    if (current === undefined || revealed >= looks) {
      return;
    }
    timer.current = globalThis.setTimeout(
      () => setRevealed((shown) => shown + 1),
      STEP_MS,
    );
    return () => globalThis.clearTimeout(timer.current);
  }, [current, looks, revealed]);

  const crossings = useMemo(
    () => runs.map((run) => crossingLook(run.scores, cutoffs)),
    [cutoffs, runs],
  );
  const falseWins = crossings.filter((look) => look !== null).length;
  const currentCrossing = crossings[crossings.length - 1] ?? null;
  const flagged = currentCrossing !== null && revealed >= currentCrossing;

  const plotWidth = Math.max(60, width - MARGIN.left - MARGIN.right);
  const plotHeight = 268;

  const ceiling = useMemo(() => {
    const peaks = runs.flatMap((run) => run.scores.map(Math.abs));
    // With the plain bar the interesting range is just above 1.96; with the
    // stricter bars the whole falling boundary has to be visible, which is
    // itself the point being made.
    const floor = strict ? Math.max(...cutoffs, 1) : 2.5;
    return Math.max(floor, ...peaks.map((peak) => peak * 1.1)) * 1.04;
  }, [cutoffs, runs, strict]);

  const x = useMemo(
    () => scaleLinear().domain([1, looks]).range([0, plotWidth]),
    [looks, plotWidth],
  );
  const y = useMemo(
    () => scaleLinear().domain([0, ceiling]).range([plotHeight, 0]),
    [ceiling],
  );

  const path = useMemo(
    () =>
      d3line<number>()
        .x((_: number, index: number) => x(index + 1))
        .y((score: number) => y(Math.abs(score))),
    [x, y],
  );

  const cutoffPath = useMemo(
    () =>
      d3line<number>()
        .x((_: number, index: number) => x(index + 1))
        .y((cutoff: number) => y(cutoff))(cutoffs) ?? "",
    [cutoffs, x, y],
  );

  const history = runs.slice(0, -1).slice(-30);

  return (
    <div className="lab" ref={ref}>
      <span ref={hostRef} hidden mo-value="peeking_lab" />

      {value === undefined ? <div className="pending" /> : (
        <>
          <div className="lab__controls">
            <button
              className="button button--primary"
              onClick={runTest}
              type="button"
            >
              Run a fake test
            </button>

            <label className="toggle">
              <Switch.Root
                checked={strict}
                className="toggle__track"
                onCheckedChange={setStrict}
              >
                <Switch.Thumb className="toggle__thumb" />
              </Switch.Root>
              <span className="toggle__label">Use stricter cut-offs</span>
            </label>

            <dl className="lab__count" aria-live="polite">
              <div>
                <dt>Tests run</dt>
                <dd>{runs.length}</dd>
              </div>
              <div>
                <dt>False wins</dt>
                <dd className={falseWins > 0 ? "lab__count--flag" : undefined}>
                  {falseWins}
                </dd>
              </div>
            </dl>
          </div>

          {width === 0 ? null : (
            <svg
              aria-label={`Simulated tests scored after each of ${looks} looks, against the ${
                strict ? "falling stricter" : "1.96"
              } cut-off. ${runs.length} tests run, ${falseWins} called a false win.`}
              className="lab__svg"
              height={plotHeight + MARGIN.top + MARGIN.bottom}
              role="img"
              viewBox={`0 0 ${width} ${
                plotHeight + MARGIN.top + MARGIN.bottom
              }`}
              width={width}
            >
              <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
                {y.ticks(4).map((tick: number) => (
                  <g key={tick} transform={`translate(0,${y(tick)})`}>
                    <line stroke={palette.ruleSoft} x1={0} x2={plotWidth} />
                    <text
                      className="chart__tick"
                      fill={palette.inkFaint}
                      textAnchor="end"
                      x={-10}
                      y={4}
                    >
                      {formatScore(tick)}
                    </text>
                  </g>
                ))}
                {Array.from({ length: looks }, (_, index) => index + 1).map(
                  (look) => (
                    <text
                      className="chart__tick"
                      fill={palette.inkFaint}
                      key={look}
                      textAnchor="middle"
                      x={x(look)}
                      y={plotHeight + 22}
                    >
                      {look}
                    </text>
                  ),
                )}

                <path
                  d={cutoffPath}
                  fill="none"
                  stroke={palette.inkSoft}
                  strokeDasharray="5 4"
                  strokeWidth={1.25}
                />
                <text
                  className="chart__value"
                  fill={palette.inkSoft}
                  textAnchor="start"
                  x={plotWidth + 10}
                  y={y(cutoffs[looks - 1]) + 4}
                >
                  {strict ? "stricter cut-off" : "1.96 cut-off"}
                </text>

                {history.map((run) => (
                  <path
                    d={path(run.scores) ?? ""}
                    fill="none"
                    key={run.id}
                    opacity={0.16}
                    stroke={palette.inkSoft}
                    strokeWidth={1}
                  />
                ))}

                {current === undefined ? null : (
                  <>
                    <path
                      d={path(current.scores.slice(0, revealed)) ?? ""}
                      fill="none"
                      stroke={flagged ? palette.warn : palette.ink}
                      strokeLinecap="round"
                      strokeWidth={2.25}
                    />
                    {revealed === 0 ? null : (
                      <motion.circle
                        animate={{
                          cx: x(revealed),
                          cy: y(Math.abs(current.scores[revealed - 1])),
                        }}
                        fill={flagged ? palette.warn : palette.ink}
                        initial={false}
                        r={4}
                        transition={reduceMotion
                          ? { duration: 0 }
                          : { duration: STEP_MS / 1000 }}
                      />
                    )}
                    {currentCrossing === null || !flagged ? null : (
                      <g>
                        <line
                          stroke={palette.warn}
                          strokeDasharray="2 3"
                          x1={x(currentCrossing)}
                          x2={x(currentCrossing)}
                          y1={y(Math.abs(current.scores[currentCrossing - 1]))}
                          y2={plotHeight}
                        />
                        <text
                          className="chart__value"
                          fill={palette.warn}
                          textAnchor="middle"
                          x={x(currentCrossing)}
                          y={y(Math.abs(current.scores[currentCrossing - 1])) -
                            12}
                        >
                          called a win at look {currentCrossing}
                        </text>
                      </g>
                    )}
                  </>
                )}
              </g>
              <text
                className="chart__axis"
                fill={palette.inkFaint}
                x={MARGIN.left}
                y={plotHeight + MARGIN.top + 38}
              >
                Look &middot; {formatInteger(value.customers_per_look)}{" "}
                more customers each time
              </text>
            </svg>
          )}

          <p className="caveat">
            {runs.length === 0
              ? `Each run plays one of ${
                formatInteger(value.sample_size)
              } real simulated tests, drawn at random from the ${
                formatInteger(value.drawn_from)
              } the notebook ran. Both groups got the same treatment, so any win is a false one.`
              : `Drawn at random from the ${
                formatInteger(value.drawn_from)
              } simulated tests, never picked for effect. Both groups got the same treatment, so any win is a false one.`}
          </p>
          <CellLink name="peeking_lab" />
        </>
      )}
    </div>
  );
};
