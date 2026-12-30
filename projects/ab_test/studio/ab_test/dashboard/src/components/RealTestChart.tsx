// @deno-types="npm:@types/react@19.3.0"
import { useCallback, useMemo } from "react";
import * as Plot from "@observablehq/plot";

import { useMarimoValue } from "../lib/use-marimo-value.ts";
import { formatInteger, formatScore, toNumber } from "../lib/data.ts";
import { type Palette, plotStyle } from "../lib/theme.ts";
import { CellLink } from "./Inspector.tsx";
import { PlotFigure } from "./PlotFigure.tsx";

type Look = {
  look: number;
  customers_so_far: number;
  z_score: number;
  cutoff: number;
  can_stop: boolean;
};

type PeekingSummary = {
  looks: Look[];
  first_crossing: Look | null;
  total_customers: number;
};

/** The real men's email test, scored after each tenth of the data arrives. */
export const RealTestChart = ({ palette }: { palette: Palette }) => {
  const { hostRef, value } = useMarimoValue<PeekingSummary>("peeking_summary");

  const looks = useMemo(
    () =>
      (value?.looks ?? []).map((look) => ({
        canStop: look.can_stop,
        customers: toNumber(look.customers_so_far),
        cutoff: toNumber(look.cutoff),
        look: toNumber(look.look),
        score: toNumber(look.z_score),
      })),
    [value],
  );

  const render = useCallback(
    (width: number) =>
      Plot.plot({
        height: 286,
        marginBottom: 44,
        marginLeft: 46,
        marginRight: width < 520 ? 22 : 92,
        marginTop: 22,
        style: plotStyle(palette),
        width,
        x: {
          domain: [1, 10],
          grid: false,
          label: "Look \u2192",
          labelAnchor: "left",
          labelOffset: 36,
          tickFormat: (look: number) => String(look),
          tickPadding: 10,
          ticks: looks.map((look) => look.look),
          tickSize: 0,
        },
        y: {
          domain: [0, Math.max(...looks.map((look) => look.cutoff)) * 1.08],
          grid: false,
          label: "Test score",
          labelAnchor: "top",
          tickPadding: 8,
          ticks: 4,
          tickSize: 0,
        },
        marks: [
          Plot.ruleY([0], { stroke: palette.rule, strokeWidth: 1 }),
          Plot.line(looks, {
            stroke: palette.none,
            strokeDasharray: "5 4",
            strokeWidth: 1.25,
            x: "look",
            y: "cutoff",
          }),
          Plot.line(looks, {
            stroke: palette.mens,
            strokeWidth: 2.25,
            x: "look",
            y: "score",
          }),
          Plot.dot(looks.filter((look) => look.canStop), {
            fill: palette.mens,
            r: 3.75,
            stroke: palette.panel,
            strokeWidth: 1.25,
            x: "look",
            y: "score",
          }),
          Plot.dot(looks.filter((look) => !look.canStop), {
            fill: palette.panel,
            r: 3.75,
            stroke: palette.mens,
            strokeWidth: 1.5,
            x: "look",
            y: "score",
          }),
          Plot.text(looks.filter((look) => look.look === 10), {
            dx: width < 520 ? -8 : 10,
            dy: width < 520 ? -14 : 0,
            fill: palette.mens,
            fontSize: 13,
            fontWeight: 600,
            text: () => "Men's email",
            textAnchor: width < 520 ? "end" : "start",
            x: "look",
            y: "score",
          }),
          Plot.text(looks.filter((look) => look.look === 10), {
            dx: width < 520 ? -8 : 10,
            dy: width < 520 ? 14 : 0,
            fill: palette.inkFaint,
            fontSize: 13,
            text: () => "Stricter cut-off",
            textAnchor: width < 520 ? "end" : "start",
            x: "look",
            y: "cutoff",
          }),
          Plot.ruleX(looks.filter((look) => look.canStop).slice(0, 1), {
            stroke: palette.ink,
            strokeDasharray: "2 3",
            strokeWidth: 1,
            x: "look",
          }),
        ],
      }),
    [looks, palette],
  );

  const crossing = value?.first_crossing ?? null;

  const alt = looks.length === 0
    ? "Peeking chart, loading."
    : `The men's email test score at each of ${looks.length} looks, rising from ${
      formatScore(looks[0]?.score ?? 0)
    } to ${
      formatScore(looks[looks.length - 1]?.score ?? 0)
    }, against a cut-off that falls from ${
      formatScore(looks[0]?.cutoff ?? 0)
    } to ${
      formatScore(looks[looks.length - 1]?.cutoff ?? 0)
    }. The score crosses the cut-off at look ${
      crossing === null ? "\u2014" : toNumber(crossing.look)
    }.`;

  return (
    <div>
      <span ref={hostRef} hidden mo-value="peeking_summary" />
      {value === undefined ? <div className="pending" /> : (
        <>
          <PlotFigure alt={alt} render={render} />
          {crossing === null ? null : (
            <p className="callout">
              The men&rsquo;s email clears the stricter cut-off at look{" "}
              {toNumber(crossing.look)}, after{" "}
              {formatInteger(crossing.customers_so_far)} of{" "}
              {formatInteger(value.total_customers)} customers &mdash; score
              {" "}
              {formatScore(crossing.z_score)} against a cut-off of{" "}
              {formatScore(crossing.cutoff)}. A team using a plain 1.96 bar
              would have stopped even earlier, on weaker evidence.
            </p>
          )}
          <p className="caveat">
            The arrival order is simulated. This dataset carries no dates, so
            the customers were shuffled once with a fixed seed and dealt out in
            ten equal batches. The order is illustrative; the final score is the
            real one.
          </p>
          <CellLink name="peeking_real" />
        </>
      )}
    </div>
  );
};
