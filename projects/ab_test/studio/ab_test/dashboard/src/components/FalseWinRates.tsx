// @deno-types="npm:@types/react@19.3.0"
import { useCallback, useMemo } from "react";
import * as Plot from "@observablehq/plot";

import { useMarimoValue } from "../lib/use-marimo-value.ts";
import { formatInteger, formatPercent, toNumber } from "../lib/data.ts";
import { type Palette, plotStyle } from "../lib/theme.ts";
import { CellLink } from "./Inspector.tsx";
import { PlotFigure } from "./PlotFigure.tsx";

type PeekingSummary = {
  false_win_rates: { label: string; rate: number }[];
  total_customers: number;
  simulations: number;
  looks_per_test: number;
};

/** The settled answer from all simulated tests, beside the hands-on lab. */
export const FalseWinRates = ({ palette }: { palette: Palette }) => {
  const { hostRef, value } = useMarimoValue<PeekingSummary>("peeking_summary");

  const rates = useMemo(
    () =>
      (value?.false_win_rates ?? []).map((entry) => ({
        label: entry.label,
        rate: toNumber(entry.rate),
      })),
    [value],
  );

  const render = useCallback(
    (width: number) =>
      Plot.plot({
        height: 24 + rates.length * 58,
        marginBottom: 36,
        marginLeft: Math.min(230, Math.max(136, width * 0.38)),
        marginRight: 54,
        marginTop: 6,
        style: plotStyle(palette),
        width,
        x: {
          domain: [0, Math.max(...rates.map((entry) => entry.rate)) * 1.22],
          grid: false,
          label: "False winners \u2192",
          labelAnchor: "left",
          labelOffset: 30,
          // Not Plot's `percent`, which rescales the data but not an explicit
          // domain. The domain stays in proportions and only labels change.
          tickFormat: (rate: number) => formatPercent(rate, 0),
          tickPadding: 10,
          ticks: 4,
          tickSize: 0,
        },
        y: {
          domain: rates.map((entry) => entry.label),
          label: null,
          tickPadding: 10,
          tickSize: 0,
        },
        marks: [
          Plot.barX(rates, {
            fill: (entry: { rate: number }) =>
              entry.rate > 0.1 ? palette.warn : palette.none,
            insetBottom: 13,
            insetTop: 13,
            x: "rate",
            y: "label",
          }),
          Plot.ruleX([0], { stroke: palette.rule, strokeWidth: 1 }),
          Plot.text(rates, {
            dx: 10,
            fill: palette.ink,
            fontSize: 14,
            fontWeight: 600,
            text: (entry: { rate: number }) => formatPercent(entry.rate),
            textAnchor: "start",
            x: "rate",
            y: "label",
          }),
        ],
      }),
    [palette, rates],
  );

  const alt = rates.length === 0
    ? "False-winner rates, loading."
    : `Share of simulated tests that declared a false winner: ${
      rates
        .map((entry) => `${entry.label}, ${formatPercent(entry.rate)}`)
        .join("; ")
    }.`;

  return (
    <div>
      <span ref={hostRef} hidden mo-value="peeking_summary" />
      {value === undefined ? <div className="pending" /> : (
        <>
          <PlotFigure
            alt={alt}
            note={`All ${
              formatInteger(value.simulations)
            } simulated tests, in which the two groups were identical by construction.`}
            render={render}
          />
          <CellLink name="peeking_simulation" />
        </>
      )}
    </div>
  );
};
