// @deno-types="npm:@types/react@19.3.0"
import { useMemo, useState } from "react";

import { type MarimoTable, useMarimoValue } from "../lib/use-marimo-value.ts";
import {
  bySegmentOrder,
  formatMoney,
  formatMultiple,
  formatSignedRate,
  type MetricKey,
  metricSpec,
  tableRows,
  toNumber,
} from "../lib/data.ts";
import type { Palette } from "../lib/theme.ts";
import { CellLink } from "./Inspector.tsx";
import { type ChartRow, MainChart } from "./MainChart.tsx";
import { MetricSwitch } from "./MetricSwitch.tsx";
import { NumberTile } from "./NumberTile.tsx";

export type AudienceSummary = {
  audience: string;
  phrase: string;
  is_everyone: boolean;
  customers: number;
  note: string | null;
  answer: string;
  extra_buyers_per_1000: number;
  times_more_purchases: number;
  extra_spend_per_customer: number;
  purchases_proven: boolean;
  spend_proven: boolean;
  proven_count: number;
  test_count: number;
  cutoff: number;
};

type ResultRow = Record<string, number | string> & {
  segment: string;
  customers: number;
};

export const Hero = ({ palette }: { palette: Palette }) => {
  const summary = useMarimoValue<AudienceSummary>("audience_summary");
  const results = useMarimoValue<MarimoTable<ResultRow>>("audience_results");
  const [metric, setMetric] = useState<MetricKey>("purchases");

  const spec = metricSpec(metric);

  const rows = useMemo<ChartRow[]>(
    () =>
      bySegmentOrder(tableRows(results.value)).map((row) => ({
        customers: toNumber(row.customers),
        high: toNumber(row[spec.high]),
        low: toNumber(row[spec.low]),
        segment: row.segment,
        value: toNumber(row[spec.value]),
      })),
    [results.value, spec],
  );

  const value = summary.value;

  return (
    <section className="hero" aria-labelledby="hero-question">
      <span ref={summary.hostRef} hidden mo-value="audience_summary" />
      <span ref={results.hostRef} hidden mo-value="audience_results" />

      <div className="hero__head">
        <p className="kicker">The question</p>
        <h1 className="hero__question" id="hero-question">
          Did the emails make people buy more?
        </h1>
        <p className="hero__answer" aria-live="polite">
          {value === undefined ? "\u2014" : value.answer}
        </p>
        <CellLink name="audience_summary" />

        {value?.note == null
          ? null
          : <p className="note" role="note">{value.note}</p>}
      </div>

      <div className="hero__tiles">
        <NumberTile
          cell="audience_tests"
          format={(amount) => formatSignedRate(amount)}
          label="Extra buyers per 1,000"
          note="Men's email versus no email"
          value={value?.extra_buyers_per_1000}
        />
        <NumberTile
          cell="audience_results"
          format={(amount) => formatMultiple(amount)}
          label="Times more purchases"
          note="Men's email versus no email"
          value={value?.times_more_purchases}
        />
        <NumberTile
          cell="audience_tests"
          format={(amount) => formatMoney(amount)}
          label="Extra spend per customer"
          note="Men's email versus no email"
          value={value?.extra_spend_per_customer}
        />
      </div>

      <div className="panel-block hero__chart">
        <div className="panel-block__head">
          <div>
            <h2 className="panel-block__title">{spec.axis}</h2>
            <p className="panel-block__note">
              Bars are the measured average; the whisker is the 95% range.
            </p>
          </div>
          <MetricSwitch onChange={setMetric} value={metric} />
        </div>
        {rows.length === 0
          ? <div className="pending" />
          : <MainChart metric={spec} palette={palette} rows={rows} />}
        <div className="panel-block__foot">
          <CellLink name="audience_results" />
        </div>
      </div>
    </section>
  );
};
