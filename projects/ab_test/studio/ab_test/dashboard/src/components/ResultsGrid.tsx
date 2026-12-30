// @deno-types="npm:@types/react@19.3.0"
import { useMemo } from "react";
import { motion, useReducedMotion } from "motion/react";

import { type MarimoTable, useMarimoValue } from "../lib/use-marimo-value.ts";
import {
  formatScore,
  type MetricKey,
  METRICS,
  metricSpec,
  tableRows,
  toNumber,
} from "../lib/data.ts";
import { CellLink } from "./Inspector.tsx";
import { Method } from "./Method.tsx";

type TestRow = {
  comparison: string;
  treatment: string;
  control: string;
  metric: string;
  difference: number;
  score: number;
  cutoff: number;
  proven: boolean;
};

/** The cell that computed each comparison in the original notebook. */
const SOURCE_CELL: Record<string, Record<MetricKey, string>> = {
  "Men's email vs no email": {
    purchases: "purchases_mens",
    spend: "spend_mens",
    visits: "visits_mens",
  },
  "Women's email vs no email": {
    purchases: "purchases_womens",
    spend: "spend_womens",
    visits: "visits_womens",
  },
  "Men's email vs women's email": {
    purchases: "purchases_mens_vs_womens",
    spend: "spend_mens_vs_womens",
    visits: "visits_mens_vs_womens",
  },
};

export const ResultsGrid = () => {
  const tests = useMarimoValue<MarimoTable<TestRow>>("audience_tests");
  const reduceMotion = useReducedMotion();
  const rows = useMemo(() => tableRows(tests.value), [tests.value]);

  const comparisons = useMemo(() => {
    const order: string[] = [];
    for (const row of rows) {
      if (!order.includes(row.comparison)) {
        order.push(row.comparison);
      }
    }
    return order.map((comparison) => ({
      cells: METRICS.map((metric) =>
        rows.find(
          (row) => row.comparison === comparison && row.metric === metric.key,
        )
      ),
      comparison,
    }));
  }, [rows]);

  const cutoff = rows[0] === undefined ? undefined : toNumber(rows[0].cutoff);
  const proven = rows.filter((row) => row.proven).length;

  return (
    <div className="panel-block">
      <span ref={tests.hostRef} hidden mo-value="audience_tests" />

      <div className="panel-block__head">
        <div>
          <h2 className="panel-block__title">Nine tests, one cut-off</h2>
          <p className="panel-block__note" aria-live="polite">
            {rows.length === 0 ? "\u2014" : (
              <>
                {proven} of {rows.length} clear a score of{" "}
                {cutoff === undefined ? "\u2014" : formatScore(cutoff)}{" "}
                for this audience.
              </>
            )}
          </p>
        </div>
        <CellLink name="audience_tests" />
      </div>

      {rows.length === 0 ? <div className="pending" /> : (
        <>
          <div className="tests-scroll">
            <table className="tests">
              <thead>
                <tr>
                  <th scope="col">Comparison</th>
                  {METRICS.map((metric) => (
                    <th key={metric.key} scope="col">
                      <span className="tests__metric">{metric.label}</span>
                      <span className="tests__unit">{metric.unit}</span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {comparisons.map((row) => (
                  <tr key={row.comparison}>
                    <th scope="row">
                      <span className="tests__comparison">
                        {row.comparison}
                      </span>
                      <CellLink
                        name={SOURCE_CELL[row.comparison]?.purchases ??
                          "audience_tests"}
                      />
                    </th>
                    {row.cells.map((cell, index) => {
                      const metric = METRICS[index];
                      if (cell === undefined) {
                        return <td key={metric.key}>{"\u2014"}</td>;
                      }
                      return (
                        <td key={metric.key}>
                          <motion.span
                            animate={{ opacity: 1 }}
                            className="tests__diff"
                            initial={reduceMotion ? false : { opacity: 0.3 }}
                            key={`${cell.difference}`}
                            transition={{ duration: 0.3 }}
                          >
                            {metricSpec(metric.key).formatDelta(
                              toNumber(cell.difference),
                            )}
                          </motion.span>
                          <span className="tests__score">
                            score {formatScore(cell.score)}
                          </span>
                          <span
                            className={cell.proven
                              ? "verdict verdict--real"
                              : "verdict verdict--unproven"}
                          >
                            {cell.proven ? "real" : "not proven"}
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <Method>
            <p>
              Visits and purchases use a pooled two-proportion z-test; spend
              uses the two-sample test on mean dollars per customer, with every
              customer counted, including those who spent nothing. The
              difference in each cell is the gap between the two groups&rsquo;
              averages for the audience currently selected.
            </p>
            <p>
              Each metric is compared three times, so a single 1.96 cut-off
              would find a false winner far more often than 5% of the time.
              Dividing the 5% across the three comparisons (Bonferroni) gives a
              two-sided cut-off of{" "}
              <code>
                z<sub>1&minus;0.05/6</sub> ={" "}
                {cutoff === undefined ? "\u2014" : formatScore(cutoff)}
              </code>. &ldquo;Not proven&rdquo; means the score did not clear
              that bar, not that the two groups are equal.
            </p>
          </Method>
        </>
      )}
    </div>
  );
};
