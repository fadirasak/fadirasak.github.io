import { useMarimoValue } from "../lib/use-marimo-value.ts";
import { formatPercent, toNumber } from "../lib/data.ts";
import { CellLink } from "./Inspector.tsx";
import { Method } from "./Method.tsx";

type CupedSummary = {
  correlation_spend: number;
  noise_removed_spend: number;
  correlation_visit: number;
  noise_removed_visit: number;
  segments: {
    segment: string;
    sd_spend: number;
    sd_spend_cuped: number;
    sd_reduction: number;
  }[];
};

export const Cuped = () => {
  const { hostRef, value } = useMarimoValue<CupedSummary>("cuped_summary");

  return (
    <div>
      <span ref={hostRef} hidden mo-value="cuped_summary" />

      {value === undefined ? <div className="pending" /> : (
        <>
          <div className="cuped">
            <dl className="facts">
              <div className="facts__item">
                <dt className="facts__term">
                  Past spend vs spend
                </dt>
                <dd className="facts__value">
                  {toNumber(value.correlation_spend).toFixed(3)}
                </dd>
              </div>
              <div className="facts__item">
                <dt className="facts__term">Noise removed</dt>
                <dd className="facts__value">
                  {formatPercent(value.noise_removed_spend, 2)}
                </dd>
              </div>
            </dl>

            <p className="lede">
              CUPED subtracts the part of each customer&rsquo;s spend that their
              past spend already predicted, which shrinks the noise and sharpens
              the test. It only helps when the two are strongly related. Here
              they are barely related at all, so there was nothing to subtract.
            </p>
          </div>

          <CellLink name="cuped" />

          <Method>
            <p>
              CUPED replaces spend with{" "}
              <code>
                spend &minus; &theta;(history &minus; mean history)
              </code>, choosing{" "}
              <code>&theta; = cov(spend, history) / var(history)</code>. That
              leaves the group averages unbiased, because <code>history</code>
              {" "}
              was recorded before the emails went out and cannot have been
              affected by them.
            </p>
            <p>
              The variance it removes is{" "}
              <code>&rho;&sup2;</code>, the square of the correlation between
              the pre-period and the outcome. At &rho; ={" "}
              {toNumber(value.correlation_spend).toFixed(3)} that is{" "}
              {formatPercent(value.noise_removed_spend, 3)}{" "}
              of the variance, so the standard errors barely move and no
              conclusion in the table above changes. Reporting it is still worth
              it: a technique that did not help is a result, and a reader can
              see it was tried rather than quietly dropped.
            </p>
          </Method>
        </>
      )}
    </div>
  );
};
