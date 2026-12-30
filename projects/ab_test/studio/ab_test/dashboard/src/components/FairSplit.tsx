import { useMarimoValue } from "../lib/use-marimo-value.ts";
import { formatInteger, formatScore, segmentLabel } from "../lib/data.ts";
import { CellLink } from "./Inspector.tsx";
import { Method } from "./Method.tsx";

type SplitFairness = {
  groups: { segment: string; customers: number; expected: number }[];
  total: number;
  chi_square: number;
  pvalue: number;
  degrees_of_freedom: number;
};

export const FairSplit = () => {
  const { hostRef, value } = useMarimoValue<SplitFairness>("split_fairness");

  return (
    <div>
      <span ref={hostRef} hidden mo-value="split_fairness" />

      {value === undefined ? <div className="pending" /> : (
        <>
          <dl className="facts">
            {value.groups.map((group) => (
              <div className="facts__item" key={group.segment}>
                <dt className="facts__term">{segmentLabel(group.segment)}</dt>
                <dd className="facts__value">
                  {formatInteger(group.customers)}
                </dd>
              </div>
            ))}
            <div className="facts__item">
              <dt className="facts__term">Chi-square</dt>
              <dd className="facts__value">{formatScore(value.chi_square)}</dd>
            </div>
            <div className="facts__item">
              <dt className="facts__term">p-value</dt>
              <dd className="facts__value">{formatScore(value.pvalue)}</dd>
            </div>
          </dl>

          <CellLink name="chi_square_test" />

          <Method>
            <p>
              A chi-square goodness-of-fit test on the three group sizes against
              an even split of {formatInteger(value.total)} customers:{" "}
              <code>
                &chi;&sup2; = &Sigma;(observed &minus; expected)&sup2; /
                expected
              </code>, with {value.degrees_of_freedom} degrees of freedom and
              {" "}
              {formatScore(value.groups[0]?.expected ?? 0)}{" "}
              customers expected per group.
            </p>
            <p>
              &chi;&sup2; = {formatScore(value.chi_square)} gives p ={" "}
              {formatScore(value.pvalue)}. A high p-value here is the reassuring
              result: the sizes sit well inside the spread that random
              assignment produces, so nothing suggests a broken split. This
              checks the split only, not the outcome.
            </p>
          </Method>
        </>
      )}
    </div>
  );
};
