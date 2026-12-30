import type { MarimoTable } from "./use-marimo-value.ts";

/** Segment keys as the notebook writes them. */
export const MENS = "Mens E-Mail";
export const WOMENS = "Womens E-Mail";
export const NONE = "No E-Mail";

const SEGMENT_LABELS: Record<string, string> = {
  [MENS]: "Men's email",
  [WOMENS]: "Women's email",
  [NONE]: "No email",
};

export const segmentLabel = (segment: string): string =>
  SEGMENT_LABELS[segment] ?? segment;

/** Rows from an Arrow-backed notebook table, or an empty list before it arrives. */
export const tableRows = <Row extends object>(
  table: MarimoTable<Row> | undefined,
): Row[] => (table === undefined ? [] : table.toArray());

/**
 * A Prepared export reads 64-bit integers as `bigint`, so every number that
 * reaches arithmetic or a formatter passes through here first.
 */
export const toNumber = (value: unknown): number => {
  if (typeof value === "bigint") {
    return Number(value);
  }
  return typeof value === "number" ? value : Number.NaN;
};

const decimal = (digits: number) =>
  new Intl.NumberFormat("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

const integerFormat = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
});

const oneDecimal = decimal(1);
const twoDecimal = decimal(2);

export const formatInteger = (value: unknown): string =>
  integerFormat.format(toNumber(value));

export const formatRate = (value: unknown): string =>
  oneDecimal.format(toNumber(value));

export const formatScore = (value: unknown): string =>
  twoDecimal.format(toNumber(value));

export const formatMoney = (value: unknown, digits = 2): string =>
  `$${decimal(digits).format(toNumber(value))}`;

/** Signed dollars, for a difference between two groups. */
export const formatMoneyDelta = (value: unknown, digits = 2): string => {
  const amount = toNumber(value);
  return `${amount < 0 ? "\u2212" : "+"}$${
    decimal(digits).format(
      Math.abs(amount),
    )
  }`;
};

/** A proportion as a percentage, for false-win rates. */
export const formatPercent = (value: unknown, digits = 1): string =>
  `${decimal(digits).format(toNumber(value) * 100)}%`;

/** A rate difference expressed per 1,000 customers. */
export const formatPerThousandDelta = (value: unknown, digits = 1): string => {
  const amount = toNumber(value) * 1000;
  return `${amount < 0 ? "\u2212" : "+"}${
    decimal(digits).format(
      Math.abs(amount),
    )
  }`;
};

/** Percentage points, for a visit-rate difference. */
export const formatPointsDelta = (value: unknown, digits = 1): string => {
  const amount = toNumber(value) * 100;
  return `${amount < 0 ? "\u2212" : "+"}${
    decimal(digits).format(
      Math.abs(amount),
    )
  } pp`;
};

/** The three metrics the dashboard charts, in the order the notebook uses. */
export type MetricKey = "visits" | "purchases" | "spend";

export type MetricSpec = {
  key: MetricKey;
  label: string;
  /** Axis caption on the main chart. */
  axis: string;
  /** Unit printed under a comparison column. */
  unit: string;
  /** Columns of `audience_results` holding the value and its 95% range. */
  value: string;
  low: string;
  high: string;
  format: (value: unknown) => string;
  formatDelta: (value: unknown) => string;
};

export const METRICS: MetricSpec[] = [
  {
    key: "visits",
    label: "Visits",
    axis: "Visitors per 1,000 customers",
    unit: "percentage points",
    value: "visitors_per_1000",
    low: "visitors_low",
    high: "visitors_high",
    format: (value) => formatRate(value),
    formatDelta: (value) => formatPointsDelta(value),
  },
  {
    key: "purchases",
    label: "Purchases",
    axis: "Buyers per 1,000 customers",
    unit: "per 1,000 customers",
    value: "buyers_per_1000",
    low: "buyers_low",
    high: "buyers_high",
    format: (value) => formatRate(value),
    formatDelta: (value) => formatPerThousandDelta(value),
  },
  {
    key: "spend",
    label: "Spend",
    axis: "Spend per customer",
    unit: "per customer",
    value: "spend_per_customer",
    low: "spend_low",
    high: "spend_high",
    format: (value) => formatMoney(value),
    formatDelta: (value) => formatMoneyDelta(value),
  },
];

export const metricSpec = (key: MetricKey): MetricSpec =>
  METRICS.find((metric) => metric.key === key) ?? METRICS[1];

/** One fixed colour per group, on every chart in the view. */
export const segmentColor = (
  segment: string,
  palette: { mens: string; womens: string; none: string },
): string => {
  if (segment === MENS) {
    return palette.mens;
  }
  if (segment === WOMENS) {
    return palette.womens;
  }
  return palette.none;
};

/** Row order on every chart: men's, women's, then no email. */
export const SEGMENT_ORDER = [MENS, WOMENS, NONE];

export const bySegmentOrder = <T extends { segment: string }>(
  rows: readonly T[],
): T[] =>
  [...rows].sort(
    (left, right) =>
      SEGMENT_ORDER.indexOf(left.segment) -
      SEGMENT_ORDER.indexOf(right.segment),
  );

/** A signed count, for a difference expressed in whole units. */
export const formatSignedRate = (value: unknown, digits = 1): string => {
  const amount = toNumber(value);
  return `${amount < 0 ? "\u2212" : "+"}${
    new Intl.NumberFormat("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(Math.abs(amount))
  }`;
};

/** "2.19x", for a ratio between two rates. */
export const formatMultiple = (value: unknown, digits = 2): string =>
  `${
    new Intl.NumberFormat("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(toNumber(value))
  }\u00d7`;
