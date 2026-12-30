// @deno-types="npm:@types/react@19.3.0"
import { useRef } from "react";

import { type MetricKey, METRICS } from "../lib/data.ts";

type MetricSwitchProps = {
  value: MetricKey;
  onChange: (value: MetricKey) => void;
};

/** A three-way switch for the main chart, driven by arrow keys as well. */
export const MetricSwitch = ({ value, onChange }: MetricSwitchProps) => {
  const groupRef = useRef<HTMLDivElement>(null);

  const move = (step: number) => {
    const index = METRICS.findIndex((metric) => metric.key === value);
    const next = METRICS[(index + step + METRICS.length) % METRICS.length];
    onChange(next.key);
    const buttons = groupRef.current?.querySelectorAll("button");
    buttons?.[METRICS.indexOf(next)]?.focus();
  };

  return (
    <div
      className="switch"
      ref={groupRef}
      role="radiogroup"
      aria-label="Metric"
      onKeyDown={(event) => {
        if (event.key === "ArrowRight" || event.key === "ArrowDown") {
          event.preventDefault();
          move(1);
        }
        if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
          event.preventDefault();
          move(-1);
        }
      }}
    >
      {METRICS.map((metric) => (
        <button
          aria-checked={metric.key === value}
          className="switch__option"
          key={metric.key}
          onClick={() => onChange(metric.key)}
          role="radio"
          tabIndex={metric.key === value ? 0 : -1}
          type="button"
        >
          {metric.label}
        </button>
      ))}
    </div>
  );
};
