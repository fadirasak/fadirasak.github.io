// @deno-types="npm:@types/react@19.3.0"
import { useEffect, useRef, useState } from "react";
import { useReducedMotion } from "motion/react";

import { CellLink } from "./Inspector.tsx";

type NumberTileProps = {
  label: string;
  /** The number itself, so the tile can count to it. */
  value: number | undefined;
  format: (value: number) => string;
  note?: string;
  cell: string;
};

const DURATION = 520;

/** Count from the previous value to the next one, unless motion is reduced. */
const useCountTo = (value: number | undefined, enabled: boolean): number => {
  const [shown, setShown] = useState(value ?? 0);
  const from = useRef(value ?? 0);

  useEffect(() => {
    if (value === undefined) {
      return;
    }
    if (!enabled) {
      from.current = value;
      setShown(value);
      return;
    }
    const start = performance.now();
    const origin = from.current;
    let frame = 0;
    const step = (now: number) => {
      const progress = Math.min(1, (now - start) / DURATION);
      const eased = 1 - (1 - progress) ** 3;
      setShown(origin + (value - origin) * eased);
      if (progress < 1) {
        frame = requestAnimationFrame(step);
      } else {
        from.current = value;
      }
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [enabled, value]);

  return shown;
};

export const NumberTile = (
  { label, value, format, note, cell }: NumberTileProps,
) => {
  const reduceMotion = useReducedMotion();
  const shown = useCountTo(value, !reduceMotion);

  return (
    <div className="tile">
      <p className="tile__label">{label}</p>
      <p className="tile__value">
        {value === undefined ? "\u2014" : format(shown)}
      </p>
      {note === undefined ? null : <p className="tile__note">{note}</p>}
      <CellLink name={cell} />
    </div>
  );
};
