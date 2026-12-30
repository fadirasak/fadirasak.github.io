// @deno-types="npm:@types/react@19.3.0"
import { useEffect, useRef } from "react";
import { motion, useReducedMotion } from "motion/react";

import { useElementWidth } from "../lib/use-element-width.ts";

type PlotFigureProps = {
  /**
   * Draws the chart at a given pixel width. Memoise this in the caller, so the
   * chart is redrawn only when its data or the available width changes.
   */
  render: (width: number) => SVGSVGElement | HTMLElement;
  /** Describes the chart for anyone who cannot see it. */
  alt: string;
  /** Optional visible note printed under the chart. */
  note?: string;
};

/** Mounts an Observable Plot figure as SVG and redraws it to the measured width. */
export const PlotFigure = ({ render, alt, note }: PlotFigureProps) => {
  const { ref, width } = useElementWidth();
  const plotRef = useRef<HTMLDivElement>(null);
  const reduceMotion = useReducedMotion();

  useEffect(() => {
    const host = plotRef.current;
    if (host === null || width === 0) {
      return;
    }

    const chart = render(width);
    // The figure carries one label on the wrapper instead of per-mark titles.
    chart.setAttribute("aria-hidden", "true");
    host.replaceChildren(chart);

    return () => {
      host.replaceChildren();
    };
  }, [render, width]);

  return (
    <figure className="figure" ref={ref}>
      <motion.div
        animate={{ opacity: 1, y: 0 }}
        aria-label={alt}
        className="figure__plot"
        initial={reduceMotion ? false : { opacity: 0, y: 6 }}
        ref={plotRef}
        role="img"
        transition={{ duration: 0.4, ease: [0.22, 0.61, 0.36, 1] }}
      />
      {note === undefined
        ? null
        : <figcaption className="figure__note">{note}</figcaption>}
    </figure>
  );
};
