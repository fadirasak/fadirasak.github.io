// @deno-types="npm:@types/react@19.3.0"
import type { ReactNode } from "react";

type SectionProps = {
  /** Printed above the title, e.g. "02". */
  index: string;
  /** The finding itself, written as a plain sentence. */
  title: string;
  /** At most two short sentences. */
  lede?: ReactNode;
  children: ReactNode;
};

export const Section = ({ index, title, lede, children }: SectionProps) => {
  const headingId = `section-${index}`;

  return (
    <section className="section" aria-labelledby={headingId}>
      <p className="section__index">{index}</p>
      <h2 className="section__title" id={headingId}>
        {title}
      </h2>
      {lede === undefined ? null : <p className="section__lede">{lede}</p>}
      <div className="section__body">{children}</div>
    </section>
  );
};
