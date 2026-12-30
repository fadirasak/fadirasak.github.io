// @deno-types="npm:@types/react@19.3.0"
import { useEffect, useRef, useState } from "react";

/**
 * Track an element's content width so charts can be redrawn to fit, rather
 * than scaled after the fact. A width of zero is ignored once a real one has
 * been seen, because a tab panel reports zero while it is hidden and the
 * chart should keep its last good size instead of collapsing.
 */
export const useElementWidth = <T extends HTMLElement = HTMLDivElement>() => {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const element = ref.current;
    if (element === null) {
      return;
    }

    const apply = (next: number) => {
      setWidth((current) => {
        if (next === 0) {
          return current;
        }
        return Math.abs(current - next) < 1 ? current : next;
      });
    };

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        apply(entry.contentRect.width);
      }
    });

    observer.observe(element);
    apply(element.getBoundingClientRect().width);

    // A panel that was hidden reports its real width only after layout, so
    // measure again on the next frame.
    const frame = requestAnimationFrame(() =>
      apply(element.getBoundingClientRect().width)
    );

    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, []);

  return { ref, width };
};
