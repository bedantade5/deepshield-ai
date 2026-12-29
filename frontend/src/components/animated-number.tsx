"use client";

import * as React from "react";
import { animate, useReducedMotion } from "framer-motion";

interface AnimatedNumberProps {
  value: number;
  decimals?: number;
  suffix?: string;
  className?: string;
}

export function AnimatedNumber({
  value,
  decimals = 1,
  suffix = "",
  className,
}: AnimatedNumberProps) {
  const ref = React.useRef<HTMLSpanElement | null>(null);
  const prevRef = React.useRef<number>(0);
  const shouldReduce = useReducedMotion();

  React.useEffect(() => {
    const node = ref.current;
    if (!node) return;

    const target = Number.isFinite(value) ? value : 0;
    if (shouldReduce) {
      node.textContent = `${target.toFixed(decimals)}${suffix}`;
      prevRef.current = target;
      return;
    }

    const start = prevRef.current;
    const controls = animate(start, target, {
      duration: 0.45,
      ease: [0.23, 1, 0.32, 1],
      onUpdate(latest) {
        node.textContent = `${latest.toFixed(decimals)}${suffix}`;
      },
      onComplete() {
        prevRef.current = target;
      },
    });

    return () => controls.stop();
  }, [value, decimals, suffix, shouldReduce]);

  return (
    <span ref={ref} className={className}>
      {`${(Number.isFinite(value) ? value : 0).toFixed(decimals)}${suffix}`}
    </span>
  );
}
