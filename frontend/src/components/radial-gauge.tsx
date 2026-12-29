"use client";

import * as React from "react";
import { motion } from "framer-motion";
import { AnimatedNumber } from "@/components/animated-number";

interface RadialGaugeProps {
  /** Value between 0 and 1 */
  value: number;
  strokeColor: string;
  label: string;
  size?: number;
}

export function RadialGauge({
  value,
  strokeColor,
  label,
  size = 84,
}: RadialGaugeProps) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
  const strokeWidth = 7;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const arcFraction = 0.75; // 270 deg forensic dial
  const arcLength = circumference * arcFraction;
  const targetOffset = arcLength * (1 - clamped);

  return (
    <div
      className="relative flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
      aria-label={`${label}: ${(clamped * 100).toFixed(1)}%`}
    >
      <svg
        width={size}
        height={size}
        viewBox={`0 0 ${size} ${size}`}
        className="rotate-[135deg]"
      >
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="currentColor"
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={`${arcLength} ${circumference}`}
          className="text-secondary"
        />
        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={strokeColor}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={`${arcLength} ${circumference}`}
          initial={{ strokeDashoffset: arcLength }}
          animate={{ strokeDashoffset: targetOffset }}
          transition={{ duration: 0.55, ease: [0.23, 1, 0.32, 1] }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center pt-1">
        <span className="font-mono text-sm font-bold tracking-tight tabular-nums text-foreground">
          <AnimatedNumber value={clamped * 100} decimals={1} suffix="%" />
        </span>
      </div>
    </div>
  );
}
