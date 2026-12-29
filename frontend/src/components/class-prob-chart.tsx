"use client";

import * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ChartTooltip } from "@/components/chart-tooltip";
import { CLASS_DISPLAY_LABELS } from "@/lib/api";

interface ClassProbChartProps {
  classProbabilities: Record<string, number>;
  predictedClass: string;
}

export function ClassProbChart({
  classProbabilities,
  predictedClass,
}: ClassProbChartProps) {
  const data = React.useMemo(
    () =>
      Object.entries(classProbabilities)
        .map(([key, prob]) => {
          const isBonafide = key === "BONAFIDE";
          const isPredicted = key === predictedClass;
          const color = isBonafide
            ? "#10b981"
            : isPredicted
            ? "#ef4444"
            : "#06b6d4";
          return {
            key,
            label: CLASS_DISPLAY_LABELS[key] || key,
            percent: Number((prob * 100).toFixed(2)),
            isPredicted,
            color,
          };
        })
        .sort((a, b) => b.percent - a.percent),
    [classProbabilities, predictedClass]
  );

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 8, right: 24, left: 12, bottom: 8 }}
        >
          <CartesianGrid
            strokeDasharray="3 3"
            horizontal={false}
            stroke="hsl(var(--border))"
            opacity={0.45}
          />
          <XAxis
            type="number"
            domain={[0, 100]}
            tickFormatter={(v) => `${v}%`}
            tick={{ fill: "hsl(var(--muted-foreground))", fontSize: 11 }}
            axisLine={{ stroke: "hsl(var(--border))" }}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="label"
            width={170}
            tick={{ fill: "hsl(var(--foreground))", fontSize: 12 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            cursor={{ fill: "hsl(var(--muted))", opacity: 0.3 }}
            content={<ChartTooltip valueSuffix="%" />}
          />
          <Bar dataKey="percent" name="Class Probability" radius={[0, 6, 6, 0]} maxBarSize={26}>
            {data.map((entry) => (
              <Cell
                key={entry.key}
                fill={entry.color}
                fillOpacity={entry.isPredicted ? 1 : 0.72}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
