"use client";

import * as React from "react";

interface TooltipPayloadItem {
  name?: string;
  value?: number | string;
  color?: string;
  payload?: {
    color?: string;
    label?: string;
  };
}

interface ChartTooltipProps {
  active?: boolean;
  payload?: TooltipPayloadItem[];
  label?: string;
  valueSuffix?: string;
  labelFallback?: string;
}

export function ChartTooltip({
  active,
  payload,
  label,
  valueSuffix = "%",
  labelFallback,
}: ChartTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  const heading = label || payload[0]?.payload?.label || labelFallback;

  return (
    <div className="min-w-[160px] rounded-lg border border-border/90 bg-popover/95 px-3 py-2 text-xs text-popover-foreground shadow-xl backdrop-blur-md">
      {heading && (
        <div className="mb-1.5 border-b border-border/60 pb-1 font-medium text-foreground">
          {heading}
        </div>
      )}
      <div className="space-y-1">
        {payload.map((entry, idx) => {
          const dotColor = entry.color || entry.payload?.color || "#06b6d4";
          const formatted =
            typeof entry.value === "number"
              ? `${entry.value.toFixed(2)}${valueSuffix}`
              : `${entry.value ?? "—"}${valueSuffix}`;
          return (
            <div
              key={`${entry.name}-${idx}`}
              className="flex items-center justify-between gap-4"
            >
              <span className="flex items-center gap-1.5 text-muted-foreground">
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{ backgroundColor: dotColor }}
                />
                <span>{entry.name || "Value"}</span>
              </span>
              <span className="font-mono font-semibold text-foreground tabular-nums">
                {formatted}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
