"use client";

import * as React from "react";
import { motion } from "framer-motion";
import { Activity, CheckCircle2, Cpu, Eye, Volume2 } from "lucide-react";

const SCAN_STAGES = [
  {
    label: "Decoding frames & scene motion",
    detail: "Sampling visual sequence & computing sharpness",
    icon: Eye,
  },
  {
    label: "Extracting 16 kHz mono audio & Log-Mel",
    detail: "Inspecting spectral flatness & band energy",
    icon: Volume2,
  },
  {
    label: "Scoring AV correspondence & RAGMF gates",
    detail: "Weighting modalities by signal reliability",
    icon: Activity,
  },
  {
    label: "Generating Grad-CAM & sliding windows",
    detail: "Rendering overlays & compiling report telemetry",
    icon: Cpu,
  },
];

export function ScanProgressPanel() {
  const [stageIdx, setStageIdx] = React.useState(0);

  React.useEffect(() => {
    const timer = window.setInterval(() => {
      setStageIdx((prev) => (prev < SCAN_STAGES.length - 1 ? prev + 1 : prev));
    }, 900);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2, ease: [0.23, 1, 0.32, 1] }}
      className="rounded-lg border border-primary/30 bg-primary/[0.06] p-3.5 space-y-2.5"
      aria-live="polite"
    >
      <div className="flex items-center justify-between text-[11px] font-mono uppercase tracking-wider text-primary">
        <span className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-primary animate-pulse" />
          Forensic Telemetry Active
        </span>
        <span className="tabular-nums">
          Step {stageIdx + 1} / {SCAN_STAGES.length}
        </span>
      </div>

      <div className="h-1.5 w-full overflow-hidden rounded-full bg-secondary">
        <motion.div
          className="h-full rounded-full bg-primary"
          initial={{ width: "18%" }}
          animate={{ width: `${((stageIdx + 1) / SCAN_STAGES.length) * 94}%` }}
          transition={{ duration: 0.45, ease: [0.23, 1, 0.32, 1] }}
        />
      </div>

      <div className="space-y-1.5 pt-0.5">
        {SCAN_STAGES.map((stage, idx) => {
          const Icon = stage.icon;
          const completed = idx < stageIdx;
          const active = idx === stageIdx;
          return (
            <div
              key={stage.label}
              className={`flex items-start gap-2 text-xs transition-opacity duration-200 ${
                completed
                  ? "text-emerald-500 dark:text-emerald-400"
                  : active
                  ? "text-foreground font-medium"
                  : "text-muted-foreground/55"
              }`}
            >
              {completed ? (
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              ) : (
                <Icon
                  className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                    active ? "text-primary animate-pulse" : ""
                  }`}
                />
              )}
              <div className="min-w-0 leading-tight">
                <div>{stage.label}</div>
                {active && (
                  <div className="text-[11px] font-normal text-muted-foreground">
                    {stage.detail}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </motion.div>
  );
}
