"use client";

import * as React from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  ChevronDown,
  Download,
  FileCode2,
  FileJson,
  FileText,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ClassProbChart } from "@/components/class-prob-chart";
import { RadialGauge } from "@/components/radial-gauge";
import {
  CLASS_DISPLAY_LABELS,
  getReportDownloadUrl,
  type VideoAnalysisResult,
} from "@/lib/api";

interface VerdictSummaryProps {
  analysisId: string;
  result: VideoAnalysisResult;
}

export function VerdictSummary({ analysisId, result }: VerdictSummaryProps) {
  const [warningsOpen, setWarningsOpen] = React.useState(false);

  const isBonafide = result.predicted_class === "BONAFIDE";
  const audioAvailable = result.quality.audio_available;
  const meta = result.video_metadata;
  const friendlyLabel =
    CLASS_DISPLAY_LABELS[result.predicted_class] || result.predicted_class;

  const syntheticGaugeColor =
    result.overall_manipulation_prob >= 0.5 ? "#ef4444" : "#10b981";
  const syncGaugeColor =
    result.sync_consistency_prob >= 0.5 ? "#10b981" : "#f59e0b";

  return (
    <motion.section
      aria-label="Overall analysis summary"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, ease: [0.23, 1, 0.32, 1] }}
      className="space-y-4"
    >
      <Card className="relative overflow-hidden">
        {/* Ambient verdict accent glow */}
        <div
          aria-hidden="true"
          className={`pointer-events-none absolute -top-24 left-12 h-52 w-80 rounded-full blur-3xl ${
            isBonafide
              ? "bg-emerald-500/[0.11] dark:bg-emerald-500/[0.12]"
              : "bg-red-500/[0.11] dark:bg-red-500/[0.13]"
          }`}
        />

        <div className="relative flex flex-col gap-4 border-b bg-muted/25 px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <Badge
                variant={isBonafide ? "success" : "destructive"}
                className="px-3 py-1 font-mono text-xs font-bold tracking-wide"
              >
                {isBonafide ? (
                  <ShieldCheck className="h-3.5 w-3.5" />
                ) : (
                  <ShieldAlert className="h-3.5 w-3.5" />
                )}
                {result.predicted_class}
              </Badge>
              <span className="text-sm font-semibold text-foreground">
                {friendlyLabel}
              </span>
            </div>
            <p className="text-xs text-muted-foreground sm:text-sm">
              {result.predicted_description}
            </p>
            <div className="flex flex-wrap items-center gap-2 pt-0.5 font-mono text-[11px] text-muted-foreground tabular-nums">
              <span className="rounded bg-background/70 px-2 py-0.5 border border-border/60">
                {meta.width}&times;{meta.height}
              </span>
              <span className="rounded bg-background/70 px-2 py-0.5 border border-border/60">
                {meta.fps.toFixed(1)} fps
              </span>
              <span className="rounded bg-background/70 px-2 py-0.5 border border-border/60">
                {meta.duration_sec.toFixed(2)}s
              </span>
              <span className="rounded bg-background/70 px-2 py-0.5 border border-border/60">
                {meta.decoded_frames} frames
              </span>
              <span className="rounded bg-background/70 px-2 py-0.5 border border-border/60">
                {audioAvailable ? "Audio present" : "No audio stream"}
              </span>
            </div>
          </div>

          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="outline" size="sm" className="shrink-0">
                <Download className="h-4 w-4" />
                Download Report
                <ChevronDown className="h-3.5 w-3.5 opacity-60" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem asChild>
                <a href={getReportDownloadUrl(analysisId, "html")} download>
                  <FileCode2 className="h-4 w-4 text-primary" />
                  HTML Report
                </a>
              </DropdownMenuItem>
              <DropdownMenuItem asChild>
                <a href={getReportDownloadUrl(analysisId, "json")} download>
                  <FileJson className="h-4 w-4 text-amber-500" />
                  JSON Report
                </a>
              </DropdownMenuItem>
              <DropdownMenuItem asChild>
                <a href={getReportDownloadUrl(analysisId, "markdown")} download>
                  <FileText className="h-4 w-4 text-emerald-500" />
                  Markdown Report
                </a>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>

        <CardContent className="relative space-y-5 pt-5">
          {/* 4 Staggered KPI Metric Cards */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {/* Card 1: Synthetic Evidence with Radial Gauge */}
            <motion.div
              initial={{ opacity: 0, y: 10, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.24, delay: 0, ease: [0.23, 1, 0.32, 1] }}
              className="flex items-center justify-between gap-3 rounded-xl border border-border/80 bg-background/65 p-4 dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]"
            >
              <div className="min-w-0 space-y-1">
                <div className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                  Joint Evidence
                </div>
                <div className="text-sm font-semibold text-foreground">
                  Synthetic Evidence
                </div>
                <p className="text-[11px] text-muted-foreground">
                  1 &minus; P(BONAFIDE)
                </p>
              </div>
              <RadialGauge
                value={result.overall_manipulation_prob}
                strokeColor={syntheticGaugeColor}
                label="Synthetic Evidence"
                size={76}
              />
            </motion.div>

            {/* Card 2: Visual Score with Radial Gauge */}
            <motion.div
              initial={{ opacity: 0, y: 10, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.24, delay: 0.045, ease: [0.23, 1, 0.32, 1] }}
              className="flex items-center justify-between gap-3 rounded-xl border border-border/80 bg-background/65 p-4 dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]"
            >
              <div className="min-w-0 space-y-1">
                <div className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                  Scene
                </div>
                <div className="text-sm font-semibold text-foreground">
                  Visual Score
                </div>
                <p className="text-[11px] text-muted-foreground">
                  Visual synthetic prob
                </p>
              </div>
              <RadialGauge
                value={result.visual_synthetic_prob}
                strokeColor="#06b6d4"
                label="Visual Score"
                size={76}
              />
            </motion.div>

            {/* Card 3: Audio Score with Radial Gauge */}
            <motion.div
              initial={{ opacity: 0, y: 10, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.24, delay: 0.09, ease: [0.23, 1, 0.32, 1] }}
              className="flex items-center justify-between gap-3 rounded-xl border border-border/80 bg-background/65 p-4 dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]"
            >
              <div className="min-w-0 space-y-1">
                <div className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                  Acoustic
                </div>
                <div className="text-sm font-semibold text-foreground">
                  Audio Score
                </div>
                <p className="text-[11px] text-muted-foreground">
                  {audioAvailable ? "Audio synthetic prob" : "No usable audio"}
                </p>
              </div>
              {audioAvailable ? (
                <RadialGauge
                  value={result.audio_synthetic_prob}
                  strokeColor="#f59e0b"
                  label="Audio Score"
                  size={76}
                />
              ) : (
                <div className="flex h-[76px] w-[76px] shrink-0 items-center justify-center rounded-full border-4 border-secondary font-mono text-sm font-bold text-muted-foreground">
                  N/A
                </div>
              )}
            </motion.div>

            {/* Card 4: AV Correspondence with Radial Gauge */}
            <motion.div
              initial={{ opacity: 0, y: 10, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.24, delay: 0.135, ease: [0.23, 1, 0.32, 1] }}
              className="flex items-center justify-between gap-3 rounded-xl border border-border/80 bg-background/65 p-4 dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]"
            >
              <div className="min-w-0 space-y-1">
                <div className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                  Cross-Modal
                </div>
                <div className="text-sm font-semibold text-foreground">
                  AV Correspondence
                </div>
                <p className="text-[11px] text-muted-foreground">
                  Scene &ndash; sound fit
                </p>
              </div>
              <RadialGauge
                value={result.sync_consistency_prob}
                strokeColor={syncGaugeColor}
                label="AV Correspondence"
                size={76}
              />
            </motion.div>
          </div>

          {/* 5-class probability distribution */}
          <Card className="border-border/80 bg-background/45 shadow-none">
            <CardHeader className="pb-2">
              <CardTitle className="text-sm font-semibold">
                5-Class Manipulation Probability Distribution
              </CardTitle>
            </CardHeader>
            <CardContent>
              <ClassProbChart
                classProbabilities={result.class_probabilities}
                predictedClass={result.predicted_class}
              />
            </CardContent>
          </Card>

          {/* Collapsible Warnings Banner (only rendered when warnings exist) */}
          {result.warnings.length > 0 && (
            <div className="overflow-hidden rounded-lg border border-amber-500/35 bg-amber-500/10">
              <button
                type="button"
                aria-expanded={warningsOpen}
                onClick={() => setWarningsOpen((prev) => !prev)}
                className="flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left text-xs font-semibold text-amber-800 dark:text-amber-200 transition-colors hover:bg-amber-500/10"
              >
                <span className="flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 shrink-0 text-amber-500" />
                  Pipeline Warnings ({result.warnings.length})
                </span>
                <ChevronDown
                  className={`h-4 w-4 shrink-0 transition-transform duration-200 ${
                    warningsOpen ? "rotate-180" : ""
                  }`}
                />
              </button>
              <AnimatePresence initial={false}>
                {warningsOpen && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: "auto", opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.22, ease: [0.23, 1, 0.32, 1] }}
                    className="overflow-hidden"
                  >
                    <ul className="border-t border-amber-500/25 px-4 py-3 space-y-1.5 text-xs text-amber-900 dark:text-amber-100 list-disc list-inside">
                      {result.warnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          )}
        </CardContent>
      </Card>
    </motion.section>
  );
}
