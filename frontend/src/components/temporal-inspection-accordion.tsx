"use client";

import * as React from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowUpDown, Info, ZoomIn } from "lucide-react";
import {
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { ChartTooltip } from "@/components/chart-tooltip";
import type { LightboxImage } from "@/components/image-lightbox";
import type { AnalysisVisuals, VideoAnalysisResult } from "@/lib/api";

interface TemporalInspectionAccordionProps {
  result: VideoAnalysisResult;
  visuals: AnalysisVisuals;
  onInspectImage: (img: LightboxImage) => void;
}

type SortKey =
  | "window_index"
  | "start_sec"
  | "combined_suspiciousness"
  | "visual_suspiciousness"
  | "sync_mismatch_score";

export function TemporalInspectionAccordion({
  result,
  visuals,
  onInspectImage,
}: TemporalInspectionAccordionProps) {
  const windows = result.exploratory_windows;
  const [sortKey, setSortKey] = React.useState<SortKey>("window_index");
  const [sortAsc, setSortAsc] = React.useState(true);
  const [selectedWindowIdx, setSelectedWindowIdx] = React.useState<string>(
    windows.length > 0 ? String(windows[0].window_index) : ""
  );

  React.useEffect(() => {
    if (windows.length > 0) {
      setSelectedWindowIdx(String(windows[0].window_index));
    } else {
      setSelectedWindowIdx("");
    }
  }, [windows]);

  const chartData = React.useMemo(
    () =>
      windows.map((w) => ({
        window: `#${w.window_index}`,
        timeLabel: `${w.start_sec.toFixed(1)}-${w.end_sec.toFixed(1)}s`,
        combined: Number((w.combined_suspiciousness * 100).toFixed(1)),
        visual:
          w.visual_suspiciousness !== null
            ? Number((w.visual_suspiciousness * 100).toFixed(1))
            : null,
        syncMismatch:
          w.sync_mismatch_score !== null
            ? Number((w.sync_mismatch_score * 100).toFixed(1))
            : null,
      })),
    [windows]
  );

  const sortedWindows = React.useMemo(() => {
    const copy = [...windows];
    copy.sort((a, b) => {
      const av = a[sortKey] ?? -1;
      const bv = b[sortKey] ?? -1;
      return sortAsc ? Number(av) - Number(bv) : Number(bv) - Number(av);
    });
    return copy;
  }, [windows, sortKey, sortAsc]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(key);
      setSortAsc(key === "window_index" || key === "start_sec");
    }
  };

  const inspectedWindow = React.useMemo(
    () =>
      windows.find((w) => String(w.window_index) === selectedWindowIdx) ||
      windows[0] ||
      null,
    [windows, selectedWindowIdx]
  );

  const sceneFrameSrc =
    inspectedWindow && inspectedWindow.representative_frame_idx !== null
      ? visuals.window_scene_frames[String(inspectedWindow.representative_frame_idx)] ||
        null
      : null;

  return (
    <AccordionItem value="temporal-inspection">
      <AccordionTrigger>
        <div className="flex flex-wrap items-center gap-2.5">
          <span>Temporal Inspection</span>
          <Badge variant="secondary" className="text-[11px] font-normal">
            Exploratory Sliding Windows ({windows.length})
          </Badge>
        </div>
      </AccordionTrigger>
      <AccordionContent className="space-y-5">
        <Alert variant="info">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-500" />
          <div className="text-xs leading-relaxed">
            <span className="font-semibold">Exploratory Note: </span>
            {result.window_disclaimer}
          </div>
        </Alert>

        {windows.length === 0 ? (
          <p className="text-xs text-muted-foreground">
            Window-level suspiciousness scoring was disabled or the clip was too short to form sliding windows.
          </p>
        ) : (
          <>
            {/* Multi-line suspiciousness timeline */}
            <Card className="shadow-none bg-background/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">
                  Exploratory Suspiciousness Timeline
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={chartData}
                      margin={{ top: 10, right: 20, left: -8, bottom: 4 }}
                    >
                      <CartesianGrid
                        strokeDasharray="3 3"
                        stroke="hsl(var(--border))"
                        opacity={0.5}
                      />
                      <XAxis
                        dataKey="timeLabel"
                        tick={{ fill: "hsl(var(--muted-foreground))", fontSize: 11 }}
                        axisLine={{ stroke: "hsl(var(--border))" }}
                        tickLine={false}
                      />
                      <YAxis
                        domain={[0, 100]}
                        tickFormatter={(v) => `${v}%`}
                        tick={{ fill: "hsl(var(--muted-foreground))", fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip content={<ChartTooltip valueSuffix="%" />} />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />
                      <Line
                        type="monotone"
                        dataKey="combined"
                        name="Combined Suspiciousness"
                        stroke="#ef4444"
                        strokeWidth={2.2}
                        dot={{ r: 3 }}
                        activeDot={{ r: 5 }}
                      />
                      <Line
                        type="monotone"
                        dataKey="visual"
                        name="Visual Suspiciousness"
                        stroke="#06b6d4"
                        strokeWidth={2}
                        dot={{ r: 2.5 }}
                        connectNulls
                      />
                      <Line
                        type="monotone"
                        dataKey="syncMismatch"
                        name="Sync Mismatch"
                        stroke="#f59e0b"
                        strokeWidth={2}
                        dot={{ r: 2.5 }}
                        connectNulls
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            {/* Sortable, scrollable Window Scores table */}
            <Card className="shadow-none bg-background/50">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm">Window Scores Table</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="max-h-72 overflow-auto rounded-md border">
                  <Table>
                    <TableHeader className="sticky top-0 bg-card z-10">
                      <TableRow>
                        <TableHead>
                          <button
                            type="button"
                            onClick={() => toggleSort("window_index")}
                            className="inline-flex items-center gap-1 hover:text-foreground"
                          >
                            Window <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </TableHead>
                        <TableHead>
                          <button
                            type="button"
                            onClick={() => toggleSort("start_sec")}
                            className="inline-flex items-center gap-1 hover:text-foreground"
                          >
                            Interval <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </TableHead>
                        <TableHead>
                          <button
                            type="button"
                            onClick={() => toggleSort("combined_suspiciousness")}
                            className="inline-flex items-center gap-1 hover:text-foreground"
                          >
                            Combined <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </TableHead>
                        <TableHead>
                          <button
                            type="button"
                            onClick={() => toggleSort("visual_suspiciousness")}
                            className="inline-flex items-center gap-1 hover:text-foreground"
                          >
                            Visual <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </TableHead>
                        <TableHead>
                          <button
                            type="button"
                            onClick={() => toggleSort("sync_mismatch_score")}
                            className="inline-flex items-center gap-1 hover:text-foreground"
                          >
                            Sync Mismatch <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </TableHead>
                        <TableHead>Coverage (V / A)</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {sortedWindows.map((w) => (
                        <TableRow key={w.window_index}>
                          <TableCell className="font-mono text-xs">
                            #{w.window_index}
                          </TableCell>
                          <TableCell className="text-xs whitespace-nowrap">
                            {w.start_sec.toFixed(2)}s &ndash; {w.end_sec.toFixed(2)}s
                          </TableCell>
                          <TableCell className="font-mono text-xs font-semibold">
                            {(w.combined_suspiciousness * 100).toFixed(1)}%
                          </TableCell>
                          <TableCell className="font-mono text-xs">
                            {w.visual_suspiciousness !== null
                              ? `${(w.visual_suspiciousness * 100).toFixed(1)}%`
                              : "N/A"}
                          </TableCell>
                          <TableCell className="font-mono text-xs">
                            {w.sync_mismatch_score !== null
                              ? `${(w.sync_mismatch_score * 100).toFixed(1)}%`
                              : "N/A"}
                          </TableCell>
                          <TableCell className="font-mono text-xs text-muted-foreground">
                            {(w.video_coverage * 100).toFixed(0)}% /{" "}
                            {(w.audio_coverage * 100).toFixed(0)}%
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </CardContent>
            </Card>

            {/* Interval Inspector */}
            {inspectedWindow && (
              <Card className="shadow-none bg-background/50">
                <CardHeader className="pb-3">
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <CardTitle className="text-sm">Interval Inspector</CardTitle>
                    <div className="w-full sm:w-64">
                      <Select
                        value={String(inspectedWindow.window_index)}
                        onValueChange={setSelectedWindowIdx}
                      >
                        <SelectTrigger aria-label="Select time window to inspect">
                          <SelectValue placeholder="Choose window" />
                        </SelectTrigger>
                        <SelectContent>
                          {windows.map((w) => (
                            <SelectItem
                              key={w.window_index}
                              value={String(w.window_index)}
                            >
                              Window #{w.window_index} ({w.start_sec.toFixed(2)}s &ndash;{" "}
                              {w.end_sec.toFixed(2)}s)
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-12 md:items-center">
                    <div className="md:col-span-7 grid grid-cols-1 gap-3 sm:grid-cols-3">
                      <div className="rounded-lg border bg-card p-3.5 space-y-1">
                        <div className="text-[11px] text-muted-foreground">
                          Combined Suspiciousness
                        </div>
                        <div className="text-xl font-bold tabular-nums">
                          {(inspectedWindow.combined_suspiciousness * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div className="rounded-lg border bg-card p-3.5 space-y-1">
                        <div className="text-[11px] text-muted-foreground">
                          Visual Suspiciousness
                        </div>
                        <div className="text-xl font-bold tabular-nums">
                          {inspectedWindow.visual_suspiciousness !== null
                            ? `${(inspectedWindow.visual_suspiciousness * 100).toFixed(1)}%`
                            : "N/A"}
                        </div>
                      </div>
                      <div className="rounded-lg border bg-card p-3.5 space-y-1">
                        <div className="text-[11px] text-muted-foreground">
                          Sync Mismatch Score
                        </div>
                        <div className="text-xl font-bold tabular-nums">
                          {inspectedWindow.sync_mismatch_score !== null
                            ? `${(inspectedWindow.sync_mismatch_score * 100).toFixed(1)}%`
                            : "N/A"}
                        </div>
                      </div>
                    </div>

                    <div className="md:col-span-5">
                      {sceneFrameSrc ? (
                        <button
                          type="button"
                          onClick={() =>
                            onInspectImage({
                              src: sceneFrameSrc,
                              title: `Window #${inspectedWindow.window_index} Sampled Scene Frame`,
                              subtitle: `Interval: ${inspectedWindow.start_sec.toFixed(2)}s – ${inspectedWindow.end_sec.toFixed(2)}s · Frame #${inspectedWindow.representative_frame_idx}`,
                            })
                          }
                          className="group relative w-full overflow-hidden rounded-lg border bg-card text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                        >
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={sceneFrameSrc}
                            alt={`Sampled scene frame for window ${inspectedWindow.window_index}`}
                            className="h-40 w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                          />
                          <div className="flex items-center justify-between border-t px-3 py-1.5 text-[11px] text-muted-foreground tabular-nums">
                            <span>
                              Sampled Frame #{inspectedWindow.representative_frame_idx}
                            </span>
                            <span className="inline-flex items-center gap-1">
                              <ZoomIn className="h-3 w-3" /> Zoom
                            </span>
                          </div>
                        </button>
                      ) : (
                        <div className="flex h-36 items-center justify-center rounded-lg border border-dashed text-xs text-muted-foreground">
                          No representative scene frame cached for this window.
                        </div>
                      )}
                    </div>
                  </div>
                </CardContent>
              </Card>
            )}
          </>
        )}
      </AccordionContent>
    </AccordionItem>
  );
}
