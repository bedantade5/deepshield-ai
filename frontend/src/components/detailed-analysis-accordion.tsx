"use client";

import * as React from "react";
import { AnimatePresence, motion } from "framer-motion";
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
import { ChevronDown, Eye, HelpCircle, Volume2, ZoomIn } from "lucide-react";
import {
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { ChartTooltip } from "@/components/chart-tooltip";
import type { LightboxImage } from "@/components/image-lightbox";
import type { AnalysisVisuals, VideoAnalysisResult } from "@/lib/api";

interface DetailedAnalysisAccordionProps {
  result: VideoAnalysisResult;
  visuals: AnalysisVisuals;
  onInspectImage: (img: LightboxImage) => void;
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-border/50 py-1.5 last:border-b-0 text-xs">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-mono font-medium text-foreground tabular-nums">
        {value}
      </span>
    </div>
  );
}

export function DetailedAnalysisAccordion({
  result,
  visuals,
  onInspectImage,
}: DetailedAnalysisAccordionProps) {
  const [guideOpen, setGuideOpen] = React.useState(false);

  const weightsData = React.useMemo(
    () => [
      {
        name: "Visual Gate",
        weightPct: Number((result.modality_weights.visual * 100).toFixed(1)),
        color: "#06b6d4",
      },
      {
        name: "Audio Gate",
        weightPct: Number((result.modality_weights.audio * 100).toFixed(1)),
        color: "#f59e0b",
      },
      {
        name: "AV Sync Gate",
        weightPct: Number((result.modality_weights.sync * 100).toFixed(1)),
        color: "#10b981",
      },
    ],
    [result.modality_weights]
  );

  const q = result.quality;
  const band = result.audio_band_energy;

  return (
    <AccordionItem value="detailed-analysis">
      <AccordionTrigger>
        <div className="flex flex-wrap items-center gap-2.5">
          <span>Detailed Analysis</span>
          <Badge variant="secondary" className="text-[11px] font-normal">
            Modality Gates &middot; Quality &middot; Grad-CAM &middot; Spectrogram
          </Badge>
        </div>
      </AccordionTrigger>
      <AccordionContent className="space-y-6">
        {/* Modality Scores & RAGMF Fusion Weights */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <Card className="lg:col-span-6 shadow-none bg-background/50">
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="text-sm">RAGMF Fusion Gate Weights</CardTitle>
                <Badge variant="outline" className="font-mono text-[11px]">
                  Dominant: {result.fusion_explanation.dominant_modality}
                </Badge>
              </div>
            </CardHeader>
            <CardContent>
              <div className="h-48 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={weightsData}
                    margin={{ top: 10, right: 16, left: -12, bottom: 4 }}
                  >
                    <CartesianGrid
                      strokeDasharray="3 3"
                      vertical={false}
                      stroke="hsl(var(--border))"
                      opacity={0.5}
                    />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "hsl(var(--foreground))", fontSize: 12 }}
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
                    <Tooltip
                      cursor={{ fill: "hsl(var(--muted))", opacity: 0.3 }}
                      content={<ChartTooltip valueSuffix="%" />}
                    />
                    <Bar dataKey="weightPct" name="Gate Weight" radius={[6, 6, 0, 0]} maxBarSize={48}>
                      {weightsData.map((item) => (
                        <Cell key={item.name} fill={item.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>

          <Card className="lg:col-span-6 shadow-none bg-background/50">
            <CardHeader className="pb-2">
              <CardTitle className="text-sm">Fusion &amp; Modality Interpretation</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="grid grid-cols-3 gap-2">
                <div className="rounded-md border bg-card p-2.5">
                  <div className="text-[11px] text-muted-foreground">Visual Weight</div>
                  <div className="text-sm font-semibold tabular-nums">
                    {(result.modality_weights.visual * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-md border bg-card p-2.5">
                  <div className="text-[11px] text-muted-foreground">Audio Weight</div>
                  <div className="text-sm font-semibold tabular-nums">
                    {(result.modality_weights.audio * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-md border bg-card p-2.5">
                  <div className="text-[11px] text-muted-foreground">Sync Weight</div>
                  <div className="text-sm font-semibold tabular-nums">
                    {(result.modality_weights.sync * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
              <ul className="space-y-1.5 text-xs text-muted-foreground leading-relaxed">
                {result.fusion_explanation.interpretation_notes.map((note, idx) => (
                  <li key={idx} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-primary" />
                    <span>{note}</span>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>
        </div>

        {/* Visual & Audio Input Quality Metrics (Structured Cards — No Raw JSON) */}
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <Card className="shadow-none bg-background/50">
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2 text-sm">
                  <Eye className="h-4 w-4 text-cyan-500" />
                  Visual Input Quality
                </CardTitle>
                <span className="font-mono text-xs font-semibold tabular-nums">
                  {(q.visual_quality_score * 100).toFixed(0)} / 100
                </span>
              </div>
              <Progress
                value={q.visual_quality_score * 100}
                indicatorClassName="bg-cyan-500"
              />
            </CardHeader>
            <CardContent className="space-y-0.5">
              <MetricRow
                label="Resolution"
                value={`${q.source_width} × ${q.source_height} (${q.resolution_megapixels.toFixed(2)} MP)`}
              />
              <MetricRow
                label="Valid Frame Ratio"
                value={`${(q.valid_frame_ratio * 100).toFixed(1)}% (${q.decoded_frames_count} ok / ${q.unreadable_frames_count} dropped)`}
              />
              <MetricRow
                label="Sharpness (Laplacian Var)"
                value={q.mean_blur_laplacian.toFixed(1)}
              />
              <MetricRow
                label="Mean Brightness"
                value={`${q.mean_brightness.toFixed(1)} / 255`}
              />
              <MetricRow
                label="Temporal Motion"
                value={q.mean_temporal_motion.toFixed(2)}
              />
            </CardContent>
          </Card>

          <Card className="shadow-none bg-background/50">
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2 text-sm">
                  <Volume2 className="h-4 w-4 text-amber-500" />
                  Audio Input Quality
                </CardTitle>
                <div className="flex items-center gap-2">
                  <Badge variant={q.audio_available ? "success" : "warning"}>
                    {q.audio_available ? "Available" : "Missing / Unusable"}
                  </Badge>
                  <span className="font-mono text-xs font-semibold tabular-nums">
                    {(q.audio_quality_score * 100).toFixed(0)} / 100
                  </span>
                </div>
              </div>
              <Progress
                value={q.audio_quality_score * 100}
                indicatorClassName="bg-amber-500"
              />
            </CardHeader>
            <CardContent className="space-y-0.5">
              {!q.audio_available && q.audio_reason && (
                <MetricRow label="Reason" value={q.audio_reason} />
              )}
              <MetricRow
                label="Stream Rate / Duration"
                value={
                  q.audio_available
                    ? `${q.sample_rate} Hz · ${q.audio_duration_sec.toFixed(2)}s`
                    : "N/A"
                }
              />
              <MetricRow
                label="RMS Level / Peak"
                value={
                  q.audio_available
                    ? `${q.rms_db.toFixed(1)} dBFS · ${q.peak_amplitude.toFixed(3)}`
                    : "N/A"
                }
              />
              <MetricRow
                label="Silence / Clipping Ratio"
                value={
                  q.audio_available
                    ? `${(q.silence_ratio * 100).toFixed(1)}% · ${(q.clipping_ratio * 100).toFixed(2)}%`
                    : "N/A"
                }
              />
              <MetricRow
                label="Spectral SNR Proxy"
                value={
                  q.audio_available ? `${q.spectral_snr_proxy_db.toFixed(1)} dB` : "N/A"
                }
              />
              <MetricRow
                label="Spectral Flatness"
                value={q.audio_available ? q.spectral_flatness.toFixed(4) : "N/A"}
              />
            </CardContent>
          </Card>
        </div>

        {/* Grad-CAM Frame Heatmap Gallery */}
        <Card className="shadow-none bg-background/50">
          <CardHeader className="pb-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle className="text-sm">
                Visual Saliency (Grad-CAM Frame Heatmaps)
              </CardTitle>
              {visuals.gradcam_layer_name && (
                <span className="font-mono text-[11px] text-muted-foreground">
                  Layer: {visuals.gradcam_layer_name}
                </span>
              )}
            </div>
          </CardHeader>
          <CardContent>
            {visuals.gradcam_frames.length > 0 ? (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                {visuals.gradcam_frames.map((frame) => (
                  <button
                    key={frame.frame_index}
                    type="button"
                    onClick={() =>
                      onInspectImage({
                        src: frame.image_data_uri,
                        title: `Grad-CAM Frame #${frame.frame_index}`,
                        subtitle: `Timestamp: ${frame.timestamp_sec.toFixed(2)}s · Layer: ${visuals.gradcam_layer_name || "visual backbone"}`,
                      })
                    }
                    className="group relative overflow-hidden rounded-lg border bg-card text-left transition-colors hover:border-primary/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    <div className="relative aspect-square w-full overflow-hidden bg-muted">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={frame.image_data_uri}
                        alt={`Grad-CAM frame ${frame.frame_index} at ${frame.timestamp_sec.toFixed(2)}s`}
                        className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                      />
                      <span className="absolute right-1.5 top-1.5 rounded bg-black/65 p-1 text-white opacity-0 transition-opacity group-hover:opacity-100">
                        <ZoomIn className="h-3.5 w-3.5" />
                      </span>
                    </div>
                    <div className="flex items-center justify-between px-2 py-1.5 text-[11px] text-muted-foreground tabular-nums">
                      <span>#{frame.frame_index}</span>
                      <span>{frame.timestamp_sec.toFixed(2)}s</span>
                    </div>
                  </button>
                ))}
              </div>
            ) : (
              <p className="text-xs text-muted-foreground">
                Grad-CAM heatmaps were disabled or unavailable for this run.
              </p>
            )}
          </CardContent>
        </Card>

        {/* Audio Log-Mel Spectrogram & Relative Band Energy Ratios */}
        <Card className="shadow-none bg-background/50">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">
              Audio Log-Mel Spectrogram &amp; Relative Band Energy Ratios
            </CardTitle>
          </CardHeader>
          <CardContent>
            {q.audio_available && visuals.spectrogram_data_uri ? (
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-center">
                <button
                  type="button"
                  onClick={() =>
                    onInspectImage({
                      src: visuals.spectrogram_data_uri!,
                      title: "Log-Mel Spectrogram",
                      subtitle: `Sample rate: ${q.sample_rate} Hz · Duration: ${q.audio_duration_sec.toFixed(2)}s`,
                    })
                  }
                  className="group relative lg:col-span-8 overflow-hidden rounded-lg border bg-black/40 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={visuals.spectrogram_data_uri}
                    alt="Audio Log-Mel Spectrogram"
                    className="max-h-60 w-full object-contain"
                  />
                  <span className="absolute right-2 top-2 inline-flex items-center gap-1 rounded bg-black/70 px-2 py-1 text-[11px] text-white opacity-0 transition-opacity group-hover:opacity-100">
                    <ZoomIn className="h-3 w-3" /> Zoom
                  </span>
                </button>
                <div className="lg:col-span-4 space-y-4">
                  <p className="text-xs text-muted-foreground">
                    Relative spectral energy distribution across acoustic frequency bands:
                  </p>
                  <div className="space-y-3">
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium">Low-Frequency Band</span>
                        <span className="font-mono tabular-nums">
                          {(band.low_band * 100).toFixed(1)}%
                        </span>
                      </div>
                      <Progress value={band.low_band * 100} indicatorClassName="bg-cyan-500" />
                    </div>
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium">Mid-Frequency Band</span>
                        <span className="font-mono tabular-nums">
                          {(band.mid_band * 100).toFixed(1)}%
                        </span>
                      </div>
                      <Progress value={band.mid_band * 100} indicatorClassName="bg-emerald-500" />
                    </div>
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium">High-Frequency Band</span>
                        <span className="font-mono tabular-nums">
                          {(band.high_band * 100).toFixed(1)}%
                        </span>
                      </div>
                      <Progress value={band.high_band * 100} indicatorClassName="bg-amber-500" />
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-muted-foreground">
                No audio spectrogram is available because this video has no usable audio track.
              </p>
            )}
          </CardContent>
        </Card>

        {/* Collapsible "What Do These Scores Mean?" Guide */}
        <div className="rounded-lg border bg-background/50">
          <button
            type="button"
            aria-expanded={guideOpen}
            onClick={() => setGuideOpen((prev) => !prev)}
            className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left text-xs font-semibold hover:bg-muted/40 transition-colors"
          >
            <span className="flex items-center gap-2">
              <HelpCircle className="h-4 w-4 text-primary" />
              What Do These Scores Mean?
            </span>
            <ChevronDown
              className={`h-4 w-4 text-muted-foreground transition-transform duration-200 ${
                guideOpen ? "rotate-180" : ""
              }`}
            />
          </button>
          <AnimatePresence initial={false}>
            {guideOpen && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.24, ease: [0.23, 1, 0.32, 1] }}
                className="overflow-hidden"
              >
                <div className="border-t px-4 py-3.5 text-xs text-muted-foreground space-y-2.5 leading-relaxed">
                  <p>
                    <strong className="text-foreground">Synthetic Evidence (Joint):</strong>{" "}
                    Estimated probability that the clip belongs to one of the four synthetic VCapAV categories (1 &minus; P(BONAFIDE)).
                  </p>
                  <p>
                    <strong className="text-foreground">Visual &amp; Audio Scores:</strong>{" "}
                    Auxiliary branch estimates indicating how strongly visual scene dynamics or acoustic Log-Mel patterns resemble synthetic generation (T2V, T2A, V2A, or AV).
                  </p>
                  <p>
                    <strong className="text-foreground">AV Correspondence:</strong>{" "}
                    Self-supervised correspondence estimate measuring whether environmental sound aligns temporally with the visual scene. A low score highlights desynchronization or Foley/dubbing mismatch, which alone is not proof of deepfake manipulation.
                  </p>
                  <p>
                    <strong className="text-foreground">RAGMF Gate Weights:</strong>{" "}
                    Learned reliability-aware attention weights conditioned on visual/audio input quality signals so degraded streams (heavy blur, missing/clipped audio) receive reduced influence during multimodal fusion.
                  </p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </AccordionContent>
    </AccordionItem>
  );
}
