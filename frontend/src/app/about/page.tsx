"use client";

import * as React from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertCircle,
  Cpu,
  Eye,
  GitMerge,
  Layers,
  Loader2,
  ShieldAlert,
  Volume2,
  ZoomIn,
} from "lucide-react";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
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
import { ImageLightbox, type LightboxImage } from "@/components/image-lightbox";
import { useWorkspace } from "@/components/workspace-context";
import {
  CLASS_DISPLAY_LABELS,
  fetchExperiments,
  resolveApiUrl,
  type ExperimentsResponse,
} from "@/lib/api";

function fmtMetric(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

const ARCHITECTURE_BRANCHES = [
  {
    title: "1. Visual Scene Encoder",
    icon: Eye,
    badge: "CNN + GRU",
    description:
      "Decodes scene frames with temporal timestamps, extracts frame-level convolutional embeddings (Xception / ResNet / EfficientNet family), and models temporal scene coherence with a bidirectional GRU.",
  },
  {
    title: "2. Environmental Audio Encoder",
    icon: Volume2,
    badge: "16 kHz Log-Mel CNN",
    description:
      "Converts audio streams to 16 kHz mono waveforms, computes normalized Log-Mel spectrograms, and inspects spectral dynamics across synthetic environmental sound generators (T2A, V2A).",
  },
  {
    title: "3. Audio–Visual Correspondence",
    icon: Activity,
    badge: "Contrastive / Sync",
    description:
      "Learns temporal alignment between scene visual motion and acoustic events using positive and temporally shifted negative pairs. Mismatch flags inconsistency without acting as standalone proof.",
  },
  {
    title: "4. Reliability-Aware Fusion (RAGMF)",
    icon: GitMerge,
    badge: "5-Class VCapAV",
    description:
      "Combines visual, audio, and correspondence embeddings alongside explicit visual and audio quality signals to dynamically weight modalities and output 5-class probabilities plus auxiliary scores.",
  },
];

const LIMITATIONS = [
  "VCapAV focuses on AI-generated environmental audio and video rather than human speech lip-sync or face identity swapping.",
  "VCapAV does not provide ground-truth temporal manipulation boundaries; sliding-window scores in Temporal Inspection are strictly exploratory.",
  "Audio–visual desynchronization may occur from legitimate re-encoding, latency, or Foley sound design and never proves manipulation alone.",
  "Videos without an audio stream cannot use acoustic or cross-modal audio–visual evidence; RAGMF down-weights missing audio automatically.",
  "Generalization depends on the diversity of generators represented in the active VCapAV training split; unseen synthesis models may degrade calibration.",
];

export default function AboutPage() {
  const { workspace, workspaces } = useWorkspace();
  const [data, setData] = React.useState<ExperimentsResponse | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);
  const [robustnessModelFilter, setRobustnessModelFilter] = React.useState<string>("all");
  const [lightboxImage, setLightboxImage] = React.useState<LightboxImage | null>(null);

  React.useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    fetchExperiments(workspace)
      .then((res) => {
        if (!active) return;
        setData(res);
        setRobustnessModelFilter("all");
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load experiment results from backend."
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [workspace]);

  const activeWsInfo = React.useMemo(
    () => workspaces.find((w) => w.id === workspace) || null,
    [workspaces, workspace]
  );

  const robustnessModels = React.useMemo(() => {
    if (!data) return [];
    return Array.from(new Set(data.robustness_results.map((r) => r.model)));
  }, [data]);

  const filteredRobustness = React.useMemo(() => {
    if (!data) return [];
    if (robustnessModelFilter === "all") return data.robustness_results;
    return data.robustness_results.filter(
      (r) => r.model === robustnessModelFilter
    );
  }, [data, robustnessModelFilter]);

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">
            Model &amp; Project Information
          </h1>
          <p className="text-sm text-muted-foreground">
            Multimodal architecture, quantitative benchmarks, robustness evaluations, and scientific scope for VCapAV.
          </p>
        </div>
        {activeWsInfo && (
          <div className="flex items-center gap-2">
            <Badge variant="outline" className="font-mono text-xs">
              Workspace: {activeWsInfo.label} ({activeWsInfo.subtitle})
            </Badge>
          </div>
        )}
      </div>

      {/* 1. Architecture Overview (4 Branches) */}
      <section className="space-y-3" aria-label="System Architecture Overview">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-primary" />
          <h2 className="text-lg font-semibold tracking-tight">
            Multimodal Architecture (4 Branches)
          </h2>
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {ARCHITECTURE_BRANCHES.map((branch, idx) => {
            const Icon = branch.icon;
            return (
              <motion.div
                key={branch.title}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{
                  duration: 0.22,
                  delay: idx * 0.04,
                  ease: [0.23, 1, 0.32, 1],
                }}
              >
                <Card className="h-full bg-card/85 transition-colors hover:border-primary/40">
                  <CardHeader className="pb-2">
                    <div className="flex items-center justify-between gap-2">
                      <CardTitle className="flex items-center gap-2 text-base">
                        <Icon className="h-4 w-4 shrink-0 text-primary" />
                        {branch.title}
                      </CardTitle>
                      <Badge variant="secondary" className="font-mono text-[11px]">
                        {branch.badge}
                      </Badge>
                    </div>
                  </CardHeader>
                  <CardContent>
                    <CardDescription>{branch.description}</CardDescription>
                  </CardContent>
                </Card>
              </motion.div>
            );
          })}
        </div>
      </section>

      {loading && (
        <div className="flex items-center gap-2 rounded-lg border bg-card p-6 text-sm text-muted-foreground">
          <Loader2 className="h-4 w-4 animate-spin text-primary" />
          Loading experiment reports and figures for workspace &ldquo;{workspace}&rdquo;...
        </div>
      )}

      {error && (
        <Alert variant="destructive">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" />
          <div className="text-xs sm:text-sm">
            <span className="font-semibold">Unable to Load Experiments: </span>
            {error}
          </div>
        </Alert>
      )}

      {!loading && data && (
        <>
          {/* Active Checkpoint Summary */}
          <Card className="bg-muted/25">
            <CardContent className="flex flex-wrap items-center justify-between gap-3 py-4">
              <div className="flex items-center gap-2.5 text-sm">
                <Cpu className="h-4 w-4 text-primary" />
                <span className="font-medium">Active Inference Checkpoint:</span>
                <span className="font-mono text-xs text-muted-foreground">
                  {data.checkpoint.fusion_name || "No checkpoint detected"}
                </span>
              </div>
              <Badge variant={data.checkpoint.ready ? "success" : "warning"}>
                {data.checkpoint.ready ? data.checkpoint.mode : "Not Ready"}
              </Badge>
            </CardContent>
          </Card>

          {/* 2. Experiment Tables */}
          <section className="space-y-5" aria-label="Experiment Results">
            {/* Ablation Table */}
            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Comparative &amp; Ablation Study Results
                </CardTitle>
                <CardDescription>
                  Independent baselines vs. concatenation and Reliability-Aware Gated Multimodal Fusion (RAGMF).
                </CardDescription>
              </CardHeader>
              <CardContent>
                {data.ablation_table.length === 0 ? (
                  <p className="text-xs text-muted-foreground">
                    No ablation_table.csv found for the selected workspace.
                  </p>
                ) : (
                  <div className="max-h-96 overflow-auto rounded-md border">
                    <Table>
                      <TableHeader className="sticky top-0 bg-card z-10">
                        <TableRow>
                          <TableHead>Experiment</TableHead>
                          <TableHead>Scope</TableHead>
                          <TableHead>Accuracy</TableHead>
                          <TableHead>Bal Acc</TableHead>
                          <TableHead>Macro F1</TableHead>
                          <TableHead>ROC-AUC</TableHead>
                          <TableHead>PR-AUC</TableHead>
                          <TableHead>ECE</TableHead>
                          <TableHead>Brier</TableHead>
                          <TableHead>Gate Weights (V/A/S)</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {data.ablation_table.map((row, idx) => (
                          <TableRow key={`${row.experiment}-${idx}`}>
                            <TableCell className="font-mono text-xs font-semibold">
                              {row.experiment}
                            </TableCell>
                            <TableCell className="text-xs text-muted-foreground">
                              {row.eval_scope}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.accuracy)}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.balanced_accuracy)}
                            </TableCell>
                            <TableCell className="font-mono text-xs font-semibold">
                              {fmtMetric(row.macro_f1)}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.roc_auc)}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.pr_auc)}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.ece)}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.brier_score)}
                            </TableCell>
                            <TableCell className="font-mono text-xs whitespace-nowrap text-muted-foreground">
                              {row.mean_modality_weights &&
                              row.mean_modality_weights.length === 3
                                ? row.mean_modality_weights
                                    .map((w) => w.toFixed(2))
                                    .join(" / ")
                                : "—"}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Robustness Table */}
            <Card>
              <CardHeader>
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <CardTitle className="text-base">
                      Degradation &amp; Robustness Evaluation
                    </CardTitle>
                    <CardDescription>
                      Performance and adaptive RAGMF gate shifts under blur, downscaling, noise, and audio–visual desynchronization.
                    </CardDescription>
                  </div>
                  {robustnessModels.length > 1 && (
                    <div className="w-full sm:w-52">
                      <Select
                        value={robustnessModelFilter}
                        onValueChange={setRobustnessModelFilter}
                      >
                        <SelectTrigger aria-label="Filter robustness results by model">
                          <SelectValue placeholder="Filter model" />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="all">All models</SelectItem>
                          {robustnessModels.map((modelName) => (
                            <SelectItem key={modelName} value={modelName}>
                              {modelName}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  )}
                </div>
              </CardHeader>
              <CardContent>
                {filteredRobustness.length === 0 ? (
                  <p className="text-xs text-muted-foreground">
                    No robustness_results.json found for the selected workspace.
                  </p>
                ) : (
                  <div className="max-h-96 overflow-auto rounded-md border">
                    <Table>
                      <TableHeader className="sticky top-0 bg-card z-10">
                        <TableRow>
                          <TableHead>Model</TableHead>
                          <TableHead>Perturbation</TableHead>
                          <TableHead>Level</TableHead>
                          <TableHead>Accuracy</TableHead>
                          <TableHead>Bal Acc</TableHead>
                          <TableHead>Macro F1</TableHead>
                          <TableHead>ROC-AUC</TableHead>
                          <TableHead>Gates (V / A / S)</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {filteredRobustness.map((row, idx) => (
                          <TableRow
                            key={`${row.model}-${row.perturbation}-${row.level}-${idx}`}
                          >
                            <TableCell className="font-mono text-xs font-semibold">
                              {row.model}
                            </TableCell>
                            <TableCell className="text-xs">
                              {row.perturbation}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {String(row.level)}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.accuracy)}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.balanced_accuracy)}
                            </TableCell>
                            <TableCell className="font-mono text-xs font-semibold">
                              {fmtMetric(row.macro_f1)}
                            </TableCell>
                            <TableCell className="font-mono text-xs">
                              {fmtMetric(row.roc_auc_ovr_macro)}
                            </TableCell>
                            <TableCell className="font-mono text-xs whitespace-nowrap text-muted-foreground">
                              {fmtMetric(row.mean_gate_visual, 2)} /{" "}
                              {fmtMetric(row.mean_gate_audio, 2)} /{" "}
                              {fmtMetric(row.mean_gate_sync, 2)}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Formatted Generalization Report */}
            <Card>
              <CardHeader>
                <CardTitle className="text-base">
                  Withheld-Generator Generalization Evaluation
                </CardTitle>
                <CardDescription>
                  Cross-generator evaluation holding out unseen synthesis methods from training.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {!data.generalization ? (
                  <p className="text-xs text-muted-foreground">
                    No generalization_report.json found for the selected workspace.
                  </p>
                ) : !data.generalization.eligible || !data.generalization.test_metrics ? (
                  <Alert variant="warning">
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
                    <div className="text-xs space-y-1">
                      <p className="font-semibold">
                        Holdout generalization not eligible in this subset
                      </p>
                      <p>{data.generalization.reason || data.generalization.scope_note}</p>
                    </div>
                  </Alert>
                ) : (
                  <div className="space-y-4">
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                      <div className="rounded-lg border bg-background/50 p-3.5">
                        <div className="text-[11px] text-muted-foreground">
                          Holdout Generator
                        </div>
                        <div className="mt-1 font-mono text-base font-bold text-primary">
                          {data.generalization.holdout_generator || "—"}
                        </div>
                      </div>
                      <div className="rounded-lg border bg-background/50 p-3.5">
                        <div className="text-[11px] text-muted-foreground">
                          Holdout Accuracy
                        </div>
                        <div className="mt-1 font-mono text-base font-bold tabular-nums">
                          {fmtMetric(data.generalization.test_metrics.accuracy)}
                        </div>
                      </div>
                      <div className="rounded-lg border bg-background/50 p-3.5">
                        <div className="text-[11px] text-muted-foreground">
                          Balanced Acc / Macro F1
                        </div>
                        <div className="mt-1 font-mono text-base font-bold tabular-nums">
                          {fmtMetric(data.generalization.test_metrics.balanced_accuracy)} /{" "}
                          {fmtMetric(data.generalization.test_metrics.macro_f1)}
                        </div>
                      </div>
                      <div className="rounded-lg border bg-background/50 p-3.5">
                        <div className="text-[11px] text-muted-foreground">
                          Holdout Split Samples
                        </div>
                        <div className="mt-1 font-mono text-base font-bold tabular-nums">
                          {data.generalization.test_metrics.num_samples} (
                          {data.generalization.test_synthetic_count ?? 0} syn /{" "}
                          {data.generalization.test_bonafide_count ?? 0} real)
                        </div>
                      </div>
                    </div>

                    {data.generalization.train_generators && (
                      <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                        <span className="font-medium text-foreground">
                          Training generators:
                        </span>
                        {data.generalization.train_generators.map((g) => (
                          <Badge key={g} variant="secondary" className="font-mono text-[11px]">
                            {g}
                          </Badge>
                        ))}
                      </div>
                    )}

                    <div className="overflow-auto rounded-md border">
                      <Table>
                        <TableHeader>
                          <TableRow>
                            <TableHead>Class</TableHead>
                            <TableHead>Support</TableHead>
                            <TableHead>Precision</TableHead>
                            <TableHead>Recall</TableHead>
                            <TableHead>F1-Score</TableHead>
                            <TableHead>ROC-AUC</TableHead>
                            <TableHead>PR-AUC</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody>
                          {Object.entries(
                            data.generalization.test_metrics.per_class
                          ).map(([cls, m]) => (
                            <TableRow key={cls}>
                              <TableCell className="text-xs font-medium">
                                <span className="font-mono">{cls}</span>
                                <span className="block text-[11px] text-muted-foreground">
                                  {CLASS_DISPLAY_LABELS[cls] || cls}
                                </span>
                              </TableCell>
                              <TableCell className="font-mono text-xs">
                                {m.support}
                              </TableCell>
                              <TableCell className="font-mono text-xs">
                                {fmtMetric(m.precision)}
                              </TableCell>
                              <TableCell className="font-mono text-xs">
                                {fmtMetric(m.recall)}
                              </TableCell>
                              <TableCell className="font-mono text-xs font-semibold">
                                {fmtMetric(m.f1)}
                              </TableCell>
                              <TableCell className="font-mono text-xs">
                                {fmtMetric(m.roc_auc_ovr)}
                              </TableCell>
                              <TableCell className="font-mono text-xs">
                                {fmtMetric(m.pr_auc_ovr)}
                              </TableCell>
                            </TableRow>
                          ))}
                        </TableBody>
                      </Table>
                    </div>

                    <p className="text-xs text-muted-foreground leading-relaxed">
                      {data.generalization.scope_note}
                    </p>
                  </div>
                )}
              </CardContent>
            </Card>
          </section>

          {/* 3. Charts Gallery (2-column grid with click-to-zoom) */}
          <section className="space-y-3" aria-label="Evaluation Charts Gallery">
            <h2 className="text-lg font-semibold tracking-tight">
              Evaluation Charts Gallery
            </h2>
            {data.figures.length === 0 ? (
              <Card>
                <CardContent className="py-6 text-xs text-muted-foreground">
                  No evaluation figures (.png) found in this workspace.
                </CardContent>
              </Card>
            ) : (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {data.figures.map((fig) => {
                  const fullSrc = resolveApiUrl(fig.url);
                  return (
                    <Card
                      key={fig.filename}
                      className="overflow-hidden transition-colors hover:border-primary/45"
                    >
                      <CardHeader className="border-b bg-muted/25 py-3 px-4">
                        <div className="flex items-center justify-between gap-2">
                          <CardTitle className="truncate text-sm">
                            {fig.title}
                          </CardTitle>
                          <span className="inline-flex items-center gap-1 text-[11px] text-muted-foreground shrink-0">
                            <ZoomIn className="h-3.5 w-3.5" />
                            Click to zoom
                          </span>
                        </div>
                      </CardHeader>
                      <CardContent className="p-3">
                        <button
                          type="button"
                          onClick={() =>
                            setLightboxImage({
                              src: fullSrc,
                              title: fig.title,
                              subtitle: `Workspace: ${workspace} · ${fig.filename}`,
                            })
                          }
                          className="group relative w-full overflow-hidden rounded-md border bg-white/95 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                        >
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={fullSrc}
                            alt={fig.title}
                            className="h-64 w-full object-contain p-2 transition-transform duration-200 group-hover:scale-[1.02]"
                          />
                        </button>
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
            )}
          </section>
        </>
      )}

      {/* 4. Scope & Scientific Limitations */}
      <section aria-label="Scope and Scientific Limitations">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <ShieldAlert className="h-4 w-4 text-amber-500" />
              Scope &amp; Scientific Limitations
            </CardTitle>
          </CardHeader>
          <CardContent>
            <ul className="space-y-2 text-xs text-muted-foreground leading-relaxed sm:text-sm list-disc list-inside">
              {LIMITATIONS.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </CardContent>
        </Card>
      </section>

      <ImageLightbox
        image={lightboxImage}
        onOpenChange={(open) => {
          if (!open) setLightboxImage(null);
        }}
      />
    </div>
  );
}
