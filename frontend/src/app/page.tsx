"use client";

import * as React from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  Film,
  Info,
  Loader2,
  Play,
  Trash2,
  Upload,
} from "lucide-react";
import { Accordion } from "@/components/ui/accordion";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { useAnalysis } from "@/components/analysis-context";
import { DetailedAnalysisAccordion } from "@/components/detailed-analysis-accordion";
import { ImageLightbox, type LightboxImage } from "@/components/image-lightbox";
import { ScanProgressPanel } from "@/components/scan-progress-panel";
import { TemporalInspectionAccordion } from "@/components/temporal-inspection-accordion";
import { UploadDropzone } from "@/components/upload-dropzone";
import { VerdictSummary } from "@/components/verdict-summary";
import { useWorkspace } from "@/components/workspace-context";

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const value = bytes / Math.pow(1024, idx);
  return `${value.toFixed(value >= 10 || idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export default function VideoAnalysisPage() {
  const { workspace, workspaces, supportedExtensions, error: workspaceError } =
    useWorkspace();
  const {
    selectedFile,
    previewUrl,
    uploadError,
    computeGradcam,
    setComputeGradcam,
    computeWindows,
    setComputeWindows,
    openAccordions,
    setOpenAccordions,
    analyzing,
    analysisError,
    analysisResponse,
    selectFile,
    clearVideo,
    runAnalysis,
  } = useAnalysis();

  const replaceInputRef = React.useRef<HTMLInputElement | null>(null);
  const [lightboxImage, setLightboxImage] =
    React.useState<LightboxImage | null>(null);

  const activeWsInfo = React.useMemo(
    () => workspaces.find((w) => w.id === workspace) || null,
    [workspaces, workspace]
  );

  const acceptAttr = React.useMemo(
    () => supportedExtensions.map((ext) => `.${ext}`).join(","),
    [supportedExtensions]
  );

  return (
    <div className="space-y-6">
      {/* Header + Scientific Disclaimer */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-1">
            <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">
              Video Analysis
            </h1>
            <p className="text-xs text-muted-foreground sm:text-sm">
              Multimodal scene, acoustic spectrogram, and audio–visual correspondence inspection.
            </p>
          </div>
          {activeWsInfo && (
            <Badge variant="outline" className="font-mono text-xs">
              {activeWsInfo.label} &middot;{" "}
              {activeWsInfo.active_checkpoint || "No checkpoint"}
            </Badge>
          )}
        </div>

        <Alert variant="info">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-500" />
          <p className="text-xs leading-relaxed sm:text-sm">
            Predictions represent probabilistic model evidence from VCapAV-trained multimodal branches—not definitive forensic proof or verified temporal manipulation localization.
          </p>
        </Alert>

        {workspaceError && (
          <Alert variant="destructive">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" />
            <div className="text-xs sm:text-sm">
              <span className="font-semibold">Backend Connection Error: </span>
              {workspaceError}
            </div>
          </Alert>
        )}
      </div>

      {/* Upload Zone OR Persistent Preview & Controls */}
      {!selectedFile ? (
        <UploadDropzone
          supportedExtensions={supportedExtensions}
          onFileSelected={selectFile}
          errorMessage={uploadError}
        />
      ) : (
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.24, ease: [0.23, 1, 0.32, 1] }}
        >
          <Card className="overflow-hidden">
            <CardContent className="p-5">
              <input
                ref={replaceInputRef}
                type="file"
                accept={acceptAttr}
                className="sr-only"
                aria-label="Upload new video file"
                onChange={(e) => {
                  const next = e.target.files?.[0];
                  if (next) selectFile(next);
                  e.target.value = "";
                }}
              />

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-start">
                {/* Left (wider): Playable HTML5 video player + live scan sweep */}
                <div className="lg:col-span-7 space-y-2">
                  <div className="relative overflow-hidden rounded-xl border border-border/80 bg-black shadow-inner">
                    {previewUrl && (
                      <video
                        key={previewUrl}
                        src={previewUrl}
                        controls
                        playsInline
                        preload="metadata"
                        className="aspect-video w-full object-contain"
                      />
                    )}
                    {analyzing && (
                      <div
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-0 overflow-hidden bg-cyan-950/20"
                      >
                        <motion.div
                          initial={{ y: "-10%" }}
                          animate={{ y: "110%" }}
                          transition={{
                            duration: 1.5,
                            repeat: Infinity,
                            ease: "linear",
                          }}
                          className="h-14 w-full bg-gradient-to-b from-transparent via-cyan-400/25 to-transparent border-b border-cyan-400/70"
                        />
                      </div>
                    )}
                  </div>
                </div>

                {/* Right: Filename, swap/clear actions, checkboxes, Run button & telemetry */}
                <div className="lg:col-span-5 flex flex-col justify-between gap-4">
                  <div className="space-y-3.5">
                    <div className="rounded-xl border border-border/80 bg-muted/30 p-3.5 space-y-3">
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2">
                          <Film className="h-4 w-4 shrink-0 text-primary" />
                          <p
                            className="truncate text-sm font-bold text-foreground"
                            title={selectedFile.name}
                          >
                            {selectedFile.name}
                          </p>
                        </div>
                        <p className="font-mono text-xs text-muted-foreground tabular-nums">
                          {formatBytes(selectedFile.size)} &middot;{" "}
                          {selectedFile.type || "video stream"}
                        </p>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          onClick={() => replaceInputRef.current?.click()}
                          disabled={analyzing}
                          className="h-8 flex-1 text-xs"
                        >
                          <Upload className="h-3.5 w-3.5" />
                          Upload New Video
                        </Button>
                        <Button
                          type="button"
                          variant="ghost"
                          size="sm"
                          onClick={clearVideo}
                          disabled={analyzing}
                          className="h-8 px-2.5 text-xs text-muted-foreground hover:text-destructive"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          Clear
                        </Button>
                      </div>
                    </div>

                    {uploadError && (
                      <p className="text-xs font-medium text-red-500" role="alert">
                        {uploadError}
                      </p>
                    )}

                    <div className="space-y-3 rounded-xl border border-border/80 bg-background/40 p-4">
                      <label className="flex cursor-pointer items-center gap-3 text-sm font-medium select-none">
                        <Checkbox
                          checked={computeGradcam}
                          onCheckedChange={(checked) =>
                            setComputeGradcam(Boolean(checked))
                          }
                          disabled={analyzing}
                        />
                        <span>Compute Grad-CAM heatmaps</span>
                      </label>

                      <label className="flex cursor-pointer items-center gap-3 text-sm font-medium select-none">
                        <Checkbox
                          checked={computeWindows}
                          onCheckedChange={(checked) =>
                            setComputeWindows(Boolean(checked))
                          }
                          disabled={analyzing}
                        />
                        <span>Compute window scores</span>
                      </label>
                    </div>
                  </div>

                  <div className="space-y-3">
                    <Button
                      type="button"
                      size="lg"
                      className="w-full font-semibold shadow-sm"
                      onClick={() => runAnalysis(workspace)}
                      disabled={analyzing}
                    >
                      {analyzing ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" />
                          Running Multimodal Analysis...
                        </>
                      ) : (
                        <>
                          <Play className="h-4 w-4" />
                          Run Multimodal Analysis
                        </>
                      )}
                    </Button>

                    {analyzing && <ScanProgressPanel />}

                    {analysisError && (
                      <Alert variant="destructive">
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" />
                        <p className="text-xs leading-relaxed">{analysisError}</p>
                      </Alert>
                    )}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        </motion.div>
      )}

      {/* Results Section */}
      {analysisResponse && (
        <div className="space-y-5">
          <VerdictSummary
            analysisId={analysisResponse.analysis_id}
            result={analysisResponse.result}
          />

          <Accordion
            type="multiple"
            value={openAccordions}
            onValueChange={setOpenAccordions}
            className="space-y-3"
          >
            <DetailedAnalysisAccordion
              result={analysisResponse.result}
              visuals={analysisResponse.visuals}
              onInspectImage={setLightboxImage}
            />
            <TemporalInspectionAccordion
              result={analysisResponse.result}
              visuals={analysisResponse.visuals}
              onInspectImage={setLightboxImage}
            />
          </Accordion>
        </div>
      )}

      <ImageLightbox
        image={lightboxImage}
        onOpenChange={(open) => {
          if (!open) setLightboxImage(null);
        }}
      />
    </div>
  );
}
