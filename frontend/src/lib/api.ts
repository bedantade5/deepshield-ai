export type WorkspaceId = "expanded" | "baseline";

export interface WorkspaceItem {
  id: WorkspaceId;
  label: string;
  subtitle: string;
  ready: boolean;
  checkpoint_mode: string;
  active_checkpoint: string | null;
  available_checkpoints: Record<string, number>;
}

export interface WorkspacesResponse {
  has_expanded: boolean;
  default_workspace: WorkspaceId;
  supported_extensions: string[];
  workspaces: WorkspaceItem[];
}

export interface VideoMetadata {
  filename: string;
  file_size_bytes: number;
  width: number;
  height: number;
  fps: number;
  duration_sec: number;
  decoded_frames: number;
  has_video: boolean;
  has_audio: boolean;
  video_codec: string | null;
  audio_codec: string | null;
  probe_backend: string;
}

export interface ModalityQuality {
  source_width: number;
  source_height: number;
  resolution_megapixels: number;
  decoded_frames_count: number;
  unreadable_frames_count: number;
  valid_frame_ratio: number;
  mean_blur_laplacian: number;
  mean_brightness: number;
  mean_temporal_motion: number;
  visual_quality_score: number;
  audio_available: boolean;
  audio_reason: string | null;
  audio_duration_sec: number;
  sample_rate: number;
  rms_db: number;
  peak_amplitude: number;
  silence_ratio: number;
  clipping_ratio: number;
  spectral_snr_proxy_db: number;
  spectral_flatness: number;
  audio_quality_score: number;
}

export interface ExploratoryWindow {
  window_index: number;
  start_sec: number;
  end_sec: number;
  visual_suspiciousness: number | null;
  sync_mismatch_score: number | null;
  combined_suspiciousness: number;
  video_coverage: number;
  audio_coverage: number;
  valid: boolean;
  representative_frame_idx: number | null;
  exploratory: boolean;
}

export interface VideoAnalysisResult {
  video_metadata: VideoMetadata;
  predicted_class: string;
  predicted_class_id: number;
  predicted_description: string;
  overall_manipulation_prob: number;
  class_probabilities: Record<string, number>;
  visual_synthetic_prob: number;
  audio_synthetic_prob: number;
  sync_consistency_prob: number;
  modality_weights: {
    visual: number;
    audio: number;
    sync: number;
  };
  quality: ModalityQuality;
  fusion_explanation: {
    dominant_modality: string;
    modality_weights: {
      visual: number;
      audio: number;
      sync: number;
    };
    visual_synthetic_prob: number;
    audio_synthetic_prob: number;
    sync_consistency_prob: number;
    interpretation_notes: string[];
  };
  audio_band_energy: {
    low_band: number;
    mid_band: number;
    high_band: number;
  };
  exploratory_windows: ExploratoryWindow[];
  window_disclaimer: string;
  evidence_disclaimer: string;
  checkpoint_info: Record<string, unknown>;
  warnings: string[];
}

export interface GradCamFrame {
  frame_index: number;
  timestamp_sec: number;
  image_data_uri: string;
}

export interface AnalysisVisuals {
  gradcam_layer_name: string | null;
  gradcam_frames: GradCamFrame[];
  spectrogram_data_uri: string | null;
  window_scene_frames: Record<string, string>;
}

export interface AnalyzeResponse {
  analysis_id: string;
  workspace: WorkspaceId;
  result: VideoAnalysisResult;
  visuals: AnalysisVisuals;
}

export interface AblationRow {
  experiment: string;
  eval_scope: string;
  accuracy: number | null;
  balanced_accuracy: number | null;
  macro_precision: number | null;
  macro_recall: number | null;
  macro_f1: number | null;
  roc_auc: number | null;
  pr_auc: number | null;
  ece: number | null;
  brier_score: number | null;
  mean_modality_weights: number[] | null;
  checkpoint_path: string | null;
}

export interface RobustnessRow {
  model: string;
  perturbation: string;
  level: string | number;
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  roc_auc_ovr_macro: number;
  mean_gate_visual: number;
  mean_gate_audio: number;
  mean_gate_sync: number;
}

export interface PerClassMetrics {
  support: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc_ovr: number | null;
  pr_auc_ovr: number | null;
}

export interface GeneralizationReport {
  eligible: boolean;
  holdout_generator?: string;
  train_generators?: string[];
  test_synthetic_count?: number;
  test_bonafide_count?: number;
  scope_note: string;
  reason?: string;
  test_metrics?: {
    num_samples: number;
    class_names: string[];
    accuracy: number;
    balanced_accuracy: number;
    macro_precision: number;
    macro_recall: number;
    macro_f1: number;
    weighted_f1: number;
    roc_auc_ovr_macro: number | null;
    pr_auc_macro: number | null;
    confusion_matrix: number[][];
    per_class: Record<string, PerClassMetrics>;
  };
}

export interface ExperimentFigure {
  filename: string;
  title: string;
  url: string;
}

export interface ExperimentsResponse {
  workspace: WorkspaceId;
  checkpoint: {
    ready: boolean;
    mode: string;
    fusion_checkpoint: string | null;
    fusion_name: string | null;
    visual_checkpoint: string | null;
    audio_checkpoint: string | null;
    sync_checkpoint: string | null;
    available_counts: Record<string, number>;
  };
  ablation_table: AblationRow[];
  visual_comparison: Array<Record<string, unknown>>;
  robustness_results: RobustnessRow[];
  generalization: GeneralizationReport | null;
  figures: ExperimentFigure[];
}

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") || "http://127.0.0.1:8000";

export function resolveApiUrl(pathOrUrl: string): string {
  if (/^https?:\/\//i.test(pathOrUrl) || pathOrUrl.startsWith("data:")) {
    return pathOrUrl;
  }
  const normalized = pathOrUrl.startsWith("/") ? pathOrUrl : `/${pathOrUrl}`;
  return `${API_BASE_URL}${normalized}`;
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const data = await response.json();
    if (typeof data?.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
  } catch {
    // Ignore non-JSON error body
  }
  return `Request failed with HTTP ${response.status}`;
}

export async function fetchWorkspaces(): Promise<WorkspacesResponse> {
  const res = await fetch(`${API_BASE_URL}/api/workspaces`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function fetchExperiments(workspace: WorkspaceId): Promise<ExperimentsResponse> {
  const res = await fetch(
    `${API_BASE_URL}/api/experiments?workspace=${encodeURIComponent(workspace)}`,
    { cache: "no-store" }
  );
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export async function analyzeVideoFile(params: {
  file: File;
  workspace: WorkspaceId;
  computeGradcam: boolean;
  computeWindows: boolean;
}): Promise<AnalyzeResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("workspace", params.workspace);
  form.append("compute_gradcam", String(params.computeGradcam));
  form.append("compute_windows", String(params.computeWindows));

  const res = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

export function getReportDownloadUrl(
  analysisId: string,
  format: "html" | "json" | "markdown"
): string {
  return `${API_BASE_URL}/api/reports/${encodeURIComponent(analysisId)}?format=${format}`;
}

export const CLASS_DISPLAY_LABELS: Record<string, string> = {
  BONAFIDE: "Bonafide (Genuine)",
  SYNTHETIC_AUDIO_T2A: "Synthetic Audio (T2A)",
  SYNTHETIC_AUDIO_V2A: "Synthetic Audio (V2A)",
  SYNTHETIC_VIDEO_T2V: "Synthetic Video (T2V)",
  SYNTHETIC_AV: "Synthetic Audio + Video",
};
