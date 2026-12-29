# System Architecture

**DeepShield AI — A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video**

## 1. Remote Access, Data & Preprocessing Pipeline
- **Remote HF Client (`src/deepshield/data/remote.py`)**: `VCapAVRemoteClient` supports `remote_stream` (HTTP byte-range `zipfile.ZipFile` access over `HfFileSystem`), `selective_download`, and `auto` fallback with retries, error handling, and `BoundedLocalCache` LRU eviction.
- **Manifests & Pairing (`src/deepshield/data/manifest.py`)**: Pairs visual and environmental audio streams by VGGSound `source_id` into `BONAFIDE (0)`, `SYNTHETIC_AUDIO_T2A (1)`, `SYNTHETIC_AUDIO_V2A (2)`, `SYNTHETIC_VIDEO_T2V (3)`, and `SYNTHETIC_AV (4)`.
- **Leakage-Aware Splitting (`src/deepshield/data/splitting.py`)**: Groups by `video_source_id` / `source_id` so paired real and synthetic clips from the same source scene never cross split boundaries.
- **Visual Scene Preprocessing (`src/deepshield/preprocessing/video.py`)**: Timestamp-preserving frame sampling, aspect-preserving letterboxing/resizing (`224×224`), and inter-frame L1 temporal motion computation.
- **Environmental Audio Preprocessing (`src/deepshield/preprocessing/audio.py`)**: Supports explicit separate audio track overrides (`audio_override_path`) from VCapAV audio ZIPs or container audio fallback, mono `16 kHz` resampling, and 80-bin Log-Mel spectrograms with preserved timestamps.
- **Modality Quality (`src/deepshield/preprocessing/quality.py`)**: Per-sample `ModalityQualityReport` capturing source resolution, valid frame ratio, Laplacian sharpness, brightness, temporal scene motion, RMS dB, silence ratio, clipping ratio, spectral SNR proxy, and spectral flatness (`8`-dim vector for RAGMF gating).

## 2. Model Branches & Fusion
- **Visual Scene Branch (`src/deepshield/models/visual_encoder.py`, `visual_temporal.py`)**: `VisualFrameEncoder` (`xception` / `efficientnet` via `timm`/`torchvision` or built-in PyTorch fallbacks) + `TemporalGRUClassifier`.
- **Environmental Audio Branch (`src/deepshield/models/audio_encoder.py`)**: `AudioLogMelCNN` 2D residual CNN with masked temporal attention pooling (and optional `Wav2Vec2AudioClassifier`).
- **Audio–Visual Correspondence Branch (`src/deepshield/models/sync_encoder.py`)**: `AudioVisualSyncModel` (`SceneSyncEncoder` + `AudioSyncEncoder` + pairwise/cosine correspondence) trained with matched vs. temporally shifted audio–scene pairs.
- **Multimodal Fusion (`src/deepshield/models/fusion.py`, `multitask_model.py`)**:
  - `LateFusionClassifier`
  - `ConcatenationFusionHead`
  - `RAGMFFusionHead` (quality-conditioned learned softmax gates over `[visual, audio, sync]` with availability masking).

## 3. Inference, Explainability & Web Application
- **Inference (`src/deepshield/inference/analyzer.py`)**: `DeepShieldAnalyzer` runs container validation, scene & audio preprocessing, trained checkpoint inference, scene Grad-CAM (`gradcam.py`), Log-Mel band/saliency analysis (`audio_explanation.py`), exploratory window scoring (`windowing.py`), and HTML/JSON/Markdown report export (`report.py`).
- **FastAPI Backend (`src/deepshield/api/app.py`)**: Serves workspace/checkpoint discovery, multimodal video upload analysis, PNG evaluation figures, experiment tables, and downloadable HTML/JSON/Markdown reports over HTTP (`deepshield serve-api`).
- **Next.js Frontend (`frontend/`)**: Interactive React + Tailwind CSS + shadcn/ui + Recharts web app featuring Video Analysis (upload/player, radial gauges, 5-class probabilities, Detailed Analysis, Temporal Inspection) and Model & Project Information (`/about` with live workspace switching between `Expanded` and `Baseline` results).
