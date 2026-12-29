# DeepShield AI

**A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video**

DeepShield AI is a modular PyTorch research platform and full-stack web application built on **VCapAV** (`WailyWang/VCapAV` on Hugging Face Hub / Zenodo record `15498946`). It detects synthetic environmental audio (`T2A`, `V2A`), synthetic visual scenes (`T2V`), and joint audio–visual manipulations by modeling visual scene dynamics, 16 kHz environmental acoustics, and cross-modal scene–sound correspondence through **Reliability-Aware Gated Multimodal Fusion (RAGMF)**.

---

## Key Features

- **5-Class Environmental Forensic Classification**: Identifies `BONAFIDE`, `SYNTHETIC_AUDIO_T2A`, `SYNTHETIC_AUDIO_V2A`, `SYNTHETIC_VIDEO_T2V`, and `SYNTHETIC_AV` while surfacing auxiliary modality-level scores.
- **Zero-Bulk-Download Remote Data Pipeline**: Streams individual members directly from VCapAV's 62+ GB remote ZIP archives via `HfFileSystem` + HTTP byte-range reads backed by an LRU-evicted local cache (`max_cache_gb`) and automatic selective-download fallback.
- **Source-Grouped Leakage-Safe Splits**: Deterministic `train` / `val` / `test` splitting grouped by VGGSound `source_id` so paired bonafide and manipulated clips never leak across splits.
- **Reliability-Aware Gated Multimodal Fusion (RAGMF)**: Dynamically weights visual, audio, and correspondence embeddings using an 8-dimensional per-sample input-quality vector (resolution, valid frame ratio, Laplacian sharpness, brightness, motion, RMS dB, silence ratio, clipping, SNR proxy, and spectral flatness) with missing-audio masking.
- **Explainability & Exploratory Inspection**: Per-frame visual Grad-CAM overlays, 80-bin Log-Mel spectrogram band-energy breakdown, sliding-window suspiciousness timelines, and downloadable HTML / JSON / Markdown reports.
- **Next.js 15 + FastAPI Web Application**: Dark-first interactive web UI (`Next.js 15`, `Tailwind CSS`, `Recharts`, `Framer Motion`, `Lucide`) paired with a typed **FastAPI** inference and benchmark API featuring persistent upload state, radial metric dials, live scan telemetry, zoomable figures, and workspace switching (`Expanded` / `Baseline`).

---

## Dataset Taxonomy (`VCapAV`)

VCapAV organizes 10-second clips indexed by VGGSound `source_id` (`<ytid>_<start>`) across nine remote ZIP archives:

| Class ID | Label | Visual Stream | Audio Stream | Primary Archive Sources |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `BONAFIDE` | Real VGGSound scene | Real VGGSound audio | `VGGsound_test_14923_video_cut.zip` + `audio_cut.zip` |
| `1` | `SYNTHETIC_AUDIO_T2A` | Real VGGSound scene | Text-to-Audio synthesis | `T2A/audioLDM1`, `T2A/audioLDM2`, `T2A/audiocraft` |
| `2` | `SYNTHETIC_AUDIO_V2A` | Real VGGSound scene | Video-to-Audio synthesis | `V2A/V2A_mapper`, `V2A/V2A_mlp` |
| `3` | `SYNTHETIC_VIDEO_T2V` | Text-to-Video (`Kling`) | Real VGGSound audio | `T2V/T2V_Kling.zip` + paired bonafide audio |
| `4` | `SYNTHETIC_AV` | Text-to-Video (`Kling`) | Synthetic V2A audio | `V2A/V2A_MLP_Kling.zip` |

---

## System Architecture

### 1. Multimodal ML & Forensic Pipeline

```text
  Uploaded / VCapAV Video
           │
           ├──► Visual Pipeline ──► Scene Frames (224x224) ──► Visual CNN + GRU ──────┐
           │                                                                          │
           ├──► Audio Pipeline  ──► 16 kHz Mono Log-Mel    ──► Residual Audio CNN ────┼──► RAGMF Gated Fusion ──► 5-Class Probabilities
           │                                                                          │         ▲                  + Modality Scores
           ├──► AV Sync Branch  ──► Scene + Audio Windows  ──► Correspondence Score ──┘         │                  + Gate Weights
           │                                                                                    │
           └──► Quality Scorer  ──► Visual & Audio Telemetry (8-dim vector + audio mask) ───────┘
```

- **Visual Scene Branch** (`src/deepshield/models/visual_encoder.py`, `visual_temporal.py`): Frame-level CNN (`Xception` / `EfficientNet` or built-in PyTorch backbone) and `TemporalGRUClassifier` over sequence embeddings.
- **Environmental Audio Branch** (`src/deepshield/models/audio_encoder.py`): 2D residual CNN over 80-bin Log-Mel spectrograms with masked temporal attention pooling (plus optional `Wav2Vec2AudioClassifier`).
- **Audio–Visual Correspondence Branch** (`src/deepshield/models/sync_encoder.py`): Contrastive correspondence model trained with matched vs. temporally shifted audio–scene windows.
- **Multimodal Fusion** (`src/deepshield/models/fusion.py`, `multitask_model.py`): Supports `LateFusionClassifier`, `ConcatenationFusionHead`, and the proposed quality-conditioned `RAGMFFusionHead`.

### 2. Web Stack (`FastAPI` + `Next.js 15`)

- **Backend API (`src/deepshield/api/app.py`)**:
  - Automatic checkpoint discovery per workspace (`Expanded` in `artifacts/expanded` vs. `Baseline` in `artifacts`, preferring `ragmf_full`).
  - Temporary-file streaming upload handling with format/corruption validation and cleanup.
  - Endpoints:

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/api/health` | API readiness probe |
| `GET` | `/api/workspaces` | Workspace availability, extensions, active checkpoint summary |
| `POST` | `/api/analyze` | Run multimodal inference, Grad-CAM, and window scoring |
| `GET` | `/api/reports/{analysis_id}?format=html\|json\|markdown` | Download self-contained forensic analysis report |
| `GET` | `/api/experiments?workspace=expanded\|baseline` | Structured ablation, robustness, generalization, and figure list |
| `GET` | `/api/figures/{workspace}/{filename}` | Serve evaluation `.png` figures |

- **Frontend (`frontend/`)**:
  - **Video Analysis (`/`)**: Drag-and-drop upload (`mp4`, `avi`, `mov`, `mkv`, `webm`), persistent HTML5 `<video>` player across route switches, live forensic scan telemetry, verdict banner, `RadialGauge` KPI dials (`Synthetic Evidence`, `Visual Score`, `Audio Score`, `AV Correspondence`), interactive 5-class Recharts distribution, downloadable HTML/JSON/Markdown reports, **Detailed Analysis** accordion (RAGMF weights, structured quality cards, click-to-zoom Grad-CAM gallery, Log-Mel spectrogram & band energy ratios), and **Temporal Inspection** accordion (timeline chart, sortable window table, and interval scene inspector).
  - **Model & Project Information (`/about`)**: 4-branch architecture overview, interactive Ablation / Robustness / Generalization tables, responsive 2-column zoomable evaluation charts gallery, and scientific scope notes synchronized with the navbar workspace selector (`Expanded` / `Baseline`) and Dark/Light theme toggle.

---

## Project Structure

```text
DEEPSHIELD-AI/
├── pyproject.toml                        # Package metadata, CLI entrypoint (`deepshield`), lint/test config
├── .env.example                          # Hugging Face & workspace environment variables template
├── requirements/
│   ├── base.txt                          # Core config, HF Hub, data & metrics dependencies
│   ├── training.txt                      # PyTorch, torchvision, librosa, OpenCV, plotting libraries
│   └── app.txt                           # FastAPI, uvicorn, python-multipart, Pillow, OpenCV
├── configs/
│   ├── data/{vcapav,vcapav_expanded}.yaml
│   ├── preprocessing/{default,subset_dev,expanded_dev}.yaml
│   ├── models/{visual_cnn,visual_gru,audio_cnn,audio_wav2vec2,sync_encoder,fusion_late,fusion_concat,fusion_ragmf}.yaml
│   ├── training/{visual,audio,sync,fusion}.yaml
│   └── experiments/research_suite.yaml
├── src/deepshield/
│   ├── api/app.py                        # FastAPI backend & CORS/checkpoint/report/figure endpoints
│   ├── data/                             # Labels, schemas, HF remote client, manifest, splits, PyTorch datasets
│   ├── preprocessing/                    # Media probe, scene video, audio Log-Mel, sync alignment, quality, .npz cache
│   ├── models/                           # Visual, audio, correspondence, fusion heads & multitask wrapper
│   ├── losses/                           # Classification, synchronization & multitask loss functions
│   ├── training/                         # Trainer loop, checkpoints, per-branch & fusion training entrypoints
│   ├── evaluation/                       # Metrics, calibration, robustness, generalization, ablation, visualization
│   ├── explainability/                   # Visual Grad-CAM, audio band energy & RAGMF gate analysis
│   ├── inference/                        # Unified analyzer, validation, sliding windows & HTML/JSON/MD reports
│   └── cli.py                            # Unified `deepshield` CLI (`serve-api`, training, experiments, inspect)
├── frontend/
│   ├── package.json                      # Next.js 15, React 18, Tailwind CSS, Framer Motion, Recharts, Radix UI
│   └── src/
│       ├── app/{layout.tsx,page.tsx,about/page.tsx,globals.css}
│       ├── components/                   # Navbar, persistent contexts, radial gauges, charts, accordions & UI primitives
│       └── lib/{api.ts,utils.ts}         # Typed FastAPI client & shared utilities
├── scripts/                              # Thin CLI wrappers for dataset prep, training, experiments & inference
├── tests/                                # Automated unit & API integration tests (`unittest`)
└── docs/                                 # Proposal, research questions, methodology, architecture & limitations
```

---

## Setup & Installation

### Prerequisites
- **Python**: `>= 3.10`
- **Node.js & npm**: `>= 20.17` (for the Next.js 15 frontend)

### 1. Python Backend & ML Environment

```powershell
# Install core, training, and FastAPI dependencies
pip install -r requirements/base.txt
pip install -r requirements/training.txt
pip install -r requirements/app.txt
pip install -e . --no-build-isolation --no-deps

# Configure environment variables (optional HF_TOKEN for private mirrors / higher rate limits)
Copy-Item .env.example .env
```

Key `.env` variables:
- `DEEPSHIELD_VCAPAV_REPO_ID`: Defaults to `WailyWang/VCapAV`
- `DEEPSHIELD_VCAPAV_ACCESS_MODE`: `remote_stream` | `selective_download` | `auto`
- `DEEPSHIELD_VCAPAV_CACHE_DIR`: Bounded raw-member cache path (`data/cache/vcapav`)
- `DEEPSHIELD_VCAPAV_MAX_CACHE_GB`: Cache size ceiling before LRU eviction (`5.0`)
- `DEEPSHIELD_DATASET_ROOT`: Optional local extracted dataset directory (leave empty for remote Hugging Face access)
- `DEEPSHIELD_CORS_ORIGINS`: Optional comma-separated allowed origins (defaults to `http://localhost:3000,http://127.0.0.1:3000`)

### 2. Next.js Frontend

```powershell
cd frontend
npm install
Copy-Item .env.example .env.local   # Optional; defaults NEXT_PUBLIC_API_BASE_URL to http://127.0.0.1:8000
```

---

## Running the Web Application

Start the FastAPI backend and Next.js frontend in two terminals from the repository root:

```powershell
# Terminal 1 — FastAPI inference & experiments backend (http://127.0.0.1:8000)
deepshield serve-api --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js web application (http://localhost:3000)
cd frontend
npm run dev
```

For a production frontend build:

```powershell
cd frontend
npm run build
npm run start -- --port 3000
```

Open `http://localhost:3000` to upload a video for analysis, or visit `http://localhost:3000/about` to inspect architecture details, experiment tables, and evaluation figures.

---

## Data Preparation, Training, Evaluation & Testing Workflows

### Data Pipeline

```powershell
# 1. Inspect remote VCapAV ZIP central directories (no bulk media download)
python scripts/inspect_dataset.py

# 2. Build a subset or expanded manifest from remote archives
python scripts/build_manifest.py --max-source-ids 50

# 3. Verify manifest integrity & source pairings
python scripts/verify_dataset.py --manifest data/manifests/vcapav_manifest.csv --check-remote-index

# 4. Create leakage-safe source-grouped train / val / test splits
python scripts/create_splits.py --manifest data/manifests/vcapav_manifest.csv

# 5. Preprocess clips through the bounded cache into standardized .npz tensors
python scripts/preprocess_dataset.py --config configs/preprocessing/subset_dev.yaml --limit 10
```

### Training & Research Experiments

```powershell
# Train individual branches and fusion model
python scripts/train_visual.py --variant compare
python scripts/train_audio.py --variant audio_cnn
python scripts/train_sync.py
python scripts/train_fusion.py --fusion-type ragmf

# Run comparative baselines, ablations, robustness perturbations, calibration & error analysis
python scripts/run_experiments.py --config configs/experiments/research_suite.yaml

# Run CLI inference on a single video file
python scripts/analyze_video.py --video path/to/clip.mp4
```

### Automated Verification

```powershell
# Python unit & FastAPI integration tests
python -m unittest discover -s tests -v

# Frontend TypeScript check, ESLint, and production build
cd frontend
npx tsc --noEmit
npm run lint
npm run build
```

---

## Scope & Scientific Limitations

- **Sole Primary Dataset**: All models and experiments are configured for **VCapAV**. Performance on external datasets or human face-swap / speech-cloning benchmarks is not evaluated or claimed.
- **No Ground-Truth Temporal Localization**: VCapAV provides clip-level manipulation provenance without frame-level forgery timestamps. Window-level timelines in **Temporal Inspection** are strictly exploratory.
- **Audio–Visual Mismatch Is Auxiliary Evidence**: Acoustic–visual correspondence scores help flag cross-modal discrepancies, but desynchronization alone can stem from legitimate re-encoding, Foley effects, or ambient noise and is never standalone proof of manipulation.
- **Probabilistic Model Evidence**: Outputs represent learned statistical estimates conditioned on training-split generator coverage and input quality signals; unseen generators or severe media corruption may degrade calibration. See [docs/limitations.md](file:///d:/Projects/deepshield-ai/docs/limitations.md) for full methodological details.
