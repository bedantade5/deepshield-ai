# DeepShield AI

**A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video**

DeepShield AI is a modular PyTorch research codebase and interactive Streamlit application built exclusively on **VCapAV** (`WailyWang/VCapAV` on Hugging Face Hub / Zenodo record `15498946`). It detects synthetic environmental audio (`T2A`, `V2A`), synthetic visual scenes (`T2V`), and joint audio–visual synthetic clips by analyzing visual scene dynamics, environmental audio acoustics, and cross-modal scene–audio correspondence using **Reliability-Aware Gated Multimodal Fusion (RAGMF)**.

> **Scope & Evidence Notice**
> - **Sole Primary Dataset**: Configured for **VCapAV** (`https://huggingface.co/datasets/WailyWang/VCapAV`, Zenodo `https://zenodo.org/records/15498946`). External-dataset generalization is not claimed.
> - **No Validated Temporal Localization**: VCapAV clips carry clip-level provenance without verified temporal manipulation boundaries. Sliding-window scores in inference/UI are strictly exploratory.
> - **Correspondence Mismatch Is Not Proof**: Audio–visual correspondence scores provide an auxiliary consistency signal rather than standalone proof of synthetic media.
> - **Model-Generated Evidence**: Dashboard outputs represent statistical model evidence requiring independent verification.

---

## Dataset Taxonomy & Remote Access

VCapAV organizes 10-second paired clips by VGGSound `source_id` (`<ytid>_<start>`) across 9 ZIP archives (~62.16 GB total on Hugging Face Hub):
- `BONAFIDE (0)`: Real VGGSound video + real VGGSound audio (`VGGsound_test_14923_video_cut.zip` + `VGGsound_test_14923_audio_cut.zip`)
- `SYNTHETIC_AUDIO_T2A (1)`: Real video + Text-to-Audio (`T2A/audioLDM1_audio_cut.zip`, `T2A/audioLDM2_audio_cut.zip`, `T2A/audiocraft_audio_cut.zip`)
- `SYNTHETIC_AUDIO_V2A (2)`: Real video + Video-to-Audio (`V2A/V2A_mapper_audio_cut.zip`, `V2A/V2A_mlp_audio_cut.zip`)
- `SYNTHETIC_VIDEO_T2V (3)`: Synthetic Kling video (`T2V/T2V_Kling.zip`, 242 video-only clips) + paired real audio
- `SYNTHETIC_AV (4)`: Synthetic Kling video + synthetic V2A audio (`V2A/V2A_MLP_Kling.zip`, 242 `_0`-suffixed clips)

To avoid downloading 62+ GB up front, `src/deepshield/data/remote.py` uses `HfFileSystem` + `zipfile.ZipFile` for **HTTP byte-range remote member streaming**, paired with an LRU-evicted **bounded local cache** (`data/cache/vcapav`, `max_cache_gb: 5.0`), retry/backoff handling, and an optional `selective_download` fallback.

---

## Repository Structure

```text
DEEPSHIELD-AI/
├── configs/
│   ├── data/vcapav.yaml
│   ├── preprocessing/{default.yaml, subset_dev.yaml}
│   ├── models/{visual_cnn,visual_gru,audio_cnn,audio_wav2vec2,sync_encoder,fusion_late,fusion_concat,fusion_ragmf}.yaml
│   ├── training/{visual,audio,sync,fusion}.yaml
│   └── experiments/research_suite.yaml
├── src/deepshield/
│   ├── config.py, cli.py
│   ├── data/{labels,schema,remote,manifest,splitting,verify,dataset}.py
│   ├── preprocessing/{media_probe,video,audio,synchronization,quality,cache}.py
│   ├── models/{visual_encoder,visual_temporal,audio_encoder,sync_encoder,fusion,multitask_model}.py
│   ├── losses/{classification,synchronization,multitask}.py
│   ├── training/{engine,trainer,checkpoint,train_visual,train_audio,train_sync,train_fusion}.py
│   ├── evaluation/{metrics,classification,calibration,robustness,generalization,ablation,error_analysis,visualization,experiments}.py
│   ├── explainability/{gradcam,audio_explanation,fusion_analysis}.py
│   ├── inference/{video_pipeline,audio_pipeline,windowing,aggregation,analyzer,report}.py
│   ├── utils/{seed,logger,device}.py
│   └── app/{streamlit_app.py, components/ui.py, pages/{video_analysis,detailed_analysis,temporal_inspection,model_info}.py}
├── scripts/
├── tests/
└── docs/
```

---

## Installation & Hugging Face Setup

```powershell
# 1. Install dependencies and package in editable mode
pip install -r requirements/base.txt
pip install -r requirements/training.txt
pip install -r requirements/app.txt
pip install -e . --no-build-isolation --no-deps

# 2. Configure environment variables (optional HF_TOKEN for higher rate limits / private mirrors)
Copy-Item .env.example .env
# Edit .env or run: huggingface-cli login
```

Key `.env` variables:
- `HF_TOKEN`: Optional Hugging Face access token
- `DEEPSHIELD_VCAPAV_REPO_ID`: Defaults to `WailyWang/VCapAV`
- `DEEPSHIELD_VCAPAV_ACCESS_MODE`: `remote_stream` | `selective_download` | `auto`
- `DEEPSHIELD_VCAPAV_CACHE_DIR`: Bounded raw-member cache path (`data/cache/vcapav`)
- `DEEPSHIELD_VCAPAV_MAX_CACHE_GB`: Cache ceiling before LRU eviction (`5.0`)
- `DEEPSHIELD_DATASET_ROOT`: Optional local directory override (omit to use remote Hugging Face access)

---

## End-to-End Pipeline Commands

```powershell
# 1. Inspect remote VCapAV ZIP central directories (reads central directories only, no bulk download)
python scripts/inspect_dataset.py

# 2. Build a subset or full manifest from remote archives
python scripts/build_manifest.py --max-source-ids 50

# 3. Verify manifest integrity (add --check-remote-index to cross-check remote ZIP central directories)
python scripts/verify_dataset.py --manifest data/manifests/vcapav_manifest.csv --check-remote-index

# 4. Create leakage-safe source-grouped train / val / test splits
python scripts/create_splits.py --manifest data/manifests/vcapav_manifest.csv

# 5. Stream only requested clips through the bounded cache & preprocess to .npz tensors
python scripts/preprocess_dataset.py --config configs/preprocessing/subset_dev.yaml --limit 10

# 6. Train independent branches, correspondence model, and RAGMF fusion (optional when moving to training)
python scripts/train_visual.py --variant compare
python scripts/train_audio.py --variant audio_cnn
python scripts/train_sync.py
python scripts/train_fusion.py --fusion-type ragmf

# 7. Launch web application (Next.js frontend + FastAPI backend)
# Terminal 1 (FastAPI backend on http://127.0.0.1:8000):
deepshield serve-api --host 127.0.0.1 --port 8000

# Terminal 2 (Next.js frontend on http://localhost:3000):
cd frontend && npm install && npm run dev

# (Legacy Streamlit prototype remains available at:)
streamlit run src/deepshield/app/streamlit_app.py

# 8. Run automated test suite
python -m unittest discover -s tests -v
```
