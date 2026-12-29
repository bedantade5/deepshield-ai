# VCapAV Dataset Documentation

## 1. Dataset Overview
DeepShield AI uses **VCapAV** as its sole primary dataset:
- **Hugging Face Repository**: `https://huggingface.co/datasets/WailyWang/VCapAV` (`WailyWang/VCapAV`)
- **Zenodo Record**: `https://zenodo.org/records/15498946`

VCapAV focuses on **synthetic environmental audio and audio–visual synthesis** built around paired 10-second clips indexed by VGGSound `source_id` (`<ytid>_<start>`).

## 2. Actual Archive Structure (Verified via `HfApi` & `HfFileSystem`)
The Hugging Face repository (`~62.16 GB` total across 9 `.zip` archives) stores single-modality or real reference clips per archive:

1. `VGGsound_test_14923_video_cut.zip` (15.15 GB, 14,923 `.mp4` clips, ~640×360, 24 fps, 10 s, video + AAC audio)
2. `VGGsound_test_14923_audio_cut.zip` (18.79 GB, 14,923 `.wav` clips, 44.1 kHz stereo, 10 s — genuine reference audio)
3. `T2A/audioLDM1_audio_cut.zip` (3.90 GB, 14,923 `.wav`, 16 kHz mono — Text-to-Audio via AudioLDM1)
4. `T2A/audioLDM2_audio_cut.zip` (4.31 GB, 14,923 `.wav` — Text-to-Audio via AudioLDM2)
5. `T2A/audiocraft_audio_cut.zip` (4.24 GB, 14,923 `.wav` — Text-to-Audio via AudioCraft/AudioGen)
6. `V2A/V2A_mapper_audio_cut.zip` (4.09 GB, 15,446 `.wav` — Video-to-Audio via V2A Mapper)
7. `V2A/V2A_mlp_audio_cut.zip` (3.98 GB, 14,923 `.wav` — Video-to-Audio via V2A MLP)
8. `T2V/T2V_Kling.zip` (7.63 GB, 242 `.mp4` clips, 1920×1080, 30 fps H.264 video-only without audio — Text-to-Video via Kling; all 242 stems overlap `VGGsound_test_14923_video_cut.zip`)
9. `V2A/V2A_MLP_Kling.zip` (64.45 MB, 242 `.wav`, 16 kHz mono, stems suffixed `_0` — V2A MLP audio conditioned on `T2V_Kling`)

Because VCapAV stores visual and audio streams in separate archives (and does not provide pre-defined HF train/val/test split CSVs), DeepShield AI explicitly pairs them by `source_id` rather than fabricating labels or split files.

## 3. Five-Category Label Taxonomy (`VCapAVCategory`)
Defined in `src/deepshield/data/labels.py`:

| ID | Category | Video | Audio | Pairing Provenance |
| --- | --- | --- | --- | --- |
| `0` | `BONAFIDE` | Real | Real | `VGGsound_test_14923_video_cut` + `VGGsound_test_14923_audio_cut` |
| `1` | `SYNTHETIC_AUDIO_T2A` | Real | Synthetic (T2A) | `VGGsound_test_14923_video_cut` + `T2A/*` |
| `2` | `SYNTHETIC_AUDIO_V2A` | Real | Synthetic (V2A) | `VGGsound_test_14923_video_cut` + `V2A/V2A_{mapper,mlp}_audio_cut` |
| `3` | `SYNTHETIC_VIDEO_T2V` | Synthetic (T2V) | Real | `T2V/T2V_Kling` + `VGGsound_test_14923_audio_cut` (when overlapping) |
| `4` | `SYNTHETIC_AV` | Synthetic (T2V) | Synthetic (V2A) | `T2V/T2V_Kling` + `V2A/V2A_MLP_Kling` |

## 4. Progressive Remote Access & Bounded Local Caching
`src/deepshield/data/remote.py` implements `VCapAVRemoteClient` and `BoundedLocalCache`:
- **`remote_stream` (default)**: Opens `.zip` archives on `WailyWang/VCapAV` via `HfFileSystem.open(..., "rb")` + Python `zipfile.ZipFile` HTTP byte-range reads. Reads central directories cleanly (cached locally as JSON indexes) and extracts only requested sample members into `DEEPSHIELD_VCAPAV_CACHE_DIR` (`data/cache/vcapav` by default). Note: this is progressive member-level remote extraction (not zero-download streaming).
- **`selective_download`**: Downloads individual archives via `huggingface_hub.hf_hub_download` only if explicitly requested or chosen as fallback.
- **`auto`**: Tries `remote_stream` with exponential retry backoff and falls back to `selective_download` if range requests fail.
- **LRU Eviction**: Enforces `max_cache_gb` (configured via `DEEPSHIELD_VCAPAV_MAX_CACHE_GB`, default `5.0 GB`) with atomic file writes.
- **Authentication**: Reads `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` from environment/`.env` or Hugging Face CLI login if needed.

## 5. Manifest Schema (`DatasetSample`) & Leakage-Safe Splitting
Manifests (`data/manifests/vcapav_manifest.csv`) record `sample_id`, `relative_path`, `storage_mode` (`remote_hf_zip` or `local_file`), `source_id`, `video_source_id`, `video_archive`/`video_member`, `audio_archive`/`audio_member`, `label`, `label_id`, `video_is_synthetic`, `audio_is_synthetic`, `generation_paradigm`, `video_generator`, `audio_generator`, `group_id`, `group_id_source`, and `split`.

`create_splits()` groups all real and synthetic pairings derived from the same `video_source_id` / `source_id` into the exact same partition (`train`, `val`, or `test`), preventing shared scene leakage across splits.
