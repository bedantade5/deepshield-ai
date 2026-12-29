# Scope & Dataset Limitations

1. **No Ground-Truth Temporal Localization**:
   VCapAV provides clip-level source/generator provenance without validated frame-level or audio-segment manipulation timestamps. DeepShield AI therefore does not claim validated temporal localization. Any sliding-window suspiciousness scores produced during inference are strictly exploratory.

2. **Audio–Visual Correspondence Is Not Standalone Proof**:
   Environmental correspondence scores measure alignment between visual scene dynamics and audio events, but low correspondence can also result from off-screen ambient sound sources, wind/background noise, codec offsets, or container re-encoding. Correspondence mismatch must never be treated as standalone proof of synthetic media.

3. **Archive Size & Sampling Trade-offs**:
   `WailyWang/VCapAV` spans `~62.16 GB` across 9 ZIP archives on Hugging Face Hub (`14,923` VGGSound-based clips per major audio/video archive vs. `242` `T2V_Kling` clips). While HTTP byte-range ZIP streaming retrieves individual members without downloading complete `15–19 GB` archives, preprocessing thousands of remote clips sequentially over the network incurs per-clip HTTP latency unless bounded caching or selective archive caching is tuned (`DEEPSHIELD_VCAPAV_MAX_CACHE_GB`), and `SYNTHETIC_VIDEO_T2V` / `SYNTHETIC_AV` are inherently much smaller classes (`242` clips each) unless balanced via class weighting or capped sampling.

4. **Missing Official Split CSVs**:
   Inspecting `WailyWang/VCapAV` and its companion repository confirmed no official train/val/test split CSV is distributed alongside the HF ZIPs. DeepShield AI constructs deterministic source-ID-grouped splits (`create_splits`) and documents split membership in `split_audit.json`.

5. **Single-Dataset Domain Scope**:
   Models trained exclusively on VCapAV reflect 10-second VGGSound environmental clips and VCapAV's specific synthesis models (`AudioLDM1`, `AudioLDM2`, `AudioCraft`, `V2A_mapper`, `V2A_mlp`, `Kling`). External-dataset generalization is not claimed without evaluating on independent datasets.

6. **Media Tooling Dependency**:
   Container inspection and audio extraction/resampling use `ffmpeg`/`ffprobe` or `av` (with `scipy` wave fallback for standalone `.wav` members). When an uploaded video has no usable audio track (`T2V_Kling` or silent clips), analysis proceeds with `audio_available=False`, and RAGMF zeroes audio and correspondence gate weights.

7. **Model-Generated Evidence Caveat**:
   All predictions represent statistical model-generated evidence rather than definitive forensic proof and should be corroborated alongside quality diagnostics and human verification.
