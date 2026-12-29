# DeepShield AI — Project Proposal

**A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video**

## Problem Statement
Modern generative audio and video synthesis tools can fabricate realistic environmental soundscapes (Text-to-Audio via AudioLDM/AudioCraft, Video-to-Audio via V2A) or synthetic video scenes (Text-to-Video via Kling) either independently or jointly. Unimodal detectors often miss cross-modal inconsistencies or degrade silently when one stream suffers from compression, blur, silence, or low acoustic SNR.

## Objective
Build **DeepShield AI**, an end-to-end multimodal detection system evaluated on **VCapAV** (`WailyWang/VCapAV`, Zenodo `15498946`) for **synthetic environmental audio and audio–visual inconsistency detection** across VCapAV's five supported categories (`BONAFIDE`, `SYNTHETIC_AUDIO_T2A`, `SYNTHETIC_AUDIO_V2A`, `SYNTHETIC_VIDEO_T2V`, `SYNTHETIC_AV`), featuring:
1. Progressive remote dataset access via Hugging Face Hub HTTP byte-range ZIP streaming and a bounded LRU local cache.
2. Source-grouped, leakage-safe splitting and standardized scene + environmental audio preprocessing.
3. Independent visual scene (CNN / CNN+GRU) and environmental audio (Log-Mel CNN / optional Wav2Vec2) detectors.
4. An environmental audio–visual correspondence branch modeling whether soundtracks match visual scene dynamics.
5. **Reliability-Aware Gated Multimodal Fusion (RAGMF)** that modulates modality contributions using visual scene and audio quality indicators.
6. An interactive Next.js + FastAPI web application with visual Grad-CAM overlays, spectrograms, exploratory interval inspection, experiment benchmarks, and downloadable reports.
