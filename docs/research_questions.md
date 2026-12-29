# Research Questions

1. **RQ1 (Temporal Scene Modeling)**: Does adding GRU temporal modeling over frame-level CNN embeddings improve synthetic visual scene detection over frame-level CNN pooling alone?
2. **RQ2 (Multimodal Complementarity)**: How does five-category joint multimodal classification (`BONAFIDE`, `SYNTHETIC_AUDIO_T2A`, `SYNTHETIC_AUDIO_V2A`, `SYNTHETIC_VIDEO_T2V`, `SYNTHETIC_AV`) compare against independent visual-only and audio-only branches?
3. **RQ3 (Audio–Visual Correspondence)**: Does an explicit environmental scene–audio correspondence branch improve detection of mismatched or cross-modal synthetic audio/video when integrated into joint fusion?
4. **RQ4 (Reliability-Aware Gating)**: Does **RAGMF** outperform Late Fusion and Concatenation MLP baselines, particularly under degraded visual/audio quality (compression, downscaling, additive spectral noise, or missing audio)?
5. **RQ5 (Intra-Dataset Generalization & Paradigm Distinction)**: Can features learned across seen environmental audio/video generators transfer within VCapAV when holding out an unseen generator (`T2A`, `V2A`, or `T2V`) under strict source-ID isolation?
