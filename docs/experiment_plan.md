# Experiment Plan

All comparative experiments run on identical source-isolated `train` / `val` / `test` splits with recorded configs and fixed random seeds (`42` by default).

1. **Visual Scene Ablation**: Frame-level CNN (`frame_cnn`) vs. CNN + Temporal GRU (`cnn_gru`) via `deepshield train-visual --variant compare`.
2. **Unimodal Environmental Audio Evaluation**: Log-Mel Residual CNN (`audio_cnn`) and optional `wav2vec2` via `deepshield train-audio`.
3. **Audio–Visual Correspondence Evaluation**: Independent matching vs. temporally shifted scene–audio classification via `deepshield train-sync`.
4. **Fusion & Component Ablation (`deepshield run-experiments`)**:
   - `visual_only` & `audio_only`
   - `late_fusion`
   - `concat_fusion`
   - `ragmf_no_sync` (correspondence branch removed)
   - `ragmf_no_quality_gating` (quality features removed from gating)
   - `ragmf_full` (proposed complete model)
5. **Robustness Sweeps**: Test-time evaluation under JPEG video compression (`75, 50, 25`), spatial downscaling (`0.75, 0.5, 0.25`), additive spectral noise (`20, 10, 0 dB`), and controlled temporal desynchronisation (`0.25, 0.5, 1.0 s`).
6. **Within-VCapAV Generator Holdout**: Withheld-generator evaluation (`prepare_generator_holdout_splits`) isolating source groups across `audioLDM1`, `audioLDM2`, `audiocraft`, `V2A_mapper`, `V2A_mlp`, and `Kling` when present in the manifest.
7. **Calibration & Error Analysis**: ECE, MCE, Brier score, reliability diagrams, per-class failure breakdown, and RAGMF gate weight analysis saved under `artifacts/reports/` and `artifacts/figures/`.
