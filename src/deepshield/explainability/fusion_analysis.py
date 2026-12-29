"""Human-readable fusion gate and modality-evidence interpretation helpers."""

from __future__ import annotations

from typing import Any


def explain_fusion_decision(
    predicted_class: str,
    class_probs: dict[str, float],
    visual_prob: float,
    audio_prob: float,
    sync_prob: float,
    modality_weights: list[float],
    visual_available: bool,
    audio_available: bool,
    visual_quality: float,
    audio_quality: float,
) -> dict[str, Any]:
    """Summarize modality contributions, quality weighting, and interpretation caveats."""
    w_v, w_a, w_s = (
        float(modality_weights[0]),
        float(modality_weights[1]),
        float(modality_weights[2]),
    )
    dominant = max(
        [("Visual", w_v), ("Audio", w_a), ("Audio-Visual Sync", w_s)],
        key=lambda item: item[1],
    )[0]

    notes: list[str] = []
    if not visual_available:
        notes.append(
            "No readable visual scene frames were available; visual gate weight was suppressed."
        )
    elif visual_quality < 0.45:
        notes.append(
            f"Visual input quality is relatively low ({visual_quality:.2f}), reducing visual reliability."
        )

    if not audio_available:
        notes.append(
            "No usable audio stream was extracted; audio and synchronization weights were zeroed."
        )
    elif audio_quality < 0.45:
        notes.append(
            f"Audio input quality is relatively low ({audio_quality:.2f}), reducing audio reliability."
        )

    if visual_available and audio_available and sync_prob < 0.45:
        notes.append(
            "Lower audio-visual correspondence score indicates potential environmental sound-to-scene mismatch, "
            "which is treated as an auxiliary cue rather than standalone proof of synthetic media."
        )

    top_prob = class_probs.get(predicted_class, 0.0)
    notes.append(
        f"Predicted category `{predicted_class}` ({top_prob * 100:.1f}% model probability) reflects "
        "automated model evidence and should be verified independently."
    )

    return {
        "dominant_modality": dominant,
        "modality_weights": {
            "visual": round(w_v, 4),
            "audio": round(w_a, 4),
            "sync": round(w_s, 4),
        },
        "visual_synthetic_prob": round(float(visual_prob), 4),
        "audio_synthetic_prob": round(float(audio_prob), 4),
        "sync_consistency_prob": round(float(sync_prob), 4),
        "interpretation_notes": notes,
    }
