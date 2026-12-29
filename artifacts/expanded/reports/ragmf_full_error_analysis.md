# Error Analysis Report — ragmf_full

- **Samples evaluated**: 48
- **Misclassified**: 19
- **Accuracy**: 0.6042

## Per-Class Error Rates
| Class | Total | Errors | Error Rate |
| --- | --- | --- | --- |
| BONAFIDE | 6 | 4 | 0.6667 |
| SYNTHETIC_AUDIO_T2A | 18 | 6 | 0.3333 |
| SYNTHETIC_AUDIO_V2A | 12 | 7 | 0.5833 |
| SYNTHETIC_AV | 6 | 0 | 0.0000 |
| SYNTHETIC_VIDEO_T2V | 6 | 2 | 0.3333 |

## Top Confusion Pairs
- `SYNTHETIC_AUDIO_V2A -> SYNTHETIC_AUDIO_T2A`: 4
- `SYNTHETIC_AUDIO_T2A -> SYNTHETIC_AUDIO_V2A`: 2
- `BONAFIDE -> SYNTHETIC_AUDIO_V2A`: 2
- `SYNTHETIC_VIDEO_T2V -> SYNTHETIC_AV`: 2
- `SYNTHETIC_AUDIO_T2A -> SYNTHETIC_AV`: 2
- `SYNTHETIC_AUDIO_V2A -> SYNTHETIC_AV`: 2
- `SYNTHETIC_AUDIO_V2A -> BONAFIDE`: 1
- `SYNTHETIC_AUDIO_T2A -> BONAFIDE`: 1
- `BONAFIDE -> SYNTHETIC_AUDIO_T2A`: 1
- `BONAFIDE -> SYNTHETIC_VIDEO_T2V`: 1
