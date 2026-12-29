"""Dashboard page modules for DeepShield AI."""

from deepshield.app.pages.detailed_analysis import render_detailed_analysis_page
from deepshield.app.pages.model_info import render_model_info_page
from deepshield.app.pages.temporal_inspection import render_temporal_inspection_page
from deepshield.app.pages.video_analysis import render_video_analysis_page

__all__ = [
    "render_detailed_analysis_page",
    "render_model_info_page",
    "render_temporal_inspection_page",
    "render_video_analysis_page",
]
