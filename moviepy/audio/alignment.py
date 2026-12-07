"""Convenient re-export of the multi-track audio alignment tools.

The implementation lives in :mod:`moviepy.audio.tools.alignment`; this module
provides a shorter import path:

.. code:: python

    from moviepy.audio.alignment import compute_alignment_table, align_tracks
"""

from moviepy.audio.tools.alignment import (
    DEFAULT_ANALYSIS_FPS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_SILENCE_RMS,
    STATUS_INVALID,
    STATUS_LARGE_OFFSET,
    STATUS_LOW_CONFIDENCE,
    STATUS_OK,
    STATUS_REFERENCE,
    STATUS_SILENT,
    STATUS_UNRELIABLE,
    AlignmentEntry,
    AlignmentResult,
    AlignmentSegment,
    AlignmentTable,
    AlignmentTrack,
    OffsetEstimate,
    align_audio_tracks,
    align_multitrack,
    align_tracks,
    apply_alignment,
    build_aligned_composite,
    build_alignment_table,
    compute_alignment_table,
    estimate_alignment,
    estimate_clip_offset,
    estimate_offset,
    format_alignment_table,
    normalize_tracks,
    resample_waveform,
    waveform_from_clip,
)


__all__ = [
    "AlignmentEntry",
    "AlignmentTable",
    "AlignmentResult",
    "AlignmentSegment",
    "AlignmentTrack",
    "OffsetEstimate",
    "align_tracks",
    "align_multitrack",
    "align_audio_tracks",
    "apply_alignment",
    "build_aligned_composite",
    "compute_alignment_table",
    "build_alignment_table",
    "estimate_offset",
    "estimate_clip_offset",
    "estimate_alignment",
    "normalize_tracks",
    "resample_waveform",
    "waveform_from_clip",
    "format_alignment_table",
    "DEFAULT_ANALYSIS_FPS",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_SILENCE_RMS",
    "STATUS_OK",
    "STATUS_REFERENCE",
    "STATUS_SILENT",
    "STATUS_LOW_CONFIDENCE",
    "STATUS_LARGE_OFFSET",
    "STATUS_UNRELIABLE",
    "STATUS_INVALID",
]
