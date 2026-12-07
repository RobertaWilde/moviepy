"""Multi-track audio alignment.

When several audio tracks (or several segments of one track) are merged in a
composition, their waveforms can be shifted relative to the reference timeline
(for instance a voice track that lands half a beat late against the picture).
This module estimates those shifts with waveform cross-correlation (FFT based,
so a 10-minute pair of tracks is aligned in well under a second on a normal
machine), turns the results into a explicit
``(track, segment, offset, confidence)`` table that is computed *before* any
composite is built, and applies the offsets as timeline compensation.

The only hard dependency is NumPy. MoviePy clips are consumed through their
duck-typed ``duration`` / ``fps`` / ``get_frame`` interface, so the estimator
can also be used directly on plain waveforms.

Sign convention
---------------

All offsets are expressed in seconds and are **signed relative to the
reference**: ``offset > 0`` means the segment's content happens *later* on the
master timeline than the matching reference content (the track is late, e.g.
the voice is half a beat behind the picture). Compensation therefore moves the
segment earlier by ``offset`` seconds, i.e. its placement start becomes
``segment.start - offset``.

Typical usage
-------------

.. code:: python

    from moviepy import AudioArrayClip, CompositeAudioClip
    from moviepy.audio.tools.alignment import align_tracks

    reference = video.audio          # picture / guide track
    voice = AudioFileClip("voice.wav")
    music = AudioFileClip("music.wav")

    result = align_tracks([voice, music], reference=reference)

    # The required track/segment/offset/confidence table is available before
    # the compensated composite is built:
    print(result.table.format())
    aligned_audio = result.composite
    video = video.with_audio(aligned_audio)

The table can also be computed on its own and inspected / exported first:

.. code:: python

    table = compute_alignment_table([voice, music], reference=reference)
    for row in table.to_records():
        print(row["track"], row["segment"], row["offset"], row["confidence"])
    compensated = build_aligned_composite(table)
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# Status labels used in the alignment table rows.
STATUS_OK = "ok"
STATUS_REFERENCE = "reference"
STATUS_SILENT = "silent"
STATUS_LOW_CONFIDENCE = "low_confidence"
STATUS_LARGE_OFFSET = "large_offset"
STATUS_UNRELIABLE = "unreliable"
STATUS_INVALID = "invalid"

#: Confidence at/above which an estimated offset is applied by default.
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

#: Analysis sample rate. Alignment only needs a coarse time resolution
#: (sub-millisecond), so 8 kHz keeps the FFT correlation cheap even for
#: very long tracks while remaining accurate far beyond frame/beat tolerance.
DEFAULT_ANALYSIS_FPS = 8000

#: RMS below which a waveform is considered completely silent.
DEFAULT_SILENCE_RMS = 1e-8

#: Minimum number of samples required on each side to correlate.
MIN_CORRELATION_SAMPLES = 8


WaveformLike = Union[np.ndarray, Any]
TrackSpec = Union[
    Any, "AlignmentTrack", "AlignmentSegment", Dict[str, Any], Sequence[Any]
]


@dataclass
class OffsetEstimate:
    """Result of correlating one segment waveform against a reference waveform.

    Attributes
    ----------
    offset
      Signed delay of the segment relative to the reference, in seconds.
      Positive means the segment is late.
    confidence
      Alignment confidence in ``[0, 1]`` (local normalized correlation,
      peak prominence and overlap coverage combined).
    lag_samples
      Integer peak lag at the correlation sample rate.
    analysis_fps
      Sample rate at which the correlation was computed.
    normalized_correlation
      Cosine similarity of the overlapping waveforms at the best lag.
    peak_to_background
      Peak prominence measured as a z-score against the correlation surface.
    overlap_fraction
      Fraction of the segment samples covered by the overlap at the best lag.
    status
      One of the ``STATUS_*`` constants.
    message
      Human readable diagnostic, empty when everything is fine.
    """

    offset: float
    confidence: float
    lag_samples: int
    analysis_fps: int
    normalized_correlation: float = 0.0
    peak_to_background: float = 0.0
    overlap_fraction: float = 1.0
    status: str = STATUS_OK
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serializable representation of the estimate."""
        return {
            "offset": self.offset,
            "confidence": self.confidence,
            "lag_samples": self.lag_samples,
            "analysis_fps": self.analysis_fps,
            "normalized_correlation": self.normalized_correlation,
            "peak_to_background": self.peak_to_background,
            "overlap_fraction": self.overlap_fraction,
            "status": self.status,
            "message": self.message,
        }


@dataclass
class AlignmentSegment:
    """A single piece of a track that gets its own offset estimate.

    Parameters
    ----------
    clip
      Any MoviePy audio clip (or duck-typed object exposing ``duration`` and
      ``get_frame``) holding the segment content.
    segment_id
      Human readable identifier of the segment within its track.
    start
      Planned position of the segment on the shared master timeline, in
      seconds. This is the clock against which the reference is measured.
    end
      Optional end time of the segment on the master timeline. When omitted
      the clip duration is used.
    track_id
      Identifier of the track this segment belongs to (filled automatically
      by :func:`compute_alignment_table` when missing).
    """

    clip: Any
    segment_id: str = ""
    start: float = 0.0
    end: Optional[float] = None
    track_id: Optional[str] = None

    @property
    def duration(self) -> Optional[float]:
        """Duration of the segment in seconds."""
        if self.end is not None:
            return max(0.0, float(self.end) - float(self.start))
        duration = getattr(self.clip, "duration", None)
        return None if duration is None else float(duration)


@dataclass
class AlignmentTrack:
    """A named audio track made of one or more :class:`AlignmentSegment`."""

    track_id: str
    segments: Sequence[AlignmentSegment]


@dataclass
class AlignmentEntry:
    """One row of the alignment table: **track – segment – offset – confidence**.

    The four canonical columns are ``track``, ``segment``, ``offset`` and
    ``confidence``. The remaining fields are diagnostics used to judge why a
    row got its confidence (silence, missing overlap, large offset, ...).
    """

    track: str
    segment: str
    offset: float
    confidence: float
    status: str = STATUS_OK
    lag_samples: int = 0
    analysis_fps: int = DEFAULT_ANALYSIS_FPS
    normalized_correlation: float = 0.0
    peak_to_background: float = 0.0
    overlap_fraction: float = 1.0
    segment_duration: Optional[float] = None
    reference_window_start: float = 0.0
    large_offset: bool = False
    applied_offset: float = 0.0
    applied: bool = False
    message: str = ""
    segment_ref: Optional[AlignmentSegment] = field(
        default=None, repr=False, compare=False
    )

    @property
    def track_id(self) -> str:
        """Alias for the ``track`` column."""
        return self.track

    @property
    def segment_id(self) -> str:
        """Alias for the ``segment`` column."""
        return self.segment

    def as_row(self) -> Tuple[str, str, float, float]:
        """Return the canonical ``(track, segment, offset, confidence)`` row."""
        return (self.track, self.segment, self.offset, self.confidence)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON/CSV friendly dictionary (clip reference excluded)."""
        return {
            "track": self.track,
            "segment": self.segment,
            "offset": self.offset,
            "confidence": self.confidence,
            "status": self.status,
            "lag_samples": self.lag_samples,
            "analysis_fps": self.analysis_fps,
            "normalized_correlation": self.normalized_correlation,
            "peak_to_background": self.peak_to_background,
            "overlap_fraction": self.overlap_fraction,
            "segment_duration": self.segment_duration,
            "reference_window_start": self.reference_window_start,
            "large_offset": self.large_offset,
            "applied_offset": self.applied_offset,
            "applied": self.applied,
            "message": self.message,
        }


@dataclass
class AlignmentTable:
    """The pre-composition **track/segment/offset/confidence** table.

    Iterating the table yields :class:`AlignmentEntry` rows. Use
    :meth:`to_records` for dictionaries, :meth:`to_tuples` for the raw four
    column tuples, :meth:`format` for a readable table and :meth:`to_csv` to
    persist it.
    """

    entries: List[AlignmentEntry]
    reference: str = "reference"
    analysis_fps: int = DEFAULT_ANALYSIS_FPS
    estimation_seconds: float = 0.0
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    reference_segments: List[AlignmentSegment] = field(default_factory=list, repr=False)
    timeline_end: float = 0.0

    #: Canonical column names of the table.
    columns: Tuple[str, ...] = ("track", "segment", "offset", "confidence")

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __getitem__(self, index):
        if isinstance(index, str):
            return self._column(index)
        return self.entries[index]

    def _column(self, name: str) -> List[Any]:
        aliases = {
            "track": "track",
            "track_id": "track",
            "tracks": "track",
            "segment": "segment",
            "segment_id": "segment",
            "segments": "segment",
            "offset": "offset",
            "offsets": "offset",
            "confidence": "confidence",
            "confidences": "confidence",
        }
        field_name = aliases.get(name)
        if field_name is None:
            raise KeyError(
                f"Unknown table column {name!r}; columns are {self.columns}."
            )
        return [getattr(entry, field_name) for entry in self.entries]

    @property
    def tracks(self) -> List[str]:
        """All track identifiers in row order."""
        return [entry.track for entry in self.entries]

    @property
    def segments(self) -> List[str]:
        """All segment identifiers in row order."""
        return [entry.segment for entry in self.entries]

    @property
    def offsets(self) -> List[float]:
        """All estimated offsets in row order (seconds)."""
        return [entry.offset for entry in self.entries]

    @property
    def confidences(self) -> List[float]:
        """All confidence values in row order."""
        return [entry.confidence for entry in self.entries]

    @property
    def rows(self) -> List[AlignmentEntry]:
        """The table rows (same as ``entries``)."""
        return self.entries

    def to_tuples(self) -> List[Tuple[str, str, float, float]]:
        """Return the canonical ``(track, segment, offset, confidence)`` rows."""
        return [entry.as_row() for entry in self.entries]

    def to_records(self) -> List[Dict[str, Any]]:
        """Return all rows as dictionaries with the four canonical columns first."""
        records = []
        for entry in self.entries:
            record = {
                "track": entry.track,
                "segment": entry.segment,
                "offset": entry.offset,
                "confidence": entry.confidence,
            }
            record.update(entry.to_dict())
            records.append(record)
        return records

    def for_track(self, track: str) -> List[AlignmentEntry]:
        """Return all rows belonging to ``track``."""
        return [entry for entry in self.entries if entry.track == track]

    def offset_map(self) -> Dict[Tuple[str, str], float]:
        """Map ``(track, segment)`` to the estimated offset in seconds."""
        return {(entry.track, entry.segment): entry.offset for entry in self.entries}

    def reliable_entries(
        self, min_confidence: Optional[float] = None
    ) -> List[AlignmentEntry]:
        """Return rows whose confidence is at least ``min_confidence``."""
        if min_confidence is None:
            min_confidence = self.confidence_threshold
        return [
            entry
            for entry in self.entries
            if entry.status != STATUS_REFERENCE and entry.confidence >= min_confidence
        ]

    def format(
        self, offset_fmt: str = "{:+.4f}", confidence_fmt: str = "{:.3f}"
    ) -> str:
        """Render the table as an aligned plain-text table."""
        header = ("track", "segment", "offset_s", "confidence", "status")
        body = [
            (
                entry.track,
                entry.segment,
                offset_fmt.format(entry.offset),
                confidence_fmt.format(entry.confidence),
                entry.status,
            )
            for entry in self.entries
        ]
        widths = [len(name) for name in header]
        for row in body:
            for i, value in enumerate(row):
                widths[i] = max(widths[i], len(str(value)))
        separator = "  "
        lines = [
            separator.join(
                name.ljust(widths[i]) for i, name in enumerate(header)
            ).rstrip(),
            separator.join("-" * widths[i] for i in range(len(header))),
        ]
        for row in body:
            lines.append(
                separator.join(
                    str(value).ljust(widths[i]) for i, value in enumerate(row)
                ).rstrip()
            )
        lines.append(
            f"reference={self.reference!r} analysis_fps={self.analysis_fps} "
            f"alignment_time={self.estimation_seconds:.3f}s rows={len(self.entries)}"
        )
        return "\n".join(lines)

    def to_csv(self, filename: str) -> str:
        """Write the full table (including diagnostics) to a CSV file."""
        records = self.to_records()
        if not records:
            fieldnames = list(self.columns)
        else:
            fieldnames = list(records[0].keys())
        with open(filename, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        return filename

    def to_dataframe(self):
        """Return the table as a pandas ``DataFrame`` (requires pandas)."""
        import pandas as pd

        return pd.DataFrame(self.to_records())

    def __str__(self) -> str:
        return self.format()


@dataclass
class AlignmentResult:
    """Outcome of :func:`align_tracks`: the table plus optional compensated mix."""

    table: AlignmentTable
    composite: Any = None
    compensated_segments: List[AlignmentSegment] = field(default_factory=list)
    elapsed: float = 0.0

    def format_table(self) -> str:
        """Convenience shortcut for ``result.table.format()``."""
        return self.table.format()


# ---------------------------------------------------------------------------
# Waveform extraction and resampling
# ---------------------------------------------------------------------------


def _downmix_to_mono(wave: np.ndarray) -> np.ndarray:
    """Return a 1-D mono float64 copy of a waveform array."""
    array = np.asarray(wave, dtype=np.float64)
    if array.ndim == 1:
        return array
    if array.ndim == 2:
        # MoviePy stores frames as (n_samples, n_channels).
        return array.mean(axis=1)
    return array.reshape(array.shape[0], -1).mean(axis=1)


def resample_waveform(
    wave: np.ndarray, src_fps: Optional[float], dst_fps: int
) -> np.ndarray:
    """Resample a mono waveform to ``dst_fps`` with linear interpolation.

    Linear interpolation is fast (C-level ``numpy.interp``) and accurate
    enough for cross-correlation based alignment; the alignment operates on
    envelopes/transients rather than sample-perfect waveform reconstruction.
    """
    mono = _downmix_to_mono(wave)
    if src_fps is None or float(src_fps) <= 0 or int(src_fps) == int(dst_fps):
        return mono.astype(np.float64, copy=False)

    src_rate = float(src_fps)
    n_out = int(round(mono.size * float(dst_fps) / src_rate))
    if n_out <= 1:
        return mono[:0].astype(np.float64)

    src_time = np.arange(mono.size, dtype=np.float64) / src_rate
    dst_time = np.arange(n_out, dtype=np.float64) / float(dst_fps)
    return np.interp(dst_time, src_time, mono).astype(np.float64)


def waveform_from_clip(
    clip: Any,
    target_fps: int,
    chunk_samples: Optional[int] = None,
    *,
    chunk_duration: float = 1.0,
) -> np.ndarray:
    """Extract a mono float64 waveform from a MoviePy-like clip at ``target_fps``.

    The clip is sampled on a uniform time grid (so clips with different native
    sample rates are all converted to the same analysis clock) and read in
    chunks to keep peak memory bounded for very long tracks.
    """
    duration = getattr(clip, "duration", None)
    if duration is None:
        raise ValueError(
            "Cannot extract a waveform from a clip without a known 'duration'; "
            "pass a MoviePy AudioClip/AudioArrayClip/AudioFileClip or a numpy array."
        )

    target_rate = int(target_fps)
    if chunk_samples is None:
        chunk_samples = max(1, int(round(float(chunk_duration) * target_rate)))
    chunk_samples = max(1, int(chunk_samples))

    # Array-backed clips (AudioArrayClip and the internal adapter) already hold
    # the full waveform: downmix and resample the native array directly, which
    # gives better rate conversion than time-grid nearest indexing.
    native_array = getattr(clip, "array", None)
    native_fps = getattr(clip, "fps", None)
    if native_array is not None and native_fps is not None:
        native_mono = _downmix_to_mono(np.asarray(native_array))
        return resample_waveform(native_mono, float(native_fps), target_rate)

    n_samples = max(1, int(np.ceil(float(duration) * target_rate)))
    chunks: List[np.ndarray] = []
    for start_index in range(0, n_samples, chunk_samples):
        indices = np.arange(
            start_index, min(start_index + chunk_samples, n_samples), dtype=np.int64
        )
        times = indices / float(target_rate)
        frame = np.asarray(clip.get_frame(times), dtype=np.float64)
        chunks.append(_downmix_to_mono(frame))

    if not chunks:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(chunks).astype(np.float64, copy=False)


def _coerce_waveform(
    value: WaveformLike, fps: Optional[float], analysis_fps: int
) -> np.ndarray:
    """Coerce a clip or raw array into a mono waveform at ``analysis_fps``."""
    if hasattr(value, "get_frame") and hasattr(value, "duration"):
        return waveform_from_clip(value, analysis_fps)
    wave = _downmix_to_mono(np.asarray(value))
    return resample_waveform(wave, fps, analysis_fps)


# ---------------------------------------------------------------------------
# Cross-correlation core
# ---------------------------------------------------------------------------


def _fft_correlation_surface(
    segment: np.ndarray, reference: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Full linear cross-correlation via FFT with an explicit signed lag axis.

    The correlation surface is defined as
    ``C[d] = sum_t segment[t] * reference[t - d]``. With this convention the
    peak lag ``d`` is the delay of ``segment`` relative to ``reference`` in
    samples (``d > 0`` means the segment is shifted later). The FFT computes
    the full linear correlation via zero-padding; the lag axis is remapped
    from the circular FFT output so negative lags are returned intuitively.
    """
    nx = int(segment.size)
    ny = int(reference.size)
    nfft = 1 << (nx + ny - 2).bit_length()
    spectrum_segment = np.fft.rfft(segment, nfft)
    spectrum_reference = np.fft.rfft(reference, nfft)
    correlation_full = np.fft.irfft(
        spectrum_segment * np.conj(spectrum_reference), nfft
    )

    # Lags span -(ny - 1) ... nx - 1.
    lags = np.arange(-(ny - 1), nx, dtype=np.int64)
    correlation = np.empty(lags.size, dtype=np.float64)
    negative = lags < 0
    correlation[~negative] = correlation_full[lags[~negative].astype(np.intp)]
    correlation[negative] = correlation_full[nfft + lags[negative].astype(np.intp)]
    return lags, correlation


def _parabolic_refinement(
    correlation: np.ndarray, peak_index: int, peak_lag: int
) -> float:
    """Refine ``peak_lag`` with parabolic interpolation around ``peak_index``."""
    if peak_index <= 0 or peak_index >= correlation.size - 1:
        return float(peak_lag)
    left = float(correlation[peak_index - 1])
    center = float(correlation[peak_index])
    right = float(correlation[peak_index + 1])
    denominator = left - 2.0 * center + right
    if abs(denominator) <= 1e-12:
        return float(peak_lag)
    delta = 0.5 * (left - right) / denominator
    return float(peak_lag + np.clip(delta, -1.0, 1.0))


def _overlap_normalized_correlation(
    segment: np.ndarray, reference: np.ndarray, delay: int
) -> Tuple[float, float]:
    """Cosine similarity and segment coverage at a given integer lag."""
    nx = int(segment.size)
    ny = int(reference.size)
    overlap_start_x = max(0, delay)
    overlap_end_x = min(nx, ny + delay)
    if overlap_end_x <= overlap_start_x:
        return 0.0, 0.0
    segment_overlap = segment[overlap_start_x:overlap_end_x]
    reference_overlap = reference[overlap_start_x - delay : overlap_end_x - delay]
    energy_segment = float(np.dot(segment_overlap, segment_overlap))
    energy_reference = float(np.dot(reference_overlap, reference_overlap))
    normalized = float(
        np.dot(segment_overlap, reference_overlap)
        / (np.sqrt(energy_segment * energy_reference) + 1e-12)
    )
    coverage = float((overlap_end_x - overlap_start_x) / nx)
    return normalized, coverage


def _peak_prominence(
    correlation: np.ndarray, peak_index: int, analysis_fps: int
) -> float:
    """Peak z-score against the correlation surface outside a peak neighborhood."""
    radius = max(2, int(round(analysis_fps / 500.0)))
    background_mask = np.ones(correlation.size, dtype=bool)
    background_mask[
        max(0, peak_index - radius) : min(correlation.size, peak_index + radius + 1)
    ] = False
    background = correlation[background_mask]
    if background.size > 10:
        background_mean = float(background.mean())
        background_std = float(background.std())
    else:
        background_mean = 0.0
        background_std = 1.0
    return float(
        (float(correlation[peak_index]) - background_mean) / (background_std + 1e-12)
    )


def _correlate_fft(
    segment: np.ndarray,
    reference: np.ndarray,
    analysis_fps: int,
    max_lag: Optional[int] = None,
    parabolic: bool = True,
) -> Dict[str, Any]:
    """Single-stage FFT correlation with the full diagnostic surface."""
    lags, correlation = _fft_correlation_surface(segment, reference)

    if max_lag is not None and max_lag >= 0:
        selected = np.abs(lags) <= int(max_lag)
        lags = lags[selected]
        correlation = correlation[selected]

    peak_index = int(np.argmax(correlation))
    peak_lag = int(lags[peak_index])
    refined_lag = (
        _parabolic_refinement(correlation, peak_index, peak_lag)
        if parabolic
        else float(peak_lag)
    )
    normalized_correlation, overlap_fraction = _overlap_normalized_correlation(
        segment, reference, peak_lag
    )
    peak_to_background = _peak_prominence(correlation, peak_index, analysis_fps)

    return {
        "lag_samples": peak_lag,
        "refined_lag_samples": refined_lag,
        "peak_value": float(correlation[peak_index]),
        "normalized_correlation": normalized_correlation,
        "overlap_fraction": overlap_fraction,
        "peak_to_background": peak_to_background,
    }


def _correlate_coarse_to_fine(
    segment: np.ndarray,
    reference: np.ndarray,
    analysis_fps: int,
    max_lag: Optional[int] = None,
    parabolic: bool = True,
) -> Dict[str, Any]:
    """Fast global scan at a low rate plus a small direct fine-rate search.

    Long tracks (10 minutes at 8 kHz are ~4.8M samples each) would need an
    FFT of ~16M points at the fine rate. Instead the full correlation is found
    on a ~1 kHz decimated copy (FFT of a few million points at most), and the
    peak is refined by direct dot products over a tiny lag window at the full
    analysis rate. Accuracy stays well below one millisecond while the whole
    alignment stays comfortably under the performance budget.
    """
    nx = int(segment.size)
    ny = int(reference.size)
    coarse_fps = int(max(250, min(1000, analysis_fps)))

    coarse_segment = resample_waveform(segment, analysis_fps, coarse_fps)
    coarse_reference = resample_waveform(reference, analysis_fps, coarse_fps)
    coarse_max_lag = (
        None
        if max_lag is None
        else max(0, int(round(int(max_lag) * coarse_fps / analysis_fps)))
    )
    coarse = _correlate_fft(
        coarse_segment,
        coarse_reference,
        coarse_fps,
        max_lag=coarse_max_lag,
        parabolic=parabolic,
    )

    rate_ratio = float(analysis_fps) / float(coarse_fps)
    center_fine = int(round(coarse["refined_lag_samples"] * rate_ratio))
    half_width = max(16, int(np.ceil(rate_ratio)) * 6)

    lower_lag = -(ny - 1)
    upper_lag = nx - 1
    if max_lag is not None:
        lower_lag = max(lower_lag, -int(max_lag))
        upper_lag = min(upper_lag, int(max_lag))
    lower_lag = max(lower_lag, center_fine - half_width)
    upper_lag = min(upper_lag, center_fine + half_width)

    fine_lags = np.arange(lower_lag, upper_lag + 1, dtype=np.int64)
    fine_correlation = np.empty(fine_lags.size, dtype=np.float64)
    for index, delay in enumerate(fine_lags):
        overlap_start_x = max(0, int(delay))
        overlap_end_x = min(nx, ny + int(delay))
        if overlap_end_x <= overlap_start_x:
            fine_correlation[index] = 0.0
        else:
            fine_correlation[index] = np.dot(
                segment[overlap_start_x:overlap_end_x],
                reference[overlap_start_x - int(delay) : overlap_end_x - int(delay)],
            )

    peak_index = int(np.argmax(fine_correlation))
    peak_lag = int(fine_lags[peak_index])
    refined_lag = (
        _parabolic_refinement(fine_correlation, peak_index, peak_lag)
        if parabolic
        else float(peak_lag)
    )
    normalized_correlation, overlap_fraction = _overlap_normalized_correlation(
        segment, reference, peak_lag
    )

    return {
        "lag_samples": peak_lag,
        "refined_lag_samples": refined_lag,
        "peak_value": float(fine_correlation[peak_index]),
        "normalized_correlation": normalized_correlation,
        "overlap_fraction": overlap_fraction,
        "peak_to_background": coarse["peak_to_background"],
    }


def _correlate_delay(
    segment: np.ndarray,
    reference: np.ndarray,
    analysis_fps: int,
    max_lag: Optional[int] = None,
    parabolic: bool = True,
) -> Dict[str, Any]:
    """Cross-correlate two mono waveforms with an explicit signed lag axis.

    See :func:`_fft_correlation_surface` for the lag convention. Short inputs
    use a single full-rate FFT; long inputs use the coarse-to-fine path to
    keep the 10-minute dual-track budget.
    """
    nx = int(segment.size)
    ny = int(reference.size)
    if nx < 2 or ny < 2:
        raise ValueError("Cross-correlation needs at least 2 samples per waveform.")

    nfft = 1 << (nx + ny - 2).bit_length()
    if nfft <= 1 << 22:
        return _correlate_fft(segment, reference, analysis_fps, max_lag, parabolic)
    return _correlate_coarse_to_fine(
        segment, reference, analysis_fps, max_lag, parabolic
    )


def _confidence_from_correlation(
    normalized_correlation: float,
    peak_to_background: float,
    overlap_fraction: float,
) -> float:
    """Map correlation diagnostics to a deterministic ``[0, 1]`` confidence."""
    match = float(np.clip(normalized_correlation, 0.0, 1.0))
    sharpness = float(np.clip((peak_to_background - 2.0) / 10.0, 0.0, 1.0))
    coverage = float(np.clip(overlap_fraction, 0.0, 1.0))
    # Waveform agreement dominates; sharpness and coverage are mild gates so
    # that periodic-but-correct signals still receive a usable confidence.
    confidence = match * (0.75 + 0.25 * sharpness) * (0.6 + 0.4 * coverage)
    return float(np.clip(confidence, 0.0, 1.0))


def estimate_offset(
    reference: WaveformLike,
    segment: WaveformLike,
    reference_fps: Optional[float] = None,
    segment_fps: Optional[float] = None,
    *,
    analysis_fps: int = DEFAULT_ANALYSIS_FPS,
    max_offset: Optional[float] = None,
    silence_rms: float = DEFAULT_SILENCE_RMS,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    parabolic: bool = True,
) -> OffsetEstimate:
    """Estimate the signed offset of ``segment`` against ``reference``.

    The estimation uses FFT waveform cross-correlation at a common analysis
    sample rate, so inputs with different native sample rates (or MoviePy
    clips with different ``fps``) are handled transparently.

    Parameters
    ----------
    reference
      Reference waveform: a numpy array (mono or ``(n, channels)``) or a
      MoviePy-like audio clip. This is the sync master (e.g. the picture's
      audio).
    segment
      Segment waveform / clip whose offset should be estimated.
    reference_fps, segment_fps
      Native sample rates of raw array inputs. Ignored when a clip is passed
      (clips are sampled directly at ``analysis_fps``). If omitted for arrays,
      the arrays are assumed to already be at ``analysis_fps``.
    analysis_fps
      Common correlation sample rate. Lower values are faster and still give
      sub-millisecond offset resolution.
    max_offset
      Optional maximum |offset| to search, in seconds. ``None`` searches the
      full correlation range (recommended when an offset may exceed the
      segment length).
    silence_rms
      RMS threshold below which a side is treated as a completely silent
      track (confidence 0, offset 0).
    confidence_threshold
      Confidence below which the returned status is ``low_confidence``.
    parabolic
      Whether to apply parabolic sub-sample peak refinement.

    Returns
    -------
    OffsetEstimate
      The estimated offset (positive = segment late), confidence and
      diagnostics.
    """
    rate = int(analysis_fps)
    reference_wave = _coerce_waveform(reference, reference_fps, rate)
    segment_wave = _coerce_waveform(segment, segment_fps, rate)

    if (
        reference_wave.size < MIN_CORRELATION_SAMPLES
        or segment_wave.size < MIN_CORRELATION_SAMPLES
    ):
        return OffsetEstimate(
            offset=0.0,
            confidence=0.0,
            lag_samples=0,
            analysis_fps=rate,
            overlap_fraction=0.0,
            status=STATUS_INVALID,
            message="Waveform too short for cross-correlation.",
        )

    reference_rms = float(np.sqrt(np.mean(reference_wave * reference_wave)))
    segment_rms = float(np.sqrt(np.mean(segment_wave * segment_wave)))
    if reference_rms <= silence_rms or segment_rms <= silence_rms:
        silent_side = "reference" if reference_rms <= silence_rms else "segment"
        return OffsetEstimate(
            offset=0.0,
            confidence=0.0,
            lag_samples=0,
            analysis_fps=rate,
            normalized_correlation=0.0,
            overlap_fraction=0.0,
            status=STATUS_SILENT,
            message=f"{silent_side} waveform is silent (rms below {silence_rms:g}).",
        )

    max_lag = None if max_offset is None else int(round(float(max_offset) * rate))
    result = _correlate_delay(
        segment_wave,
        reference_wave,
        analysis_fps=rate,
        max_lag=max_lag,
        parabolic=parabolic,
    )

    offset = result["refined_lag_samples"] / float(rate)
    confidence = _confidence_from_correlation(
        result["normalized_correlation"],
        result["peak_to_background"],
        result["overlap_fraction"],
    )

    if result["overlap_fraction"] <= 0.0 or result["normalized_correlation"] <= 0.0:
        return OffsetEstimate(
            offset=0.0,
            confidence=0.0,
            lag_samples=result["lag_samples"],
            analysis_fps=rate,
            normalized_correlation=result["normalized_correlation"],
            peak_to_background=result["peak_to_background"],
            overlap_fraction=result["overlap_fraction"],
            status=STATUS_UNRELIABLE,
            message="No overlapping support at the correlation peak.",
        )

    status = STATUS_OK if confidence >= confidence_threshold else STATUS_LOW_CONFIDENCE
    return OffsetEstimate(
        offset=float(offset),
        confidence=confidence,
        lag_samples=result["lag_samples"],
        analysis_fps=rate,
        normalized_correlation=result["normalized_correlation"],
        peak_to_background=result["peak_to_background"],
        overlap_fraction=result["overlap_fraction"],
        status=status,
    )


def estimate_clip_offset(
    reference_clip: Any,
    segment_clip: Any,
    *,
    analysis_fps: int = DEFAULT_ANALYSIS_FPS,
    max_offset: Optional[float] = None,
    **kwargs: Any,
) -> OffsetEstimate:
    """Clip-friendly wrapper around :func:`estimate_offset`."""
    return estimate_offset(
        reference_clip,
        segment_clip,
        analysis_fps=analysis_fps,
        max_offset=max_offset,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Track / segment normalization and table construction
# ---------------------------------------------------------------------------


def _is_clip_like(value: Any) -> bool:
    return hasattr(value, "get_frame") and hasattr(value, "duration")


def _wrap_array_clip(array: np.ndarray, fps: float) -> Any:
    """Wrap a raw waveform array in a real MoviePy clip when available.

    Falls back to the lightweight :class:`_ArrayWaveformClip` adapter when the
    MoviePy package is not importable (e.g. standalone algorithm usage).
    """
    try:
        from moviepy.audio.AudioClip import AudioArrayClip

        return AudioArrayClip(np.asarray(array), fps=int(fps))
    except ImportError:
        return _ArrayWaveformClip(array, fps=int(fps))


def _segment_from_spec(spec: Any, track_id: str, index: int) -> AlignmentSegment:
    """Normalize one segment specification into an :class:`AlignmentSegment`."""
    if isinstance(spec, AlignmentSegment):
        segment = spec
        if not segment.segment_id:
            segment.segment_id = f"segment_{index}"
        if segment.track_id is None:
            segment.track_id = track_id
        return segment

    if _is_clip_like(spec):
        start = float(getattr(spec, "start", 0.0) or 0.0)
        return AlignmentSegment(
            clip=spec,
            segment_id=f"segment_{index}",
            start=start,
            track_id=track_id,
        )

    if isinstance(spec, np.ndarray):
        # Raw arrays are assumed to already live at the analysis rate.
        adapter = _wrap_array_clip(spec, DEFAULT_ANALYSIS_FPS)
        return AlignmentSegment(
            clip=adapter, segment_id=f"segment_{index}", start=0.0, track_id=track_id
        )

    if isinstance(spec, dict):
        clip = spec.get("clip", spec.get("audio", spec.get("waveform")))
        segment_id = str(
            spec.get("segment_id", spec.get("id", spec.get("name", f"segment_{index}")))
        )
        start = float(spec.get("start", 0.0) or 0.0)
        end = spec.get("end", None)
        if clip is None and "array" in spec:
            clip = _wrap_array_clip(
                spec["array"], float(spec.get("fps", DEFAULT_ANALYSIS_FPS))
            )
        if clip is None:
            raise ValueError(
                f"Segment dict for track {track_id!r} must contain a clip/array."
            )
        return AlignmentSegment(
            clip=clip, segment_id=segment_id, start=start, end=end, track_id=track_id
        )

    raise TypeError(
        f"Unsupported segment specification of type {type(spec).__name__}: "
        "expected an AudioClip, AlignmentSegment, numpy array or dict."
    )


class _ArrayWaveformClip:
    """Minimal clip-like adapter for raw numpy waveforms (analysis/test use)."""

    def __init__(self, array: np.ndarray, fps: int = DEFAULT_ANALYSIS_FPS):
        self.array = np.asarray(array)
        self.fps = int(fps)
        self.duration = float(self.array.shape[0]) / self.fps
        self.start = 0.0
        self.end = self.duration
        self.nchannels = 1 if self.array.ndim == 1 else self.array.shape[1]

    def get_frame(self, t):
        """Return samples at time(s) ``t`` using nearest-index lookup."""
        if isinstance(t, np.ndarray):
            indices = np.round(self.fps * t).astype(np.int64)
            valid = (indices >= 0) & (indices < self.array.shape[0])
            if self.array.ndim == 1:
                result = np.zeros(t.shape, dtype=np.float64)
                result[valid] = self.array[indices[valid]]
                return result
            result = np.zeros((t.shape[0], self.array.shape[1]), dtype=np.float64)
            result[valid] = self.array[indices[valid]]
            return result
        index = int(self.fps * float(t))
        if 0 <= index < self.array.shape[0]:
            return self.array[index]
        return np.zeros_like(self.array[0]) if self.array.ndim == 2 else 0.0


def normalize_tracks(tracks: TrackSpec) -> List[AlignmentTrack]:
    """Normalize the flexible ``tracks`` argument into a list of tracks.

    Accepted forms:

    - a single :class:`AlignmentTrack` / :class:`AlignmentSegment` / clip;
    - a sequence of track specs, each being an :class:`AlignmentTrack`, an
      :class:`AlignmentSegment`, a MoviePy clip, a dict
      (``{"track_id": ..., "segments": [...]}`` or ``{"clip": ...}``) or a
      ``(track_id, segments)`` tuple.
    """
    if isinstance(tracks, AlignmentTrack):
        normalized = [tracks]
    elif (
        isinstance(tracks, AlignmentSegment)
        or _is_clip_like(tracks)
        or isinstance(tracks, np.ndarray)
    ):
        normalized = [AlignmentTrack(track_id="track_0", segments=[tracks])]
    elif isinstance(tracks, dict) and (
        "segments" in tracks or "clip" in tracks or "array" in tracks
    ):
        normalized = [tracks]
    else:
        try:
            normalized = list(tracks)
        except TypeError as exc:
            raise TypeError(
                "'tracks' must be a track spec or an iterable of track specs."
            ) from exc

    result: List[AlignmentTrack] = []
    for track_index, spec in enumerate(normalized):
        default_id = f"track_{track_index}"

        if isinstance(spec, AlignmentTrack):
            track = spec
            if not track.track_id:
                track.track_id = default_id
            segments = [
                _segment_from_spec(segment, track.track_id, seg_index)
                for seg_index, segment in enumerate(track.segments)
            ]
            result.append(AlignmentTrack(track_id=track.track_id, segments=segments))
            continue

        if (
            isinstance(spec, AlignmentSegment)
            or _is_clip_like(spec)
            or isinstance(spec, np.ndarray)
        ):
            segments = [_segment_from_spec(spec, default_id, 0)]
            result.append(AlignmentTrack(track_id=default_id, segments=segments))
            continue

        if isinstance(spec, dict):
            track_id = str(
                spec.get("track_id", spec.get("id", spec.get("name", default_id)))
            )
            if "segments" in spec:
                raw_segments = spec["segments"]
            elif "clips" in spec:
                raw_segments = spec["clips"]
            else:
                raw_segments = [spec]
            segments = [
                _segment_from_spec(segment, track_id, seg_index)
                for seg_index, segment in enumerate(raw_segments)
            ]
            result.append(AlignmentTrack(track_id=track_id, segments=segments))
            continue

        if (
            isinstance(spec, (tuple, list))
            and len(spec) == 2
            and isinstance(spec[0], str)
        ):
            track_id, raw_segments = spec
            if not isinstance(raw_segments, (list, tuple)):
                raw_segments = [raw_segments]
            segments = [
                _segment_from_spec(segment, track_id, seg_index)
                for seg_index, segment in enumerate(raw_segments)
            ]
            result.append(AlignmentTrack(track_id=track_id, segments=segments))
            continue

        raise TypeError(
            f"Unsupported track specification of type {type(spec).__name__}: {spec!r}"
        )

    for track_index, track in enumerate(result):
        if not track.track_id:
            track.track_id = f"track_{track_index}"
        for seg_index, segment in enumerate(track.segments):
            if not segment.segment_id:
                segment.segment_id = f"segment_{seg_index}"
            segment.track_id = track.track_id

    return result


def _build_track_reference_wave(
    track: AlignmentTrack, analysis_fps: int
) -> Tuple[np.ndarray, float, List[AlignmentSegment]]:
    """Place a track's segments on a master timeline buffer (analysis only)."""
    rate = int(analysis_fps)
    laid_out: List[Tuple[AlignmentSegment, np.ndarray, int]] = []
    horizon = 0.0
    for segment in track.segments:
        wave = waveform_from_clip(segment.clip, rate)
        start_index = max(0, int(round(float(segment.start) * rate)))
        duration = segment.duration
        if duration is None:
            duration = wave.size / rate
        horizon = max(horizon, float(segment.start) + float(duration))
        laid_out.append((segment, wave, start_index))

    buffer_length = max(1, int(np.ceil(horizon * rate)) + 1)
    master = np.zeros(buffer_length, dtype=np.float64)
    for segment, wave, start_index in laid_out:
        end_index = min(buffer_length, start_index + wave.size)
        if end_index > start_index:
            master[start_index:end_index] += wave[: end_index - start_index]
    return master, 0.0, list(track.segments)


def _resolve_reference(
    reference: Any, tracks: List[AlignmentTrack], analysis_fps: int
) -> Tuple[np.ndarray, float, str, List[AlignmentSegment]]:
    """Return ``(reference_wave, wave_origin_seconds, reference_label, segments)``."""
    if reference is None:
        reference_track = tracks[0]
        wave, origin, segments = _build_track_reference_wave(
            reference_track, analysis_fps
        )
        return wave, origin, reference_track.track_id, segments

    if isinstance(reference, int):
        reference_track = tracks[reference]
        wave, origin, segments = _build_track_reference_wave(
            reference_track, analysis_fps
        )
        return wave, origin, reference_track.track_id, segments

    if isinstance(reference, AlignmentTrack):
        wave, origin, segments = _build_track_reference_wave(reference, analysis_fps)
        return wave, origin, reference.track_id or "reference", segments

    if isinstance(reference, AlignmentSegment):
        wave = waveform_from_clip(reference.clip, analysis_fps)
        label = reference.track_id or reference.segment_id or "reference"
        return wave, float(reference.start), label, [reference]

    if _is_clip_like(reference):
        wave = waveform_from_clip(reference, analysis_fps)
        origin = float(getattr(reference, "start", 0.0) or 0.0)
        label = str(getattr(reference, "name", None) or "reference")
        segment = AlignmentSegment(
            clip=reference, segment_id="reference", start=origin, track_id=label
        )
        return wave, origin, label, [segment]

    wave = _downmix_to_mono(np.asarray(reference))
    return wave, 0.0, "reference", []


def compute_alignment_table(
    tracks: TrackSpec,
    reference: Any = None,
    *,
    analysis_fps: int = DEFAULT_ANALYSIS_FPS,
    max_offset: Optional[float] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    silence_rms: float = DEFAULT_SILENCE_RMS,
    logger: Any = None,
) -> AlignmentTable:
    """Compute the **track/segment/offset/confidence** table before composition.

    This is the central, composition-independent step of the feature: every
    segment of every track is waveform-correlated against the reference
    timeline and receives a signed offset and a confidence. No
    ``CompositeAudioClip`` is built here.

    Parameters
    ----------
    tracks
      One or more tracks. Each track may be an :class:`AlignmentTrack`, an
      :class:`AlignmentSegment`, a MoviePy ``AudioClip``, a dict spec or a
      ``(track_id, segments)`` tuple. A track can contain several segments
      (``AlignmentTrack(track_id, [AlignmentSegment(clip, ...), ...])``),
      each estimated independently.
    reference
      Sync master: an ``AudioClip`` (e.g. ``video.audio``), an
      :class:`AlignmentTrack`/:class:`AlignmentSegment`, a raw waveform, or
      an integer index selecting one of ``tracks``. When ``None`` the first
      track is used as the reference and its rows are marked ``reference``
      with offset 0 and confidence 1.
    analysis_fps
      Common analysis sample rate (default 8000 Hz).
    max_offset
      Optional search radius in seconds around each segment's nominal
      position. ``None`` (default) searches the whole reference, which is the
      robust choice when an offset can exceed the segment length.
    confidence_threshold
      Rows scoring below this confidence are flagged ``low_confidence`` and
      are not compensated by default.
    silence_rms
      Silence detection threshold passed to the estimator.
    logger
      Unused; accepted for API symmetry with MoviePy functions.

    Returns
    -------
    AlignmentTable
      The computed table (also timed in ``estimation_seconds``).
    """
    started = time.perf_counter()
    rate = int(analysis_fps)
    normalized_tracks = normalize_tracks(tracks)
    if not normalized_tracks:
        raise ValueError("At least one track is required for alignment.")

    reference_wave, reference_origin, reference_label, reference_segments = (
        _resolve_reference(reference, normalized_tracks, rate)
    )
    if reference_wave.size == 0:
        raise ValueError("The reference waveform is empty; cannot align tracks.")
    reference_timeline_end = float(reference_origin) + float(
        reference_wave.size
    ) / float(rate)

    # When the reference is one of the supplied tracks (default: the first
    # track, or an explicit integer index), its segments are the timeline
    # anchor: emit reference rows and exclude that track from candidate
    # estimation so it is neither re-aligned nor double-composed.
    if reference is None:
        reference_track_index = 0
        reference_track_id = normalized_tracks[0].track_id
    elif isinstance(reference, int):
        reference_track_index = reference
        reference_track_id = normalized_tracks[reference].track_id
    else:
        reference_track_index = None
        reference_track_id = reference_label

    entries: List[AlignmentEntry] = []

    if reference_track_index is not None:
        reference_track = normalized_tracks[reference_track_index]
        for segment in reference_track.segments:
            entries.append(
                AlignmentEntry(
                    track=reference_track.track_id,
                    segment=segment.segment_id,
                    offset=0.0,
                    confidence=1.0,
                    status=STATUS_REFERENCE,
                    analysis_fps=rate,
                    overlap_fraction=1.0,
                    segment_duration=segment.duration,
                    message="Reference timeline anchor.",
                    segment_ref=segment,
                )
            )
        candidate_tracks = [
            track
            for index, track in enumerate(normalized_tracks)
            if index != reference_track_index
        ]
    else:
        for segment in reference_segments:
            entries.append(
                AlignmentEntry(
                    track=segment.track_id or reference_label,
                    segment=segment.segment_id or "reference",
                    offset=0.0,
                    confidence=1.0,
                    status=STATUS_REFERENCE,
                    analysis_fps=rate,
                    overlap_fraction=1.0,
                    segment_duration=segment.duration,
                    message="Reference timeline anchor.",
                    segment_ref=segment,
                )
            )
        candidate_tracks = normalized_tracks

    for track in candidate_tracks:
        for segment in track.segments:
            entry = _align_one_segment(
                track=track,
                segment=segment,
                reference_wave=reference_wave,
                reference_origin=reference_origin,
                analysis_fps=rate,
                max_offset=max_offset,
                confidence_threshold=confidence_threshold,
                silence_rms=silence_rms,
            )
            entries.append(entry)

    elapsed = time.perf_counter() - started
    return AlignmentTable(
        entries=entries,
        reference=reference_track_id,
        analysis_fps=rate,
        estimation_seconds=elapsed,
        confidence_threshold=float(confidence_threshold),
        reference_segments=reference_segments,
        timeline_end=reference_timeline_end,
    )


def _align_one_segment(
    *,
    track: AlignmentTrack,
    segment: AlignmentSegment,
    reference_wave: np.ndarray,
    reference_origin: float,
    analysis_fps: int,
    max_offset: Optional[float],
    confidence_threshold: float,
    silence_rms: float,
) -> AlignmentEntry:
    rate = int(analysis_fps)
    segment_wave = waveform_from_clip(segment.clip, rate)
    segment_duration = segment.duration
    if segment_duration is None:
        segment_duration = segment_wave.size / rate

    window_start = reference_origin
    if max_offset is None:
        window_wave = reference_wave
        window_origin = reference_origin
    else:
        radius = float(max_offset)
        nominal_end = float(segment.start) + float(segment_duration)
        window_low = float(segment.start) - radius
        window_high = nominal_end + radius
        low_index = int(np.floor((window_low - reference_origin) * rate))
        high_index = int(np.ceil((window_high - reference_origin) * rate))
        low_index = max(0, low_index)
        high_index = min(reference_wave.size, high_index)
        if high_index <= low_index:
            return AlignmentEntry(
                track=track.track_id,
                segment=segment.segment_id,
                offset=0.0,
                confidence=0.0,
                status=STATUS_INVALID,
                analysis_fps=rate,
                segment_duration=segment_duration,
                reference_window_start=window_start,
                message="Search window does not intersect the reference timeline.",
                segment_ref=segment,
            )
        window_wave = reference_wave[low_index:high_index]
        window_origin = reference_origin + low_index / rate
        window_start = window_origin

    estimate = estimate_offset(
        window_wave,
        segment_wave,
        analysis_fps=rate,
        silence_rms=silence_rms,
        confidence_threshold=confidence_threshold,
    )

    # Convert the lag measured against the (possibly shifted) reference window
    # into a correction on the shared master timeline.
    master_offset = (float(segment.start) - window_origin) + estimate.offset
    large_offset = abs(master_offset) + 0.5 / rate >= float(segment_duration)

    status = estimate.status
    message = estimate.message
    if status == STATUS_OK and large_offset:
        status = STATUS_LARGE_OFFSET
        message = (
            f"Offset {master_offset:+.4f}s is at least the segment duration "
            f"({segment_duration:.4f}s); estimate relies on cross-context match."
        )
    elif status == STATUS_OK and estimate.confidence < confidence_threshold:
        status = STATUS_LOW_CONFIDENCE

    return AlignmentEntry(
        track=track.track_id,
        segment=segment.segment_id,
        offset=float(master_offset),
        confidence=float(estimate.confidence),
        status=status,
        lag_samples=estimate.lag_samples,
        analysis_fps=rate,
        normalized_correlation=estimate.normalized_correlation,
        peak_to_background=estimate.peak_to_background,
        overlap_fraction=estimate.overlap_fraction,
        segment_duration=segment_duration,
        reference_window_start=window_start,
        large_offset=bool(large_offset),
        message=message,
        segment_ref=segment,
    )


# ---------------------------------------------------------------------------
# Compensation and composition
# ---------------------------------------------------------------------------


def apply_alignment(
    table: AlignmentTable,
    min_confidence: Optional[float] = None,
) -> List[AlignmentSegment]:
    """Apply the table offsets and return compensated segment specs.

    Rows with confidence at/above ``min_confidence`` (default: the table's
    threshold) are compensated by moving the segment start from
    ``segment.start`` to ``segment.start - entry.offset`` (positive offset =
    late -> move earlier). Silent, invalid and no-overlap rows are never
    shifted. The table entries are updated in place with ``applied`` /
    ``applied_offset`` for traceability. This function does not build any
    MoviePy composite.
    """
    if min_confidence is None:
        min_confidence = table.confidence_threshold

    compensated: List[AlignmentSegment] = []
    for entry in table.entries:
        segment = entry.segment_ref
        if segment is None or entry.status == STATUS_REFERENCE:
            continue

        actionable = entry.confidence >= float(min_confidence) and entry.status not in (
            STATUS_SILENT,
            STATUS_INVALID,
            STATUS_UNRELIABLE,
        )
        if actionable and entry.offset != 0.0:
            entry.applied = True
            entry.applied_offset = entry.offset
            compensated.append(
                replace(segment, start=float(segment.start) - entry.offset)
            )
        else:
            entry.applied = False
            entry.applied_offset = 0.0
            compensated.append(segment)

    return compensated


def build_aligned_composite(
    table: AlignmentTable,
    *,
    include_reference: bool = False,
    min_confidence: Optional[float] = None,
) -> Any:
    """Build the final ``CompositeAudioClip`` from a computed alignment table.

    The table must already have been computed by :func:`compute_alignment_table`
    (this is the "table first, composition after" guarantee). Compensation is
    applied through clip ``start`` attributes; negative starts are supported by
    ``CompositeAudioClip`` and the portion before t=0 is naturally outside the
    exported timeline.
    """
    from moviepy.audio.AudioClip import CompositeAudioClip

    compensated_segments = apply_alignment(table, min_confidence=min_confidence)
    placed_clips = [
        segment.clip.with_start(float(segment.start))
        for segment in compensated_segments
    ]

    if include_reference:
        for segment in table.reference_segments:
            placed_clips.append(segment.clip.with_start(float(segment.start)))

    if not placed_clips:
        raise ValueError("Alignment table contains no segments to compose.")

    composite = CompositeAudioClip(placed_clips)

    # Keep the timeline span explicit (compensated negative starts can shrink
    # the automatically inferred end). The reference timeline is used as a
    # lower bound so attaching the mix to a full picture does not lose its
    # tail merely because a late segment was moved to a negative start.
    ends = [clip.end for clip in placed_clips if getattr(clip, "end", None) is not None]
    placed_horizon = max(0.0, max(ends) if ends else 0.0)
    horizon = max(float(table.timeline_end or 0.0), placed_horizon)
    if horizon > composite.duration or composite.duration is None:
        composite = composite.with_duration(horizon)
    return composite


def align_tracks(
    tracks: TrackSpec,
    reference: Any = None,
    *,
    analysis_fps: int = DEFAULT_ANALYSIS_FPS,
    max_offset: Optional[float] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    silence_rms: float = DEFAULT_SILENCE_RMS,
    compose: bool = True,
    include_reference: Optional[bool] = None,
    logger: Any = None,
) -> AlignmentResult:
    """Compute the alignment table and optionally build the compensated mix.

    This is the one-call entry point for the feature. The
    :class:`AlignmentTable` is always computed first and exposed on
    ``result.table`` (and via ``result.format_table()``); only afterwards is
    the compensated :class:`~moviepy.audio.AudioClip.CompositeAudioClip` built
    when ``compose=True``.

    ``include_reference`` defaults to ``True`` when the reference is one of
    the supplied tracks (``reference=None`` or an integer index), so the
    returned mix contains every track including the anchor; it defaults to
    ``False`` for an external reference such as ``video.audio`` (the guide
    track is typically kept with the video and not added to the audio mix).

    See :func:`compute_alignment_table` for the full parameter semantics and
    the module docstring for the sign convention and examples.
    """
    started = time.perf_counter()
    if include_reference is None:
        include_reference = reference is None or isinstance(reference, int)
    table = compute_alignment_table(
        tracks,
        reference=reference,
        analysis_fps=analysis_fps,
        max_offset=max_offset,
        confidence_threshold=confidence_threshold,
        silence_rms=silence_rms,
        logger=logger,
    )
    compensated_segments = apply_alignment(table)
    composite = None
    if compose:
        composite = build_aligned_composite(
            table,
            include_reference=include_reference,
            min_confidence=confidence_threshold,
        )
    return AlignmentResult(
        table=table,
        composite=composite,
        compensated_segments=compensated_segments,
        elapsed=time.perf_counter() - started,
    )


# Descriptive alias matching the feature wording ("multi-track alignment").
align_multitrack = align_tracks
align_audio_tracks = align_tracks
build_alignment_table = compute_alignment_table
estimate_alignment = estimate_offset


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
    "build_alignment_table",
    "estimate_alignment",
    "apply_alignment",
    "build_aligned_composite",
    "compute_alignment_table",
    "estimate_offset",
    "estimate_clip_offset",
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


def format_alignment_table(table: AlignmentTable) -> str:
    """Functional shortcut for :meth:`AlignmentTable.format`."""
    return table.format()
