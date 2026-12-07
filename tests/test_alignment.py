"""Tests for multi-track audio alignment (cross-correlation offsets,
per-segment compensation and the track/segment/offset/confidence table).

These tests only use in-memory ``AudioArrayClip`` objects and rendered arrays,
so they do not require an ffmpeg binary.
"""

import time

import numpy as np

import pytest

from moviepy import (
    AlignmentSegment,
    AlignmentTable,
    AlignmentTrack,
    AudioArrayClip,
    AudioClip,
    CompositeAudioClip,
    align_tracks,
    build_aligned_composite,
    compute_alignment_table,
    estimate_offset,
)
from moviepy.audio.tools.alignment import (
    STATUS_LARGE_OFFSET,
    STATUS_REFERENCE,
    STATUS_SILENT,
    waveform_from_clip,
)


ANALYSIS_FPS = 8000


def program_wave(duration, rate=ANALYSIS_FPS, seed=1, burst_every=0.37):
    """Synthetic but correlation-friendly program: noise floor, sparse
    transients (speech-like bursts) and a low tonal component.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration * rate))
    t = np.arange(n_samples) / float(rate)
    signal = rng.standard_normal(n_samples).astype(np.float64) * 0.15

    burst_times = np.arange(0.25, duration - 0.05, burst_every)
    for burst_time in burst_times:
        start = int(burst_time * rate)
        length = max(8, int(0.05 * rate))
        end = min(n_samples, start + length)
        length = end - start
        envelope = np.hanning(length)
        signal[start:end] += envelope * rng.standard_normal(length) * 1.6

    signal += (
        0.25 * np.sin(2 * np.pi * 220.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t))
    )
    return signal


def make_clip(wave, fps=ANALYSIS_FPS):
    return AudioArrayClip(np.asarray(wave, dtype=np.float64), fps=fps)


def clean_program_wave(duration, rate, seed=15, burst_offset=0.0):
    """Deterministic, band-limited program (tonal bed + sine bursts).

    Unlike white noise this survives resampling between sample rates with
    near-identical waveforms, which makes it suitable for the sample-rate
    boundary tests.
    """
    n_samples = int(round(duration * rate))
    t = np.arange(n_samples) / float(rate) - burst_offset
    signal = (
        0.25 * np.sin(2 * np.pi * 220.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t))
    )
    for burst_time in np.arange(0.25, duration - 0.05, 0.37):
        start = int((burst_time + burst_offset) * rate)
        length = max(8, int(0.05 * rate))
        end = min(n_samples, start + length)
        length = end - start
        if length <= 0 or start >= n_samples:
            continue
        envelope = np.hanning(length)
        signal[start:end] += (
            envelope * np.sin(2 * np.pi * 900.0 * np.arange(length) / rate) * 1.2
        )
    return signal


def resample_wave(wave, src_rate, dst_rate, duration=None):
    if duration is None:
        n_out = int(round(wave.size * dst_rate / src_rate))
    else:
        n_out = int(round(duration * dst_rate))
    src_time = np.arange(wave.size, dtype=np.float64) / src_rate
    dst_time = np.arange(n_out, dtype=np.float64) / dst_rate
    return np.interp(dst_time, src_time, wave)


def rendered_mono(composite, duration, fps=ANALYSIS_FPS):
    times = np.arange(0.0, duration, 1.0 / fps)
    frame = np.asarray(composite.get_frame(times), dtype=np.float64)
    if frame.ndim == 2:
        frame = frame.mean(axis=1)
    return frame.ravel()


def normalized_cross_correlation(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(a.size, b.size)
    a = a[:n] - a[:n].mean()
    b = b[:n] - b[:n].mean()
    denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / (denom + 1e-12))


# ---------------------------------------------------------------------------
# Core estimator
# ---------------------------------------------------------------------------


def test_estimate_offset_detects_late_segment_with_sign_and_confidence():
    reference = program_wave(6.0, seed=1)
    true_offset = 0.37
    shift = int(round(true_offset * ANALYSIS_FPS))
    late = np.concatenate([np.zeros(shift), reference[:-shift]])

    estimate = estimate_offset(reference, late, ANALYSIS_FPS, ANALYSIS_FPS)

    assert estimate.status == "ok"
    assert abs(estimate.offset - true_offset) < 0.01
    assert estimate.confidence > 0.9
    assert 0.0 <= estimate.confidence <= 1.0
    assert estimate.normalized_correlation > 0.99


def test_estimate_offset_detects_early_segment():
    reference = program_wave(6.0, seed=2)
    true_offset = -0.21
    shift = int(round(abs(true_offset) * ANALYSIS_FPS))
    early = np.concatenate([reference[shift:], np.zeros(shift)])

    estimate = estimate_offset(reference, early, ANALYSIS_FPS, ANALYSIS_FPS)

    assert abs(estimate.offset - true_offset) < 0.01
    assert estimate.confidence > 0.9


def test_estimate_offset_unrelated_signal_has_low_confidence():
    rng = np.random.default_rng(123)
    reference = program_wave(3.0, seed=3)
    unrelated = rng.standard_normal(reference.size) * 0.5

    estimate = estimate_offset(reference, unrelated, ANALYSIS_FPS, ANALYSIS_FPS)

    assert estimate.confidence < 0.35
    assert estimate.status in {"low_confidence", "unreliable"}


def test_estimate_offset_accepts_clips_and_different_native_rates():
    true_offset = 0.42
    reference_48 = clean_program_wave(6.0, 48000)
    master_44 = clean_program_wave(6.0, 44100)
    shifted_master = np.concatenate(
        [np.zeros(int(round(true_offset * 44100))), master_44]
    )
    voice_22 = resample_wave(shifted_master, 44100, 22050)

    estimate = estimate_offset(
        make_clip(reference_48, 48000),
        make_clip(voice_22, 22050),
    )

    assert abs(estimate.offset - true_offset) < 0.02
    assert estimate.confidence > 0.8


# ---------------------------------------------------------------------------
# The mandatory track/segment/offset/confidence table
# ---------------------------------------------------------------------------


def test_table_has_canonical_track_segment_offset_confidence_columns():
    reference = make_clip(program_wave(4.0, seed=5))
    voice = make_clip(program_wave(4.0, seed=5) * 0.0 + program_wave(4.0, seed=5))

    table = compute_alignment_table([voice], reference=reference)

    assert isinstance(table, AlignmentTable)
    assert table.columns == ("track", "segment", "offset", "confidence")

    tuples = table.to_tuples()
    assert all(len(row) == 4 for row in tuples)
    records = table.to_records()
    assert set(records[0]) >= {"track", "segment", "offset", "confidence"}
    assert table["offset"] == table.offsets
    assert table["confidence"] == table.confidences
    assert table["track"] == table.tracks
    assert table["segment"] == table.segments

    rendered = table.format()
    assert "track" in rendered and "segment" in rendered
    assert "offset" in rendered and "confidence" in rendered


def test_table_is_computed_before_composite_and_compose_consumes_it():
    reference = make_clip(program_wave(3.0, seed=6))
    voice = make_clip(program_wave(3.0, seed=6))

    result = align_tracks([voice], reference=reference, compose=False)

    assert result.composite is None
    assert isinstance(result.table, AlignmentTable)
    assert len(result.table) == 2  # reference anchor + one candidate row

    composite = build_aligned_composite(result.table)
    assert isinstance(composite, CompositeAudioClip)

    # One-shot entry point exposes both the table and the composite.
    full = align_tracks([voice], reference=reference, compose=True)
    assert isinstance(full.table, AlignmentTable)
    assert isinstance(full.composite, CompositeAudioClip)


def test_table_csv_export(tmp_path):
    reference = make_clip(program_wave(2.0, seed=7))
    voice = make_clip(program_wave(2.0, seed=7))
    table = compute_alignment_table([voice], reference=reference)

    csv_path = tmp_path / "alignment.csv"
    table.to_csv(str(csv_path))

    text = csv_path.read_text(encoding="utf-8")
    assert "track" in text and "segment" in text
    assert "offset" in text and "confidence" in text


# ---------------------------------------------------------------------------
# Boundary 1: completely silent track (and silent reference)
# ---------------------------------------------------------------------------


def test_completely_silent_track_gets_zero_offset_and_zero_confidence():
    reference = make_clip(program_wave(4.0, seed=8))
    silent_track = make_clip(np.zeros(int(4.0 * ANALYSIS_FPS)))

    table = compute_alignment_table([silent_track], reference=reference)
    silent_rows = [row for row in table if row.status == STATUS_SILENT]

    assert len(silent_rows) == 1
    row = silent_rows[0]
    assert row.confidence == 0.0
    assert row.offset == 0.0
    assert row.applied is False

    # Compensation + composition must still work and render silence.
    result = align_tracks([silent_track], reference=reference)
    assert isinstance(result.composite, CompositeAudioClip)
    output = rendered_mono(result.composite, duration=4.0)
    assert np.max(np.abs(output)) < 1e-12


def test_completely_silent_reference_is_handled():
    silent_reference = make_clip(np.zeros(int(3.0 * ANALYSIS_FPS)))
    voice = make_clip(program_wave(3.0, seed=9))

    table = compute_alignment_table([voice], reference=silent_reference)
    candidate = [row for row in table if row.status != STATUS_REFERENCE][0]

    assert candidate.status == STATUS_SILENT
    assert candidate.confidence == 0.0
    assert candidate.offset == 0.0

    result = align_tracks([voice], reference=silent_reference)
    assert isinstance(result.composite, CompositeAudioClip)
    assert rendered_mono(result.composite, duration=3.0).size > 0


# ---------------------------------------------------------------------------
# Boundary 2: segments with different lengths and distinct offsets
# ---------------------------------------------------------------------------


def test_per_segment_offsets_with_different_segment_lengths():
    rate = ANALYSIS_FPS
    master = program_wave(8.0, rate=rate, seed=10)

    # Segment 1: 3.0 s excerpt starting at master 0, delayed by +0.20 s
    # (right-shifted inside its own clip, tail filled with zeros).
    segment1_content = master[0 : int(3.0 * rate)].copy()
    delta1 = int(round(0.20 * rate))
    segment1_wave = np.concatenate([np.zeros(delta1), segment1_content[:-delta1]])
    assert segment1_wave.size == int(3.0 * rate)

    # Segment 2: 1.2 s excerpt starting at master 3.0 s, advanced by -0.10 s
    # (left-shifted inside its clip, tail filled with zeros).
    segment2_content = master[int(3.0 * rate) : int(4.2 * rate)].copy()
    delta2 = int(round(0.10 * rate))
    segment2_wave = np.concatenate([segment2_content[delta2:], np.zeros(delta2)])
    assert segment2_wave.size == int(1.2 * rate)

    track = AlignmentTrack(
        "dialogue",
        [
            AlignmentSegment(
                clip=make_clip(segment1_wave, rate),
                segment_id="line_1",
                start=0.0,
            ),
            AlignmentSegment(
                clip=make_clip(segment2_wave, rate),
                segment_id="line_2",
                start=3.0,
            ),
        ],
    )
    reference = make_clip(master, rate)

    table = compute_alignment_table(track, reference=reference)
    rows = {row.segment: row for row in table if row.status != STATUS_REFERENCE}

    assert set(rows) == {"line_1", "line_2"}
    assert rows["line_1"].segment_duration == pytest.approx(3.0, abs=1e-6)
    assert rows["line_2"].segment_duration == pytest.approx(1.2, abs=1e-6)
    assert rows["line_1"].offset == pytest.approx(0.20, abs=0.02)
    assert rows["line_2"].offset == pytest.approx(-0.10, abs=0.02)
    assert rows["line_1"].confidence > 0.8
    assert rows["line_2"].confidence > 0.8

    # Compensation moves the segments to their corrected master positions.
    compensated = align_tracks(track, reference=reference)
    starts = {
        segment.segment_id: segment.start
        for segment in compensated.compensated_segments
    }
    assert starts["line_1"] == pytest.approx(-0.20, abs=1e-6)
    assert starts["line_2"] == pytest.approx(3.10, abs=1e-6)

    # The rendered compensated mix should match the reference program over the
    # covered timeline (the two corrected excerpts land exactly on master).
    output = rendered_mono(compensated.composite, duration=4.3, fps=rate)
    target = master[: output.size]
    assert normalized_cross_correlation(output, target) > 0.85


def test_tracks_as_plain_clips_with_different_durations():
    reference = make_clip(program_wave(7.0, seed=11))
    short_track = make_clip(program_wave(1.5, seed=11)[: int(1.5 * ANALYSIS_FPS)])
    long_track = make_clip(program_wave(6.0, seed=11))

    table = compute_alignment_table([short_track, long_track], reference=reference)
    candidate_rows = [row for row in table if row.status != STATUS_REFERENCE]

    assert len(candidate_rows) == 2
    durations = sorted(row.segment_duration for row in candidate_rows)
    assert durations[0] == pytest.approx(1.5, abs=1e-6)
    assert durations[1] == pytest.approx(6.0, abs=1e-6)
    assert all(0.0 <= row.confidence <= 1.0 for row in candidate_rows)


# ---------------------------------------------------------------------------
# Boundary 3: offset larger than the segment length
# ---------------------------------------------------------------------------


def test_offset_exceeding_segment_length_is_estimated_and_flagged():
    rate = ANALYSIS_FPS
    reference = program_wave(8.0, rate=rate, seed=12)

    # A 0.5 s segment is an exact excerpt that lives 2.0 s into the reference;
    # the displacement (2.0 s) is four times the segment length.
    segment_wave = reference[int(2.0 * rate) : int(2.5 * rate)].copy()
    segment = AlignmentSegment(
        clip=make_clip(segment_wave, rate),
        segment_id="tiny_clip",
        start=0.0,
    )
    table = compute_alignment_table(
        AlignmentTrack("short_track", [segment]),
        reference=make_clip(reference, rate),
    )
    row = [entry for entry in table if entry.segment == "tiny_clip"][0]

    assert abs(abs(row.offset) - 2.0) < 0.02
    assert row.large_offset is True
    assert row.status == STATUS_LARGE_OFFSET
    assert row.confidence > 0.9

    # Applying the correction places the short excerpt at t=2.0 s and the
    # rendered composite contains its signature at that position.
    result = align_tracks(
        AlignmentTrack("short_track", [segment]),
        reference=make_clip(reference, rate),
    )
    result_row = [entry for entry in result.table if entry.segment == "tiny_clip"][0]
    assert result_row.applied is True
    assert result_row.applied_offset == pytest.approx(row.offset, abs=1e-9)
    output = rendered_mono(result.composite, duration=2.6, fps=rate)
    local_estimate = estimate_offset(output, segment_wave, rate, rate)
    # The excerpt appears near the 2.0 s mark of the rendered timeline.
    assert abs(local_estimate.offset - (-2.0)) < 0.05
    assert local_estimate.confidence > 0.9


def test_segment_outside_reference_window_is_invalid_not_crash():
    reference = make_clip(program_wave(4.0, seed=13))
    far_segment = AlignmentSegment(
        clip=make_clip(program_wave(1.0, seed=14)),
        segment_id="far",
        start=100.0,
    )
    table = compute_alignment_table(
        AlignmentTrack("far_track", [far_segment]),
        reference=reference,
        max_offset=0.1,
    )
    row = [entry for entry in table if entry.segment == "far"][0]

    assert row.status == "invalid"
    assert row.confidence == 0.0
    assert row.offset == 0.0

    result = align_tracks(
        AlignmentTrack("far_track", [far_segment]),
        reference=reference,
        max_offset=0.1,
    )
    assert isinstance(result.composite, CompositeAudioClip)


# ---------------------------------------------------------------------------
# Boundary 4: different sample rates
# ---------------------------------------------------------------------------


def test_alignment_across_sample_rates_table_and_compensation():
    true_offset = 0.42
    reference_clip = make_clip(clean_program_wave(6.0, 48000), 48000)
    master_44 = clean_program_wave(6.0, 44100)
    shifted_master = np.concatenate(
        [np.zeros(int(round(true_offset * 44100))), master_44]
    )
    voice_clip = make_clip(resample_wave(shifted_master, 44100, 22050), 22050)

    table = compute_alignment_table([voice_clip], reference=reference_clip)
    row = [entry for entry in table if entry.status != STATUS_REFERENCE][0]

    assert abs(row.offset - true_offset) < 0.03
    assert row.confidence > 0.8
    assert row.analysis_fps == ANALYSIS_FPS

    result = align_tracks([voice_clip], reference=reference_clip)
    assert isinstance(result.composite, CompositeAudioClip)


def test_waveform_from_clip_chunks_file_like_clip():
    class FileLikeAudioClip:
        duration = 120.0
        fps = 44100
        start = 0.0

        def __init__(self):
            self.chunk_sizes = []

        def get_frame(self, times):
            times = np.asarray(times)
            self.chunk_sizes.append(len(times))
            return np.zeros((len(times), 2), dtype=np.float64)

    clip = FileLikeAudioClip()
    waveform = waveform_from_clip(clip, ANALYSIS_FPS)

    assert waveform.shape == (int(120.0 * ANALYSIS_FPS),)
    assert max(clip.chunk_sizes) <= ANALYSIS_FPS
    assert sum(clip.chunk_sizes) == waveform.size


# ---------------------------------------------------------------------------
# End-to-end user scenario: voice half a beat late vs picture
# ---------------------------------------------------------------------------


def test_voice_late_half_beat_is_estimated_and_aligned():
    rate = ANALYSIS_FPS
    picture_audio = program_wave(5.0, rate=rate, seed=20)
    lag = 0.45
    shift = int(round(lag * rate))
    voice_wave = np.concatenate([np.zeros(shift), picture_audio])

    picture = make_clip(picture_audio, rate)
    voice = make_clip(voice_wave, rate)

    # Before compensation the raw mix is misaligned by ~lag.
    raw_mix = CompositeAudioClip([voice.with_start(0.0)])
    raw_output = rendered_mono(raw_mix, duration=5.0, fps=rate)
    raw_estimate = estimate_offset(
        picture_audio[: raw_output.size], raw_output, rate, rate
    )
    assert abs(raw_estimate.offset - lag) < 0.02

    result = align_tracks([voice], reference=picture)
    row = result.table.to_tuples()[-1]
    assert abs(row[2] - lag) < 0.02
    assert row[3] > 0.9
    assert result.composite.duration == pytest.approx(5.0, abs=1e-6)

    aligned_output = rendered_mono(result.composite, duration=5.0, fps=rate)
    target = picture_audio[: aligned_output.size]
    assert normalized_cross_correlation(aligned_output, target) > 0.95


def test_align_tracks_with_plain_mono_audioclip_renders_mono_timeline():
    rate = ANALYSIS_FPS
    reference_wave = program_wave(4.0, rate=rate, seed=41)
    lag = 0.27
    shift = int(round(lag * rate))
    voice_wave = np.concatenate([np.zeros(shift), reference_wave[:-shift]])
    voice_times = np.arange(voice_wave.size) / float(rate)
    voice = AudioClip(
        lambda t: np.interp(t, voice_times, voice_wave),
        duration=voice_wave.size / float(rate),
        fps=rate,
    )
    reference = make_clip(reference_wave, rate)

    result = align_tracks([voice], reference=reference)
    row = [entry for entry in result.table if entry.status != STATUS_REFERENCE][0]

    assert abs(row.offset - lag) < 0.02
    assert row.confidence > 0.8
    assert result.composite.nchannels == 1

    output = rendered_mono(result.composite, duration=4.0, fps=rate)
    assert output.shape == (int(4.0 * rate),)
    assert normalized_cross_correlation(output, reference_wave[: output.size]) > 0.95


# ---------------------------------------------------------------------------
# Performance gate: 10-minute dual tracks alignment <= 3 s
# ---------------------------------------------------------------------------


def test_default_reference_is_first_track_and_mix_contains_all_tracks():
    rate = ANALYSIS_FPS
    master = program_wave(4.0, rate=rate, seed=30)
    lag = 0.30
    shift = int(round(lag * rate))
    voice_wave = np.concatenate([np.zeros(shift), master[:-shift]])

    reference_track = make_clip(master, rate)
    voice_track = make_clip(voice_wave, rate)

    # No explicit reference: the first supplied track is the anchor and the
    # default composite includes the reference track plus compensated voice.
    result = align_tracks([reference_track, voice_track])

    statuses = [row.status for row in result.table]
    assert statuses.count(STATUS_REFERENCE) == 1
    candidate = [row for row in result.table if row.status != STATUS_REFERENCE][0]
    assert abs(candidate.offset - lag) < 0.02

    assert len(result.composite.clips) == 2
    output = rendered_mono(result.composite, duration=4.0, fps=rate)
    assert output.size > 0

    # Explicitly excluding the reference leaves only the compensated voice.
    voice_only = align_tracks([reference_track, voice_track], include_reference=False)
    assert len(voice_only.composite.clips) == 1


def test_dict_and_tuple_track_specs_and_short_import_path():
    from moviepy.audio.alignment import (
        AlignmentTable as ShortAlignmentTable,
        compute_alignment_table as short_compute,
    )

    assert ShortAlignmentTable is AlignmentTable

    reference = make_clip(program_wave(2.0, seed=31))
    voice = make_clip(program_wave(2.0, seed=31))

    table_from_dict = compute_alignment_table(
        [{"track_id": "voice", "segments": [voice]}], reference=reference
    )
    assert [row.track for row in table_from_dict if row.status != STATUS_REFERENCE] == [
        "voice"
    ]

    table_from_tuple = short_compute([("voice_tuple", [voice])], reference=reference)
    assert [
        row.track for row in table_from_tuple if row.status != STATUS_REFERENCE
    ] == ["voice_tuple"]

    # Raw numpy arrays are accepted as track specs and can be composed too.
    raw_reference = program_wave(2.0, seed=33)
    raw_voice = program_wave(2.0, seed=33)
    raw_result = align_tracks([raw_voice], reference=raw_reference)
    assert isinstance(raw_result.composite, CompositeAudioClip)
    raw_output = rendered_mono(raw_result.composite, duration=2.0)
    assert raw_output.size > 0


def test_table_repr_and_dataframe_optional():
    reference = make_clip(program_wave(2.0, seed=32))
    voice = make_clip(program_wave(2.0, seed=32))
    table = compute_alignment_table([voice], reference=reference)

    assert "track" in str(table)
    assert (
        table.to_tuples()[0][0] == "reference" or table.to_tuples()[0][1] == "reference"
    )

    pandas = pytest.importorskip("pandas")
    frame = table.to_dataframe()
    assert list(frame.columns[:4]) == ["track", "segment", "offset", "confidence"]
    assert len(frame) == len(table)
    assert isinstance(frame, pandas.DataFrame)


# ---------------------------------------------------------------------------
# Performance gate: 10-minute dual tracks alignment <= 3 s
# ---------------------------------------------------------------------------


def test_performance_10min_dual_track_under_3_seconds():
    duration = 600.0
    rate = 44100
    n_samples = int(round(duration * rate))
    rng = np.random.default_rng(2024)

    reference = rng.standard_normal(n_samples).astype(np.float64) * 0.12
    burst_starts = np.arange(0.2, duration - 0.1, 0.37)
    for burst_time in burst_starts:
        start = int(burst_time * rate)
        length = 2205
        reference[start : start + length] += (
            np.hanning(length) * rng.standard_normal(length) * 1.4
        )

    true_offset = 0.37
    shift = int(round(true_offset * rate))
    voice = np.concatenate([np.zeros(shift, dtype=np.float64), reference[:-shift]])

    reference_clip = make_clip(reference, rate)
    voice_clip = make_clip(voice, rate)

    started = time.perf_counter()
    table = compute_alignment_table([voice_clip], reference=reference_clip)
    wall_seconds = time.perf_counter() - started

    candidate = [row for row in table if row.status != STATUS_REFERENCE][0]

    assert wall_seconds < 3.0, f"alignment took {wall_seconds:.2f}s (limit 3s)"
    assert table.estimation_seconds < 3.0
    assert abs(candidate.offset - true_offset) < 0.02
    assert candidate.confidence > 0.8
