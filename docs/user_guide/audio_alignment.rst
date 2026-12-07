.. _audio_alignment:

Multi-track audio alignment
===========================

When several audio tracks are merged — for example the picture's own audio, a
voice-over recorded separately and a music bed — their waveforms can be
shifted relative to the picture timeline. A typical symptom is the voice
landing half a beat late.

MoviePy provides a dedicated alignment toolbox in
:mod:`moviepy.audio.tools.alignment` (also available from the top-level
``moviepy`` namespace and as :mod:`moviepy.audio.alignment`). It:

- estimates offsets with **FFT waveform cross-correlation**,
- estimates one offset **per track segment** (a track may contain several
  independently shifted clips),
- scores every estimate with an **alignment confidence** in ``[0, 1]``,
- produces the required **track / segment / offset / confidence table before
  any composite is built**,
- compensates the offsets by moving segment starts and builds the aligned
  ``CompositeAudioClip``.

The estimator only depends on NumPy and correlates at a reduced analysis
sample rate (default 8 kHz, with a coarse-to-fine FFT search): aligning two
10-minute tracks takes well below the 3 second budget on a normal machine.

Sign convention
---------------

Offsets are signed seconds relative to the reference timeline:

- ``offset > 0``: the segment content plays **late** (the voice is behind the
  picture), so compensation moves the segment earlier by ``offset`` seconds
  (its placement start becomes ``segment.start - offset``);
- ``offset < 0``: the segment plays early and is moved later.

Basic usage
-----------

.. code:: python

    from moviepy import VideoFileClip, AudioFileClip, align_tracks

    video = VideoFileClip("picture.mp4")
    voice = AudioFileClip("voice.wav")
    music = AudioFileClip("music.wav")

    # The picture audio is the sync master. The table is computed first and
    # exposed on `result.table`; the compensated mix is built afterwards.
    result = align_tracks([voice, music], reference=video.audio)

    print(result.table.format())

    aligned_audio = result.composite
    video = video.with_audio(aligned_audio)
    video.write_videofile("picture_aligned.mp4", codec="libx264", audio_codec="aac")

The printed table looks like::

    track       segment     offset_s   confidence  status
    ----------  ----------  ---------  ----------  -------------
    reference   reference   +0.0000    1.000       reference
    track_0     segment_0   +0.4500    0.982       ok
    track_1     segment_0   -0.1200    0.914       ok

    reference='reference' analysis_fps=8000 alignment_time=0.710s rows=3

You can also persist the table (CSV / pandas) or inspect it programmatically:

.. code:: python

    table = result.table
    table.to_csv("alignment_table.csv")
    for track, segment, offset, confidence in table.to_tuples():
        print(track, segment, f"{offset:+.3f}s", f"{confidence:.2f}")
    df = table.to_dataframe()  # requires pandas, optional

Per-segment offsets
-------------------

Pass :class:`~moviepy.audio.tools.alignment.AlignmentTrack` objects containing
several :class:`~moviepy.audio.tools.alignment.AlignmentSegment` instances when
different pieces of a track need independent corrections (e.g. ADR lines):

.. code:: python

    from moviepy.audio.tools.alignment import (
        AlignmentSegment,
        AlignmentTrack,
        apply_alignment,
        build_aligned_composite,
        compute_alignment_table,
    )

    dialogue = AlignmentTrack(
        "dialogue",
        [
            AlignmentSegment(clip=line_1, segment_id="line_1", start=0.0),
            AlignmentSegment(clip=line_2, segment_id="line_2", start=3.0),
        ],
    )

    table = compute_alignment_table([dialogue], reference=picture_audio)

    # Review the table, then compensate and compose explicitly:
    compensated_segments = apply_alignment(table, min_confidence=0.6)
    aligned_audio = build_aligned_composite(table)

``tracks`` also accepts plain MoviePy audio clips (one segment each), dicts
such as ``{"track_id": "voice", "segments": [clip_a, clip_b]}`` or
``(track_id, [clips])`` tuples. ``reference`` accepts a clip, a track/segment
spec, a raw waveform, or an integer index selecting one of the tracks (in which
case that first track is the reference anchor).

Confidence and edge cases
-------------------------

Confidence combines the local normalized cross-correlation at the best lag, the
peak prominence against the correlation surface and the overlap coverage. Rows
below ``confidence_threshold`` are flagged ``low_confidence`` and are not
compensated by default; pass ``min_confidence=0.0`` to
:func:`~moviepy.audio.tools.alignment.apply_alignment` if you want every
estimate applied.

The boundary cases are handled explicitly and covered by the test suite
(``tests/test_alignment.py``):

- **Completely silent track** (or silent reference): the row gets
  ``offset=0``, ``confidence=0`` and ``status="silent"``; it is left unshifted
  and composition still renders.
- **Segments of different lengths**: every segment is correlated independently
  with its own duration and a per-segment offset/confidence row.
- **Offset larger than the segment length**: the full reference context is
  searched by default (``max_offset=None``), so a short excerpt displaced by
  more than its own length is still located; the row is flagged
  ``large_offset``. If no overlapping support exists the row is marked
  ``unreliable``/``invalid`` with confidence 0 and no compensation.
- **Different sample rates**: clips and arrays at e.g. 44100/48000/22050 Hz
  are resampled to the common analysis clock before correlation.

The performance test generates two 10-minute, 44.1 kHz tracks with a known
shift and asserts that table computation stays under 3 seconds.

API reference
-------------

.. automodule:: moviepy.audio.tools.alignment
   :members:
   :undoc-members:
