"""Optional AI helpers.

The main enhancer is 100% classical DSP and needs no model, no download and no
GPU. This package exists for the *one* place where a neural network genuinely
adds something a filter cannot do: **source separation** (Demucs). With real
stems you can

* put the bass enhancement on the bass stem only (no vocal mud),
* place each stem as an object around your head ("360"-style rendering),
* de-reverb / clean a vocal without touching the drums.

Everything here is opt-in. ``python -m optaudio.ai.doctor`` tells you what your
machine can do and how long a track would take *before* anything is installed
or rented.
"""

from __future__ import annotations

from .stems import (DEFAULT_LAYOUT, SPEED_HINTS, STEREO_SPREAD, StemJob, benchmark,
                    describe_environment, doctor, estimate, is_available, object_render,
                    separate, separate_and_enhance)

__all__ = ["DEFAULT_LAYOUT", "SPEED_HINTS", "STEREO_SPREAD", "StemJob", "benchmark",
           "describe_environment", "doctor", "estimate", "is_available", "object_render",
           "separate", "separate_and_enhance"]
