"""Signal processing core of OptAudio Studio.

Every stage is classical DSP (biquads, FFT, envelope followers, overlap-save
MIMO convolution) – no neural networks, no GPU, deterministic and fast enough
to run a whole album on a laptop while you wait.

Submodules
----------
``util``      shared helpers (streaming STFT, envelopes, level maths)
``eq``        biquad parametric EQ, house target curves, auto tone balance
``dynamics``  compressor, multiband, true-peak limiter
``loudness``  EBU R128 measurement and normalisation
``repair``    declipping, bandwidth extension, denoise, de-hum, de-ess
``tone``      bass harmonics, sub synthesis, punch, exciter, saturation
``hrtf``      parametric head model + measured SOFA HRTFs
``spatial``   the 3D engine (binaural / hybrid / crossfeed / wide)
"""

from __future__ import annotations

from .dynamics import (BandSettings, CompSettings, LimiterSettings, LimitResult,
                       MultibandSettings, clip_guard, compress, limit, multiband,
                       split_bands, true_peak, true_peak_envelope)
from .eq import (Band, apply_bands, apply_curve, auto_tone, curve_from_bands,
                 measured_levels, measured_spectrum_db, parse_parametric_eq,
                 target_curve, tilt_bands)
from .hrtf import (HRTFBase, ModelHRTF, SofaHRTF, available_hrtfs,
                   compare_model_with_measured, get_hrtf, resampled_hrir)
from .loudness import (LoudnessInfo, block_loudness, integrated_loudness,
                       loudness_range, measure_loudness, normalize_loudness)
from .repair import (BWESettings, ClipReport, DenoiseSettings, bandwidth_extend,
                     band_level_db, declip, deess, denoise, detect_bandwidth,
                     detect_hum, dehum, find_clipping, highpass_rumble)
from .spatial import (SpatialReport, SpatialSettings, VirtualSource,
                      binaural_room_ir, correlation, default_layout,
                      mimo_convolve, spatialize)
from .tone import (ToneReport, ToneSettings, apply_tone, bass_harmonics,
                   bass_punch, exciter, saturate, sub_octave)
from .util import (as_stereo, db, ensure_2d, fade_edges, from_db, music_like,
                   normalize_peak, peak, pink_noise, power_spectrum_mean, rms,
                   soft_clip, spectral_process, third_octave_bands,
                   third_octave_frequencies, tpdf_dither)

__all__ = [
    # dynamics
    "BandSettings", "CompSettings", "LimiterSettings", "LimitResult", "MultibandSettings",
    "clip_guard", "compress", "limit", "multiband", "split_bands", "true_peak", "true_peak_envelope",
    # eq
    "Band", "apply_bands", "apply_curve", "auto_tone", "curve_from_bands", "measured_levels",
    "measured_spectrum_db", "parse_parametric_eq", "target_curve", "tilt_bands",
    # hrtf
    "HRTFBase", "ModelHRTF", "SofaHRTF", "available_hrtfs", "compare_model_with_measured",
    "get_hrtf", "resampled_hrir",
    # loudness
    "LoudnessInfo", "block_loudness", "integrated_loudness", "loudness_range",
    "measure_loudness", "normalize_loudness",
    # repair
    "BWESettings", "ClipReport", "DenoiseSettings", "bandwidth_extend", "band_level_db",
    "declip", "deess", "denoise", "detect_bandwidth", "detect_hum", "dehum",
    "find_clipping", "highpass_rumble",
    # spatial
    "SpatialReport", "SpatialSettings", "VirtualSource", "binaural_room_ir", "correlation",
    "default_layout", "mimo_convolve", "spatialize",
    # tone
    "ToneReport", "ToneSettings", "apply_tone", "bass_harmonics", "bass_punch", "exciter",
    "saturate", "sub_octave",
    # util
    "as_stereo", "db", "ensure_2d", "fade_edges", "from_db", "music_like", "normalize_peak",
    "peak", "pink_noise", "power_spectrum_mean", "rms", "soft_clip", "spectral_process",
    "third_octave_bands", "third_octave_frequencies", "tpdf_dither",
]
