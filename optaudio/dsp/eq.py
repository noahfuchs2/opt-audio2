"""Parametric EQ, target-curve matching and linear-phase filtering.

Offline mastering wants *no* phase distortion, so EQ is applied as a real
magnitude curve inside the STFT (zero phase). Crossovers use the same idea,
which keeps the bands summing back to the original signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np

from .util import EPS, db, from_db, power_spectrum_mean, spectral_process

BAND_TYPES = ("peak", "lowshelf", "highshelf", "highpass", "lowpass", "allpass", "notch", "bandpass")


@dataclass
class Band:
    """One parametric band (RBJ Audio-EQ-Cookbook compatible)."""

    type: str = "peak"
    f0: float = 1000.0
    gain_db: float = 0.0
    q: float = 1.0
    order: int = 2  # for highpass/lowpass: 2 -> 12 dB/oct, 4 -> 24 dB/oct
    slope: float = 1.0  # shelving slope (dB/oct style, only informational)

    def as_dict(self) -> dict:
        return {"type": self.type, "f0": float(self.f0), "gain_db": float(self.gain_db),
                "q": float(self.q), "order": int(self.order)}

    @classmethod
    def from_dict(cls, d: dict) -> "Band":
        return cls(
            type=str(d.get("type", "peak")).lower(),
            f0=float(d.get("f0", 1000.0)),
            gain_db=float(d.get("gain_db", 0.0)),
            q=float(d.get("q", 1.0)),
            order=int(d.get("order", 2)),
        )


def biquad_coeffs(band: Band, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(b, a)`` for one biquad section."""
    f0 = float(np.clip(band.f0, 5.0, sr * 0.499))
    w0 = 2.0 * np.pi * f0 / sr
    cw = np.cos(w0)
    sw = np.sin(w0)
    A = 10.0 ** (band.gain_db / 40.0)
    q = max(float(band.q), 1e-3)
    alpha = sw / (2.0 * q)
    t = band.type
    if t == "peak":
        b = np.array([1 + alpha * A, -2 * cw, 1 - alpha * A])
        a = np.array([1 + alpha / A, -2 * cw, 1 - alpha / A])
    elif t == "lowshelf":
        sa = 2 * np.sqrt(A) * alpha
        b = np.array([A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa)])
        a = np.array([(A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa])
    elif t == "highshelf":
        sa = 2 * np.sqrt(A) * alpha
        b = np.array([A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)])
        a = np.array([(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa])
    elif t == "highpass":
        b = np.array([(1 + cw) / 2, -(1 + cw), (1 + cw) / 2])
        a = np.array([1 + alpha, -2 * cw, 1 - alpha])
    elif t == "lowpass":
        b = np.array([(1 - cw) / 2, 1 - cw, (1 - cw) / 2])
        a = np.array([1 + alpha, -2 * cw, 1 - alpha])
    elif t == "notch":
        b = np.array([1.0, -2 * cw, 1.0])
        a = np.array([1 + alpha, -2 * cw, 1 - alpha])
    elif t == "bandpass":
        b = np.array([alpha, 0.0, -alpha])
        a = np.array([1 + alpha, -2 * cw, 1 - alpha])
    elif t == "allpass":
        b = np.array([1 - alpha, -2 * cw, 1 + alpha])
        a = np.array([1 + alpha, -2 * cw, 1 - alpha])
    else:
        raise ValueError(f"unknown band type: {band.type}")
    return b / a[0], a / a[0]


def magnitude_response(b: np.ndarray, a: np.ndarray, freqs: np.ndarray, sr: int) -> np.ndarray:
    """Complex frequency response of an IIR section evaluated at ``freqs``."""
    z = np.exp(-1j * 2 * np.pi * np.asarray(freqs, dtype=np.float64) / sr)
    num = b[0] + b[1] * z + b[2] * z * z
    den = a[0] + a[1] * z + a[2] * z * z
    return num / np.where(np.abs(den) < EPS, EPS, den)


def band_magnitude(band: Band, freqs: np.ndarray, sr: int) -> np.ndarray:
    """Linear magnitude of one band (cascaded ``order`` times for filters)."""
    b, a = biquad_coeffs(band, sr)
    h = magnitude_response(b, a, freqs, sr)
    if band.type in ("highpass", "lowpass") and band.order > 2:
        repeats = max(1, int(round(band.order / 2)))
        return np.abs(h) ** repeats
    if band.type in ("allpass", "notch", "bandpass"):
        return np.abs(h)
    return np.abs(h)


def curve_from_bands(bands: Iterable[Band], freqs: np.ndarray, sr: int) -> np.ndarray:
    """Combined linear magnitude of a band list (unity when empty)."""
    gain = np.ones_like(np.asarray(freqs, dtype=np.float64))
    for band in bands:
        if band.type == "peak" and abs(band.gain_db) < 1e-6:
            continue
        gain *= band_magnitude(band, freqs, sr)
    return gain


def apply_bands(x: np.ndarray, sr: int, bands: Sequence[Band], nfft: int = 8192) -> np.ndarray:
    """Zero-phase parametric EQ."""
    bands = [b for b in bands if abs(b.gain_db) > 1e-6 or b.type in ("highpass", "lowpass", "notch", "bandpass", "allpass")]
    if not bands:
        return np.asarray(x, dtype=np.float64)

    def fn(freqs: np.ndarray, spec: np.ndarray) -> np.ndarray:
        g = curve_from_bands(bands, freqs, sr)
        return spec * (g[:, None] if spec.ndim == 3 else g)

    return spectral_process(x, sr, fn, nfft=nfft)


def apply_curve(x: np.ndarray, sr: int, curve_db: np.ndarray, curve_freqs: np.ndarray, nfft: int = 8192) -> np.ndarray:
    """Apply an arbitrary magnitude curve defined on a (log spaced) frequency grid."""
    curve_db = np.asarray(curve_db, dtype=np.float64)
    curve_freqs = np.asarray(curve_freqs, dtype=np.float64)

    def fn(freqs: np.ndarray, spec: np.ndarray) -> np.ndarray:
        g = from_db(np.interp(np.maximum(freqs, curve_freqs[0]), curve_freqs, curve_db))
        return spec * (g[:, None] if spec.ndim == 3 else g)

    return spectral_process(x, sr, fn, nfft=nfft)


# ------------------------------------------------------------------ tilt / air
def tilt_bands(tilt_db: float, pivot: float = 800.0, sr: int = 48000) -> List[Band]:
    """Return two shelves giving a smooth spectral tilt (positive = brighter)."""
    if abs(tilt_db) < 1e-6:
        return []
    nyq = sr / 2
    return [
        Band("lowshelf", f0=float(np.clip(pivot / 3.2, 30, nyq * 0.4)), gain_db=-tilt_db, q=0.707),
        Band("highshelf", f0=float(np.clip(pivot * 3.2, 60, nyq * 0.8)), gain_db=tilt_db, q=0.707),
    ]


# ------------------------------------------------------------- target curves
# Smooth house curves, dB relative to 1 kHz, defined on 1/3-octave centres.
# "harman_like" is an approximation of published over-ear headphone target
# research (Olive et al.) – not the licensed Harman curve.
_TARGETS = {
    "flat": {
        20: 0, 31.5: 0, 50: 0, 63: 0, 100: 0, 125: 0, 160: 0, 200: 0, 250: 0, 315: 0,
        400: 0, 500: 0, 630: 0, 800: 0, 1000: 0, 1250: 0, 1600: 0, 2000: 0, 2500: 0,
        3150: 0, 4000: 0, 5000: 0, 6300: 0, 8000: 0, 10000: 0, 12500: 0, 16000: 0, 20000: 0,
    },
    "harman_like": {
        20: 5.0, 31.5: 5.6, 50: 5.6, 63: 5.2, 100: 4.2, 125: 3.4, 160: 2.6, 200: 1.9, 250: 1.2,
        315: 0.6, 400: 0.2, 500: 0.0, 630: 0.0, 800: 0.0, 1000: 0.0, 1250: -0.1, 1600: -0.3,
        2000: -0.4, 2500: 0.3, 3150: 0.2, 4000: -1.0, 5000: -1.3, 6300: -1.6, 8000: -2.4,
        10000: -3.2, 12500: -4.4, 16000: -6.0, 20000: -8.5,
    },
    "sony_ult": {  # bass forward, warm top – matches the ULT WEAR house sound
        20: 9.0, 31.5: 9.5, 50: 9.0, 63: 8.0, 100: 6.4, 125: 5.0, 160: 3.4, 200: 2.2, 250: 1.2,
        315: 0.5, 400: 0.1, 500: 0.0, 630: 0.0, 800: 0.0, 1000: 0.0, 1250: -0.2, 1600: -0.5,
        2000: -0.6, 2500: 0.2, 3150: 0.4, 4000: -0.6, 5000: -1.0, 6300: -1.8, 8000: -2.6,
        10000: -3.4, 12500: -4.6, 16000: -6.2, 20000: -8.0,
    },
    "loud_pop": {  # forward, bright, club/playlist energy
        20: 8.0, 31.5: 8.4, 50: 8.0, 63: 7.0, 100: 5.4, 125: 4.0, 160: 2.6, 200: 1.4, 250: 0.6,
        315: 0.0, 400: -0.4, 500: -0.6, 630: -0.6, 800: -0.4, 1000: 0.0, 1250: 0.4, 1600: 0.8,
        2000: 1.2, 2500: 1.4, 3150: 1.2, 4000: 0.6, 5000: 0.0, 6300: -0.8, 8000: -1.6,
        10000: -2.2, 12500: -3.2, 16000: -5.0, 20000: -7.0,
    },
}

TARGET_NAMES = tuple(_TARGETS.keys())


def target_curve(name: str, freqs: np.ndarray) -> np.ndarray:
    """Interpolated house curve in dB on an arbitrary frequency grid."""
    key = (name or "harman_like").lower()
    table = _TARGETS.get(key, _TARGETS["harman_like"])
    xs = np.array(sorted(table.keys()), dtype=np.float64)
    ys = np.array([table[f] for f in xs], dtype=np.float64)
    lx = np.log2(np.maximum(xs, 1.0))
    lf = np.log2(np.maximum(np.asarray(freqs, dtype=np.float64), 1.0))
    return np.interp(lf, lx, ys)


def measured_levels(avg: np.ndarray, freqs: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """1/3-octave levels in dB from an already averaged power spectrum."""
    out = np.full(len(centers), -140.0)
    freqs = np.asarray(freqs, dtype=np.float64)
    for i, fc in enumerate(centers):
        lo, hi = fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            out[i] = 10.0 * np.log10(max(float(avg[mask].sum() / max(mask.sum(), 1)), 1e-15))
    return out


def measured_spectrum_db(x: np.ndarray, sr: int, centers: np.ndarray, nfft: int = 16384) -> np.ndarray:
    """Average energy in dB at 1/3-octave ``centers``."""
    from .util import ensure_2d, power_spectrum_mean

    mono = ensure_2d(np.asarray(x, dtype=np.float64)).mean(axis=1)
    return measured_levels(power_spectrum_mean(mono, sr, nfft=nfft, hop=nfft // 2),
                           np.fft.rfftfreq(nfft, 1.0 / sr), centers)


@dataclass
class AutoToneResult:
    curve_db: np.ndarray
    freqs: np.ndarray
    correction_db: np.ndarray
    applied_db: np.ndarray
    rms_dev_before: float = 0.0
    rms_dev_after: float = 0.0


def auto_tone(
    x: np.ndarray,
    sr: int,
    target: str = "harman_like",
    strength: float = 0.7,
    max_boost_db: float = 5.0,
    max_cut_db: float = 6.0,
    centers: Optional[np.ndarray] = None,
    nfft: int = 16384,
) -> tuple[np.ndarray, AutoToneResult]:
    """Match the *broad* tonal balance of a track to a house curve.

    Only heavily smoothed, gain-limited corrections are applied – the mix keeps
    its character, muddiness/harshness from low-bitrate rips gets pulled back.
    """
    from scipy.ndimage import uniform_filter1d

    centers = np.asarray(centers if centers is not None else sorted(_TARGETS["harman_like"].keys()), dtype=np.float64)
    meas = measured_spectrum_db(x, sr, centers, nfft=nfft)
    tgt = target_curve(target, centers)
    # align overall level: compare on the midrange (400 Hz .. 4 kHz)
    mid = (centers >= 400) & (centers <= 4000)
    offset = float(np.median(meas[mid] - tgt[mid])) if mid.any() else 0.0
    dev = meas - offset - tgt
    # ignore bands with no real content (below the noise floor of the track)
    quiet = meas < (np.max(meas) - 55)
    dev[quiet] = 0.0
    dev = uniform_filter1d(dev, size=3, mode="nearest")  # ~1 octave smoothing
    corr = -dev * float(np.clip(strength, 0.0, 1.0))
    corr = np.clip(corr, -abs(max_cut_db), abs(max_boost_db))
    corr[quiet] = 0.0
    result = AutoToneResult(
        curve_db=corr, freqs=centers, correction_db=dev, applied_db=corr,
        rms_dev_before=float(np.sqrt(np.mean(dev ** 2))),
        rms_dev_after=float(np.sqrt(np.mean((dev + corr) ** 2))),
    )
    y = apply_curve(x, sr, corr, np.maximum(centers, 1.0), nfft=8192)
    return y, result


def parse_parametric_eq(text: str) -> List[Band]:
    """Import a parametric EQ from text (AutoEq / EqualizerAPO style).

    Accepted lines::

        Filter 1: ON PK Fc 90 Hz Gain -3.5 dB Q 1.10
        PK       Fc 90    Hz  Gain -3.5 dB  Q 1.10
        90 Hz -3.5 dB Q 1.1
    """
    import re

    bands: List[Band] = []
    type_map = {"PK": "peak", "PEAK": "peak", "LS": "lowshelf", "LOW SHELF": "lowshelf",
                "HS": "highshelf", "HIGH SHELF": "highshelf", "LP": "lowpass", "LPF": "lowpass",
                "HP": "highpass", "HPF": "highpass", "NOTCH": "notch", "BP": "bandpass"}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.search(r"Fc\s*([\d.,]+)\s*(hz|khz)?", line, re.I)
        if not m:
            m = re.search(r"([\d.,]+)\s*(hz|khz)", line, re.I)
        if not m:
            continue
        f0 = float(m.group(1).replace(",", "."))
        unit = (m.group(2) or "hz").lower()
        if unit == "khz":
            f0 *= 1000.0
        gm = re.search(r"Gain\s*([+-]?[\d.,]+)\s*dB", line, re.I) or re.search(r"([+-]?[\d.,]+)\s*dB", line, re.I)
        gain = float(gm.group(1).replace(",", ".")) if gm else 0.0
        qm = re.search(r"Q\s*([\d.,]+)", line, re.I)
        q = float(qm.group(1).replace(",", ".")) if qm else 1.0
        tm = re.search(r"\b(PK|PEAK|LS|HS|LP|LPF|HP|HPF|NOTCH|BP|LOW SHELF|HIGH SHELF)\b", line, re.I)
        btype = type_map.get(tm.group(1).upper(), "peak") if tm else "peak"
        if btype in ("lowpass", "highpass"):
            bands.append(Band(btype, f0=f0, q=0.707, order=2))
        else:
            bands.append(Band(btype, f0=f0, gain_db=gain, q=q))
    return bands


__all__ = [
    "AutoToneResult", "BAND_TYPES", "Band", "TARGET_NAMES", "apply_bands", "apply_curve",
    "band_magnitude", "biquad_coeffs", "curve_from_bands", "magnitude_response",
    "measured_levels", "measured_spectrum_db", "auto_tone", "parse_parametric_eq", "target_curve", "tilt_bands",
]
