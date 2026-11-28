"""Dynamics: compressor, multiband, parallel 'glue' and a true-peak limiter.

Detectors run at a reduced block rate (1 ms by default) and the gain curve is
interpolated back to audio rate: fast enough for a whole album on a laptop
while staying sample accurate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.signal import firwin, upfirdn

from .eq import Band, apply_curve, band_magnitude, curve_from_bands
from .util import EPS, ar_envelope, as_stereo, block_detector, coef_from_time, db, expand_to_rate, from_db


# --------------------------------------------------------------- gain computer
def gain_computer(level_db: np.ndarray, threshold_db: float, ratio: float, knee_db: float = 6.0) -> np.ndarray:
    """Static gain in dB for a soft-knee compressor (always <= 0)."""
    ratio = max(float(ratio), 1.0)
    knee = max(float(knee_db), 0.0)
    over = np.asarray(level_db, dtype=np.float64) - threshold_db
    slope = 1.0 / ratio - 1.0
    if knee <= 1e-6:
        return np.where(over > 0, over * slope, 0.0)
    gain = np.zeros_like(over)
    low = over < -knee / 2
    high = over > knee / 2
    mid = ~(low | high)
    gain[high] = over[high] * slope
    gain[mid] = slope * (over[mid] + knee / 2) ** 2 / (2 * knee)
    return gain


@dataclass
class CompSettings:
    threshold_db: float = -18.0
    ratio: float = 3.0
    knee_db: float = 6.0
    attack_ms: float = 8.0
    release_ms: float = 140.0
    makeup_db: float = 0.0
    detector: str = "rms"          # 'rms' | 'peak'
    stereo_link: bool = True
    block_ms: float = 1.0
    mix: float = 1.0               # 1.0 = serial, <1 = parallel ('New York') compression

    def to_dict(self) -> dict:
        return {
            "threshold_db": float(self.threshold_db), "ratio": float(self.ratio),
            "knee_db": float(self.knee_db), "attack_ms": float(self.attack_ms),
            "release_ms": float(self.release_ms), "makeup_db": float(self.makeup_db),
            "detector": self.detector, "stereo_link": bool(self.stereo_link),
            "block_ms": float(self.block_ms), "mix": float(self.mix),
        }

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "CompSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


def compress(x: np.ndarray, sr: int, s: Optional[CompSettings] = None,
             sidechain: Optional[np.ndarray] = None, return_curve: bool = False):
    """Feed-forward compressor with soft knee, stereo link and parallel mix."""
    s = s or CompSettings()
    x = as_stereo(np.asarray(x, dtype=np.float64))
    if s.ratio <= 1.001 and abs(s.makeup_db) < 1e-6 and s.mix >= 0.999:
        return (x, np.zeros((x.shape[0], 1))) if return_curve else x
    block = max(1, int(round(s.block_ms * 1e-3 * sr)))
    det_src = as_stereo(sidechain) if sidechain is not None else x
    det = block_detector(det_src, block=block, mode="peak" if s.detector == "peak" else "rms")
    det_db = db(det)
    if s.stereo_link and det_db.ndim > 1 and det_db.shape[1] > 1:
        det_db = np.max(det_db, axis=1, keepdims=True)
    a = coef_from_time(max(s.attack_ms, 0.05) * 1e-3, sr / block)
    r = coef_from_time(max(s.release_ms, 5.0) * 1e-3, sr / block)
    det_db = ar_envelope(det_db, a, r)
    gain_db = gain_computer(det_db, s.threshold_db, s.ratio, s.knee_db)
    gain = expand_to_rate(from_db(gain_db), x.shape[0], block=block)
    gain = np.clip(gain, 1e-4, 1.0)
    wet = x * gain
    if abs(s.makeup_db) > 1e-6:
        wet = wet * from_db(s.makeup_db)
    y = wet if s.mix >= 0.999 else x * (1.0 - s.mix) + wet * s.mix
    if return_curve:
        curve_db = 20.0 * np.log10(np.maximum(gain, 1e-6))
        if abs(s.makeup_db) > 1e-6:
            curve_db = curve_db + s.makeup_db
        return y, curve_db
    return y


# ------------------------------------------------------------------ crossover
def crossover_curves(freqs: np.ndarray, sr: int, edges: Sequence[float], order: int = 4) -> List[np.ndarray]:
    """Magnitude curves for ``len(edges)+1`` bands, built as *differences*.

    band_i = LP(edge_i) - LP(edge_i+1), with LP(-inf) = 1 and LP(+inf) = 0.

    Two properties fall out of that construction, and both matter:

    * the curves sum to exactly 1, so an unprocessed split adds back up to the
      input signal (transparent bypass, sample aligned A/B),
    * any *partial* sum also collapses: bands a..b equal HP(edge_a) · LP(edge_b)
      to numerical precision. That lets one wide split serve several effects
      with different band edges instead of paying for an FFT pass each.

    A product form (HP·LP per band, then normalise) only has the first
    property; its partial sums are off by up to 10% where bands overlap, which
    is exactly the bass region.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    edges = sorted({round(float(np.clip(e, 20.0, sr * 0.45)), 4) for e in edges})
    # H(i) = lowpass magnitude at edge i, H(-1) = 0, H(N) = 1
    lps: List[np.ndarray] = [np.zeros_like(freqs)]
    for e in edges:
        lps.append(band_magnitude(Band("lowpass", f0=e, q=0.7071, order=order), freqs, sr))
    lps.append(np.ones_like(freqs))
    curves = [np.maximum(lps[i + 1] - lps[i], 0.0) for i in range(len(lps) - 1)]
    total = np.sum(curves, axis=0)
    total = np.where(total < 1e-9, 1.0, total)
    return [c / total for c in curves]


def split_bands(x: np.ndarray, sr: int, edges: Sequence[float], order: int = 4, nfft: int = 8192) -> List[np.ndarray]:
    """Zero-phase band split with ``sum(bands) == x`` (single STFT pass)."""
    from .util import spectral_process_multi

    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    curves = crossover_curves(freqs, sr, edges, order=order)

    def make(c: np.ndarray):
        def fn(_freqs: np.ndarray, spec: np.ndarray) -> np.ndarray:
            return spec * (c[:, None] if spec.ndim == 3 else c)
        return fn

    return spectral_process_multi(x, sr, [make(c) for c in curves], nfft=nfft)


@dataclass
class BandSettings:
    low_hz: float = -np.inf
    high_hz: float = np.inf
    comp: CompSettings = field(default_factory=CompSettings)
    gain_db: float = 0.0
    enabled: bool = True
    name: str = ""

    def to_dict(self) -> dict:
        return {"low_hz": None if not np.isfinite(self.low_hz) else float(self.low_hz),
                "high_hz": None if not np.isfinite(self.high_hz) else float(self.high_hz),
                "comp": self.comp.to_dict(), "gain_db": float(self.gain_db),
                "enabled": bool(self.enabled), "name": self.name}


@dataclass
class MultibandSettings:
    edges: List[float] = field(default_factory=lambda: [110.0, 400.0, 2500.0])
    bands: List[BandSettings] = field(default_factory=list)
    order: int = 4

    def resolved_bands(self) -> List[BandSettings]:
        lows = [-np.inf] + list(self.edges)
        highs = list(self.edges) + [np.inf]
        names = ["Sub / Bass", "Low-Mid", "Mid", "High", "Air"]
        out: List[BandSettings] = []
        for i, (lo, hi) in enumerate(zip(lows, highs)):
            b = self.bands[i] if i < len(self.bands) else BandSettings(comp=CompSettings())
            b.low_hz, b.high_hz = lo, hi
            b.name = b.name or (names[i] if i < len(names) else f"Band {i + 1}")
            out.append(b)
        return out

    def to_dict(self) -> dict:
        return {"edges": [float(e) for e in self.edges], "order": int(self.order),
                "bands": [b.to_dict() for b in self.resolved_bands()]}


def multiband(x: np.ndarray, sr: int, settings: MultibandSettings, nfft: int = 8192) -> np.ndarray:
    """Multiband dynamics + static per-band gain."""
    x = as_stereo(np.asarray(x, dtype=np.float64))
    bands = settings.resolved_bands()
    if not any(b.enabled and (b.comp.ratio > 1.001 or abs(b.gain_db) > 1e-6) for b in bands):
        return x
    parts = split_bands(x, sr, settings.edges, order=settings.order, nfft=nfft)
    out = np.zeros_like(x)
    for part, bs in zip(parts, bands):
        y = part
        if bs.enabled:
            if bs.comp.ratio > 1.001:
                y = compress(y, sr, bs.comp)
            if abs(bs.gain_db) > 1e-6:
                y = y * from_db(bs.gain_db)
        out += y
    return out


# ------------------------------------------------------------- true peak / limit
_FILTER_CACHE: dict[tuple, np.ndarray] = {}


def _interp_filter(up: int, ntaps_per_phase: int = 24, beta: float = 6.0) -> np.ndarray:
    """Band-limited interpolation filter for true-peak oversampling (cached)."""
    key = (up, ntaps_per_phase, beta)
    h = _FILTER_CACHE.get(key)
    if h is None:
        h = (firwin(2 * ntaps_per_phase * up + 1, 1.0 / up, window=("kaiser", beta)) * up).astype(np.float32)
        _FILTER_CACHE[key] = h
    return h


def true_peak_envelope(x: np.ndarray, sr: int, factor: int = 4, chunk_sec: float = 8.0) -> np.ndarray:
    """Per-sample true-peak estimate (ITU-R BS.1770 style, band-limited oversampling)."""
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    x = x.astype(np.float32)          # peak detection is fine in float32, 2x faster
    n, ch = x.shape
    factor = int(max(2, factor))
    h = _interp_filter(factor)
    ctx = (len(h) - 1) // (2 * factor) + 1
    chunk = max(factor * 512, int(chunk_sec * sr))
    out = np.zeros((n, ch), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        lo, hi = max(0, start - ctx), min(n, stop + ctx)
        seg = x[lo:hi]
        os_seg = upfirdn(h, seg, up=factor, down=1, axis=0)
        skip = (start - lo) * factor + (len(h) - 1) // 2
        want = (stop - start) * factor
        body = os_seg[skip : skip + want]
        if body.shape[0] < want:
            body = np.pad(body, ((0, want - body.shape[0]), (0, 0)), mode="edge")
        out[start:stop] = np.abs(body).reshape(-1, factor, ch).max(axis=1)
    return out


def true_peak(x: np.ndarray, sr: int, factor: int = 4) -> float:
    """True peak in dBTP."""
    env = true_peak_envelope(x, sr, factor=factor)
    return float(db(np.max(env)) if env.size else -np.inf)


@dataclass
class LimiterSettings:
    ceiling_db: float = -1.0
    attack_ms: float = 1.0
    release_ms: float = 90.0
    lookahead_ms: float = 6.0
    true_peak: bool = True
    oversample: int = 4
    block_ms: float = 0.5

    def to_dict(self) -> dict:
        return {"ceiling_db": float(self.ceiling_db), "attack_ms": float(self.attack_ms),
                "release_ms": float(self.release_ms), "lookahead_ms": float(self.lookahead_ms),
                "true_peak": bool(self.true_peak), "oversample": int(self.oversample),
                "block_ms": float(self.block_ms)}


@dataclass
class LimitResult:
    audio: np.ndarray
    gain_db: np.ndarray
    attenuation_max_db: float
    est_true_peak_db: float


def limit(x: np.ndarray, sr: int, s: Optional[LimiterSettings] = None) -> LimitResult:
    """Lookahead true-peak limiter that keeps the timeline intact.

    A real-time limiter delays the audio to gain computation time. Offline we
    simply let the gain curve *look into the future* (max over the lookahead
    window) and never shift the signal – which keeps the rendered file sample
    aligned with the original, so the A/B comparison stays honest.
    """
    s = s or LimiterSettings()
    x = as_stereo(np.asarray(x, dtype=np.float64))
    n = x.shape[0]
    block = max(1, int(round(s.block_ms * 1e-3 * sr)))
    env = true_peak_envelope(x, sr, factor=int(s.oversample)) if (s.true_peak and s.oversample > 1) else np.abs(x)
    env_db = db(block_detector(env, block=block, mode="max"))
    env_db = np.max(env_db, axis=1, keepdims=True) if env_db.ndim > 1 else env_db[:, None]
    att = np.maximum(env_db - s.ceiling_db, 0.0)
    la_blocks = max(0, int(round(s.lookahead_ms * 1e-3 * sr / block)))
    if la_blocks > 0:
        padded = np.pad(att, ((0, la_blocks), (0, 0)), mode="edge")
        att = np.lib.stride_tricks.sliding_window_view(padded[:, 0], la_blocks + 1)[: att.shape[0]].max(axis=1)[:, None]
    a = coef_from_time(max(s.attack_ms, 0.02) * 1e-3, sr / block)
    r = coef_from_time(max(s.release_ms, 5.0) * 1e-3, sr / block)
    # pre-roll so the very first transient is caught as well (a limiter must not
    # start at unity gain)
    pre = min(4000, la_blocks + int(np.ceil(8.0 / max(1e-6, 1.0 - a))) + 2)
    att_pre = np.concatenate([np.full((pre,), float(att[0, 0])), att[:, 0]])
    att = ar_envelope(att_pre, a, r)[pre:][:, None]
    gain = np.clip(expand_to_rate(from_db(-att), n, block=block), 1e-4, 1.0)
    y = x * gain
    att_full = expand_to_rate(att, n, block=block)
    est_tp = float(np.max(db(env) - att_full)) if n else -np.inf
    return LimitResult(
        audio=y,
        gain_db=20.0 * np.log10(np.maximum(gain, 1e-6)),
        attenuation_max_db=float(np.max(att)) if att.size else 0.0,
        est_true_peak_db=est_tp,
    )


def clip_guard(x: np.ndarray, ceiling: float = 0.9995) -> np.ndarray:
    """Hard guard so nothing ever leaves the pipeline above full scale."""
    x = np.asarray(x, dtype=np.float64)
    p = float(np.max(np.abs(x))) if x.size else 0.0
    return x * (ceiling / p) if p > ceiling else x


__all__ = [
    "BandSettings", "CompSettings", "LimitResult", "LimiterSettings", "MultibandSettings",
    "clip_guard", "compress", "crossover_curves", "gain_computer", "limit", "multiband",
    "split_bands", "true_peak", "true_peak_envelope",
]
