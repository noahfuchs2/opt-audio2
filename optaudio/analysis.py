"""Objective measurements for the UI, the CLI report and the quality gate.

Everything here is deliberately *measurable* – there is no magic "quality
score". You get loudness, dynamics, true peak, bandwidth, clipping, stereo
image and band energies, before and after, so you can judge an enhancement
yourself (and argue with it).

One averaged spectrum is computed per call and reused by every spectral
measurement, which keeps a full 4-minute analysis around a second.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .dsp.eq import measured_levels, target_curve
from .dsp.loudness import block_loudness, measure_loudness
from .dsp.repair import detect_bandwidth, find_clipping
from .dsp.util import (EPS, as_stereo, db, ensure_2d, power_spectrum_mean,
                       third_octave_frequencies, third_octave_levels)

#: frequency bands the UI shows as a bar chart
BANDS = [
    ("sub", 20.0, 60.0),
    ("bass", 60.0, 150.0),
    ("low_mid", 150.0, 400.0),
    ("mid", 400.0, 1200.0),
    ("presence", 1200.0, 4000.0),
    ("treble", 4000.0, 9000.0),
    ("air", 9000.0, 20000.0),
]

BAND_LABELS = {
    "sub": "Sub 20-60", "bass": "Bass 60-150", "low_mid": "Low mid 150-400",
    "mid": "Mid 0.4-1.2k", "presence": "Presence 1.2-4k", "treble": "Treble 4-9k",
    "air": "Air 9-20k",
}


class Spectrum:
    """One averaged power spectrum, reused by all spectral measurements."""

    def __init__(self, x: np.ndarray, sr: int, nfft: int = 16384):
        mono = ensure_2d(np.asarray(x, dtype=np.float64)).mean(axis=1)
        self.nfft = int(nfft)
        self.sr = int(sr)
        self.avg = power_spectrum_mean(mono, sr, nfft=nfft, hop=nfft // 2)
        self.freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
        self.db = 10.0 * np.log10(np.maximum(self.avg, 1e-18))

    def band_db(self, f_lo: float, f_hi: float) -> float:
        m = (self.freqs >= f_lo) & (self.freqs < min(f_hi, self.sr / 2.0))
        if not m.any():
            return -160.0
        return float(10.0 * np.log10(max(float(self.avg[m].mean()), 1e-18)))

    def broadband_db(self) -> float:
        m = (self.freqs >= 20.0) & (self.freqs < self.sr / 2.0 * 0.995)
        return float(10.0 * np.log10(max(float(self.avg[m].mean()), 1e-18)))

    def thirds_db(self) -> np.ndarray:
        return third_octave_levels(self.avg, self.freqs)

    def log_spectrum(self, points: int = 192, f_min: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
        """1/12-octave smoothed spectrum on a log grid (for the overlay chart)."""
        from scipy.ndimage import uniform_filter1d

        avg = uniform_filter1d(self.avg, size=max(1, self.nfft // 512), mode="nearest")
        grid = np.geomspace(max(f_min, 10.0), self.sr / 2 * 0.995, int(points))
        idx_lo = np.searchsorted(self.freqs, grid / 2 ** (1 / 12))
        idx_hi = np.maximum(np.searchsorted(self.freqs, grid * 2 ** (1 / 12)), idx_lo + 1)
        out = np.empty(grid.shape)
        for i in range(grid.size):
            lo, hi = idx_lo[i], min(idx_hi[i], avg.size)
            out[i] = 10.0 * math.log10(max(float(avg[lo:hi].mean()), 1e-18)) if hi > lo else -160.0
        return grid, out


def band_energy_db(x: np.ndarray, sr: int, f_lo: float, f_hi: float, nfft: int = 16384) -> float:
    """Mean power inside a band in dB (absolute scale, for reports/tests)."""
    return Spectrum(x, sr, nfft=nfft).band_db(f_lo, f_hi)


def log_spectrum(x: np.ndarray, sr: int, points: int = 192, nfft: int = 16384,
                 f_min: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
    return Spectrum(x, sr, nfft=nfft).log_spectrum(points, f_min)


def waveform_peaks(x: np.ndarray, points: int = 1600) -> Dict[str, Any]:
    """Min/max envelope per bucket, for the waveform view."""
    x = ensure_2d(np.asarray(x, dtype=np.float64))
    n = x.shape[0]
    if n == 0:
        return {"min": [], "max": [], "min_r": [], "max_r": [], "block": 1}
    points = int(min(max(points, 16), 8000))
    block = max(1, n // points)
    m = (n // block) * block
    y = x[:m].reshape(-1, block, x.shape[1])
    lo, hi = y.min(axis=1), y.max(axis=1)
    r = 1 if x.shape[1] >= 2 else 0
    return {"min": [round(float(v), 5) for v in lo[:, 0]], "max": [round(float(v), 5) for v in hi[:, 0]],
            "min_r": [round(float(v), 5) for v in lo[:, r]], "max_r": [round(float(v), 5) for v in hi[:, r]],
            "block": block}


def loudness_curve(x: np.ndarray, sr: int, step_s: float = 0.25) -> Tuple[List[float], List[float]]:
    """1-second-gated loudness over time, for the UI meter strip."""
    l, times = block_loudness(x, sr, block_s=1.0, step_s=step_s)
    return ([round(float(t), 3) for t in times],
            [round(float(v), 2) if np.isfinite(v) else -70.0 for v in l])


def stereo_metrics(x: np.ndarray) -> Dict[str, float]:
    x = as_stereo(np.asarray(x, dtype=np.float64))
    l, r = x[:, 0], x[:, 1]
    el, er = float((l ** 2).sum()), float((r ** 2).sum())
    corr = float((l * r).sum() / (math.sqrt(el * er) + EPS))
    mid, side = (l + r) / 2.0, (l - r) / 2.0
    em, es = float((mid ** 2).sum()), float((side ** 2).sum())
    return {
        "correlation": round(corr, 4),
        "side_mid_db": round(10.0 * math.log10(max(es, EPS) / max(em, EPS)), 2),
        "balance_db": round(10.0 * math.log10(max(el, EPS) / max(er, EPS)), 2),
        "width_percent": round(100.0 * math.sqrt(max(es, 0.0))
                               / (math.sqrt(max(em, EPS)) + math.sqrt(max(es, EPS))), 1),
    }


def _num(value: Any, digits: int = 2) -> Optional[float]:
    """JSON-safe rounded float, or None for -inf / nan (silence, gated blocks)."""
    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v):
        return None
    return round(v, digits)


def measure(x: np.ndarray, sr: int, quick: bool = False,
            target_curve_name: str = "harman_like") -> Dict[str, Any]:
    """Full metric set for one signal (called for the original *and* the render)."""
    x = ensure_2d(np.asarray(x, dtype=np.float64))
    n = x.shape[0]
    spec = Spectrum(x, sr, nfft=8192 if quick else 16384)
    loud = measure_loudness(x, sr, tp_factor=2 if quick else 4)
    _mask, clip = find_clipping(x, threshold_db=-0.3)
    st = stereo_metrics(x) if x.shape[1] >= 2 else {
        "correlation": 1.0, "side_mid_db": -60.0, "balance_db": 0.0, "width_percent": 0.0}
    centers = third_octave_frequencies()
    thirds = spec.thirds_db()
    grid, logspec = spec.log_spectrum(points=120 if quick else 192)
    bw, bandlimited = detect_bandwidth(x, sr, avg=spec.avg, freqs=spec.freqs)
    bb = spec.broadband_db()
    bands = {name: round(spec.band_db(lo, hi) - bb, 2) for name, lo, hi in BANDS}
    meas = measured_levels(spec.avg, spec.freqs, centers)
    tgt = target_curve(target_curve_name, centers)
    mid = (centers >= 200) & (centers <= 6300)
    audible = meas > (float(np.max(meas)) - 50)
    off = float(np.median(meas[mid] - tgt[mid])) if mid.any() else 0.0
    dev = meas - off - tgt
    sel = audible & mid
    dev_rms = float(np.sqrt(np.mean(dev[sel] ** 2))) if sel.any() else 0.0
    rms_v = float(np.sqrt(np.mean(x ** 2)))
    peak_v = float(np.max(np.abs(x)))
    return {
        "duration_s": round(n / float(sr), 3) if sr else 0.0,
        "sample_rate": int(sr),
        "channels": int(x.shape[1]),
        "lufs_i": _num(loud.lufs_i),
        "lufs_s_max": _num(loud.lufs_s_max),
        "lra": _num(loud.lra),
        "true_peak_db": _num(loud.true_peak_db),
        "sample_peak_db": _num(db(peak_v)),
        "rms_db": _num(db(rms_v)),
        "crest_db": _num(db(peak_v) - db(rms_v)),
        "plr": _num(loud.plr),
        "bandwidth_hz": round(float(bw), 0),
        "bandlimited": bool(bandlimited),
        "bandwidth_percent": round(100.0 * float(bw) / (sr / 2.0), 1),
        "clipping": clip.to_dict(),
        "stereo": st,
        "bands_db": bands,
        "thirds_db": [round(float(v), 2) for v in thirds],
        "thirds_hz": [float(v) for v in centers],
        "target_deviation_db": round(dev_rms, 2),
        "target_curve": target_curve_name,
        "spectrum_hz": [round(float(v), 1) for v in grid],
        "spectrum_db": [round(float(v), 2) for v in logspec],
        "dc_db": _num(float(db(np.abs(np.mean(x, axis=0)).max() + EPS))),
        "peaks": waveform_peaks(x, points=900 if quick else 1600),
    }


def _delta(a: Optional[float], b: Optional[float], digits: int = 2) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(float(b) - float(a), digits)


def compare(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Deltas shown next to the A/B player ("what did this actually do?")."""
    sb, sa = before.get("stereo") or {}, after.get("stereo") or {}
    thirds_b = np.asarray(before.get("thirds_db") or [], dtype=np.float64)
    thirds_a = np.asarray(after.get("thirds_db") or [], dtype=np.float64)
    bands_delta = {k: round(float(sa2) - float(sb2), 2)
                   for k, sb2 in (before.get("bands_db") or {}).items()
                   for sa2 in [(after.get("bands_db") or {}).get(k, sb2)]}
    notes: List[str] = []
    cb = (before.get("clipping") or {}).get("clipped_samples", 0)
    ca = (after.get("clipping") or {}).get("clipped_samples", 0)
    if cb and ca < cb:
        notes.append(f"repaired {int(cb - ca)} clipped samples")
    if not ca and cb:
        notes.append("no clipping left")
    elif ca > cb:
        notes.append(f"WARNING: {int(ca - cb)} new clipped samples")
    if after.get("bandwidth_hz") and before.get("bandwidth_hz") and \
            after["bandwidth_hz"] > before["bandwidth_hz"] * 1.05:
        notes.append(f"bandwidth {before['bandwidth_hz'] / 1000:.1f} -> {after['bandwidth_hz'] / 1000:.1f} kHz")
    if sa.get("width_percent", 0) > sb.get("width_percent", 0) + 1.0:
        notes.append(f"stereo width {sb.get('width_percent', 0):.0f}% -> {sa.get('width_percent', 0):.0f}%")
    if sa.get("correlation") is not None and sa["correlation"] < -0.2:
        notes.append("WARNING: strongly out-of-phase (mono playback will cancel)")
    d_tp = _delta(before.get("true_peak_db"), after.get("true_peak_db"))
    if d_tp is not None and after.get("true_peak_db") is not None and after["true_peak_db"] > -1.0:
        notes.append("WARNING: true peak above -1 dBTP")
    return {
        "lufs_i": _delta(before.get("lufs_i"), after.get("lufs_i")),
        "lra": _delta(before.get("lra"), after.get("lra")),
        "true_peak_db": d_tp,
        "bandwidth_hz": _delta(before.get("bandwidth_hz"), after.get("bandwidth_hz"), 0),
        "crest_db": _delta(before.get("crest_db"), after.get("crest_db")),
        "target_deviation_db": _delta(before.get("target_deviation_db"), after.get("target_deviation_db")),
        "correlation": _delta(sb.get("correlation"), sa.get("correlation"), 3),
        "width_percent": _delta(sb.get("width_percent"), sa.get("width_percent"), 1),
        "side_mid_db": _delta(sb.get("side_mid_db"), sa.get("side_mid_db")),
        "clipped_samples": int(ca) - int(cb),
        "bands_db": bands_delta,
        "thirds_delta_db": ([round(float(v), 2) for v in (thirds_a - thirds_b)]
                            if thirds_a.size == thirds_b.size and thirds_a.size else []),
        "notes": notes,
    }


__all__ = ["BANDS", "BAND_LABELS", "Spectrum", "band_energy_db", "compare", "log_spectrum",
           "loudness_curve", "measure", "stereo_metrics", "waveform_peaks"]
