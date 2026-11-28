"""Tone shaping: bass (the ULT part), harmonics, air, tape glue.

The Sony WH-ULT900N already moves a lot of air, so "more bass" is the wrong
knob. What actually reads as *better* bass on a closed back headphone is:

* a controlled low shelf (level, not boom),
* multiband dynamics on the bass band so every kick hits equally hard,
* harmonics of the bass (the MaxxBass trick) – the ear reconstructs a deeper
  fundamental from them, so the bass gains definition and survives quiet
  listening levels,
* an optional sub-octave synthesiser for tracks that simply have no content
  below 45 Hz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from scipy.signal import butter, sosfiltfilt

from .dynamics import CompSettings, compress, split_bands
from .eq import Band, apply_bands
from .util import (EPS, as_stereo, block_detector, coef_from_time, db, expand_to_rate, from_db,
                   one_pole, soft_clip)


@dataclass
class ToneSettings:
    bass_db: float = 0.0            # static low shelf
    bass_freq_hz: float = 95.0
    bass_punch: float = 0.0         # 0..1 dynamic control of the bass band
    bass_punch_threshold_db: float = -26.0
    bass_drive: float = 0.0         # 0..1 harmonic bass enhancement
    bass_drive_low_hz: float = 45.0
    bass_drive_high_hz: float = 170.0
    sub_amount: float = 0.0         # 0..1 experimental sub-octave synth
    sub_low_hz: float = 28.0
    sub_high_hz: float = 120.0
    presence_db: float = 0.0        # 2.8 kHz lift (vocal clarity)
    air_db: float = 0.0             # static high shelf
    air_freq_hz: float = 9500.0
    exciter: float = 0.0            # 0..1 harmonic "air" generator
    exciter_freq_hz: float = 5200.0
    saturation: float = 0.0         # 0..1 tape style glue
    tilt_db: float = 0.0            # global spectral tilt (+ = brighter)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ToneSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s

    def is_active(self) -> bool:
        return any([
            abs(self.bass_db) > 1e-3, self.bass_punch > 1e-3, self.bass_drive > 1e-3,
            self.sub_amount > 1e-3, abs(self.presence_db) > 1e-3, abs(self.air_db) > 1e-3,
            self.exciter > 1e-3, self.saturation > 1e-3, abs(self.tilt_db) > 1e-3,
        ])


# ------------------------------------------------------------------- bass
def _hp_zero_phase(x: np.ndarray, sr: int, f0: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth high-pass.

    Used for the *additive* harmonic layers: they are new content, so linear
    phase is not required – but zero phase is, so the layer stays sample
    aligned with the dry signal. Costs a tenth of an FFT pass.
    """
    sos = butter(int(order), float(np.clip(f0 / (sr / 2.0), 1e-4, 0.98)), btype="high", output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=0)


def _asym_curve(u: np.ndarray, drive: float, bias: float) -> np.ndarray:
    """Level-preserving soft clipper with a bias -> even *and* odd harmonics."""
    b = float(bias)
    slope0 = drive * (1.0 - math.tanh(drive * b) ** 2)
    return (np.tanh(drive * (u + b)) - math.tanh(drive * b)) / max(slope0, EPS)


def bass_harmonics(x: np.ndarray, sr: int, amount: float, low_hz: float = 45.0, high_hz: float = 170.0,
                   drive: float = 2.6, warmth: float = 0.35,
                   band: Optional[np.ndarray] = None) -> np.ndarray:
    """Add harmonics of the bass band so the fundamental reads deeper/louder.

    A pure tanh would only make odd harmonics; the small bias adds the 2nd
    harmonic, which is the one the ear actually uses to "hear" a deeper
    fundamental than the driver reproduces.
    """
    if amount <= 0.001:
        return np.zeros_like(x)
    x = as_stereo(x)
    if band is None:
        band = split_bands(x, sr, [low_hz, high_hz])[1]
    p = float(np.max(np.abs(band)))
    if p < 1e-4:
        return np.zeros_like(x)
    scaled = band / p
    shaped = _asym_curve(scaled, drive, float(warmth))
    harm = shaped - scaled
    harm = harm - np.mean(harm, axis=0, keepdims=True)
    # only keep what is genuinely above the band (new harmonics)
    harm = _hp_zero_phase(harm, sr, high_hz * 0.92)
    # keep the added energy in check and let it follow the bass envelope
    env = expand_to_rate(block_detector(np.abs(band), block=256, mode="rms"), x.shape[0], block=256)
    env = env / max(float(np.max(env)), EPS)
    if env.ndim == 1:
        env = env[:, None]
    elif env.shape[1] != harm.shape[1]:
        env = env.mean(axis=1, keepdims=True)
    return harm * p * float(np.clip(amount, 0.0, 1.0)) * 0.55 * env


def sub_octave(x: np.ndarray, sr: int, amount: float, low_hz: float = 28.0, high_hz: float = 120.0,
               gate_db: float = -34.0, band: Optional[np.ndarray] = None) -> np.ndarray:
    """Experimental sub-octave synthesiser (analogue frequency divider style).

    Flips the polarity of the bass waveform once per cycle, which creates a
    component at f/2, then low-passes and gates it. Adds real weight below
    45 Hz for tracks that have none. Keep the amount small.
    """
    if amount <= 0.001:
        return np.zeros_like(x)
    x = as_stereo(x)
    if band is None:
        band = split_bands(x, sr, [low_hz, high_hz * 1.5])[1]
    env = expand_to_rate(block_detector(np.abs(band), block=256, mode="rms"), x.shape[0], block=256)
    env_db = db(env)
    gate = np.clip((env_db - (float(np.max(env_db)) + gate_db)) / 6.0, 0.0, 1.0)
    corner = float(min(high_hz * 0.62, low_hz * 2.7))
    out = np.zeros_like(x)
    for c in range(x.shape[1]):
        b = band[:, c]
        sgn = np.sign(b)
        sgn[sgn == 0] = 1.0
        cross = (sgn[1:] > 0) & (sgn[:-1] < 0)
        idx = np.flatnonzero(cross) + 1
        if idx.size < 4:
            continue
        toggle = np.zeros(b.shape[0])
        toggle[idx] = 1.0
        flip = (np.cumsum(toggle).astype(np.int64) % 2).astype(np.float64)
        out[:, c] = (b * (1.0 - 2.0 * flip)) * gate[:, c]
    # one zero-phase IIR lowpass for all channels (a synthesised sub tone does
    # not need linear phase, and sosfiltfilt keeps it sample aligned for free)
    sos = butter(8, min(corner, sr * 0.45) / (sr / 2.0), btype="low", output="sos")
    out = sosfiltfilt(sos, out, axis=0)
    peak = float(np.max(np.abs(out)))
    if peak > EPS:
        ref = float(np.max(np.abs(band)))
        out = out / peak * ref * 0.85
    return out * float(np.clip(amount, 0.0, 1.0))


def bass_punch(x: np.ndarray, sr: int, amount: float, threshold_db: float = -26.0,
               corner_hz: float = 135.0, low: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """Dynamic control of the bass band: even, hard-hitting low end."""
    if amount <= 0.001:
        return np.zeros_like(x), 0.0
    x = as_stereo(x)
    if low is None:
        low = split_bands(x, sr, [corner_hz])[0]
    a = float(np.clip(amount, 0.0, 1.0))
    comp = CompSettings(threshold_db=threshold_db, ratio=1.0 + 5.0 * a, knee_db=4.0,
                        attack_ms=6.0 - 4.0 * a, release_ms=180.0, detector="peak",
                        mix=0.35 + 0.5 * a)
    y = compress(low, sr, comp)
    # constant-RMS makeup: the band keeps its level, only the *dynamic spread*
    # inside it shrinks -> reads as tight punch instead of "bass turned down"
    ri = float(np.sqrt(np.mean(low ** 2)) + EPS)
    ro = float(np.sqrt(np.mean(y ** 2)) + EPS)
    y = y * (ri / ro) * from_db(0.8 * a)
    diff = y - low
    spread_before = float(np.std(db(block_detector(np.abs(low), block=512, mode="rms") + EPS)))
    spread_after = float(np.std(db(block_detector(np.abs(y), block=512, mode="rms") + EPS)))
    return diff, spread_before - spread_after


# ------------------------------------------------------------------- air
def exciter(x: np.ndarray, sr: int, amount: float, freq_hz: float = 5200.0, drive: float = 3.0,
            band: Optional[np.ndarray] = None) -> np.ndarray:
    """Harmonic 'air': distort the midrange, keep only what lands above ``freq_hz``."""
    if amount <= 0.001:
        return np.zeros_like(x)
    x = as_stereo(x)
    if band is None:
        lo = max(300.0, freq_hz * 0.28)
        band = split_bands(x, sr, [lo, freq_hz])[1]
    p = float(np.max(np.abs(band)))
    if p < 1e-4:
        return np.zeros_like(x)
    scaled = band / p
    harm = soft_clip(scaled, drive=drive) - scaled
    harm = _hp_zero_phase(harm, sr, freq_hz * 0.95)
    return harm * p * float(np.clip(amount, 0.0, 1.0)) * 0.5


# --------------------------------------------------------------- saturation
def saturate(x: np.ndarray, sr: int, amount: float, bias: float = 0.06) -> np.ndarray:
    """Tape style soft saturation (mostly even harmonics), level preserving."""
    if amount <= 0.001:
        return np.asarray(x, dtype=np.float64)
    x = as_stereo(np.asarray(x, dtype=np.float64))
    a = float(np.clip(amount, 0.0, 1.0))
    drive = 1.0 + 4.0 * a
    b = float(bias) * a
    slope0 = drive * (1.0 - math.tanh(b) ** 2)
    y = (np.tanh(x * drive + b) - math.tanh(b)) / max(slope0, EPS)
    y = y - np.mean(y, axis=0, keepdims=True)          # remove the bias DC
    mix = 0.35 + 0.65 * a
    out = x * (1.0 - mix) + y * mix
    # keep the RMS stable so the effect is timbre, not loudness
    ri = float(np.sqrt(np.mean(x ** 2)) + EPS)
    ro = float(np.sqrt(np.mean(out ** 2)) + EPS)
    return out * (ri / ro)


# ------------------------------------------------------------------ top level
@dataclass
class ToneReport:
    bass_punch_gain_db: float = 0.0
    harmonics_added_db: float = 0.0
    sub_added_db: float = 0.0
    exciter_added_db: float = 0.0
    saturation: float = 0.0

    def to_dict(self) -> dict:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def apply_tone(x: np.ndarray, sr: int, s: Optional[ToneSettings] = None,
               report: Optional[ToneReport] = None) -> np.ndarray:
    """Run the whole tone stage. Everything additive is summed once at the end."""
    s = s or ToneSettings()
    x = as_stereo(np.asarray(x, dtype=np.float64))
    if report is None:
        report = ToneReport()
    if not s.is_active():
        return x
    y = x
    add = np.zeros_like(x)

    # One shared crossover for every band based effect. The sub-bands telescope
    # (band_i = LP(i+1) - LP(i)), so summing adjacent parts is *exactly* the
    # band a dedicated split would produce – at a fraction of the FFT cost.
    wanted = {}
    if s.bass_drive > 0:
        wanted["harm"] = (s.bass_drive_low_hz, s.bass_drive_high_hz)
    if s.sub_amount > 0:
        wanted["sub"] = (s.sub_low_hz, s.sub_high_hz * 1.5)
    if s.bass_punch > 0:
        wanted["punch"] = (0.0, 135.0)
    if s.exciter > 0:
        wanted["exc"] = (max(300.0, s.exciter_freq_hz * 0.28), s.exciter_freq_hz)
    edges = sorted({round(float(e), 4) for lo, hi in wanted.values() for e in (lo, hi)
                    if 8.0 < float(e) < sr * 0.45})
    parts = split_bands(y, sr, edges) if edges else []
    eidx = {e: i for i, e in enumerate(edges)}

    def band_slice(lo: float, hi: float):
        lo, hi = round(float(lo), 4), round(float(hi), 4)
        if lo not in eidx or hi not in eidx or eidx[lo] >= eidx[hi]:
            return None
        sel = parts[eidx[lo] + 1 : eidx[hi] + 1]
        return sel[0] if len(sel) == 1 else np.sum(sel, axis=0)

    def below(f: float):
        f = round(float(f), 4)
        if f not in eidx:
            return None
        sel = parts[: eidx[f] + 1]
        return sel[0] if len(sel) == 1 else np.sum(sel, axis=0)

    ref = db(np.sqrt(np.mean(y ** 2)) + EPS)
    if s.bass_drive > 0:
        h = bass_harmonics(y, sr, s.bass_drive, s.bass_drive_low_hz, s.bass_drive_high_hz,
                           band=band_slice(*wanted["harm"]) if "harm" in wanted else None)
        add += h
        report.harmonics_added_db = float(db(np.sqrt(np.mean(h ** 2)) + EPS) - ref)
    if s.sub_amount > 0:
        sub = sub_octave(y, sr, s.sub_amount, s.sub_low_hz, s.sub_high_hz,
                         band=band_slice(*wanted["sub"]) if "sub" in wanted else None)
        add += sub
        report.sub_added_db = float(db(np.sqrt(np.mean(sub ** 2)) + EPS) - ref)
    if s.bass_punch > 0:
        diff, gain = bass_punch(y, sr, s.bass_punch, s.bass_punch_threshold_db,
                                low=below(135.0) if "punch" in wanted else None)
        add += diff
        report.bass_punch_gain_db = gain
    if s.exciter > 0:
        ex = exciter(y, sr, s.exciter, s.exciter_freq_hz,
                     band=band_slice(*wanted["exc"]) if "exc" in wanted else None)
        add += ex
        report.exciter_added_db = float(db(np.sqrt(np.mean(ex ** 2)) + EPS) - ref)
    y = y + add

    bands = []
    if abs(s.bass_db) > 1e-3:
        bands.append(Band("lowshelf", f0=float(s.bass_freq_hz), gain_db=float(s.bass_db), q=0.707))
    if abs(s.presence_db) > 1e-3:
        bands.append(Band("peak", f0=2800.0, gain_db=float(s.presence_db), q=1.1))
    if abs(s.air_db) > 1e-3:
        bands.append(Band("highshelf", f0=float(s.air_freq_hz), gain_db=float(s.air_db), q=0.707))
    if abs(s.tilt_db) > 1e-3:
        from .eq import tilt_bands

        bands.extend(tilt_bands(float(s.tilt_db), pivot=800.0, sr=sr))
    if bands:
        y = apply_bands(y, sr, bands)
    if s.saturation > 0:
        y = saturate(y, sr, s.saturation)
        report.saturation = float(s.saturation)
    return y


__all__ = [
    "ToneReport", "ToneSettings", "apply_tone", "bass_harmonics", "bass_punch", "exciter",
    "saturate", "sub_octave",
]
