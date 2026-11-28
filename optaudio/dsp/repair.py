"""Source repair for lossy rips: declip, bandwidth extension, denoise, de-hum.

YouTube audio (Opus/AAC ~128k, or MP3 transcodes) is band-limited and often
slightly clipped or noisy. None of this can *invent* what the codec threw
away, but it can remove the audible damage and restore the "air" on top,
which is the difference between "sounds like a YouTube rip" and "sounds like
a record".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from scipy.signal import butter, sosfiltfilt

from .dynamics import split_bands
from .eq import Band, apply_bands, apply_curve, biquad_coeffs
from .util import (EPS, ar_envelope, as_stereo, block_detector, coef_from_time, db, expand_to_rate,
                   from_db, power_spectrum_mean, soft_clip, spectral_process)


def runs_from_mask(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) / end (exclusive) indices of every True run."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not mask.any():
        return np.array([], dtype=int), np.array([], dtype=int)
    d = np.diff(mask.astype(np.int8))
    starts = np.flatnonzero(d == 1) + 1
    ends = np.flatnonzero(d == -1) + 1
    if mask[0]:
        starts = np.concatenate([[0], starts])
    if mask[-1]:
        ends = np.concatenate([ends, [mask.size]])
    return starts.astype(int), ends.astype(int)


# ------------------------------------------------------------------- declip
@dataclass
class ClipReport:
    threshold_db: float
    clipped_samples: int
    clipped_percent: float
    runs: int
    longest_run: int
    max_reconstruction_db: float = 0.0

    def to_dict(self) -> dict:
        return {"threshold_db": round(self.threshold_db, 2), "clipped_samples": int(self.clipped_samples),
                "clipped_percent": round(self.clipped_percent, 4), "runs": int(self.runs),
                "longest_run": int(self.longest_run),
                "max_reconstruction_db": round(self.max_reconstruction_db, 2)}


def find_clipping(x: np.ndarray, threshold_db: float = -0.3, min_run: int = 2) -> Tuple[np.ndarray, ClipReport]:
    """Boolean mask of clipped samples + a report."""
    x = np.asarray(x, dtype=np.float64)
    mono = np.max(np.abs(x), axis=1) if x.ndim > 1 else np.abs(x)
    thr = float(from_db(threshold_db))
    hot = mono >= thr
    # also treat "stuck" runs (identical consecutive values near full scale) as clipping
    if x.ndim > 1:
        same = np.all(np.abs(np.diff(x, axis=0)) < 1e-6, axis=1)
    else:
        same = np.abs(np.diff(x)) < 1e-6
    same = np.concatenate([same, [False]]) & (mono >= thr * 0.985)
    hot = hot | same
    if not hot.any():
        return hot, ClipReport(threshold_db, 0, 0.0, 0, 0)
    starts, ends = runs_from_mask(hot)
    runs = ends - starts
    keep = runs >= min_run
    mask = np.zeros_like(hot)
    for s, e in zip(starts[keep], ends[keep]):
        mask[s:e] = True
    return mask, ClipReport(threshold_db, int(mask.sum()), 100.0 * float(mask.mean()),
                            int(keep.sum()), int(runs[keep].max()) if keep.any() else 0)


def _solve_arc_u(run_len: int, slope: float, level: float, sr: int) -> Optional[float]:
    """Solve for the clipping angle of a sine arc (see :func:`declip`)."""
    if run_len < 2 or slope <= EPS or level <= EPS:
        return None
    ratio = slope / (level * sr * np.pi)  # = (2u/T)*tan(u)/pi  with T = run_len/sr
    lo, hi = 1e-4, np.pi / 2 - 1e-6
    f = lambda u: (2.0 * u / run_len) * np.tan(u) - slope / level
    if f(lo) > 0 or f(hi) < 0:
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def declip(x: np.ndarray, sr: int, threshold_db: float = -0.3, max_lift_db: float = 6.0,
           context: int = 64, min_run: int = 2) -> Tuple[np.ndarray, ClipReport]:
    """Reconstruct clipped peaks as sine arcs.

    For each clipped run we know the level it was cut at, how long the run is
    and how fast the signal was moving when it hit the ceiling. Assuming a
    locally sinusoidal peak, those three facts determine the *original*
    amplitude – which is what we re-synthesise (bounded by ``max_lift_db``).
    """
    x = np.asarray(x, dtype=np.float64).copy()
    if x.ndim == 1:
        x = x[:, None]
    mask, report = find_clipping(x, threshold_db, min_run=min_run)
    if not mask.any():
        return x, report
    thr = float(from_db(threshold_db))
    max_amp = thr * float(from_db(max_lift_db))
    n = x.shape[0]
    ch = x.shape[1]
    starts, ends = runs_from_mask(mask)
    lift_max = 0.0
    for s, e in zip(starts, ends):
        run = e - s
        if run <= 0 or run > sr // 4:      # absurdly long runs: leave them alone
            continue
        lo = max(0, s - context)
        hi = min(n, e + context)
        for c in range(ch):
            seg = x[:, c]
            sign = 1.0 if seg[s] >= 0 else -1.0
            level = abs(float(seg[s:e].mean()))
            left = seg[lo:s]
            right = seg[e:hi]
            if left.size >= 4 and right.size >= 4:
                slope_l = float(np.polyfit(np.arange(left.size), left, 1)[0]) * sign
                slope_r = -float(np.polyfit(np.arange(right.size), right, 1)[0]) * sign
                slope = max(abs(slope_l), abs(slope_r))
            else:
                slope = 0.0
            t = np.arange(run) / run
            # Hermite blend between the neighbouring samples keeps it continuous
            a = sign * level
            arc = np.full(run, a)
            u = _solve_arc_u(run, max(slope, 0.0), max(level, EPS), sr)
            if u is not None:
                amp = min(max(level / max(np.cos(u), 1e-3), level), max_amp)
                phase = np.linspace(np.pi / 2 - u, np.pi / 2 + u, run)
                arc = sign * amp * np.sin(phase)
                lift_max = max(lift_max, 20.0 * np.log10(max(amp / max(thr, EPS), EPS)))
            else:
                arc = sign * np.minimum(max_amp, level * (1.0 + 0.15 * np.sin(np.pi * t)))
            # smooth the seam with the surrounding samples
            fade = min(4, run // 2 + 1)
            w = np.ones(run)
            if fade > 0:
                ramp = np.linspace(0, 1, fade)
                w[:fade] = ramp
                w[-fade:] = ramp[::-1]
            seg[s:e] = seg[s:e] * (1 - w) + arc * w
    report.max_reconstruction_db = lift_max
    return x, report


# -------------------------------------------------------- bandwidth detection
def detect_bandwidth(x: np.ndarray, sr: int, drop_db: float = 38.0, nfft: int = 16384,
                     min_hz: float = 7000.0, avg: Optional[np.ndarray] = None,
                     freqs: Optional[np.ndarray] = None) -> Tuple[float, bool]:
    """Find the codec cut of a band-limited file.

    Scans *down* from Nyquist for the first 1/12-octave slice that still holds
    real energy, and requires everything above it to be dead. Natural treble
    roll-off of a mix is gradual, a codec cut is a cliff – which is what makes
    the two distinguishable. Errs on the high side, so the enhancer never
    paints fake treble over content that is actually there.
    """
    if avg is None:
        mono = np.asarray(x, dtype=np.float64)
        mono = mono.mean(axis=1) if mono.ndim > 1 else mono
        avg = power_spectrum_mean(mono, sr, nfft=nfft, hop=nfft)
        freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    freqs = np.asarray(freqs, dtype=np.float64)
    nyq = sr / 2.0
    # 1/12 octave slices from 300 Hz to Nyquist
    n_per_oct = 12
    f_lo = 300.0
    centers: List[float] = []
    f = f_lo
    while f < nyq * 0.995:
        centers.append(f)
        f *= 2.0 ** (1.0 / n_per_oct)
    if len(centers) < 12:
        return nyq, False
    levels = np.full(len(centers), -160.0)
    for i, fc in enumerate(centers):
        lo, hi = fc / 2 ** (1 / (2 * n_per_oct)), fc * 2 ** (1 / (2 * n_per_oct))
        m = (freqs >= lo) & (freqs < hi)
        if m.any():
            levels[i] = 10.0 * np.log10(max(float(avg[m].mean()), 1e-18))
    levels = np.asarray(levels)
    ref_band = (np.asarray(centers) >= 200) & (np.asarray(centers) <= 6000)
    if not ref_band.any():
        return nyq, False
    ref = float(np.max(levels[ref_band]))
    thr = ref - drop_db
    alive = levels > thr
    top = np.flatnonzero(np.asarray(centers) >= min_hz)
    if top.size == 0:
        return nyq, False
    idx_above = top[np.flatnonzero(alive[top])]
    if idx_above.size == 0:
        # everything above min_hz is dead: the cut sits below it
        below = np.flatnonzero(alive & (np.asarray(centers) < min_hz))
        cut = float(centers[below[-1]]) if below.size else min_hz
        return min(cut, nyq), True
    last_alive = int(idx_above[-1])
    if last_alive >= len(centers) - 2:
        return nyq, False
    # require the region above the last alive slice to be uniformly dead
    tail = levels[last_alive + 1 :]
    if tail.size and float(np.max(tail)) > thr:
        return nyq, False
    f_a = centers[last_alive]
    f_b = centers[min(last_alive + 1, len(centers) - 1)]
    # refine on the fine spectrum between the two slices
    fine = 10.0 * np.log10(np.maximum(avg, 1e-18))
    region = (freqs >= f_a) & (freqs <= min(f_b * 1.6, nyq))
    if region.any():
        idx = np.flatnonzero(region)
        dead = fine[idx] < thr
        if dead.any():
            first_dead = idx[np.flatnonzero(dead)[0]]
            return float(min(max(freqs[first_dead], f_a * 0.9), nyq)), True
    return float(min(f_b, nyq)), True


# ------------------------------------------------------- bandwidth extension
@dataclass
class BWESettings:
    enabled: bool = True
    strength: float = 0.65          # 0..1
    air: float = 0.35               # noise-floor "air" amount
    tilt_db: float = -3.0           # slope of the synthesised HF
    max_cutoff_hz: float = 0.44     # skip when the source already reaches this far
    drive: float = 2.2              # harmonic generation drive
    max_source_cut_hz: float = 21500.0   # above this the source counts as full band
    max_hz: float = 21000.0         # absolute ceiling of the synthesised band

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "strength": self.strength, "air": self.air,
                "tilt_db": self.tilt_db, "max_cutoff_hz": self.max_cutoff_hz, "drive": self.drive,
                "max_source_cut_hz": self.max_source_cut_hz, "max_hz": self.max_hz}


def _wn(sr: float, f0: float) -> float:
    return float(np.clip(f0 / (sr / 2.0), 1e-5, 0.98))


def _zp_hp(x: np.ndarray, sr: int, f0: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth high-pass, magnitude-identical to ``apply_bands``.

    ``apply_bands(Band("highpass", order=N))`` multiplies by |biquad|^(N/2);
    ``sosfiltfilt(butter(N/2))`` squares an N/2-order Butterworth, which for
    N=4 is the very same response – at a small fraction of the FFT cost and
    with zero delay, so the A/B stays sample aligned.
    """
    if f0 <= 0:
        return np.asarray(x, dtype=np.float64)
    sos = butter(max(1, int(order) // 2), _wn(sr, f0), btype="high", output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=0)


def _zp_lp(x: np.ndarray, sr: int, f0: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass (see :func:`_zp_hp`)."""
    if f0 >= sr * 0.49:
        return np.asarray(x, dtype=np.float64)
    sos = butter(max(1, int(order) // 2), _wn(sr, f0), btype="low", output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=0)


def _zp_bp(x: np.ndarray, sr: int, f_lo: float, f_hi: float, order: int = 4) -> np.ndarray:
    """Zero-phase band-pass built from the two halves (cheaper than a split)."""
    return _zp_lp(_zp_hp(x, sr, f_lo, order), sr, f_hi, order)


def _zp_shelf(x: np.ndarray, sr: int, f0: float, gain_db: float, kind: str = "high") -> np.ndarray:
    """Zero-phase shelf. ``sosfiltfilt`` squares the response, so halve the dB."""
    if abs(gain_db) < 1e-3 or f0 <= 0:
        return np.asarray(x, dtype=np.float64)
    b, a = biquad_coeffs(Band(kind + "shelf", f0=float(f0), gain_db=float(gain_db) / 2.0, q=0.707), sr)
    sos = np.array([np.concatenate([b, [1.0], a[1:]])])
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=0)


def _mean_spectrum(sig: np.ndarray, sr: int, nfft: int = 16384) -> Tuple[np.ndarray, np.ndarray]:
    """Averaged power spectrum + its frequency grid (computed once, reused)."""
    mono = np.asarray(sig, dtype=np.float64)
    mono = mono.mean(axis=1) if mono.ndim > 1 else mono
    # hop=nfft: this is a Welch estimate, not a resynthesis, so overlapping
    # frames would buy variance we do not need at four times the FFT cost.
    return power_spectrum_mean(mono, sr, nfft=nfft, hop=nfft), np.fft.rfftfreq(nfft, 1.0 / sr)


def _band_level(avg: np.ndarray, freqs: np.ndarray, f_lo: float, f_hi: float) -> float:
    m = (freqs >= f_lo) & (freqs < f_hi)
    if not m.any():
        return -160.0
    return float(10.0 * np.log10(max(float(avg[m].mean()), 1e-18)))


def band_level_db(sig: np.ndarray, sr: int, f_lo: float, f_hi: float, nfft: int = 16384) -> float:
    """Mean power of ``sig`` inside a band, in dB (consistent internal scale)."""
    avg, freqs = _mean_spectrum(sig, sr, nfft)
    return _band_level(avg, freqs, f_lo, f_hi)


def bandwidth_extend(x: np.ndarray, sr: int, s: Optional[BWESettings] = None,
                     cutoff: Optional[float] = None, report: Optional[dict] = None) -> np.ndarray:
    """Spectral band replication: rebuild the missing top end.

    Two complementary mechanisms, both classic (this is what SBR / a tape
    exciter does, offline and gentler):

    1. *harmonic transposition* – distort a copy of the band below the cut and
       keep only what lands above it. Those are harmonics of real content, so
       the new treble follows the music instead of sounding like added hiss.
    2. *envelope shaped air* – a noise bed following the source envelope, which
       removes the "dead" feeling above a codec cut.

    The level is *calibrated per track*: we measure the source's own spectral
    slope below the cut, extrapolate it upwards and match the synthesised
    energy to that. So a dark master gets gentle air and a bright master does
    not turn into a hiss factory.
    """
    s = s or BWESettings()
    x = as_stereo(np.asarray(x, dtype=np.float64))
    if not s.enabled:
        return x
    nyq = sr / 2
    fc, bandlimited = detect_bandwidth(x, sr) if cutoff is None else (float(cutoff), True)
    if report is not None:
        report.update({"cutoff_hz": round(fc, 1), "bandlimited": bool(bandlimited), "nyquist": nyq})
    # Absolute cap: a full-range 44.1 kHz file resampled to 96 kHz still only
    # carries content to 22.05 kHz, and synthesising 22..42 kHz on top of that
    # would be pure ultrasonic garbage.
    limit = float(min(s.max_cutoff_hz * sr, s.max_source_cut_hz))
    if fc >= limit:
        if report is not None:
            report["skipped"] = "source already full bandwidth"
        return x
    fc = float(np.clip(fc, 2000.0, min(nyq * 0.92, limit)))
    top = float(min(nyq * 0.98, s.max_hz))
    src_lo, src_hi = fc * 0.45, fc * 0.98
    band = _zp_bp(x, sr, src_lo, src_hi)
    p = float(np.max(np.abs(band)))
    if p < 1e-4:
        return x
    scaled = band / p
    harm = soft_clip(scaled, drive=max(1.0, float(s.drive))) - scaled
    upper = _zp_hp(harm, sr, fc * 0.97)
    if fc * 2 < nyq * 0.95:                       # cascade one more octave up
        up_norm = upper / max(float(np.max(np.abs(upper))), 1e-6)
        harm2 = soft_clip(up_norm, drive=max(1.0, float(s.drive))) - up_norm
        upper = upper + _zp_hp(harm2, sr, min(fc * 1.9, top * 0.9)) * p * 0.6
    upper = upper * p

    synth = _zp_shelf(upper, sr, min(nyq * 0.62, fc * 1.8), float(s.tilt_db), "high")
    if s.air > 0:
        rng = np.random.default_rng(4242)
        noise = rng.standard_normal(x.shape)
        env = expand_to_rate(block_detector(np.abs(x), block=64, mode="rms"), x.shape[0], block=64)
        if env.ndim == 1:
            env = env[:, None]
        elif env.shape[1] != noise.shape[1]:
            env = env.mean(axis=1, keepdims=True)
        noise = noise * env
        air_band = _zp_bp(noise, sr, fc * 0.98, max(fc * 1.05, min(top, nyq * 0.93)))
        synth = synth + air_band * float(s.air) * 0.35

    # ---- calibrate the synthesised level against the source's own slope ----
    f1_lo, f1_hi = fc * 0.25, fc * 0.5
    f2_lo, f2_hi = fc * 0.55, fc * 0.98
    f3_lo, f3_hi = fc * 1.02, min(top, fc * 1.9)
    if f3_hi <= f3_lo * 1.02:
        return x
    avg_x, fr_x = _mean_spectrum(x, sr)
    avg_s, fr_s = _mean_spectrum(synth, sr)
    L1 = _band_level(avg_x, fr_x, f1_lo, f1_hi)
    L2 = _band_level(avg_x, fr_x, f2_lo, f2_hi)
    L3 = _band_level(avg_s, fr_s, f3_lo, f3_hi)
    octaves_12 = math.log2((f2_lo + f2_hi) / (f1_lo + f1_hi))
    slope = (L2 - L1) / max(octaves_12, 0.1)                      # dB per octave (negative)
    slope = float(np.clip(slope, -24.0, 0.0))
    octaves_23 = math.log2((f3_lo + f3_hi) / (f2_lo + f2_hi))
    target = L2 + slope * octaves_23
    target = min(target, L2 - 1.0)                                 # never brighter than the source band
    gain_db = target - L3 - (1.0 - float(np.clip(s.strength, 0.0, 1.0))) * 12.0
    gain_db = float(np.clip(gain_db, -45.0, 14.0))
    y = x + synth * from_db(gain_db)
    if report is not None:
        avg_y, fr_y = _mean_spectrum(y, sr)
        report.update({
            "slope_db_per_oct": round(slope, 2), "target_level_db": round(target, 1),
            "synth_gain_db": round(gain_db, 1),
            "synth_raw_level_db": round(L3, 1),
            "source_hf_db": round(_band_level(avg_x, fr_x, f3_lo, f3_hi), 1),
            "result_hf_db": round(_band_level(avg_y, fr_y, f3_lo, f3_hi), 1),
            "natural_hf_db": round(target, 1),
            "extended_cutoff_hz": round(detect_bandwidth(y, sr, avg=avg_y, freqs=fr_y)[0], 1),
        })
    return y


# ------------------------------------------------------------------ denoise
@dataclass
class DenoiseSettings:
    amount_db: float = 0.0          # 0 = off; 6..12 = typical
    floor: float = 0.12             # residual noise level (avoid "under water")
    oversubtraction: float = 1.3
    sensitivity: float = 1.6        # gate steepness
    nfft: int = 4096
    estimate_percentile: float = 12.0

    def to_dict(self) -> dict:
        return {"amount_db": self.amount_db, "floor": self.floor,
                "oversubtraction": self.oversubtraction, "sensitivity": self.sensitivity}


def estimate_noise_profile(x: np.ndarray, sr: int, nfft: int = 4096, percentile: float = 12.0,
                           max_frames: int = 4000) -> np.ndarray:
    """Per-bin noise magnitude estimated from the quietest frames."""
    from .util import hann, stft_frames

    mono = np.asarray(x, dtype=np.float64)
    mono = mono.mean(axis=1) if mono.ndim > 1 else mono
    window = hann(nfft)
    hop = nfft // 2
    mags = []
    total = 0
    for block, *_ in stft_frames(mono, nfft, hop, chunk_frames=512):
        m = np.abs(np.fft.rfft(block * window, axis=1))
        mags.append(m[::2])          # decimate frames to bound memory
        total += m.shape[0]
        if total > max_frames * 2:
            break
    allm = np.concatenate(mags, axis=0)[:max_frames]
    return np.percentile(allm, percentile, axis=0)


def denoise(x: np.ndarray, sr: int, s: Optional[DenoiseSettings] = None) -> np.ndarray:
    """Soft spectral gate – removes tape/hiss/codec noise without the "underwater" artefact."""
    s = s or DenoiseSettings()
    if s.amount_db <= 0.01:
        return np.asarray(x, dtype=np.float64)
    x_in = np.asarray(x, dtype=np.float64)
    ch_in = 1 if x_in.ndim == 1 else int(x_in.shape[1])
    x = as_stereo(x_in)
    noise = estimate_noise_profile(x, sr, nfft=s.nfft, percentile=s.estimate_percentile)
    depth = float(np.clip(s.amount_db / 24.0, 0.0, 1.0))     # 24 dB -> full gate
    floor = float(np.clip(1.0 - depth, s.floor, 1.0))
    k = float(np.clip(s.sensitivity, 0.5, 4.0))
    over = float(s.oversubtraction)

    def fn(freqs: np.ndarray, spec: np.ndarray) -> np.ndarray:
        mag = np.abs(spec) + EPS
        # spec is (frames, bins) or (frames, bins, ch) – the noise profile is
        # per *bin*, so it goes on the middle axis (this used to be transposed,
        # which raised a broadcast error and silently disabled denoising).
        noise3 = noise[None, :] if spec.ndim == 2 else noise[None, :, None]
        snr = mag / np.maximum(noise3 * over, EPS)
        g = floor + (1.0 - floor) * (snr ** k / (snr ** k + 1.0))
        # smooth the gate over time to keep "musical noise" away
        g = 0.6 * g + 0.4 * _time_smooth(g)
        return spec * g

    y = spectral_process(x, sr, fn, nfft=s.nfft)
    # give the caller back the layout they handed us: a mono file that gets
    # denoised must not come back as duplicated stereo.
    if x_in.ndim == 1:
        return y[:, 0]
    return y[:, :ch_in] if ch_in <= 2 else y


def _time_smooth(g: np.ndarray, size: int = 3) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(g, size=size, axis=0, mode="nearest")


# -------------------------------------------------------------------- de-hum
def detect_hum(x: np.ndarray, sr: int, freqs: Tuple[float, ...] = (50.0, 60.0)) -> dict:
    """Report narrowband mains hum strength relative to its neighbourhood."""
    from .util import ensure_2d

    mono = ensure_2d(np.asarray(x, dtype=np.float64)).mean(axis=1)
    nfft = 32768
    avg = power_spectrum_mean(mono, sr, nfft=nfft, hop=nfft // 2)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    out = {}
    for f0 in freqs:
        bw = max(2.0, f0 * 0.02)
        peak_mask = np.abs(f - f0) < bw
        nb_mask = ((np.abs(f - f0) > bw * 3) & (np.abs(f - f0) < bw * 12))
        if peak_mask.any() and nb_mask.any():
            p_db = 10 * np.log10(max(float(avg[peak_mask].mean()), EPS))
            n_db = 10 * np.log10(max(float(avg[nb_mask].mean()), EPS))
            out[f"{int(f0)}hz"] = round(float(p_db - n_db), 1)
    return out


def dehum(x: np.ndarray, sr: int, freq: float = 50.0, harmonics: int = 5, amount_db: float = 24.0,
          q: float = 30.0) -> np.ndarray:
    """Notch mains hum (50 Hz in Europe, 60 Hz in the US) and its harmonics.

    Depth limited peak filters instead of infinite notches: they remove the
    hum without punching holes in the bass programme material.
    """
    if amount_db <= 0 or freq <= 0:
        return np.asarray(x, dtype=np.float64)
    bands = []
    for h in range(1, max(1, harmonics) + 1):
        f0 = freq * h
        if f0 >= sr * 0.45:
            break
        depth = float(amount_db) if h <= 2 else float(amount_db) * 0.65
        bands.append(Band("peak", f0=f0, gain_db=-depth, q=float(q) * (1.0 + 0.2 * (h - 1))))
    return apply_bands(x, sr, bands)


# ------------------------------------------------------------------- de-ess
def deess(x: np.ndarray, sr: int, amount_db: float = 6.0, low_hz: float = 4200.0, high_hz: float = 9500.0,
          threshold_db: float = -26.0) -> np.ndarray:
    """Tame sibilance/harshness with a dynamic cut in the presence band."""
    if amount_db <= 0:
        return np.asarray(x, dtype=np.float64)
    from .dynamics import CompSettings, compress

    x = as_stereo(np.asarray(x, dtype=np.float64))
    parts = split_bands(x, sr, [low_hz, high_hz])
    band = parts[1]
    ratio = 1.0 + max(1.0, amount_db / 2.0)
    y = compress(band, sr, CompSettings(threshold_db=threshold_db, ratio=ratio, knee_db=3.0,
                                        attack_ms=0.8, release_ms=60.0, detector="peak"), sidechain=band)
    out = parts[0] + y + parts[2]
    return out


# ------------------------------------------------------------------- rumble
def highpass_rumble(x: np.ndarray, sr: int, freq: float = 24.0, order: int = 4) -> np.ndarray:
    """Remove subsonic junk that only eats headroom (and makes the ULT drivers flap)."""
    if freq <= 0:
        return np.asarray(x, dtype=np.float64)
    return _zp_hp(x, sr, float(freq), int(order))


__all__ = [
    "BWESettings", "ClipReport", "DenoiseSettings", "bandwidth_extend", "declip",
    "deess", "denoise", "dehum", "detect_bandwidth", "detect_hum", "estimate_noise_profile",
    "band_level_db", "find_clipping", "highpass_rumble", "runs_from_mask",
]
