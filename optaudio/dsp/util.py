"""Small, well tested DSP building blocks.

Memory safety: a full STFT of a 4 minute track would need ~0.7 GB, so all
spectral processing goes through :func:`spectral_process`, a chunked
overlap-add stream (float32 internally, perfect reconstruction).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from scipy.signal import lfilter

EPS = 1e-12


# --------------------------------------------------------------------- basics
def db(x, ref: float = 1.0) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), EPS) / max(ref, EPS))


def from_db(x_db, ref: float = 1.0) -> np.ndarray:
    return ref * np.power(10.0, np.asarray(x_db, dtype=np.float64) / 20.0)


def rms(x: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
    return np.sqrt(np.maximum(np.mean(np.asarray(x, dtype=np.float64) ** 2, axis=axis), 0.0))


def peak(x: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
    return np.max(np.abs(np.asarray(x, dtype=np.float64)), axis=axis)


def as_stereo(x: np.ndarray) -> np.ndarray:
    """Return ``(n, 2)`` from mono/stereo/multichannel input."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    return np.ascontiguousarray(x)


def ensure_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x[:, None] if x.ndim == 1 else x


# -------------------------------------------------------------------- windows
_HANN_CACHE: dict[int, np.ndarray] = {}


def hann(n: int) -> np.ndarray:
    w = _HANN_CACHE.get(n)
    if w is None:
        w = np.hanning(n + 1)[:-1].astype(np.float32)
        _HANN_CACHE[n] = w
    return w


# --------------------------------------------------------------------- STFT
def stft_frames(x: np.ndarray, nfft: int, hop: int, chunk_frames: int = 256):
    """Yield ``(frames, nfft[, ch])`` frame chunks of ``x`` (memory bounded)."""
    x = np.asarray(x)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    n, ch = x.shape
    pad = nfft // 2
    tail = (-(n + 2 * pad - nfft)) % hop
    xp = np.zeros((n + 2 * pad + tail, ch), dtype=np.float32)
    xp[pad : pad + n] = x
    n_frames = 1 + (len(xp) - nfft) // hop
    for start in range(0, n_frames, chunk_frames):
        stop = min(start + chunk_frames, n_frames)
        idx = np.arange(nfft)[None, :] + hop * np.arange(start, stop)[:, None]
        block = xp[idx]  # (frames, nfft, ch)
        yield (block[:, :, 0] if ch == 1 else np.ascontiguousarray(block)), start, stop, n_frames


def stft(x: np.ndarray, nfft: int = 4096, hop: Optional[int] = None, window: Optional[np.ndarray] = None) -> np.ndarray:
    """Full forward STFT for *short* signals (analysis, meters, tests)."""
    hop = hop or nfft // 4
    window = hann(nfft) if window is None else np.asarray(window, dtype=np.float32)
    out = []
    for block, *_ in stft_frames(x, nfft, hop, chunk_frames=4096):
        if block.ndim == 3:
            out.append(np.fft.rfft(block * window[None, :, None], axis=1))
        else:
            out.append(np.fft.rfft(block * window[None, :], axis=1))
    return np.concatenate(out, axis=0)


def istft(S: np.ndarray, nfft: int = 4096, hop: Optional[int] = None, length: Optional[int] = None,
          window: Optional[np.ndarray] = None) -> np.ndarray:
    """Inverse STFT (squared window overlap-add normalisation)."""
    hop = hop or nfft // 4
    window = hann(nfft) if window is None else np.asarray(window, dtype=np.float32)
    frames = np.fft.irfft(np.asarray(S), n=nfft, axis=1)
    n_frames = frames.shape[0]
    out_len = nfft + (n_frames - 1) * hop
    acc = np.zeros((out_len,) + frames.shape[2:], dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    for i in range(n_frames):
        s = i * hop
        acc[s : s + nfft] += frames[i] * (window[:, None] if frames.ndim == 3 else window)
        wsum[s : s + nfft] += window.astype(np.float64) ** 2
    wsum[wsum < 1e-9] = 1e-9
    acc = acc / (wsum[:, None] if frames.ndim == 3 else wsum)
    acc = acc[nfft // 2 :]
    return acc[:length] if length is not None else acc


def power_spectrum_mean(x: np.ndarray, sr: int, nfft: int = 8192, hop: Optional[int] = None) -> np.ndarray:
    """Mean power per FFT bin, computed in a streaming way (bounded memory)."""
    hop = hop or nfft // 4
    window = hann(nfft)
    x = np.asarray(x)
    squeeze = x.ndim == 1
    xs = x[:, None] if squeeze else x
    acc = None
    count = 0
    for block, *_ in stft_frames(xs, nfft, hop, chunk_frames=256):
        if block.ndim == 3:
            spec = np.fft.rfft(block * window[None, :, None], axis=1)
            p = (np.abs(spec) ** 2).mean(axis=2)
        else:
            spec = np.fft.rfft(block * window[None, :], axis=1)
            p = np.abs(spec) ** 2
        acc = p.mean(axis=0).astype(np.float64) if acc is None else acc + p.mean(axis=0).astype(np.float64)
        count += 1
    if acc is None:
        return np.zeros(nfft // 2 + 1)
    return acc / count


def _fit_chunk(nfft: int, ch: int, chunk_frames: int, budget_bytes: float = 96e6) -> int:
    """Keep the working set of one STFT chunk inside a memory budget."""
    per_frame = (nfft // 2 + 1) * 8 * max(1, ch)      # complex64 spectrum
    per_frame += nfft * 4 * max(1, ch)                # float32 frames
    return int(max(2, min(chunk_frames, budget_bytes / max(per_frame, 1))))


def spectral_process(
    x: np.ndarray,
    sr: int,
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    nfft: int = 4096,
    hop: Optional[int] = None,
    chunk_frames: int = 512,
) -> np.ndarray:
    """Apply ``fn(freqs, spec_chunk) -> spec_chunk`` in a streaming STFT.

    Zero-phase (real gains keep the phase, complex gains are applied as-is),
    perfect reconstruction when ``fn`` returns its input unchanged.
    """
    hop = hop or nfft // 4
    window = hann(nfft)
    x = np.asarray(x)
    squeeze = x.ndim == 1
    xs = x[:, None] if squeeze else x
    n, ch = xs.shape
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr).astype(np.float64)
    chunk_frames = _fit_chunk(nfft, ch, chunk_frames)

    pad = nfft // 2
    tail = (-(n + 2 * pad - nfft)) % hop
    total = n + 2 * pad + tail
    n_frames = 1 + (total - nfft) // hop
    out = np.zeros((total, ch), dtype=np.float64)
    wsum = np.zeros(total, dtype=np.float64)
    w2 = (window.astype(np.float64)) ** 2

    xp = np.zeros((total, ch), dtype=np.float32)
    xp[pad : pad + n] = xs.astype(np.float32)

    for start in range(0, n_frames, chunk_frames):
        stop = min(start + chunk_frames, n_frames)
        idx = np.arange(nfft)[None, :] + hop * np.arange(start, stop)[:, None]
        block = xp[idx]  # (frames, nfft, ch)
        block = block[:, :, 0] if ch == 1 else block  # (frames, nfft[, ch])
        if ch > 1:
            spec = np.fft.rfft(block * window[None, :, None], axis=1)
        else:
            spec = np.fft.rfft(block * window[None, :], axis=1)
        spec = fn(freqs, spec)
        if ch > 1:
            frames = np.fft.irfft(spec, n=nfft, axis=1)  # (frames, nfft, ch)
        else:
            frames = np.fft.irfft(spec, n=nfft, axis=1)[:, :, None]
        for j, i in enumerate(range(start, stop)):
            s = i * hop
            out[s : s + nfft] += frames[j] * window[:, None]
            wsum[s : s + nfft] += w2
    wsum[wsum < 1e-9] = 1e-9
    out = out / wsum[:, None]
    out = out[pad : pad + n]
    return out[:, 0] if squeeze else out


def spectral_process_multi(
    x: np.ndarray,
    sr: int,
    fns: Sequence[Callable[[np.ndarray, np.ndarray], np.ndarray]],
    nfft: int = 8192,
    hop: Optional[int] = None,
    chunk_frames: int = 512,
) -> list[np.ndarray]:
    """Like :func:`spectral_process` but computes several transfer functions in
    one STFT pass (used by the band splitter – 4x fewer FFTs)."""
    hop = hop or nfft // 4
    window = hann(nfft)
    x = np.asarray(x)
    squeeze = x.ndim == 1
    xs = x[:, None] if squeeze else x
    n, ch = xs.shape
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr).astype(np.float64)
    pad = nfft // 2
    total = n + 2 * pad + (-(n + 2 * pad - nfft)) % hop
    n_frames = 1 + (total - nfft) // hop
    outs = [np.zeros((total, ch), dtype=np.float64) for _ in fns]
    wsum = np.zeros(total, dtype=np.float64)
    w2 = window.astype(np.float64) ** 2
    xp = np.zeros((total, ch), dtype=np.float32)
    xp[pad : pad + n] = xs.astype(np.float32)
    for start in range(0, n_frames, chunk_frames):
        stop = min(start + chunk_frames, n_frames)
        idx = np.arange(nfft)[None, :] + hop * np.arange(start, stop)[:, None]
        block = xp[idx]
        block = block[:, :, 0] if ch == 1 else block
        spec = (np.fft.rfft(block * window[None, :], axis=1) if ch == 1
                else np.fft.rfft(block * window[None, :, None], axis=1))
        for k, fn in enumerate(fns):
            s_k = fn(freqs, spec)
            frames = np.fft.irfft(s_k, n=nfft, axis=1)
            if ch == 1:
                frames = frames[:, :, None]
            for j, i in enumerate(range(start, stop)):
                s = i * hop
                outs[k][s : s + nfft] += frames[j] * window[:, None]
        for i in range(start, stop):
            s = i * hop
            wsum[s : s + nfft] += w2
    wsum[wsum < 1e-9] = 1e-9
    res = [(o / wsum[:, None])[pad : pad + n] for o in outs]
    return [r[:, 0] for r in res] if squeeze else res


# ------------------------------------------------------------- envelopes
def one_pole(x: np.ndarray, coef: float) -> np.ndarray:
    """Causal one-pole smoother via ``lfilter`` (fast, no python loop)."""
    c = float(np.clip(coef, 0.0, 0.9999999))
    return lfilter([1.0 - c], [1.0, -c], np.asarray(x, dtype=np.float64), axis=0)


def ar_envelope(detector: np.ndarray, attack_coef: float, release_coef: float) -> np.ndarray:
    """Attack/release smoothing. Feed a *block rate* signal (see :func:`block_detector`)."""
    detector = np.asarray(detector, dtype=np.float64)
    shape = detector.shape
    flat = detector.reshape(-1, shape[-1] if detector.ndim > 1 else 1)
    if flat.shape[1] == 1:
        flat = flat[:, 0]
        out = _ar_loop(flat, attack_coef, release_coef)
        return out.reshape(shape)
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        out[:, c] = _ar_loop(flat[:, c], attack_coef, release_coef)
    return out.reshape(shape)


def _ar_loop(x: np.ndarray, a: float, r: float) -> np.ndarray:
    out = np.empty_like(x)
    prev = 0.0
    for i in range(x.size):
        v = x[i]
        coef = a if v > prev else r
        prev = coef * prev + (1.0 - coef) * v
        out[i] = prev
    return out


def coef_from_time(seconds: float, sr: int) -> float:
    return float(np.exp(-1.0 / (max(float(seconds), 1e-6) * sr)))


def block_detector(x: np.ndarray, block: int = 32, mode: str = "rms") -> np.ndarray:
    """Detector at a reduced rate (keeps the AR loop cheap).

    ``mode``: 'peak' = max |x|, 'rms' = RMS, 'max' = max x (for dB envelopes),
    'min' = min x.
    """
    x = np.asarray(x, dtype=np.float64)
    n = (x.shape[0] // block) * block
    if n == 0:
        tail = x
        if mode == "peak":
            return np.max(np.abs(tail), axis=0)
        if mode == "max":
            return np.max(tail, axis=0)
        if mode == "min":
            return np.min(tail, axis=0)
        return rms(tail, axis=0)
    y = x[:n].reshape((n // block, block) + x.shape[1:])
    if mode == "peak":
        det = np.max(np.abs(y), axis=1)
    elif mode == "max":
        det = np.max(y, axis=1)
    elif mode == "min":
        det = np.min(y, axis=1)
    else:
        det = np.sqrt(np.maximum((y ** 2).mean(axis=1), 0.0))
    if n < x.shape[0]:
        tail = x[n:]
        if mode == "peak":
            tailv = np.max(np.abs(tail), axis=0)
        elif mode == "max":
            tailv = np.max(tail, axis=0)
        elif mode == "min":
            tailv = np.min(tail, axis=0)
        else:
            tailv = rms(tail, axis=0)
        det = np.concatenate([det, np.atleast_1d(tailv)[None, :]], axis=0)
    return det


def expand_to_rate(env: np.ndarray, n: int, block: int = 32) -> np.ndarray:
    """Linear interpolation of a block-rate envelope back to sample rate."""
    env = np.asarray(env, dtype=np.float64)
    if env.shape[0] == 0:
        return np.ones(n)
    src = np.arange(env.shape[0], dtype=np.float64) * block + block / 2.0
    dst = np.arange(n, dtype=np.float64)
    if env.ndim == 1:
        return np.interp(dst, src, env)
    out = np.empty((n, env.shape[1]))
    for c in range(env.shape[1]):
        out[:, c] = np.interp(dst, src, env[:, c])
    return out


# -------------------------------------------------------------- saturation
def soft_clip(x: np.ndarray, drive: float = 1.0, ceiling: float = 1.0) -> np.ndarray:
    """Smooth tanh saturation, normalised so unity drive is (nearly) transparent."""
    x = np.asarray(x, dtype=np.float64)
    drive = max(float(drive), 1e-3)
    norm = np.tanh(drive)
    y = np.tanh(x * drive) / norm
    return np.clip(y * ceiling, -ceiling, ceiling)


def tpdf_dither(x: np.ndarray, bits: int = 16) -> np.ndarray:
    lsb = 2.0 ** (1 - bits)
    rng = np.random.default_rng(20240815)
    return np.asarray(x, dtype=np.float64) + (rng.random(x.shape) + rng.random(x.shape) - 1.0) * lsb


def dc_block(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x - np.mean(x, axis=0, keepdims=True)


def fade_edges(x: np.ndarray, sr: int, seconds: float = 0.003) -> np.ndarray:
    n = int(max(1, seconds * sr))
    n = min(n, x.shape[0] // 2)
    if n < 2:
        return x
    y = np.array(x, dtype=np.float64, copy=True)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    if y.ndim == 2:
        y[:n] *= ramp[:, None]
        y[-n:] *= ramp[::-1, None]
    else:
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


def normalize_peak(x: np.ndarray, target: float = 1.0) -> tuple[np.ndarray, float]:
    p = float(np.max(np.abs(x))) if np.asarray(x).size else 0.0
    if p < EPS:
        return np.asarray(x, dtype=np.float64), 1.0
    g = target / p
    return np.asarray(x, dtype=np.float64) * g, g


# ------------------------------------------------------------ test signals
def pink_noise(n: int, sr: int = 48000, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.sqrt(freqs[nz] / 1000.0)
    scale /= np.max(scale)
    spec *= scale
    y = np.fft.irfft(spec, n=n)
    return y / (np.max(np.abs(y)) + EPS)


def music_like(n: int = 48000 * 20, sr: int = 48000, seed: int = 11) -> np.ndarray:
    """A synthetic 'track': kick, bass, chords, hats, panned noise – for tests/demos."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    bpm, beat = 100.0, 60.0 / 100.0
    y = np.zeros((n, 2))
    # kick
    for i in range(int(n / (beat * sr))):
        s = int(i * beat * sr)
        ln = int(0.18 * sr)
        if s + ln > n:
            break
        tt = np.arange(ln) / sr
        f = 120 * np.exp(-tt * 22) + 45
        env = np.exp(-tt * 14)
        kick = np.sin(2 * np.pi * np.cumsum(f) / sr) * env
        y[s : s + ln, 0] += kick * 0.85
        y[s : s + ln, 1] += kick * 0.85
    # bass line
    notes = [55, 55, 73.42, 65.41, 49, 49, 61.74, 55]
    for i in range(int(n / (beat * sr / 2))):
        s = int(i * beat * sr / 2)
        ln = int(beat * sr / 2 * 0.9)
        if s + ln > n:
            break
        f0 = notes[i % len(notes)]
        tt = np.arange(ln) / sr
        env = np.minimum(tt * 40, 1) * np.exp(-tt * 3)
        bass = (np.sin(2 * np.pi * f0 * tt) + 0.35 * np.sin(4 * np.pi * f0 * tt) + 0.15 * np.sin(6 * np.pi * f0 * tt)) * env * 0.5
        y[s : s + ln, 0] += bass
        y[s : s + ln, 1] += bass
    # chords (stereo wide)
    chord_sets = [[220, 277.18, 329.63], [196, 246.94, 293.66], [174.61, 220, 261.63], [196, 233.08, 293.66]]
    bar = beat * 4
    for i in range(int(n / (bar * sr))):
        s = int(i * bar * sr)
        ln = int(bar * sr)
        if s + ln > n:
            ln = n - s
        tt = np.arange(ln) / sr
        env = np.minimum(tt * 8, 1) * np.exp(-tt * 0.9) * 0.22
        for j, f in enumerate(chord_sets[i % len(chord_sets)]):
            vib = 1 + 0.003 * np.sin(2 * np.pi * 5.2 * tt + j)
            comp = (np.sin(2 * np.pi * f * vib * tt) * (1 - 0.25 * j / 3)) * env
            pan = 0.25 + 0.5 * ((i + j) % 3) / 2
            y[s : s + ln, 0] += comp * (1 - pan)
            y[s : s + ln, 1] += comp * pan
    # hats / air
    for i in range(int(n / (beat * sr / 4))):
        s = int(i * beat * sr / 4)
        ln = int(0.03 * sr)
        if s + ln > n:
            break
        tt = np.arange(ln) / sr
        hat = rng.standard_normal(ln) * np.exp(-tt * 190) * 0.13
        y[s : s + ln, 0] += hat * 1.05
        y[s : s + ln, 1] += hat * 0.85
    # room-ish noise bed
    bed = pink_noise(n, sr, seed=seed + 1) * 0.012
    y[:, 0] += bed
    y[:, 1] += pink_noise(n, sr, seed=seed + 2) * 0.012
    return y / (np.max(np.abs(y)) + EPS) * 0.7


def third_octave_frequencies() -> np.ndarray:
    return np.array([
        20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
        630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000,
        10000, 12500, 16000, 20000,
    ], dtype=np.float64)


def third_octave_levels(avg: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Energy per 1/3 octave band in dB, from an averaged power spectrum."""
    centers = third_octave_frequencies()
    out = np.full(centers.shape, -120.0)
    for i, fc in enumerate(centers):
        lo, hi = fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            out[i] = 10.0 * np.log10(max(float(avg[mask].mean()), 1e-14))
    return out


def third_octave_bands(x: np.ndarray, sr: int, nfft: int = 8192) -> np.ndarray:
    """Average energy per 1/3 octave band in dB (31 values)."""
    mono = ensure_2d(np.asarray(x, dtype=np.float64)).mean(axis=1)
    return third_octave_levels(power_spectrum_mean(mono, sr, nfft=nfft),
                               np.fft.rfftfreq(nfft, 1.0 / sr))


__all__ = [
    "EPS", "ar_envelope", "as_stereo", "block_detector", "coef_from_time", "db", "dc_block",
    "ensure_2d", "expand_to_rate", "fade_edges", "from_db", "hann", "istft", "music_like",
    "normalize_peak", "one_pole", "peak", "power_spectrum_mean", "pink_noise", "rms", "soft_clip", "spectral_process", "spectral_process_multi",
    "stft", "stft_frames", "third_octave_bands", "third_octave_frequencies", "third_octave_levels", "tpdf_dither",
]
