"""The 3D / spatial engine.

Everything the spatial stage does is linear and time invariant, so the whole
thing collapses into **one 2x2 MIMO filter** that is applied in a single STFT
pass:

    [out_L]   [H_LL H_RL]   [in_L]
    [out_R] = [H_LR H_RR] * [in_R]

``H`` is assembled from

* the stereo image matrix (width, mono bass)              – frequency domain
* the binaural virtual speaker layout (HRTF convolution)  – HRIR matrix
* the crossfeed matrix (optional, classic Meier style)    – frequency domain
* a binaural room impulse response (early reflections
  placed in 3D + a decorrelated, damped tail)             – FIR matrix

Because it is one pass, a 4 minute track costs seconds, not minutes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy.signal import lfilter

from .eq import Band, apply_bands
from .hrtf import HRTFBase, ModelHRTF, get_hrtf, log_smooth, resampled_hrir
from .util import EPS, as_stereo, from_db, spectral_process


# --------------------------------------------------------------------- MIMO
def next_pow2(n: int) -> int:
    return int(2 ** math.ceil(math.log2(max(2, n))))


def align_fir(h: np.ndarray, thresh_db: float = -70.0) -> Tuple[np.ndarray, int]:
    """Shift a causal FIR matrix so its earliest arrival sits at lag 0.

    Keeps every *relative* timing cue (ITD, room pre-delay) but removes the
    absolute offset, so the dry and the processed signal stay sample aligned.
    """
    h = np.asarray(h, dtype=np.float64)
    peak = float(np.max(np.abs(h)))
    if peak <= EPS:
        return h, 0
    energy = np.max(np.abs(h), axis=(0, 1))
    idx = np.flatnonzero(energy > peak * (10.0 ** (thresh_db / 20.0)))
    shift = int(idx[0]) if idx.size else 0
    if shift <= 0:
        return h, 0
    out = np.zeros_like(h)
    out[:, :, : h.shape[-1] - shift] = h[:, :, shift:]
    return out, shift


def fir_from_freq(H: np.ndarray, nfft: int, taps: int) -> Tuple[np.ndarray, int]:
    """Turn a (2, 2, bins) frequency matrix into a causal FIR of length ``taps``.

    Zero-phase curves become symmetric impulse responses centred on lag 0; we
    recentre, taper and shift them to be causal and return the introduced delay.
    """
    taps = int(taps)
    if taps % 2:
        taps += 1
    full = np.fft.irfft(np.asarray(H, dtype=np.complex128), n=nfft, axis=-1)
    full = np.roll(full, nfft // 2, axis=-1)                 # lag 0 -> index nfft//2
    half = taps // 2
    c = nfft // 2
    lo, hi = c - half, c + half
    if lo < 0 or hi > nfft:
        raise ValueError(f"nfft={nfft} too small for taps={taps}")
    h = full[:, :, lo:hi].copy()
    win = np.hanning(taps + 1)[:-1]
    taper = np.ones(taps)
    edge = max(4, taps // 16)
    taper[:edge] = win[:edge] / max(win[edge - 1], EPS)
    taper[-edge:] = taper[:edge][::-1]
    h = h * taper[None, None, :]
    return np.ascontiguousarray(h), half


def mono_compatibility_db(Hb: np.ndarray, freqs: np.ndarray, lo_hz: float = 100.0,
                          hi_hz: float = 10000.0) -> float:
    """How far the L+R mono sum of a 2x2 matrix is from flat, in dB.

    Binaural rendering is inherently not mono compatible: the two ears of one
    virtual source carry an interaural delay, so summing them comb-filters. This
    measures that comb straight from the matrix (no audio needed) so the result
    can be reported and, when it is bad, warned about – a phone speaker or a
    mono Bluetooth pair is a real playback path.
    """
    Hb = np.asarray(Hb)
    f = np.asarray(freqs, dtype=np.float64)
    mono = np.abs(Hb[0, 0] + Hb[0, 1] + Hb[1, 0] + Hb[1, 1]) * 0.5
    m = (f >= lo_hz) & (f <= hi_hz)
    if not np.any(m):
        return 0.0
    sm = log_smooth(np.maximum(mono, EPS), f, octaves=1.0 / 3.0)[m]
    if not np.any(sm > EPS):
        return 0.0
    ref = float(np.exp(np.mean(np.log(np.maximum(sm, EPS)))))
    dev = 20.0 * np.log10(np.maximum(sm, EPS) / max(ref, EPS))
    return float(np.max(np.abs(dev)))


def flatten_matrix(Hb: np.ndarray, freqs: np.ndarray, octaves: float = 1.0 / 3.0,
                   limit_db: float = 9.0, mono_weight: float = 0.0) -> np.ndarray:
    """Remove the tonal colouration a summed multi-source HRTF matrix adds.

    Rendering a stereo mix through several virtual loudspeakers sums their
    HRIRs, and summing transfer functions interferes: even a perfectly
    diffuse-field-equalised HRTF leaves several dB of broad ripple, so the 3D
    stage would change the *timbre* of a track and not only its image. That is
    the single most common complaint about binaural rendering, and it is also
    what makes such renders collapse on a mono phone speaker.

    The correction has to keep every localisation cue intact, so it is ONE real
    (zero phase) curve for the whole matrix – never per ear, never per input:

    * it is built from the matrix' response to the two canonical excitations
      (mid and side), measured both per ear and as the L+R mono sum,
    * being a scalar it preserves ILD, ITD and the mid/side balance exactly –
      only the shared spectral shape is removed,
    * ``mono_weight`` can additionally pull the L+R mono sum towards flat. Measured
      on 20 s of music it makes *both* axes worse (see docs/HRTF.md), because a
      mono dip is a phase cancellation and a smoothed scalar curve cannot
      represent it – so it defaults to 0 and exists only as an experiment knob,
    * it is smoothed to 1/3 octave so the fine comb structure that carries
      front/back and height survives, and limited to ``limit_db``.
    """
    Hb = np.asarray(Hb)
    mid = Hb[:, 0] + Hb[:, 1]            # out per ear for (L+R)/2 excitation
    side = Hb[:, 0] - Hb[:, 1]           # out per ear for (L-R)/2 excitation
    eps = EPS

    def _curve(c: np.ndarray) -> np.ndarray:
        c = np.asarray(c)
        mag = np.sqrt(np.maximum((np.abs(c) ** 2).mean(axis=tuple(range(c.ndim - 1))), eps))
        sm = log_smooth(mag, freqs, octaves=octaves)
        med = float(np.median(sm[sm > eps])) if np.any(sm > eps) else 1.0
        return np.maximum(sm, eps) / max(med, eps)

    ear = _curve(np.stack([mid, side]))
    mono = _curve(np.stack([mid[0] + mid[1], side[0] + side[1]]))
    w = float(np.clip(mono_weight, 0.0, 1.0))
    corr = 1.0 / (ear ** (1.0 - w) * mono ** w)
    lim = 10.0 ** (limit_db / 20.0)
    corr = np.clip(corr, 1.0 / lim, lim)
    return Hb * corr[None, None, :].astype(Hb.dtype)


def mimo_convolve(x: np.ndarray, h: np.ndarray, nfft: Optional[int] = None) -> np.ndarray:
    """Exact linear MIMO convolution via overlap-save (no windowing ripple).

    ``h`` is ``(2, 2, L)`` with ``h[out, in]``; the result is sample aligned
    with the input for a causal ``h``.
    """
    x = as_stereo(np.asarray(x, dtype=np.float64))
    h = np.asarray(h, dtype=np.float64)
    L = int(h.shape[-1])
    n = x.shape[0]
    if L <= 1:
        return x * float(h[0, 0, 0]) if h.size else x.copy()
    if nfft is None:
        nfft = int(np.clip(next_pow2(3 * L), max(1024, next_pow2(L + 1)), 1 << 18))
    nfft = max(nfft, next_pow2(L + 1))
    hop = nfft - L + 1
    if hop < 1:
        raise ValueError(f"FIR of {L} taps does not fit into nfft={nfft}")
    H = np.fft.rfft(h, n=nfft, axis=-1).astype(np.complex64)
    xp = np.zeros((n + L - 1, 2), dtype=np.float32)
    xp[L - 1 : L - 1 + n] = x.astype(np.float32)
    n_blocks = int(math.ceil(n / hop))
    buf = np.zeros((n_blocks * hop + L - 1, 2), dtype=np.float64)
    for b in range(n_blocks):
        s0 = b * hop
        seg = xp[s0 : s0 + nfft]
        if seg.shape[0] < nfft:
            seg = np.pad(seg, ((0, nfft - seg.shape[0]), (0, 0)))
        X = np.fft.rfft(seg, axis=0)
        Y = np.empty_like(X)
        Y[:, 0] = X[:, 0] * H[0, 0] + X[:, 1] * H[0, 1]
        Y[:, 1] = X[:, 0] * H[1, 0] + X[:, 1] * H[1, 1]
        y = np.fft.irfft(Y, n=nfft, axis=0)
        buf[s0 + L - 1 : s0 + nfft] = y[L - 1 :]
    return buf[L - 1 : L - 1 + n]


def mimo_freq_filter(x: np.ndarray, sr: int, H: np.ndarray, nfft: int, l_eff: int,
                     delay: int = 0) -> np.ndarray:
    """Overlap-save filtering with a frequency domain matrix.

    ``l_eff`` is the length of the effective impulse response of ``H`` (it must
    fit into ``nfft - hop + 1``); ``delay`` samples are trimmed from the output
    so the result stays aligned with the input.
    """
    x = as_stereo(np.asarray(x, dtype=np.float64))
    n = x.shape[0]
    l_eff = int(min(l_eff, nfft))
    hop = nfft - l_eff + 1
    if hop < 64:
        nfft = next_pow2(2 * l_eff)
        hop = nfft - l_eff + 1
    Hc = np.asarray(H, dtype=np.complex64)
    xp = np.zeros((n + l_eff - 1, 2), dtype=np.float32)
    xp[l_eff - 1 : l_eff - 1 + n] = x.astype(np.float32)
    n_blocks = int(math.ceil(n / hop))
    buf = np.zeros((n_blocks * hop + l_eff - 1, 2), dtype=np.float64)
    for b in range(n_blocks):
        s0 = b * hop
        seg = xp[s0 : s0 + nfft]
        if seg.shape[0] < nfft:
            seg = np.pad(seg, ((0, nfft - seg.shape[0]), (0, 0)))
        X = np.fft.rfft(seg, axis=0)
        Y = np.empty_like(X)
        Y[:, 0] = X[:, 0] * Hc[0, 0] + X[:, 1] * Hc[0, 1]
        Y[:, 1] = X[:, 0] * Hc[1, 0] + X[:, 1] * Hc[1, 1]
        y = np.fft.irfft(Y, n=nfft, axis=0)
        buf[s0 + l_eff - 1 : s0 + nfft] = y[l_eff - 1 :]
    out = buf[l_eff - 1 : l_eff - 1 + n]
    if delay > 0:
        out = np.roll(out, -int(delay), axis=0)
        if delay < n:
            out[n - int(delay):] = 0.0
    return out


# ------------------------------------------------------------- stereo image
def stereo_image_matrix(freqs: np.ndarray, sr: int, width: float = 1.0, mono_bass_hz: float = 0.0,
                        bass_tilt_db: float = 0.0) -> np.ndarray:
    """2x2 frequency matrix for width + mono bass (zero phase)."""
    f = np.maximum(np.asarray(freqs, dtype=np.float64), 1.0)
    width = float(np.clip(width, 0.0, 2.5))
    # width acts on the side signal only, and only above the mono-bass corner
    side_gain = np.full_like(f, width)
    if mono_bass_hz > 0:
        # below the corner: side -> 0 (mono bass), smooth 2nd order transition
        t = np.clip(f / max(mono_bass_hz, 1.0), 0.0, 4.0)
        blend = 1.0 - 1.0 / (1.0 + t ** 3)
        side_gain = side_gain * blend
    m_gain = np.ones_like(f)
    if abs(bass_tilt_db) > 1e-6:
        m_gain = m_gain * from_db(bass_tilt_db * np.clip(1.0 - f / 250.0, 0.0, 1.0))
    # L = m + s ; R = m - s ; with m = (L+R)/2, s = (L-R)/2
    a = 0.5 * (m_gain + side_gain)
    b = 0.5 * (m_gain - side_gain)
    H = np.zeros((2, 2, len(f)), dtype=np.complex64)
    H[0, 0] = a
    H[0, 1] = b
    H[1, 0] = b
    H[1, 1] = a
    return H


def crossfeed_matrix(freqs: np.ndarray, sr: int, level_db: float = -7.0, cutoff_hz: float = 700.0,
                     delay_ms: float = 0.35, q: float = 0.55) -> np.ndarray:
    """Classic Bauer/Meier stereophonic-to-binaural crossfeed (2x2 matrix).

    Feeds a low-passed, delayed and attenuated copy of each channel into the
    other ear – the well proven way to turn "inside the head" into "in front
    of you" without touching the bass.
    """
    f = np.maximum(np.asarray(freqs, dtype=np.float64), 1.0)
    k = float(from_db(level_db))
    cutoff = float(np.clip(cutoff_hz, 120.0, sr * 0.4))
    # 2nd order lowpass magnitude
    lp = 1.0 / np.sqrt(1.0 + (f / cutoff) ** (2 * 2)) * (1.0 + 0.0)
    # gentle Q bump around the corner keeps the timbre natural
    bump = 1.0 + (q - 0.5) * np.exp(-0.5 * (np.log(f / cutoff) / 0.7) ** 2)
    xfer = k * lp * bump
    delay = np.exp(-2j * np.pi * f * (max(0.0, delay_ms) * 1e-3))
    # keep the overall level constant: direct part is reduced by the fed energy
    direct = 1.0 - 0.42 * k
    H = np.zeros((2, 2, len(f)), dtype=np.complex64)
    H[0, 0] = direct
    H[1, 1] = direct
    H[0, 1] = xfer * delay
    H[1, 0] = xfer * delay
    return H


# ------------------------------------------------------------------ layout
@dataclass
class VirtualSource:
    """One virtual loudspeaker fed by a fixed mid/side combination."""

    az: float = 0.0
    el: float = 0.0
    mid: float = 0.0       # coefficient for (L+R)/2
    side: float = 0.0      # coefficient for (L-R)/2
    left: float = 0.0      # direct coefficient for L
    right: float = 0.0     # direct coefficient for R
    gain_db: float = 0.0
    delay_ms: float = 0.0
    itd_scale: float = 1.0     # < 1 shrinks the interaural delay of this source
    name: str = "src"

    def coeffs(self) -> Tuple[float, float]:
        """(cL, cR) so that ``signal = cL*L + cR*R``."""
        return (self.mid * 0.5 + self.side * 0.5 + self.left,
                self.mid * 0.5 - self.side * 0.5 + self.right)


@dataclass
class SpatialSettings:
    mode: str = "hybrid"            # off | crossfeed | hybrid | binaural | wide
    amount: float = 0.75            # 3D intensity 0..1
    width: float = 1.12             # stereo width
    mono_bass_hz: float = 110.0     # sum the bass to mono (tighter punch)
    speaker_angle: float = 34.0     # virtual main speakers, degrees
    ambience: float = 0.55          # decorrelated side energy to the sides
    rear: float = 0.30              # side energy to the rear speakers
    height: float = 0.42            # side energy overhead -> the "3D" cue
    center: float = 0.0             # extra phantom centre fill
    room_size: float = 0.35         # 0 = dry, 1 = big hall
    room_wet_db: float = -16.0
    room_pre_delay_ms: float = 14.0
    level_match: bool = True        # keep the stage level neutral (RMS matched)
    crossfeed_db: float = -8.0
    crossfeed_cutoff_hz: float = 720.0
    crossfeed_delay_ms: float = 0.35
    hrtf: str = "model"
    head_size: float = 1.0          # personalisation 0.85..1.15
    pinna: float = 1.0
    hrir_taps: int = 256
    flatten: bool = True            # keep the summed HRTF matrix tonally neutral
    mono_weight: float = 0.0        # flatten bias: 0 = headphone neutral (measured best)
    decorrelation: float = 0.5       # 0..1 – synthesise side content for narrow mixes
    decorrelation_floor: float = 0.10  # side/mid energy below which that engages

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "SpatialSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


#: Envelopment sources keep only a fraction of their interaural delay – see
#: :func:`scale_itd` for why that buys mono compatibility almost for free.
ENVELOPE_ITD_SCALE = 0.35


def default_layout(s: SpatialSettings) -> List[VirtualSource]:
    """Virtual speaker layout for stereo music (front pair + envelopment)."""
    ang = float(np.clip(s.speaker_angle, 12.0, 75.0))
    out = [
        VirtualSource(az=-ang, el=0.0, left=1.0, gain_db=0.0, name="L main"),
        VirtualSource(az=+ang, el=0.0, right=1.0, gain_db=0.0, name="R main"),
    ]
    if s.ambience > 0:
        g = 20 * math.log10(max(s.ambience, 1e-3))
        out += [
            VirtualSource(az=-104.0, el=+10.0, side=1.0, gain_db=g, itd_scale=ENVELOPE_ITD_SCALE,
                          name="L ambience"),
            VirtualSource(az=+104.0, el=+10.0, side=1.0, gain_db=g, itd_scale=ENVELOPE_ITD_SCALE,
                          name="R ambience"),
        ]
    if s.rear > 0:
        g = 20 * math.log10(max(s.rear, 1e-3))
        out += [
            VirtualSource(az=-152.0, el=-4.0, side=1.0, gain_db=g, itd_scale=ENVELOPE_ITD_SCALE, name="L rear"),
            VirtualSource(az=+152.0, el=-4.0, side=1.0, gain_db=g, itd_scale=ENVELOPE_ITD_SCALE, name="R rear"),
        ]
    if s.height > 0:
        out.append(VirtualSource(az=0.0, el=+62.0, side=1.0, itd_scale=ENVELOPE_ITD_SCALE,
                                 gain_db=20 * math.log10(max(s.height, 1e-3)), name="height"))
    if s.center > 0:
        out.append(VirtualSource(az=0.0, el=0.0, mid=1.0,
                                 gain_db=20 * math.log10(max(s.center, 1e-3)), name="centre"))
    return out


def scale_itd(ir: np.ndarray, sr: int, scale: float) -> np.ndarray:
    """Shrink (or grow) the interaural delay of a 2-tap-set HRIR in place.

    The envelopment sources of a music render (ambience, rear, height) sit far
    off to the sides and behind the head, so they carry the largest ITDs – up to
    0.7 ms. Those big delays are what makes a binaural render collapse into a
    comb filter when it is summed to mono (a phone speaker, a Bluetooth pair in
    mono, a club). They contribute almost nothing to the impression, because the
    side signal feeding them is already decorrelated and their direction is
    carried mainly by the ILD and the pinna cues.

    Scaling the ITD down keeps the localisation (ILD + spectral cues untouched,
    the ILD is a magnitude and survives a pure delay change) while removing most
    of the mono cancellation. Length is preserved by a fractional delay, so the
    result stays sample aligned.
    """
    ir = np.asarray(ir, dtype=np.float64)
    scale = float(np.clip(scale, 0.0, 2.0))
    if ir.ndim != 2 or ir.shape[0] < 2 or abs(scale - 1.0) < 1e-3:
        return ir
    n = ir.shape[1]
    if n < 8:
        return ir
    # measure the current ITD (L relative to R) with sub-sample accuracy
    a, b = ir[0], ir[1]
    na = float(np.sqrt((a ** 2).sum())); nb = float(np.sqrt((b ** 2).sum()))
    if na < EPS or nb < EPS:
        return ir
    nfft = int(2 ** math.ceil(math.log2(max(64, 4 * n))))
    X = np.fft.rfft(a, n=nfft) * np.conj(np.fft.rfft(b, n=nfft))
    cc = np.fft.irfft(X, n=nfft)
    cc = np.concatenate([cc[-n:], cc[: n + 1]])       # lags -n .. +n
    k = int(np.argmax(cc))
    if 0 < k < len(cc) - 1:                            # parabolic interpolation
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if abs(den) > EPS else 0.0
    else:
        frac = 0.0
    itd = (k - n) + float(np.clip(frac, -1.0, 1.0))    # samples, >0 = L delayed
    shift = itd * (1.0 - scale) * 0.5                  # split between the ears
    if abs(shift) < 1e-4:
        return ir
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    out = np.empty_like(ir)
    for i, sgn in ((0, -1.0), (1, +1.0)):              # L earlier, R later
        H = np.fft.rfft(ir[i], n=nfft) * np.exp(-2j * np.pi * f * (sgn * shift / sr))
        out[i] = np.fft.irfft(H, n=nfft)[:n]
    return out


def build_hrir_matrix(sr: int, hrtf: HRTFBase, sources: Sequence[VirtualSource],
                      taps: int = 256) -> np.ndarray:
    """Fold every virtual source into one ``(2, 2, taps)`` FIR matrix."""
    h = np.zeros((2, 2, taps), dtype=np.float64)
    for src in sources:
        ir = resampled_hrir(hrtf, src.az, src.el, sr, taps=taps)  # (2, taps)
        if abs(src.itd_scale - 1.0) > 1e-3:
            ir = scale_itd(ir, sr, src.itd_scale)
        cl, cr = src.coeffs()
        g = float(from_db(src.gain_db))
        d = int(round(max(0.0, src.delay_ms) * 1e-3 * sr))
        for ear in (0, 1):
            fir = ir[ear] * g
            if d > 0:
                fir = np.concatenate([np.zeros(min(d, taps - 1)), fir[: max(0, taps - d)]])
            if cl:
                h[ear, 0] += fir * cl
            if cr:
                h[ear, 1] += fir * cr
    return h


# --------------------------------------------------------------- room (3D IR)
def binaural_room_ir(sr: int, hrtf: HRTFBase, room_size: float = 0.35, wet_db: float = -16.0,
                     pre_delay_ms: float = 14.0, taps: Optional[int] = None,
                     seed: int = 1234) -> np.ndarray:
    """A stereo (2x2) room IR whose reflections are placed *in 3D*.

    Early reflections come from image sources of a shoebox room and are panned
    with the HRTF, the diffuse tail is decorrelated noise with air absorption.
    Convolution with this IR puts the listener in a real space instead of the
    "inside your skull" headphone stage.
    """
    rng = np.random.default_rng(seed)
    room_size = float(np.clip(room_size, 0.0, 1.0))
    if room_size <= 0.001:
        return np.zeros((2, 2, 8))
    # room dimensions in metres
    w = 4.2 + 9.0 * room_size
    l = 5.4 + 11.0 * room_size
    hgt = 2.6 + 2.2 * room_size
    tail_s = 0.16 + 0.95 * room_size
    n_taps = int(taps or min(int((tail_s + pre_delay_ms * 1e-3 + 0.05) * sr), sr * 2))
    ir = np.zeros((2, 2, n_taps))
    taps_h = max(64, min(256, n_taps // 2))
    # listener at ~40 % of the room, source in front
    ls = np.array([w * 0.42, l * 0.55, 1.35])
    sp = np.array([w * 0.42, l * 0.55 - 2.6, 1.55])
    absorb = 0.16 + 0.30 * (1.0 - room_size)     # bigger rooms are more live
    refl: List[Tuple[float, float, float, float, float]] = []  # delay, az, el, amp_l, amp_r
    for nx in (-1, 0, 1):
        for ny in (-1, 0, 1):
            for nz in (-1, 0, 1):
                if (nx, ny, nz) == (0, 0, 0):
                    continue
                img = np.array([
                    sp[0] if nx == 0 else (2 * (0 if nx < 0 else w) - sp[0]),
                    sp[1] if ny == 0 else (2 * (0 if ny < 0 else l) - sp[1]),
                    sp[2] if nz == 0 else (2 * (0 if nz < 0 else hgt) - sp[2]),
                ])
                d = float(np.linalg.norm(img - ls))
                if d > 14.0:
                    continue
                direction = img - ls
                az = math.degrees(math.atan2(direction[0], -direction[1]))
                el = math.degrees(math.atan2(direction[2], math.hypot(direction[0], direction[1])))
                bounces = int(nx != 0) + int(ny != 0) + int(nz != 0)
                amp = (1.0 - absorb) ** bounces / max(d, 0.6) ** 1.1
                if amp < 0.004:
                    continue
                refl.append((d / 343.0, az, el, amp, bounces))
    refl.sort(key=lambda r: r[0])
    refl = refl[:26]
    direct_delay = float(np.linalg.norm(sp - ls)) / 343.0
    base = max(0.0, pre_delay_ms * 1e-3 - direct_delay)
    for delay, az, el, amp, bounces in refl:
        idx = int(round((base + delay - direct_delay) * sr))
        if idx < 0 or idx + taps_h > n_taps:
            continue
        hr = resampled_hrir(hrtf, az, el, sr, taps=taps_h)
        fade = np.ones(taps_h)
        fade[:8] = np.linspace(0, 1, 8)
        for ear in (0, 1):
            ir[ear, 0, idx : idx + taps_h] += hr[ear] * amp * fade * (1.0 if bounces % 2 == 0 else 0.92)
            ir[ear, 1, idx : idx + taps_h] += hr[ear] * amp * fade * 0.92 * (1.0 if bounces % 2 else 0.92)
    # diffuse tail: decorrelated, damped noise, panned wide + overhead
    tail_start = int(round((base + (refl[0][0] - direct_delay if refl else 0.02)) * sr))
    tail_len = n_taps - tail_start
    if tail_len > 64:
        t = np.arange(tail_len) / sr
        decay = np.exp(-4.6 * t / max(tail_s, 0.05))
        # air absorption: the top end dies faster with distance
        noise_l = rng.standard_normal((2, tail_len))
        noise_r = rng.standard_normal((2, tail_len))
        for ear in (0, 1):
            for src_ch in (0, 1):
                n = (noise_l if src_ch == 0 else noise_r)[ear]
                spec = np.fft.rfft(n)
                f = np.fft.rfftfreq(tail_len, 1.0 / sr)
                damp = np.exp(-f / (5200.0 + 9000.0 * room_size))
                spec = spec * damp
                y = np.fft.irfft(spec, n=tail_len) * decay
                # cross-couple the channels a little for a diffuse field
                gain = 0.55 if ear == src_ch else 0.45
                ir[ear, src_ch, tail_start:] += y * gain * 0.9
    # Normalise the IR energy: a reverb's level must be set by ``wet_db`` and not
    # by how much noise the tail happens to contain.
    per_out = np.sqrt(np.maximum((ir ** 2).sum(axis=(1, 2)), EPS))
    scale = float(np.max(per_out))
    if scale > EPS:
        ir = ir / scale
    return ir * float(from_db(wet_db))


# ------------------------------------------------------------------ engine
@dataclass
class SpatialReport:
    mode: str = "off"
    sources: List[Dict[str, float]] = field(default_factory=list)
    nfft: int = 0
    ir_taps: int = 0
    room_tail_ms: float = 0.0
    hrtf: str = ""
    correlation_before: float = 0.0
    correlation_after: float = 0.0
    width_gain_db: float = 0.0
    side_mid_before: float = 0.0
    side_mid_after: float = 0.0
    decorrelated: bool = False
    flattened: bool = False
    mono_deviation_db: float = 0.0

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["sources"] = list(self.sources)
        return d


def correlation(x: np.ndarray) -> float:
    """Mean mid/side correlation coefficient (-1 wide, +1 mono)."""
    x = as_stereo(np.asarray(x, dtype=np.float64))
    l, r = x[:, 0], x[:, 1]
    d = math.sqrt(float((l ** 2).sum() * (r ** 2).sum())) + EPS
    return float((l * r).sum() / d)


def side_mid_energy(x: np.ndarray) -> float:
    """Energy ratio side/mid – the honest measure of how narrow a mix is."""
    x = as_stereo(np.asarray(x, dtype=np.float64))
    mid = (x[:, 0] + x[:, 1]) * 0.5
    side = (x[:, 0] - x[:, 1]) * 0.5
    return float((side ** 2).sum() / max(float((mid ** 2).sum()), EPS))


def _zp_highpass(x: np.ndarray, sr: int, f0: float, order: int = 4) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(max(1, int(order) // 2), float(np.clip(f0 / (sr / 2.0), 1e-4, 0.98)),
                 btype="high", output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=0)


def _decorrelated_side(mid: np.ndarray, sr: int, seed: int = 17) -> np.ndarray:
    """All-pass decorrelation of ``mid``, high-passed, level-normalised."""
    rng = np.random.default_rng(int(seed))
    f_a = np.sort(rng.uniform(200.0, 5200.0, 5))
    f_b = np.sort(rng.uniform(200.0, 5200.0, 5))
    f_b = np.array([f * (1.85 if i % 2 == 0 else 0.55) for i, f in enumerate(f_b)])
    side = (_allpass_chain(mid, sr, f_a) - _allpass_chain(mid, sr, f_b)) * 0.5
    # Steep, zero phase: a synthesised side layer must never widen the bass
    # image, and program material is bass-heavy enough that a gentle 4th order
    # slope leaks several dB of 20-120 Hz through.
    side = _zp_highpass(side, sr, 150.0, order=8)
    # Both all-pass chains start from a zero state, so their *difference* is
    # largest exactly where it should be silent – the first few tens of ms are a
    # start-up transient, not decorrelation. Fade it in over 50 ms.
    ramp = int(0.05 * sr)
    if 0 < ramp < side.shape[0]:
        side = side * np.concatenate([0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, ramp)),
                                      np.ones(side.shape[0] - ramp)])
    ref = float(np.sqrt(np.mean(mid ** 2)) + EPS)
    cur = float(np.sqrt(np.mean(side ** 2)) + EPS)
    return side * (0.30 * ref / cur)


def widen_narrow(x: np.ndarray, sr: int, amount: float = 0.5, floor: float = 0.10,
                 seed: int = 17) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Give a narrow (or dual-mono) mix something to be wide *with*.

    Most YouTube rips – and a lot of older material – are technically stereo but
    carry almost no side energy. Then a width knob and an ambience matrix have
    nothing to work on and "3D" does nothing at all. This synthesises the
    missing side signal from the mid with two different all-pass chains (the
    classic stereo-synthesiser trick) and adds it anti-symmetrically, so:

    * L+R stays *exactly* the original mid – mono playback is untouched,
    * the bass stays centred (the side layer is high-passed at 150 Hz),
    * nothing is delayed, so the A/B comparison stays sample aligned.

    It engages only when the measured side/mid energy is below ``floor``, so
    genuinely wide mixes are left completely alone.
    """
    x = as_stereo(np.asarray(x, dtype=np.float64))
    r = side_mid_energy(x)
    info: Dict[str, Any] = {"side_mid_before": round(r, 5), "engaged": False}
    if amount <= 0.0 or floor <= 0.0 or r >= floor:
        info["side_mid_after"] = round(r, 5)
        return x, info
    k = float(np.clip(amount, 0.0, 1.0)) * (1.0 - min(1.0, r / floor))
    mid = (x[:, 0] + x[:, 1]) * 0.5
    dec = _decorrelated_side(mid, sr, seed=seed) * k
    y = np.stack([x[:, 0] + dec, x[:, 1] - dec], axis=1)
    info.update({"engaged": True, "amount": round(k, 3),
                 "side_mid_after": round(side_mid_energy(y), 5),
                 "mono_sum_err": float(np.max(np.abs((y[:, 0] + y[:, 1]) - (x[:, 0] + x[:, 1]))))})
    return y, info


def spatialize(x: np.ndarray, sr: int, s: Optional[SpatialSettings] = None,
               hrtf: Optional[HRTFBase] = None, report: Optional[SpatialReport] = None,
               widen: bool = True) -> np.ndarray:
    """Run the whole 3D stage as one exact 2x2 MIMO convolution.

    Chain (all linear, folded into a single matrix so it costs one pass)::

        out = [ (1-w) I + w (Binaural + Room) ] . Image(width, mono bass)
              (or [ (1-w) I + w Crossfeed ] . Image  in crossfeed mode)
    """
    s = s or SpatialSettings()
    x = as_stereo(np.asarray(x, dtype=np.float64))
    n = x.shape[0]
    if report is None:
        report = SpatialReport()
    report.mode = s.mode
    if widen and s.decorrelation > 0 and s.mode not in ("off", None, "wide"):
        x, winfo = widen_narrow(x, sr, s.decorrelation, s.decorrelation_floor)
        report.decorrelated = bool(winfo.get("engaged"))
        report.side_mid_before = float(winfo.get("side_mid_before", 0.0))
        report.side_mid_after = float(winfo.get("side_mid_after", report.side_mid_before))
    corr_in = correlation(x)
    report.correlation_before = corr_in
    if s.mode in ("off", None) or (s.amount <= 0.001 and s.mode not in ("crossfeed",)):
        report.correlation_after = corr_in
        return x
    amount = float(np.clip(s.amount, 0.0, 1.0))
    if hrtf is None:
        hrtf = get_hrtf(s.hrtf, sr=sr, head_size=s.head_size, pinna=s.pinna)
    report.hrtf = hrtf.info().get("name", "?")

    # ---- image matrix (width + mono bass) as a causal FIR -----------------
    nfft_curve = 16384
    freqs_c = np.fft.rfftfreq(nfft_curve, 1.0 / sr)
    corner = max(float(s.mono_bass_hz), 0.0)
    taps_img = int(np.clip(round(6.0 * sr / max(corner, 40.0) / 2.0) * 2, 512, 8192)) if corner > 0 else 512
    img_fir, d_img = fir_from_freq(stereo_image_matrix(freqs_c, sr, width=s.width, mono_bass_hz=corner),
                                   nfft_curve, taps_img)
    report.width_gain_db = round(20 * math.log10(max(s.width, 1e-3)), 2)

    # ---- wet path ----------------------------------------------------------
    if s.mode == "crossfeed":
        taps_x = int(np.clip(round(6.0 * sr / max(s.crossfeed_cutoff_hz, 200.0) / 2.0) * 2, 512, 4096))
        wet_fir, d_wet = fir_from_freq(
            crossfeed_matrix(freqs_c, sr, level_db=s.crossfeed_db, cutoff_hz=s.crossfeed_cutoff_hz,
                             delay_ms=s.crossfeed_delay_ms), nfft_curve, taps_x)
        report.ir_taps = int(wet_fir.shape[-1])
    else:
        if hrtf is None:
            hrtf = get_hrtf(s.hrtf, sr=sr, head_size=s.head_size, pinna=s.pinna)
        hrir_taps = int(np.clip(s.hrir_taps, 64, 512))
        sources = default_layout(s)
        report.sources = [{"name": src.name, "az": round(src.az, 1), "el": round(src.el, 1),
                           "gain_db": round(src.gain_db, 2)} for src in sources]
        wet_fir = build_hrir_matrix(sr, hrtf, sources, taps=hrir_taps)
        if s.mode == "wide":
            wet_fir = np.zeros((2, 2, 8)); wet_fir[0, 0, 0] = wet_fir[1, 1, 0] = 1.0
            amount = 0.0
        elif s.room_size > 0.001 and s.mode in ("hybrid", "binaural"):
            tail_s = 0.16 + 0.95 * float(np.clip(s.room_size, 0.0, 1.0))
            room_taps = int((tail_s + max(0.0, s.room_pre_delay_ms) * 1e-3 + 0.05) * sr)
            room = binaural_room_ir(sr, hrtf, room_size=s.room_size, wet_db=s.room_wet_db,
                                    pre_delay_ms=s.room_pre_delay_ms, taps=room_taps)
            wet_fir = _add_fir(wet_fir, room)
            report.room_tail_ms = round(tail_s * 1000, 1)
        wet_fir, _ = align_fir(wet_fir)
        d_wet = 0
        report.ir_taps = int(wet_fir.shape[-1])

    # ---- combine into one matrix and run one exact overlap-save pass -------
    l_eff = int(img_fir.shape[-1] + wet_fir.shape[-1])
    nfft = int(np.clip(next_pow2(3 * l_eff), next_pow2(l_eff + 64), 1 << 18))
    nfft = max(nfft, next_pow2(l_eff + 64))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    Img = np.fft.rfft(img_fir, n=nfft, axis=-1)
    Wet = np.fft.rfft(wet_fir, n=nfft, axis=-1)
    ident = np.zeros_like(Wet)
    ident[0, 0, :] = 1.0     # frequency domain identity = all ones (delta at lag 0)
    ident[1, 1, :] = 1.0
    blend = (1.0 - amount) * ident + amount * Wet
    if s.flatten and s.mode not in ("crossfeed", "wide"):
        # Flatten the *blended* matrix: at amount < 1 the dry path interferes
        # with the HRTF path and that interference is itself a colouration.
        blend = flatten_matrix(blend, freqs, mono_weight=s.mono_weight)
        report.flattened = True
    Htot = matmul_bins(blend, Img)
    report.nfft = int(nfft)
    report.mono_deviation_db = round(mono_compatibility_db(Htot, freqs), 2)
    y = mimo_freq_filter(x, sr, Htot, nfft=nfft, l_eff=l_eff, delay=d_img + d_wet)

    # keep the stage level neutral: the loudness stage sets the final level
    if s.level_match:
        ri = float(np.sqrt(np.mean(x ** 2)) + EPS)
        ro = float(np.sqrt(np.mean(y ** 2)) + EPS)
        if ro > EPS and ri > EPS:
            y = y * (ri / ro)
    report.correlation_after = correlation(y)
    if not report.side_mid_before and not report.side_mid_after:
        report.side_mid_before = round(side_mid_energy(x), 5)
        report.side_mid_after = round(side_mid_energy(y), 5)
    return y


def _add_fir(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum two (2, 2, L) FIR matrices of different lengths."""
    L = max(a.shape[-1], b.shape[-1])
    out = np.zeros((2, 2, L), dtype=np.float64)
    out[:, :, : a.shape[-1]] += a
    out[:, :, : b.shape[-1]] += b
    return out


def matmul_bins(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Per-bin 2x2 matrix product of ``(2, 2, bins)`` arrays."""
    out = np.empty(A.shape, dtype=np.result_type(A.dtype, B.dtype))
    for i in range(2):
        for j in range(2):
            out[i, j] = A[i, 0] * B[0, j] + A[i, 1] * B[1, j]
    return out


__all__ = ["mono_to_stereo", "side_mid_energy", "widen_narrow", "flatten_matrix", "scale_itd",
    "mono_compatibility_db",
    "SpatialReport", "SpatialSettings", "VirtualSource", "_add_fir", "align_fir",
    "binaural_room_ir", "build_hrir_matrix", "correlation", "crossfeed_matrix",
    "default_layout", "fir_from_freq", "matmul_bins", "mimo_convolve", "mimo_freq_filter",
    "next_pow2", "spatialize", "stereo_image_matrix",
]


# ------------------------------------------------------- mono -> stereo upmix
def _allpass_chain(x: np.ndarray, sr: int, freqs: Sequence[float], q: float = 0.707) -> np.ndarray:
    """Cascade of 2nd-order all-pass sections: same magnitude, different phase."""
    y = np.asarray(x, dtype=np.float64)
    for f0 in freqs:
        w0 = 2.0 * math.pi * min(float(f0), sr * 0.45) / sr
        alpha = math.sin(w0) / (2.0 * q)
        cw = math.cos(w0)
        a0 = 1.0 + alpha
        b = np.array([(1.0 - alpha) / a0, (-2.0 * cw) / a0, (1.0 + alpha) / a0])
        a = np.array([1.0, (-2.0 * cw) / a0, (1.0 - alpha) / a0])
        y = lfilter(b, a, y, axis=0)
    return y


def mono_to_stereo(x: np.ndarray, sr: int, width: float = 0.55, seed: int = 7) -> np.ndarray:
    """Turn a mono source into a phase-decorrelated stereo signal.

    Classic stereo-synthesiser trick: run the mono signal through two different
    all-pass chains and use their *difference* as the side component. Because
    all-pass filters do not change magnitude, the two chains stay equal in
    level and the sum L+R reproduces the original mono exactly – so the result
    is mono compatible and cannot comb-filter on a phone speaker. The phase
    difference grows with frequency, which naturally keeps the bass centred.
    """
    mono = np.asarray(x, dtype=np.float64)
    mono = mono.mean(axis=1) if mono.ndim > 1 else mono
    rng = np.random.default_rng(int(seed))
    f_a = np.sort(rng.uniform(180.0, 5200.0, 5))
    f_b = np.sort(rng.uniform(180.0, 5200.0, 5))
    # keep the chains clearly different
    f_b = np.array([f * (1.9 if i % 2 == 0 else 0.53) for i, f in enumerate(f_b)])
    left = _allpass_chain(mono, sr, f_a)
    right = _allpass_chain(mono, sr, f_b)
    side = (left - right) * 0.5 * float(np.clip(width, 0.0, 1.5))
    # tilt the side: no decorrelation below ~150 Hz (bass stays centred)
    side = apply_bands(np.stack([side, side], axis=1), sr,
                       [Band("highpass", f0=150.0, q=0.707, order=2)])[:, 0]
    # never let the upmix itself clip a hot source: back the side off if needed
    in_peak = float(np.max(np.abs(mono)))
    side_peak = float(np.max(np.abs(side)))
    if in_peak + side_peak > 0.98:
        k = max(0.0, (0.98 - in_peak) / max(side_peak, 1e-9))
        side = side * min(1.0, k)
    return np.stack([mono + side, mono - side], axis=1)
