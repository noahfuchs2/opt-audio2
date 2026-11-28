"""EBU R128 / ITU-R BS.1770 loudness metering and normalisation.

Implemented from the published formulas (K-weighting, 400 ms blocks with 75 %
overlap, absolute -70 LUFS gate, relative -10 LU gate) so the numbers you see
are the same ones a real broadcast meter shows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.signal import lfilter, sosfilt

from .dynamics import LimiterSettings, limit, true_peak
from .util import EPS, as_stereo, ensure_2d, from_db


def k_weighting_sos(sr: int) -> np.ndarray:
    """K-weighting (BS.1770) as a second-order-section cascade."""
    # Stage 1: pre-filter (high shelf, +4 dB above ~1.5 kHz)
    f0, G, Q = 1681.9744509555319, 3.999843853973347, 0.7071752369554193
    K = np.tan(np.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.5
    a0 = 1.0 + K / Q + K * K
    b1 = np.array([Vh + Vb * K / Q + K * K, 2.0 * (K * K - Vh), Vh - Vb * K / Q + K * K]) / a0
    a1 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])
    # Stage 2: RLB weighting (high pass ~38 Hz)
    f0, Q = 38.13547087613982, 0.5003270373253953
    K = np.tan(np.pi * f0 / sr)
    a0 = 1.0 + K / Q + K * K
    b2 = np.array([1.0, -2.0, 1.0]) / a0
    a2 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])
    return np.array([
        np.concatenate([b1, [1.0], a1[1:]]),
        np.concatenate([b2, [1.0], a2[1:]]),
    ])


def channel_weights(channels: int) -> np.ndarray:
    if channels <= 2:
        return np.ones(channels)
    w = np.ones(channels)
    # L R C LFE Ls Rs -> surround channels get +1.5 dB, LFE is excluded
    if channels >= 6:
        w[3] = 0.0
        w[4] = w[5] = 1.41
    return w


def k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    return sosfilt(k_weighting_sos(sr), ensure_2d(np.asarray(x, dtype=np.float64)), axis=0)


def block_loudness(x: np.ndarray, sr: int, block_s: float = 0.4, step_s: float = 0.1,
                   k_weighted: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Loudness of gated measurement blocks (LUFS) plus their centre times (s).

    Uses a running mean instead of windowed copies: O(n) time, O(1) extra
    memory, so metering a whole album stays cheap.
    """
    from scipy.ndimage import uniform_filter1d

    x = ensure_2d(np.asarray(x, dtype=np.float64))
    y = k_weight(x, sr) if k_weighted is None else k_weighted
    w = channel_weights(x.shape[1])
    n = y.shape[0]
    n_block = max(1, int(round(block_s * sr)))
    n_step = max(1, int(round(step_s * sr)))
    if n < n_block:
        y = np.pad(y, ((0, n_block - n), (0, 0)))
        n = n_block
    z = np.zeros(n)
    for c in range(y.shape[1]):
        if w[c] == 0.0:
            continue
        z += w[c] * uniform_filter1d(y[:, c] ** 2, size=n_block, mode="constant", origin=0)
    half = n_block // 2
    idx = np.arange(half, n - half, n_step)
    if idx.size == 0:
        idx = np.array([half])
    zz = z[idx]
    l = -0.691 + 10.0 * np.log10(np.maximum(zz, EPS))
    return l, idx / sr


def integrated_loudness(x: np.ndarray, sr: int) -> float:
    """LUFS-I with the two EBU gating stages."""
    l, _ = block_loudness(x, sr, block_s=0.4, step_s=0.1)
    l = l[np.isfinite(l)]
    if l.size == 0:
        return -np.inf
    abs_gate = -70.0
    above = l[l > abs_gate]
    if above.size == 0:
        return -np.inf
    l_g = _mean_power_db(above)
    rel = l_g - 10.0
    final = l[l > rel]
    if final.size == 0:
        return float(l_g)
    return float(_mean_power_db(final))


def _mean_power_db(values_db: np.ndarray) -> float:
    """Average of loudness values in the power domain (BS.1770 style)."""
    return float(-0.691 + 10.0 * np.log10(np.maximum(np.mean(np.power(10.0, (values_db + 0.691) / 10.0)), EPS)))


def short_term_loudness(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """3 s short-term loudness (LUFS-S), 1 s step – the R128 'S' value."""
    return block_loudness(x, sr, block_s=3.0, step_s=1.0)


def loudness_range(x: np.ndarray, sr: int) -> float:
    """EBU Tech 3342 LRA in LU (95th - 10th percentile of gated short-term)."""
    l, _ = short_term_loudness(x, sr)
    l = l[np.isfinite(l)]
    if l.size < 3:
        return 0.0
    above = l[l > -70.0]
    if above.size < 3:
        return 0.0
    l_g = _mean_power_db(above)
    gated = above[above > l_g - 20.0]
    if gated.size < 3:
        gated = above
    return float(np.percentile(gated, 95) - np.percentile(gated, 10))


def momentary_loudness(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """400 ms momentary loudness curve for the UI meter."""
    return block_loudness(x, sr, block_s=0.4, step_s=0.1)


@dataclass
class LoudnessInfo:
    lufs_i: float
    lufs_s_max: float
    lra: float
    true_peak_db: float
    plr: float
    gain_to_target_db: float = 0.0

    def to_dict(self) -> dict:
        return {
            "lufs_i": round(self.lufs_i, 2), "lufs_s_max": round(self.lufs_s_max, 2),
            "lra": round(self.lra, 2), "true_peak_db": round(self.true_peak_db, 2),
            "plr": round(self.plr, 2), "gain_to_target_db": round(self.gain_to_target_db, 2),
        }


def _gated_mean(values_db: np.ndarray) -> float:
    v = values_db[np.isfinite(values_db)]
    if v.size == 0:
        return -np.inf
    above = v[v > -70.0]
    if above.size == 0:
        return -np.inf
    l_g = _mean_power_db(above)
    final = v[v > l_g - 10.0]
    return _mean_power_db(final) if final.size else float(l_g)


def measure_loudness(x: np.ndarray, sr: int, target_lufs: float = -14.0, tp_factor: int = 4,
                     true_peak_db: Optional[float] = None) -> LoudnessInfo:
    """One pass of K-weighting feeds every meter (fast + consistent)."""
    x = ensure_2d(np.asarray(x, dtype=np.float64))
    y = k_weight(x, sr)
    l, _ = block_loudness(x, sr, 0.4, 0.1, k_weighted=y)
    lufs_i = _gated_mean(l)
    ls, _ = block_loudness(x, sr, 3.0, 1.0, k_weighted=y)
    ls = ls[np.isfinite(ls)]
    lufs_s_max = float(np.max(ls)) if ls.size else -np.inf
    above = ls[ls > -70.0]
    if above.size >= 3:
        l_g = _mean_power_db(above)
        gated = above[above > l_g - 20.0]
        if gated.size < 3:
            gated = above
        lra = float(np.percentile(gated, 95) - np.percentile(gated, 10))
    else:
        lra = 0.0
    tp = true_peak(x, sr, factor=tp_factor) if true_peak_db is None else float(true_peak_db)
    gain = 0.0 if not np.isfinite(lufs_i) else target_lufs - lufs_i
    return LoudnessInfo(lufs_i=lufs_i, lufs_s_max=lufs_s_max, lra=lra, true_peak_db=tp,
                        plr=(tp - lufs_i) if np.isfinite(lufs_i) else 0.0, gain_to_target_db=gain)


def normalize_loudness(
    x: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.0,
    dynamic: bool = False,
    max_gain_db: float = 24.0,
    min_gain_db: float = -24.0,
    dynamic_window_s: float = 3.0,
    dynamic_strength: float = 0.6,
    limiter: Optional[LimiterSettings] = None,
) -> Tuple[np.ndarray, dict]:
    """Two-pass loudness normalisation.

    ``dynamic=False`` -> one static gain (transparent, keeps the mix dynamics).
    ``dynamic=True``  -> slow gain riding towards the target (evens out wildly
    inconsistent YouTube rips), still limited by ``ceiling_dbtp``.
    """
    x = as_stereo(np.asarray(x, dtype=np.float64))
    info = measure_loudness(x, sr, target_lufs=target_lufs)
    report = {"before": info.to_dict()}
    if not np.isfinite(info.lufs_i):
        return x, {"before": info.to_dict(), "applied_db": 0.0, "mode": "silent", "after": info.to_dict()}
    if dynamic:
        from scipy.ndimage import uniform_filter1d

        from .util import one_pole

        strength = float(np.clip(dynamic_strength, 0.0, 1.0))
        base = float(np.clip(info.gain_to_target_db, min_gain_db, max_gain_db))
        ls, times = short_term_loudness(x, sr)
        ls = np.where(np.isfinite(ls), ls, info.lufs_i)
        smoothed = uniform_filter1d(ls, size=max(1, int(dynamic_window_s)), mode="nearest")
        ride = strength * (target_lufs - (smoothed + base))
        gain_blocks = np.clip(base + ride, min_gain_db, max_gain_db)
        n = x.shape[0]
        src = times if times.size > 1 else np.array([0.0, float(n / sr)])
        if times.size <= 1:
            gain_blocks = np.array([base, base])
        curve = np.interp(np.arange(n) / sr, src, gain_blocks)
        curve = one_pole(curve, np.exp(-1.0 / (0.25 * sr)))  # 250 ms glide
        curve = np.clip(curve, min_gain_db, max_gain_db)
        y = x * from_db(curve)[:, None]
        applied = base
        mode = "dynamic"
    else:
        applied = float(np.clip(info.gain_to_target_db, min_gain_db, max_gain_db))
        y = x * from_db(applied)
        mode = "static"
    if mode == "dynamic":
        # second pass: trim so the *integrated* result really lands on target
        reached = integrated_loudness(y, sr)
        if np.isfinite(reached):
            trim = float(np.clip(target_lufs - reached, min_gain_db, max_gain_db))
            y = y * from_db(trim)
            applied = applied + trim
    res = limit(y, sr, limiter or LimiterSettings(ceiling_db=ceiling_dbtp, release_ms=120.0))
    after = measure_loudness(res.audio, sr, target_lufs=target_lufs, true_peak_db=res.est_true_peak_db)
    report.update({
        "applied_db": round(applied, 2), "mode": mode,
        "limiter_attenuation_db": round(res.attenuation_max_db, 2),
        "after": after.to_dict(),
    })
    return res.audio, report


__all__ = [
    "LoudnessInfo", "block_loudness", "channel_weights", "integrated_loudness", "k_weight",
    "k_weighting_sos", "loudness_range", "measure_loudness", "momentary_loudness",
    "normalize_loudness", "short_term_loudness",
]
