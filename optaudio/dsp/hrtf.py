"""Binaural HRTF engine.

Two sources of head-related impulse responses:

``ModelHRTF``
    A parametric model synthesised from psychoacoustic first principles
    (Woodworth ITD, rigid-sphere frequency dependent ILD, pinna notch/peak
    cues for elevation and front/back, torso reflection). No third party data,
    small footprint, and *personalisable* through ``head_size``.

``SofaHRTF``
    Real measured HRTFs from a ``.sofa`` file (AES69 / SOFA conventions,
    e.g. KEMAR or CIPIC). Drop a file into ``~/.optaudio/hrtf/`` and select it.
    Requires ``pip install optaudio[sofa]`` (h5py).

Coordinate system used by the whole app: azimuth **clockwise** seen from above
(0° = front, +90° = right, 180° = back), elevation up positive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import fftconvolve

from .util import EPS

C_SOUND = 343.0
DEFAULT_HEAD_RADIUS = 0.0935  # m – tuned so ITD(90 deg) = 0.70 ms, matching KEMAR (0.726 ms)


def log_smooth(mag: np.ndarray, freqs: np.ndarray, octaves: float = 1.0 / 3.0) -> np.ndarray:
    """Smooth a magnitude curve with a constant fractional-bandwidth (log) window.

    Vectorised with ``np.add.reduceat`` – a 1/3-octave smoothing of a 64k-bin
    curve has to be cheap because it runs inside every HRTF lookup.
    """
    mag = np.asarray(mag, dtype=np.float64)
    f = np.maximum(np.asarray(freqs, dtype=np.float64), 1.0)
    lf = np.log2(f)
    lo = np.clip(np.searchsorted(lf, lf - octaves / 2.0), 0, len(f) - 1)
    hi = np.clip(np.searchsorted(lf, lf + octaves / 2.0), 1, len(f))
    p2 = mag ** 2
    csum = np.concatenate([[0.0], np.cumsum(p2)])
    span = np.maximum(hi - lo, 1)
    return np.sqrt(np.maximum((csum[hi] - csum[lo]) / span, 0.0))


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class HRTFBase:
    """Interface every HRTF source implements."""

    name = "base"
    sr = 48000

    def hrir(self, azimuth_deg: float, elevation_deg: float = 0.0, taps: int = 256) -> np.ndarray:
        raise NotImplementedError

    def info(self) -> dict:
        return {"name": self.name, "sample_rate": self.sr, "kind": "unknown"}


# --------------------------------------------------------------------- model
class ModelHRTF(HRTFBase):
    """Parametric binaural model (own implementation, no external data)."""

    name = "model"

    def __init__(self, sr: int = 48000, head_radius: float = DEFAULT_HEAD_RADIUS,
                 pinna: float = 1.0, torso: float = 1.0, taps: int = 512,
                 diffuse_eq: bool = True, eq_limit_db: float = 10.0):
        self.sr = int(sr)
        self.head_radius = float(head_radius)
        self.pinna = float(np.clip(pinna, 0.0, 2.0))
        self.torso = float(np.clip(torso, 0.0, 2.0))
        self.taps = int(taps)
        self.diffuse_eq = bool(diffuse_eq)
        self.eq_limit_db = float(eq_limit_db)
        self._cache: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._df: Optional[np.ndarray] = None
        self._df_key: Optional[int] = None

    # ------------------------------------------------------------- geometry
    @staticmethod
    def _lateral_angle(azimuth_deg: float) -> float:
        """0 deg (front/back) .. 90 deg (fully to the side), sign preserved."""
        az = ((float(azimuth_deg) + 180.0) % 360.0) - 180.0
        a = abs(az)
        return math.copysign(a if a <= 90.0 else 180.0 - a, az)

    def itd(self, azimuth_deg: float, elevation_deg: float = 0.0) -> float:
        """Woodworth ITD in seconds (>0 => source on the right).

        Front/back symmetric by construction (ITD alone cannot tell front from
        back – that is what the pinna cues below are for).
        """
        lat = math.radians(self._lateral_angle(azimuth_deg))
        el = math.radians(float(elevation_deg))
        theta = math.asin(max(-1.0, min(1.0, math.cos(el) * math.sin(lat))))
        return (self.head_radius / C_SOUND) * (math.sin(theta) + theta)

    @staticmethod
    def _ramp(f: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
        """Smooth 0..1 transition (log spaced) between two frequencies."""
        return smoothstep(np.log2(np.maximum(f, 1.0) / f_lo) / np.log2(f_hi / f_lo))

    def _ild_db(self, freqs: np.ndarray, azimuth_deg: float, elevation_deg: float) -> np.ndarray:
        """Inter-aural level difference in dB (positive = right ear louder).

        Fitted to measured KEMAR data: ~4 dB at 1 kHz, ~13 dB at 4 kHz and a
        second rise towards 8-14 kHz for lateral sources, ~0 dB below 350 Hz.
        """
        lat = math.sin(math.radians(abs(self._lateral_angle(azimuth_deg))))
        side = 1.0 if self._lateral_angle(azimuth_deg) >= 0 else -1.0
        f = np.maximum(np.asarray(freqs, dtype=np.float64), 1.0)
        ild = 14.0 * (lat ** 1.1) * self._ramp(f, 350.0, 7000.0)
        ild += 8.0 * (lat ** 1.4) * self._ramp(f, 6000.0, 14000.0)
        # elevation reduces the lateral cue a little (source over the head)
        ild *= 1.0 - 0.25 * smoothstep(abs(float(elevation_deg)) / 90.0)
        # behind the head the ILD is slightly smaller above 4 kHz
        az = abs(float(azimuth_deg)) % 360.0
        rear = smoothstep((az - 90.0) / 60.0) if az > 90 else 0.0
        ild -= 3.0 * rear * self._ramp(f, 4000.0, 12000.0)
        return side * ild

    def _ild_curve(self, freqs: np.ndarray, azimuth_deg: float, elevation_deg: float) -> Tuple[np.ndarray, np.ndarray]:
        """(left ear gain, right ear gain) linear magnitude curves."""
        ild = self._ild_db(freqs, azimuth_deg, elevation_deg)
        # constant power split: g_r/g_l is exactly the wanted ILD while
        # g_r^2 + g_l^2 == 1, so panning never changes the loudness
        ratio = np.power(10.0, ild / 20.0)
        g_r = ratio / np.sqrt(1.0 + ratio ** 2)
        g_l = 1.0 / np.sqrt(1.0 + ratio ** 2)
        az = abs(float(azimuth_deg)) % 360.0
        f = np.maximum(np.asarray(freqs, dtype=np.float64), 1.0)
        # head shadow rolls the top end off for sources far to the side/behind
        shade = -2.0 * smoothstep((az - 60.0) / 90.0) * self._ramp(f, 8000.0, 18000.0)
        return g_l * 10.0 ** (shade / 20.0), g_r * 10.0 ** (shade / 20.0)

    def _pinna_filters(self, freqs: np.ndarray, azimuth_deg: float, elevation_deg: float) -> np.ndarray:
        """Direction dependent spectral colouring (pinna notch + concha peak)."""
        az = abs(float(azimuth_deg))
        el = float(elevation_deg)
        f = np.maximum(np.asarray(freqs, dtype=np.float64), 1.0)
        rear = smoothstep((az - 80.0) / 70.0) if az > 80 else 0.0
        # N0 notch drops with elevation and moves down for rear sources
        f_notch = 8300.0 - 42.0 * el - 1800.0 * rear
        f_notch = float(np.clip(f_notch, 3500.0, 11000.0))
        depth = (3.0 + 6.5 * smoothstep(abs(el) / 60.0) + 3.0 * rear) * self.pinna
        width = f_notch / 4.2
        notch = 1.0 - (1.0 - 10.0 ** (-depth / 20.0)) * np.exp(-0.5 * ((np.log(f / f_notch)) / (width / f_notch)) ** 2)
        # concha peak around 4-5 kHz for frontal sources
        f_peak = 4700.0 - 900.0 * rear
        peak_db = (4.2 - 2.2 * rear - 1.6 * smoothstep(abs(el) / 70.0)) * self.pinna
        peak = 1.0 + (10.0 ** (peak_db / 20.0) - 1.0) * np.exp(-0.5 * ((np.log(f / f_peak)) / 0.42) ** 2)
        # a broad low-frequency pinna/torso gain for lateral sources
        return notch * peak

    def direction_magnitude(self, freqs: np.ndarray, azimuth_deg: float,
                            elevation_deg: float = 0.0) -> np.ndarray:
        """``(2, bins)`` linear magnitude of both ears, without phase."""
        g_l, g_r = self._ild_curve(freqs, azimuth_deg, elevation_deg)
        p_near = self._pinna_filters(freqs, azimuth_deg, elevation_deg)
        p_far = 1.0 + (p_near - 1.0) * 0.45
        if self._lateral_angle(azimuth_deg) >= 0:
            p_r, p_l = p_near, p_far
        else:
            p_r, p_l = p_far, p_near
        shade = self._head_shade(freqs, azimuth_deg)
        return np.stack([g_l * p_l * shade, g_r * p_r * shade])

    def _head_shade(self, freqs: np.ndarray, azimuth_deg: float) -> np.ndarray:
        az = abs(float(azimuth_deg)) % 360.0
        f = np.maximum(np.asarray(freqs, dtype=np.float64), 1.0)
        shade_db = -2.0 * smoothstep((az - 60.0) / 90.0) * self._ramp(f, 8000.0, 18000.0)
        return 10.0 ** (shade_db / 20.0)

    def diffuse_field(self, freqs: np.ndarray) -> np.ndarray:
        """RMS magnitude averaged over the whole sphere (both ears).

        Dividing each direction by this removes the *common* colouration a head
        adds – the concha/pinna resonance that would otherwise make every track
        sound brighter and honkier after 3D rendering – while leaving the
        direction dependent part (ITD, ILD, notches) exactly alone. This is the
        standard "diffuse-field equalised" HRTF used for headphone rendering.
        """
        f = np.asarray(freqs, dtype=np.float64)
        key = (f.size, round(self.head_radius, 6), round(self.pinna, 4),
               round(self.torso, 4), round(self.eq_limit_db, 3))
        if self._df is not None and self._df_key == key:
            return self._df
        acc = np.zeros(f.size)
        weight = 0.0
        for el in (-30.0, 0.0, 30.0, 60.0):
            w = math.cos(math.radians(el))
            for az in range(0, 360, 15):
                m = self.direction_magnitude(f, float(az), el)
                acc += w * (m ** 2).mean(axis=0)
                weight += w
        df = np.sqrt(acc / max(weight, EPS) + EPS)
        df = log_smooth(df, f, octaves=1.0 / 3.0)
        med = float(np.median(df[df > 0])) if np.any(df > 0) else 1.0
        lim = 10.0 ** (self.eq_limit_db / 20.0)
        df = np.clip(df, med / lim, med * lim)
        # keep the overall level untouched (a pure timbre correction)
        df = df * (med / max(float(np.median(df)), EPS))
        self._df = df
        self._df_key = key
        return df

    def hrir(self, azimuth_deg: float, elevation_deg: float = 0.0, taps: Optional[int] = None) -> np.ndarray:
        """Return ``(2, taps)`` – [left ear, right ear] impulse responses."""
        taps = int(taps or self.taps)
        key = (int(round(azimuth_deg * 2)), int(round(elevation_deg * 2)), taps)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        az = float(azimuth_deg)
        el = float(elevation_deg)
        nfft = int(2 ** math.ceil(math.log2(max(2048, taps * 4))))
        freqs = np.fft.rfftfreq(nfft, 1.0 / self.sr)
        g_l, g_r = self._ild_curve(freqs, az, el)
        right_is_near = self._lateral_angle(az) >= 0
        p_near = self._pinna_filters(freqs, az, el)
        p_far = 1.0 + (p_near - 1.0) * 0.45   # the far ear hears much less pinna colouring
        p_r, p_l = (p_near, p_far) if right_is_near else (p_far, p_near)
        df = self.diffuse_field(freqs) if self.diffuse_eq else np.ones_like(freqs)
        itd = self.itd(az, el)          # > 0 => source on the right
        # The *far* ear hears everything later: for a source on the right the
        # LEFT ear signal has to be delayed, not the right one.
        delay_l = max(0.0, itd)
        delay_r = max(0.0, -itd)
        base_delay = taps / self.sr * 0.12  # keep the IR away from sample 0
        H = np.zeros((2, len(freqs)), dtype=np.complex128)
        for i, (g, p, d) in enumerate(((g_l, p_l, delay_l), (g_r, p_r, delay_r))):
            phase = np.exp(-2j * np.pi * freqs * (d + base_delay))
            Hi = g * p * phase
            # torso/shoulder reflection (~2.2 ms, direction dependent)
            if self.torso > 0:
                t_delay = 0.0022 + 0.0006 * abs(math.sin(math.radians(az)))
                amp = 0.24 * self.torso * (0.4 + 0.6 * smoothstep((90.0 - abs(el)) / 90.0))
                refl_az = az + (140.0 if az >= 0 else -140.0)
                refl_itd = self.itd(refl_az, el)
                extra = max(0.0, -refl_itd if i == 1 else refl_itd)
                Hi = Hi + amp * g * 0.6 * np.exp(-2j * np.pi * freqs * (t_delay + extra + base_delay))
            # The diffuse field is head colouration shared by *every* direction
            # and every propagation path, so it is divided out of the complete
            # transfer function. Applying it to the direct term alone re-weights
            # the reflection relative to the direct sound, which bends the
            # interaural level curve – i.e. the localisation cue itself.
            H[i] = Hi / df
        ir = np.fft.irfft(H, n=nfft, axis=1)[:, :taps]
        # fade the tail so truncation cannot click
        win = np.ones(taps)
        fade = max(8, taps // 8)
        win[-fade:] = np.linspace(1.0, 0.0, fade)
        ir = ir * win[None, :]
        # Normalise in the *frequency* domain with a pink-ish program weighting so
        # every direction has the same perceived loudness while the interaural
        # balance (the localisation cue) is preserved.
        Hr = np.fft.rfft(ir, n=nfft, axis=1)
        w = 1.0 / np.maximum(freqs, 200.0)
        power = float(np.sqrt(np.sum((np.abs(Hr) ** 2) * w[None, :]) / np.sum(w) + EPS))
        ir = ir / max(power, EPS)
        self._cache[key] = ir
        return ir

    def info(self) -> dict:
        return {
            "name": "ModelHRTF (parametric)", "sample_rate": self.sr, "kind": "model",
            "head_radius_m": self.head_radius, "max_itd_ms": round(self.itd(90.0) * 1000, 3),
            "taps": self.taps, "diffuse_field_equalised": bool(self.diffuse_eq),
            "personalisable": True,
            "description": "Woodworth ITD + rigid sphere ILD + pinna cues + torso reflection",
        }


# ---------------------------------------------------------------------- SOFA
class SofaHRTF(HRTFBase):
    """Measured HRTF from a SOFA (HDF5) file – AES69 SimpleFreeFieldHRIR."""

    name = "sofa"

    def __init__(self, ir: np.ndarray, positions: np.ndarray, sr: float, path: str = "",
                 delay: Optional[np.ndarray] = None, title: str = "",
                 diffuse_eq: bool = True, eq_limit_db: float = 10.0):
        self.ir = np.asarray(ir, dtype=np.float64)          # (M, R, N)
        self.positions = np.asarray(positions, dtype=np.float64)  # (M, 3) az, el, dist
        self.sr = int(sr)
        self.path = path
        self.delay = np.asarray(delay, dtype=np.float64) if delay is not None else None
        self.title = title or Path(path).stem
        self.name = f"sofa:{self.title}"
        self._cache: Dict[Tuple[int, int], np.ndarray] = {}
        self.diffuse_eq = bool(diffuse_eq)
        self.eq_limit_db = float(eq_limit_db)
        self._df: Optional[np.ndarray] = None
        self._df_key: Optional[int] = None
        self._az = self.positions[:, 0] % 360.0
        self._el = self.positions[:, 1]

    @classmethod
    def load(cls, path: "str | Path", diffuse_eq: bool = True,
             eq_limit_db: float = 10.0) -> "SofaHRTF":
        try:
            import h5py  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Reading measured .sofa HRTFs needs h5py: pip install 'optaudio[sofa]'"
            ) from exc
        path = str(path)
        with h5py.File(path, "r") as f:
            ir = f["Data.IR"][:]
            sr = float(np.ravel(f["Data.SamplingRate"][:])[0])
            pos = f["SourcePosition"][:]
            delay = f["Data.Delay"][:] if "Data.Delay" in f else None
            title = ""
            try:
                title = f.attrs.get("ListenerShortName", "")
                title = title.decode() if isinstance(title, bytes) else str(title)
            except Exception:
                title = ""
        if ir.ndim != 3:
            raise ValueError(f"unsupported Data.IR shape {ir.shape}")
        if delay is not None and np.any(np.abs(delay) > 0):
            d = np.ravel(delay)
            shift = int(round(float(np.min(d)) * sr))
            if shift > 0:
                ir = np.concatenate([ir[:, :, shift:], np.zeros_like(ir[:, :, :shift])], axis=2)
        return cls(ir, pos, sr, path=path, delay=None, title=title,
                   diffuse_eq=diffuse_eq, eq_limit_db=eq_limit_db)

    # ------------------------------------------------------------- lookup
    def nearest(self, azimuth_deg: float, elevation_deg: float) -> int:
        """Index of the nearest measured direction.

        SOFA stores azimuth counter-clockwise (90° = left), this API is
        clockwise (90° = right), hence the sign flip.
        """
        az = (-float(azimuth_deg)) % 360.0
        el = float(np.clip(elevation_deg, float(self._el.min()), float(self._el.max())))
        d_az = np.abs((self._az - az + 180.0) % 360.0 - 180.0)
        d_el = np.abs(self._el - el)
        # azimuth matters more than elevation for the perceived direction
        cost = (d_az / 180.0) ** 2 + 1.6 * (d_el / 90.0) ** 2
        return int(np.argmin(cost))

    def hrir(self, azimuth_deg: float, elevation_deg: float = 0.0, taps: Optional[int] = None) -> np.ndarray:
        key = (int(round(azimuth_deg)), int(round(elevation_deg)))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        i = self.nearest(azimuth_deg, elevation_deg)
        ir = self.ir[i]  # (R, N)
        if ir.shape[0] < 2:
            ir = np.repeat(ir, 2, axis=0)
        ir = ir[:2].copy()
        n = ir.shape[1]
        if taps is not None:
            if taps < n:
                ir = ir[:, :taps]
            else:
                ir = np.pad(ir, ((0, 0), (0, taps - n)))
        # Remove the diffuse-field colouration that every direction shares (the
        # concha/pinna resonance – see ModelHRTF.diffuse_field) and normalise in
        # the frequency domain with a pink-ish program weighting so each
        # direction has the same perceived loudness. The interaural balance,
        # i.e. the actual localisation cue, survives both steps.
        nfft = int(2 ** math.ceil(math.log2(max(2048, ir.shape[1] * 2))))
        freqs = np.fft.rfftfreq(nfft, 1.0 / self.sr)
        Hr = np.fft.rfft(ir, n=nfft, axis=1)
        if self.diffuse_eq:
            Hr = Hr / self.diffuse_field(nfft)[None, :]
        w = 1.0 / np.maximum(freqs, 200.0)
        power = float(np.sqrt(np.sum((np.abs(Hr) ** 2) * w[None, :]) / np.sum(w) + EPS))
        Hr = Hr / max(power, EPS)
        ir = np.fft.irfft(Hr, n=nfft, axis=1)[:, : ir.shape[1]].copy()
        self._cache[key] = ir
        return ir

    def diffuse_field(self, nfft: int) -> np.ndarray:
        """RMS magnitude averaged over every measurement and both ears."""
        if self._df is not None and self._df_key == int(nfft):
            return self._df
        step = max(1, self.ir.shape[0] // 120)
        spec = np.abs(np.fft.rfft(self.ir[:: step], n=int(nfft), axis=2)) ** 2
        df = np.sqrt(spec.mean(axis=(0, 1)) + EPS)
        df = log_smooth(df, np.fft.rfftfreq(int(nfft), 1.0 / self.sr), octaves=1.0 / 3.0)
        med = float(np.median(df[df > 0])) if np.any(df > 0) else 1.0
        lim = 10.0 ** (self.eq_limit_db / 20.0)
        df = np.clip(df, med / lim, med * lim)
        self._df = df * (med / max(float(np.median(df)), EPS))
        self._df_key = int(nfft)
        return self._df

    def directions(self) -> List[Tuple[float, float]]:
        return [(float(a), float(e)) for a, e in zip(self.positions[:, 0], self.positions[:, 1])]

    def info(self) -> dict:
        return {
            "name": self.title, "sample_rate": self.sr, "kind": "measured",
            "measurements": int(self.ir.shape[0]), "taps": int(self.ir.shape[2]),
            "path": self.path, "personalisable": False, "diffuse_field_equalised": bool(self.diffuse_eq),
            "azimuths": int(len(np.unique(self._az))), "elevations": int(len(np.unique(self._el))),
        }


def resampled_hrir(hrtf: HRTFBase, azimuth_deg: float, elevation_deg: float, sr: int, taps: int = 256) -> np.ndarray:
    """HRIR at the engine sample rate (resampled if the source differs)."""
    if hrtf.sr == sr:
        return hrtf.hrir(azimuth_deg, elevation_deg, taps=taps)
    ir = hrtf.hrir(azimuth_deg, elevation_deg)
    from scipy.signal import resample_poly
    from math import gcd

    g = gcd(int(sr), int(hrtf.sr))
    out = resample_poly(ir, sr // g, hrtf.sr // g, axis=1)
    if out.shape[1] > taps:
        out = out[:, :taps]
    else:
        out = np.pad(out, ((0, 0), (0, taps - out.shape[1])))
    return out


# ---------------------------------------------------------------- discovery
def hrtf_search_paths() -> List[Path]:
    from ..media.library import home

    return [home() / "hrtf", Path(__file__).resolve().parent / "data" / "hrtf", Path.cwd() / "hrtf"]


def available_hrtfs() -> List[dict]:
    """List installed measured HRTF files (the model is always available)."""
    out = [{"id": "model", "name": "Parametric model (built in)", "kind": "model", "path": None}]
    for base in hrtf_search_paths():
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*.sofa")):
            out.append({"id": str(p), "name": p.stem, "kind": "measured", "path": str(p)})
    return out


def get_hrtf(spec: Optional[str] = None, sr: int = 48000, head_size: float = 1.0,
             pinna: float = 1.0, diffuse_eq: bool = True) -> HRTFBase:
    """Resolve an HRTF id/path to an object, falling back to the model.

    ``diffuse_eq`` removes the direction independent head colouration from every
    HRIR, which is what keeps a 3D render tonally neutral (see ModelHRTF).
    """
    if not spec or spec in ("model", "built-in", "builtin"):
        return ModelHRTF(sr=sr, head_radius=DEFAULT_HEAD_RADIUS * float(head_size), pinna=pinna,
                         diffuse_eq=diffuse_eq)
    path = Path(spec).expanduser()
    if not path.is_file():
        for base in hrtf_search_paths():
            cand = base / Path(spec).name
            if cand.is_file():
                path = cand
                break
    if path.is_file():
        try:
            return SofaHRTF.load(path, diffuse_eq=diffuse_eq)
        except Exception as exc:
            raise RuntimeError(f"could not read HRTF '{path}': {exc}") from exc
    raise FileNotFoundError(f"HRTF not found: {spec}")


def compare_model_with_measured(model: ModelHRTF, measured: SofaHRTF,
                                azimuths: Sequence[float] = (0, 30, 60, 90, 135, 180)) -> Dict[str, float]:
    """Dev tool: how close is the model to a measured database? (ITD/ILD RMS error)"""
    itd_err: List[float] = []
    ild_err: List[float] = []
    for az in azimuths:
        h_m = model.hrir(az, 0.0, taps=256)
        h_r = measured.hrir(az, 0.0)
        if h_r.shape[1] < 256:
            h_r = np.pad(h_r, ((0, 0), (0, 256 - h_r.shape[1])))
        h_r = h_r[:, :256]

        def _itd(h):
            # energy centroid difference (robust on measured data)
            t = np.arange(h.shape[1]) / model.sr
            c = [(h[i] ** 2 * t).sum() / max((h[i] ** 2).sum(), EPS) for i in range(2)]
            return c[1] - c[0]

        def _ild(h):
            # broadband ILD restricted to the cue range 700 Hz .. 6 kHz
            nfft = 4096
            H = np.abs(np.fft.rfft(h, n=nfft, axis=1))
            f = np.fft.rfftfreq(nfft, 1.0 / model.sr)
            m = (f >= 700) & (f <= 6000)
            p = np.sqrt((H[:, m] ** 2).sum(axis=1) + EPS)
            return 20 * math.log10(max(p[1], EPS) / max(p[0], EPS))

        itd_err.append(abs(_itd(h_m) - _itd(h_r)) * 1000)
        ild_err.append(abs(_ild(h_m) - _ild(h_r)))
    return {"itd_rms_error_ms": float(np.sqrt(np.mean(np.square(itd_err)))),
            "ild_rms_error_db": float(np.sqrt(np.mean(np.square(ild_err))))}


__all__ = [
    "C_SOUND", "DEFAULT_HEAD_RADIUS", "HRTFBase", "ModelHRTF", "SofaHRTF", "available_hrtfs",
    "compare_model_with_measured", "get_hrtf", "hrtf_search_paths", "resampled_hrir", "smoothstep",
]
