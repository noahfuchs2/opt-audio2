"""Optional stem separation (Demucs) + object-based 3D rendering.

Why this is *optional*
----------------------
Everything the studio does by default – repair, bass, EQ, 3D, loudness – is
classical DSP and runs faster than realtime on a normal laptop CPU. A neural
net is only worth it for source separation, because "find the bass guitar" is
not something a filter can do.

Cost honesty
------------
Separation is the one step that is slow on a CPU (roughly realtime or slower).
:func:`estimate` gives you the numbers *before* you install anything, and
:func:`benchmark` measures your actual machine on a 10 second slice. Nothing in
this project rents a GPU for you, and nothing here will ever talk to a remote
machine unless you explicitly pass ``device="vast"`` after reading
``docs/AI.md``.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..dsp.hrtf import get_hrtf
from ..dsp.loudness import normalize_loudness
from ..dsp.spatial import binaural_room_ir, mimo_convolve
from ..dsp.tone import ToneSettings, apply_tone
from ..dsp.util import EPS, as_stereo, ensure_2d, normalize_peak
from ..media.ffmpeg import FFMpeg
from ..presets import Profile, get as get_profile

ProgressFn = Callable[[float, str, str], None]

#: where each stem sits, in degrees (azimuth clockwise, 0 = front, +90 = right)
DEFAULT_LAYOUT: Dict[str, Tuple[float, float, float]] = {
    # stem:            azimuth, elevation, gain_db
    "vocals":          (0.0,    2.0,   0.0),
    "drums":           (0.0,   -2.0,  -0.5),
    "bass":            (0.0,   -6.0,   0.5),
    "other":           (0.0,    0.0,   0.0),
    "guitar":          (-38.0,  0.0,   0.0),
    "piano":           (38.0,   4.0,   0.0),
    "strings":         (-25.0, 18.0,   0.0),
    "synth":           (25.0,  12.0,   0.0),
    "brass":           (-55.0,  6.0,   0.0),
    "woodwinds":       (55.0,   6.0,   0.0),
}

#: how far a stereo stem is spread around its own direction (degrees)
STEREO_SPREAD = 14.0

#: rough published/observed speed of ``htdemucs`` (x realtime, higher = faster)
SPEED_HINTS = {
    "cpu_4core": 0.35,
    "cpu_8core": 0.7,
    "cpu_16core": 1.3,
    "gpu_entry": 8.0,      # GTX 1660 / RTX 3050
    "gpu_mid": 18.0,       # RTX 3060 .. 4070
    "gpu_high": 40.0,      # RTX 4090 / A100
}


@dataclass
class StemJob:
    """Result of one separation run."""

    ok: bool = False
    error: str = ""
    stems: Dict[str, np.ndarray] = field(default_factory=dict)
    sample_rate: int = 44100
    model: str = "htdemucs"
    device: str = "cpu"
    seconds_audio: float = 0.0
    seconds_taken: float = 0.0
    realtime_factor: float = 0.0
    out_dir: str = ""

    def names(self) -> List[str]:
        return sorted(self.stems)


# ------------------------------------------------------------------ environment
def describe_environment() -> Dict[str, Any]:
    """What this machine can do, and what separation would cost here."""
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "cpus": os.cpu_count() or 1,
        "platform": sys.platform,
        "demucs_installed": False,
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "mps_available": False,
        "gpu_names": [],
        "ram_gb": None,
    }
    try:
        import psutil  # type: ignore

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        info["ram_gb"] = round(int(line.split()[1]) / 1e6, 1)
                        break
        except OSError:
            pass
    try:
        import torch  # type: ignore

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        pass
    try:
        import demucs  # type: ignore  # noqa: F401

        info["demucs_installed"] = True
        info["demucs_version"] = getattr(demucs, "__version__", "unknown")
    except Exception:
        pass
    info["recommended_device"] = ("cuda" if info["cuda_available"]
                                  else "mps" if info["mps_available"] else "cpu")
    info["estimate"] = estimate(duration_s=240.0, device=info["recommended_device"], cpus=info["cpus"])
    return info


def estimate(duration_s: float = 240.0, device: str = "cpu", cpus: Optional[int] = None,
             model: str = "htdemucs") -> Dict[str, Any]:
    """How long separation of one track would take – before you commit to it."""
    cpus = int(cpus or os.cpu_count() or 4)
    if device in ("cuda", "gpu"):
        factor = SPEED_HINTS["gpu_mid"]
        tier = "a mid-range GPU"
    elif device == "mps":
        factor = SPEED_HINTS["gpu_entry"]
        tier = "an Apple silicon GPU"
    else:
        factor = SPEED_HINTS["cpu_4core"] if cpus <= 4 else (
            SPEED_HINTS["cpu_8core"] if cpus <= 8 else SPEED_HINTS["cpu_16core"])
        tier = f"your CPU ({cpus} threads)"
    seconds = duration_s / max(factor, 0.05)
    return {
        "model": model,
        "device": device,
        "on": tier,
        "track_seconds": round(float(duration_s), 1),
        "estimated_seconds": round(float(seconds), 1),
        "estimated_factor": round(factor, 2),
        "note": ("Separation is optional. The default enhancer (repair + bass + EQ + 3D + "
                 "loudness) is pure DSP and runs several times faster than realtime on this "
                 "machine – you do not need a GPU for a clearly audible improvement."),
    }


def is_available() -> bool:
    try:
        import demucs  # type: ignore  # noqa: F401
    except Exception:
        return False
    return True


# ------------------------------------------------------------------- separation
def _demucs_cli() -> Optional[List[str]]:
    exe = shutil.which("demucs")
    if exe:
        return [exe]
    return [sys.executable, "-m", "demucs"]


def separate(src: str, out_dir: str, model: str = "htdemucs", device: str = "cpu",
             progress: Optional[ProgressFn] = None, two_stems: Optional[str] = None) -> StemJob:
    """Split ``src`` into stems with Demucs.

    ``device`` is ``cpu``, ``cuda`` or ``mps``. There is no remote option on
    purpose: renting a GPU is a decision you should make explicitly, see
    ``docs/AI.md``.
    """
    job = StemJob(model=model, device=device, out_dir=str(out_dir))
    if not is_available():
        job.error = ("Demucs is not installed. Optional extra:\n"
                     "    pip install 'optaudio[ai]'\n"
                     "It needs PyTorch (~2 GB disk). Separation then runs on your CPU at roughly\n"
                     "realtime; the DSP enhancer itself never needs it.")
        return job
    os.makedirs(out_dir, exist_ok=True)
    ff = FFMpeg()
    probe = ff.probe(src)
    job.seconds_audio = float(probe.duration or 0.0)
    t0 = time.time()
    cmd = _demucs_cli() or []
    cmd += ["-o", str(out_dir), "-n", model, "-d", str(device), "--float32", "-v", str(src)]
    if two_stems:
        cmd += ["--two-stems", str(two_stems)]
    try:
        if progress:
            progress(0.02, "separate", " ".join(os.path.basename(c) for c in cmd[:2]))
        proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=7200)
        if proc.returncode != 0:
            job.error = (proc.stderr or proc.stdout or "demucs failed").strip()[-1200:]
            return job
    except subprocess.TimeoutExpired:
        job.error = "demucs timed out after 2 hours"
        return job
    except Exception as exc:
        job.error = "%s: %s" % (type(exc).__name__, exc)
        return job
    job.seconds_taken = time.time() - t0
    job.realtime_factor = round(job.seconds_audio / max(job.seconds_taken, 1e-6), 2)
    # demucs writes <out_dir>/<model>/<track name>/<stem>.wav
    found: Dict[str, str] = {}
    for root, _dirs, files in os.walk(out_dir):
        for name in files:
            if name.lower().endswith(".wav"):
                found[os.path.splitext(name)[0].lower()] = os.path.join(root, name)
    if not found:
        job.error = "demucs finished but wrote no wav stems into %s" % out_dir
        return job
    sr = 44100
    for name, path in found.items():
        audio, rate = ff.decode(path, channels=2)
        sr = int(rate or sr)
        job.stems[name] = ensure_2d(np.asarray(audio, dtype=np.float64))
    job.sample_rate = sr
    job.ok = True
    if progress:
        progress(1.0, "separate", "separated into %d stems" % len(job.stems))
    return job


def benchmark(seconds: float = 10.0, src: Optional[str] = None, device: str = "cpu",
              model: str = "htdemucs") -> Dict[str, Any]:
    """Measure the real separation speed of *this* machine on a short slice."""
    if not is_available():
        return {"ok": False, "error": "demucs not installed", "estimate": estimate(seconds, device)}
    ff = FFMpeg()
    tmp = os.path.join(os.path.expanduser("~"), ".optaudio", "tmp", "bench")
    os.makedirs(tmp, exist_ok=True)
    if src is None:
        from ..dsp.util import music_like

        clip = os.path.join(tmp, "bench_source.wav")
        ff.encode(music_like(int(seconds * 44100), 44100), 44100, clip, codec="wav")
        src = clip
    else:
        clip = os.path.join(tmp, "bench_slice.wav")
        x, sr = ff.decode(src, start=20.0, duration=seconds, channels=2)
        ff.encode(x, sr, clip, codec="wav")
        src = clip
    t0 = time.time()
    job = separate(src, os.path.join(tmp, "out"), model=model, device=device)
    dt = time.time() - t0
    if not job.ok:
        return {"ok": False, "error": job.error, "estimate": estimate(seconds, device)}
    factor = seconds / max(dt, 1e-6)
    return {"ok": True, "device": device, "model": model, "measured_seconds": round(dt, 2),
            "clip_seconds": round(seconds, 2), "realtime_factor": round(factor, 2),
            "four_minute_track_seconds": round(240.0 / max(factor, 0.01), 1),
            "stems": job.names()}


# ------------------------------------------------------------- object rendering
def object_render(stems: Dict[str, np.ndarray], sr: int,
                  layout: Optional[Dict[str, Sequence[float]]] = None,
                  hrtf: str = "model", taps: int = 384, head_size: float = 1.0,
                  spread_deg: float = STEREO_SPREAD, room_size: float = 0.4,
                  room_wet_db: float = -18.0, mono_bass_hz: float = 110.0) -> np.ndarray:
    """Render each stem as a virtual object around the listener's head.

    This is the "360 Reality Audio" idea, done offline with an HRTF: every stem
    gets a direction (and a small stereo spread so it keeps its own image), is
    convolved with the head-related impulse response for that direction and
    summed. Bass stays centred and mono-compatible below ``mono_bass_hz``.
    """
    layout = dict(DEFAULT_LAYOUT, **(layout or {}))
    hrir = get_hrtf(hrtf, sr=sr, head_size=head_size)
    names = list(stems)
    if not names:
        raise ValueError("no stems to render")
    n = max(int(np.asarray(v).shape[0]) for v in stems.values())
    out = np.zeros((n, 2), dtype=np.float64)
    for name in names:
        audio = as_stereo(np.asarray(stems[name], dtype=np.float64))
        if audio.shape[0] < n:
            audio = np.pad(audio, ((0, n - audio.shape[0]), (0, 0)))
        az, el, gain_db = (list(layout.get(name, (0.0, 0.0, 0.0))) + [0.0, 0.0, 0.0])[:3]
        g = float(from_db_safe(gain_db))
        h = np.zeros((2, 2, taps), dtype=np.float64)
        if abs(float(az)) < 1e-6 and abs(float(el)) < 1e-6 and spread_deg <= 0:
            ir = _hrir_at(hrir, 0.0, 0.0, sr, taps)
            h[:, 0, :] = ir * 0.7071
            h[:, 1, :] = ir * 0.7071
        else:
            left = _hrir_at(hrir, float(az) - float(spread_deg) / 2.0, float(el), sr, taps)
            right = _hrir_at(hrir, float(az) + float(spread_deg) / 2.0, float(el), sr, taps)
            h[:, 0, :] = left * 0.7071
            h[:, 1, :] = right * 0.7071
        out += mimo_convolve(audio * g, h)
    # keep the low end phase-solid: fold it to mono below the bass corner
    if mono_bass_hz > 0:
        from ..dsp.repair import _zp_hp, _zp_lp

        low = _zp_lp(out, sr, mono_bass_hz, order=4)
        high = out - low
        mid = low.mean(axis=1, keepdims=True)
        out = np.repeat(mid, 2, axis=1) * 0.9 + high
    if room_size > 0 and room_wet_db < 0:
        ir = binaural_room_ir(sr, hrir, room_size=room_size, wet_db=room_wet_db, taps=None)
        out = out + mimo_convolve(out, ir)
    out, _g = normalize_peak(out, 0.98)
    return out


def from_db_safe(gain_db: float) -> float:
    try:
        return float(10.0 ** (float(gain_db) / 20.0))
    except (TypeError, ValueError):
        return 1.0


def _hrir_at(hrtf: Any, az: float, el: float, sr: int, taps: int) -> np.ndarray:
    from ..dsp.hrtf import resampled_hrir

    ir = resampled_hrir(hrtf, az, el, sr, taps=taps)
    ir = np.asarray(ir, dtype=np.float64)
    if ir.shape[-1] > taps:
        ir = ir[..., :taps]
    return ir


def separate_and_enhance(src: str, dst: str, profile: Optional[Profile] = None,
                         model: str = "htdemucs", device: str = "cpu",
                         layout: Optional[Dict[str, Sequence[float]]] = None,
                         bass_stem_boost_db: float = 2.0,
                         progress: Optional[ProgressFn] = None,
                         work_dir: Optional[str] = None) -> Dict[str, Any]:
    """The premium path: separate, treat each stem, render as 3D objects.

    Bass work happens on the bass stem only, so vocals never get muddy, and the
    air/exciter goes on the vocal and "other" stems. Then every stem becomes an
    object in space. Loudness normalisation and the true-peak limiter run on the
    final sum, exactly like the DSP path.
    """
    prof = (profile or get_profile("sony_xm9")).sanitize()
    ff = FFMpeg()
    work = work_dir or os.path.join(os.path.expanduser("~"), ".optaudio", "tmp",
                                    "stems-%d" % int(time.time()))
    os.makedirs(work, exist_ok=True)
    report: Dict[str, Any] = {"src": src, "dst": dst, "work_dir": work, "profile": prof.to_dict()}
    t0 = time.time()
    job = separate(src, work, model=model, device=device, progress=progress)
    report["separation"] = {"ok": job.ok, "error": job.error, "stems": job.names(),
                            "model": job.model, "device": job.device,
                            "seconds_taken": round(job.seconds_taken, 2),
                            "realtime_factor": job.realtime_factor}
    if not job.ok:
        report["ok"] = False
        report["error"] = job.error
        report["seconds"] = round(time.time() - t0, 2)
        return report
    sr = job.sample_rate
    stems = job.stems
    if progress:
        progress(0.7, "tone", "treating stems")
    bass_names = [n for n in stems if n in ("bass", "drums")]
    for name, audio in list(stems.items()):
        if name in bass_names:
            t = ToneSettings(bass_db=prof.tone.bass_db + float(bass_stem_boost_db) if name == "bass" else 0.0,
                             bass_freq_hz=prof.tone.bass_freq_hz, bass_punch=prof.tone.bass_punch,
                             bass_drive=prof.tone.bass_drive if name == "bass" else 0.0,
                             sub_amount=prof.tone.sub_amount if name == "bass" else 0.0,
                             saturation=prof.tone.saturation * 0.5)
        else:
            t = ToneSettings(presence_db=prof.tone.presence_db, air_db=prof.tone.air_db,
                             exciter=prof.tone.exciter, saturation=prof.tone.saturation * 0.5)
        if t.is_active():
            stems[name] = apply_tone(audio, sr, t)
    if progress:
        progress(0.85, "spatial", "rendering objects")
    mix = object_render(stems, sr, layout=layout, hrtf=prof.spatial.hrtf,
                        taps=int(prof.spatial.hrir_taps), head_size=prof.spatial.head_size,
                        room_size=prof.spatial.room_size, room_wet_db=prof.spatial.room_wet_db,
                        mono_bass_hz=prof.spatial.mono_bass_hz)
    if progress:
        progress(0.93, "loudness", "normalising")
    if prof.loudness.enabled and prof.loudness.mode != "off":
        target = prof.loudness.target_lufs
        mix, rep = normalize_loudness(mix, sr, target_lufs=target,
                                      ceiling_dbtp=prof.loudness.ceiling_dbtp)
        report["loudness"] = rep
    o = prof.output
    bitrate = (o.mp3_vbr if o.mp3_mode == "vbr" else o.mp3_cbr) if o.codec == "mp3" else "320k"
    ff.encode(mix, sr, dst, codec=o.codec, bitrate=bitrate, metadata_source=src)
    report["ok"] = True
    report["seconds"] = round(time.time() - t0, 2)
    report["output"] = dst
    if progress:
        progress(1.0, "done", "finished")
    return report


def doctor(as_json: bool = False) -> str:
    """Human readable capability report (``python -m optaudio.ai.doctor``)."""
    env = describe_environment()
    lines = [
        "OptAudio – AI capability report",
        "=" * 46,
        f"CPU threads        : {env['cpus']}",
        f"RAM                : {env['ram_gb'] or 'unknown'} GB",
        f"PyTorch            : {'yes ' + str(env['torch_version']) if env['torch_installed'] else 'not installed'}",
        f"CUDA GPU           : {'yes: ' + ', '.join(env['gpu_names']) if env['cuda_available'] else 'none'}",
        f"Apple MPS          : {'yes' if env['mps_available'] else 'no'}",
        f"Demucs             : {'installed' if env['demucs_installed'] else 'not installed (optional extra)'}",
        "",
        "Separation estimate for a 4 minute track:",
    ]
    for device in ("cpu", "cuda"):
        e = estimate(240.0, device=device, cpus=env["cpus"])
        lines.append(f"  on {e['on']:26s} ~{e['estimated_seconds']:.0f} s  ({e['estimated_factor']}x realtime)")
    lines += ["", env["estimate"]["note"], "",
              "The default enhancer needs none of this. Install the extra only if you want",
              "stem-level processing and object 3D:",
              "    pip install 'optaudio[ai]'",
              "    optaudio ai benchmark          # measure your machine first"]
    text = "\n".join(lines)
    if as_json:
        return json.dumps({"env": env}, indent=2, default=str)
    return text


__all__ = ["DEFAULT_LAYOUT", "STEREO_SPREAD", "SPEED_HINTS", "StemJob", "benchmark",
           "describe_environment", "doctor", "estimate", "is_available", "object_render",
           "separate", "separate_and_enhance"]
