"""The render pipeline: source file in, enhanced file out.

Stage order (fixed, and the reason is documented):

1. **repair** – declip, de-hum, denoise, rumble filter, bandwidth extension.
   Damaged material has to be fixed *before* anything amplifies it, otherwise
   a clipped peak gets EQ'd and 3D'd into something worse.
2. **tone** – bass shelf/harmonics/sub/punch, presence, air, exciter, tape
   saturation. Harmonic generators first, because they add energy that the
   tonal balance stage should see.
3. **eq** – broad auto tone matching against a house curve + manual bands.
   Last word on the spectrum, so it also catches whatever stage 2 added.
4. **spatial** – stereo width, 3D binaural rendering, room. Runs on a signal
   whose spectrum is already final, because the room IR and the HRTFs are
   broadband.
5. **dynamics** – optional parallel "glue" compression.
6. **loudness** – EBU R128 normalisation into a true-peak limiter.
7. **clip guard** – hard ceiling, so no codec ever sees a sample above 1.0.

No stage is allowed to delay the audio: the limiter compensates its own
lookahead internally and every FIR in the spatial engine is aligned to its
first significant tap. That is what makes the A/B player *sample aligned* –
you can flip between original and enhanced without a time offset, which is the
only way a blind test means anything.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import analysis
from .dsp.dynamics import CompSettings, LimiterSettings, clip_guard, compress, limit
from .dsp.eq import Band, apply_bands, auto_tone, parse_parametric_eq
from .dsp.hrtf import available_hrtfs, get_hrtf
from .dsp.loudness import integrated_loudness, measure_loudness, normalize_loudness
from .dsp.repair import (BWESettings, DenoiseSettings, bandwidth_extend, declip, deess,
                         denoise, detect_bandwidth, detect_hum, dehum, find_clipping,
                         highpass_rumble)
from .dsp.spatial import SpatialReport, mono_to_stereo, spatialize
from .dsp.tone import ToneReport, apply_tone
from .dsp.util import as_stereo, dc_block, ensure_2d, fade_edges
from .media.ffmpeg import FFMpeg, resample_to
from .presets import Profile, build as build_profile, codec_tp_margin_db, output_filename

ProgressFn = Callable[[float, str, str], None]

#: stage key -> (title, cumulative progress weight)
STAGES: List[Tuple[str, str, float]] = [
    ("decode", "Decode", 0.05),
    ("repair", "Repair", 0.20),
    ("tone", "Bass & tone", 0.34),
    ("eq", "Tonal balance", 0.46),
    ("spatial", "3D image", 0.68),
    ("dynamics", "Glue", 0.74),
    ("loudness", "Loudness", 0.86),
    ("encode", "Encode", 0.93),
    ("verify", "Measure result", 1.00),
]


@dataclass
class StageResult:
    key: str
    title: str
    enabled: bool = True
    seconds: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)
    note: str = ""


@dataclass
class RenderOptions:
    """What to render, and how much bookkeeping to do around it."""

    profile: Optional[Profile] = None
    preset: Optional[str] = None
    overrides: Optional[Dict[str, Any]] = None
    intensity: Optional[float] = None
    start: float = 0.0
    duration: Optional[float] = None      # None = whole file
    analysis: bool = True                 # full metrics for the UI
    quick_analysis: bool = True
    verify_output: bool = True            # decode the written file and measure it
    preview_fades: bool = False           # short fades, only for preview windows
    mono_upmix: bool = True               # decorrelate mono sources to stereo
    threads: int = 1

    def resolved_profile(self) -> Profile:
        if self.profile is not None:
            p = self.profile
        else:
            p = build_profile(self.preset, self.overrides, self.intensity)
        return p.sanitize()


@dataclass
class RenderResult:
    ok: bool = True
    error: str = ""
    src: str = ""
    dst: str = ""
    seconds: float = 0.0
    source_rate: int = 0
    source_channels: int = 0
    source_duration_s: float = 0.0        # the whole file, even for a partial render
    working_rate: int = 0
    output_rate: int = 0
    duration_s: float = 0.0
    stages: List[StageResult] = field(default_factory=list)
    before: Optional[Dict[str, Any]] = None
    after: Optional[Dict[str, Any]] = None
    delta: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)
    profile: Dict[str, Any] = field(default_factory=dict)
    summary: List[str] = field(default_factory=list)

    def to_dict(self, heavy: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "ok": self.ok, "error": self.error, "src": self.src, "dst": self.dst,
            "seconds": round(self.seconds, 2), "source_rate": self.source_rate,
            "source_channels": self.source_channels, "working_rate": self.working_rate,
            "source_duration_s": round(self.source_duration_s, 3),
            "output_rate": self.output_rate, "duration_s": round(self.duration_s, 3),
            "warnings": list(self.warnings), "summary": list(self.summary),
            "stages": [{"key": s.key, "title": s.title, "enabled": s.enabled,
                        "seconds": round(s.seconds, 2), "info": s.info, "note": s.note}
                       for s in self.stages],
        }
        if heavy:
            d["before"] = self.before
            d["after"] = self.after
            d["delta"] = self.delta
            d["profile"] = self.profile
        return d


class _Progress:
    """Maps per-stage work onto one 0..1 number for the UI progress bar."""

    def __init__(self, fn: Optional[ProgressFn]):
        self.fn = fn
        self.base = 0.0

    def stage(self, key: str, message: str = "", local: float = 0.0) -> None:
        if not self.fn:
            return
        for i, (k, _t, w) in enumerate(STAGES):
            if k == key:
                prev = STAGES[i - 1][2] if i else 0.0
                self.fn(min(0.999, prev + (w - prev) * float(np.clip(local, 0.0, 1.0))), key, message)
                self.base = w
                break

    def done(self, message: str = "finished") -> None:
        if self.fn:
            self.fn(1.0, "done", message)


# --------------------------------------------------------------------- stages
def _repair(x: np.ndarray, sr: int, prof: Profile, info: Dict[str, Any]) -> np.ndarray:
    r = prof.repair
    if not r.enabled:
        info["skipped"] = True
        return x
    if r.dc_block:
        x = dc_block(x)
    if r.highpass_hz > 0:
        x = highpass_rumble(x, sr, r.highpass_hz, 4)
        info["highpass_hz"] = r.highpass_hz
    if r.declip:
        mask, rep = find_clipping(x, threshold_db=r.clip_threshold_db)
        info["clipping_before"] = rep.to_dict()
        if rep.clipped_samples > 0:
            x, rep2 = declip(x, sr, threshold_db=r.clip_threshold_db)
            info["declip"] = rep2.to_dict()
            info["note_clip"] = f"rebuilt {rep2.clipped_samples} clipped sample(s)"
        else:
            info["note_clip"] = "no clipping found"
    if r.dehum:
        hum = detect_hum(x, sr)
        info["hum_db"] = hum
        worst = max(hum.values()) if hum else 0.0
        if worst >= 8.0:
            f0 = float(min(hum, key=lambda k: -hum[k]).replace("hz", ""))
            x = dehum(x, sr, f0, amount_db=r.dehum_amount_db)
            info["hum_removed_hz"] = f0
            info["note_hum"] = f"{f0:.0f} Hz mains hum removed ({worst:.0f} dB above surroundings)"
        else:
            info["note_hum"] = "no mains hum"
    if r.denoise_db > 0:
        x = denoise(x, sr, DenoiseSettings(amount_db=r.denoise_db))
        info["denoise_db"] = r.denoise_db
    if r.deess_db > 0:
        x = deess(x, sr, r.deess_db)
        info["deess_db"] = r.deess_db
    if r.bandwidth_extend and r.bwe_strength > 0:
        bwe: Dict[str, Any] = {}
        x = bandwidth_extend(x, sr, BWESettings(strength=r.bwe_strength, air=r.bwe_air), report=bwe)
        info["bandwidth"] = bwe
        if "skipped" in bwe:
            info["note_bw"] = "already full bandwidth"
        else:
            info["note_bw"] = ("treble rebuilt: %.1f kHz -> %.1f kHz"
                               % (bwe.get("cutoff_hz", 0) / 1000, bwe.get("extended_cutoff_hz", 0) / 1000))
    return x


def _tone(x: np.ndarray, sr: int, prof: Profile, info: Dict[str, Any]) -> np.ndarray:
    if not prof.tone_enabled or not prof.tone.is_active():
        info["skipped"] = True
        return x
    rep = ToneReport()
    y = apply_tone(x, sr, prof.tone, rep)
    info.update(rep.to_dict())
    bits = []
    if abs(prof.tone.bass_db) > 0.05:
        bits.append("bass %+.1f dB" % prof.tone.bass_db)
    if prof.tone.bass_drive > 0:
        bits.append("harmonics")
    if prof.tone.sub_amount > 0:
        bits.append("sub")
    if prof.tone.bass_punch > 0:
        bits.append("punch")
    if abs(prof.tone.air_db) > 0.05 or prof.tone.exciter > 0:
        bits.append("air")
    info["note"] = ", ".join(bits)
    return y


def _eq(x: np.ndarray, sr: int, prof: Profile, info: Dict[str, Any]) -> np.ndarray:
    e = prof.eq
    if not e.enabled:
        info["skipped"] = True
        return x
    if e.strength > 0:
        y, res = auto_tone(x, sr, target=e.target, strength=e.strength,
                           max_boost_db=e.max_boost_db, max_cut_db=e.max_cut_db)
        info.update({"target": e.target, "strength": e.strength,
                     "rms_dev_before_db": round(res.rms_dev_before, 2),
                     "rms_dev_after_db": round(res.rms_dev_after, 2),
                     "correction_db": [round(float(v), 2) for v in res.applied_db],
                     "correction_hz": [float(v) for v in res.freqs],
                     "note": "tonal balance %.1f -> %.1f dB RMS deviation" % (res.rms_dev_before, res.rms_dev_after)})
        x = y
    bands: List[Band] = []
    for b in e.bands or []:
        try:
            bands.append(Band(type=str(b.get("type", "peak")), f0=float(b.get("f0", 1000.0)),
                              gain_db=float(b.get("gain_db", 0.0)), q=float(b.get("q", 1.0)),
                              order=int(b.get("order", 2)), slope=float(b.get("slope", 1.0))))
        except (TypeError, ValueError):
            continue
    if bands:
        x = apply_bands(x, sr, bands)
        info["manual_bands"] = len(bands)
    return x


def _spatial(x: np.ndarray, sr: int, prof: Profile, info: Dict[str, Any],
             was_mono: bool = False) -> np.ndarray:
    s = prof.spatial
    if s.mode == "off" or s.amount <= 0:
        info["skipped"] = True
        return x
    hrtf = None
    if s.mode in ("binaural", "hybrid"):
        try:
            hrtf = get_hrtf(s.hrtf, sr=sr, head_size=s.head_size, pinna=s.pinna)
            info["hrtf"] = getattr(hrtf, "name", s.hrtf)
        except Exception as exc:                       # pragma: no cover - defensive
            info["hrtf_error"] = str(exc)
            info["hrtf"] = "model (fallback)"
    rep = SpatialReport()
    y = spatialize(x, sr, s, hrtf=hrtf, report=rep)
    info.update({"mode": rep.mode, "sources": rep.sources, "ir_taps": rep.ir_taps,
                 "nfft": rep.nfft, "room_tail_ms": round(rep.room_tail_ms, 1),
                 "correlation_before": round(rep.correlation_before, 3),
                 "correlation_after": round(rep.correlation_after, 3),
                 "width_gain_db": round(rep.width_gain_db, 2),
                 "side_mid_before": rep.side_mid_before, "side_mid_after": rep.side_mid_after,
                 "decorrelated": bool(rep.decorrelated), "flattened": bool(rep.flattened),
                 "mono_deviation_db": rep.mono_deviation_db,
                 "note": "%s, correlation %.2f -> %.2f" % (rep.mode, rep.correlation_before,
                                                           rep.correlation_after)})
    if rep.decorrelated:
        info["note"] += ", side content synthesised (was too narrow)"
    if rep.mono_deviation_db > 6.0:
        info["note"] += ", mono deviation %.1f dB" % rep.mono_deviation_db
    if was_mono:
        info["note"] = "mono source upmixed, then " + info["note"]
    return y


def _dynamics(x: np.ndarray, sr: int, prof: Profile, info: Dict[str, Any]) -> np.ndarray:
    d = prof.dynamics
    if d.glue <= 0.001:
        info["skipped"] = True
        return x
    s = CompSettings(threshold_db=d.threshold_db, ratio=d.ratio, knee_db=d.knee_db,
                     attack_ms=d.attack_ms, release_ms=d.release_ms,
                     detector="rms", stereo_link=True, mix=float(np.clip(d.glue * 0.6, 0.0, 1.0)))
    y = compress(x, sr, s)
    info.update({"glue": d.glue, "ratio": d.ratio, "threshold_db": d.threshold_db,
                 "note": "parallel glue %.1f:1 @ %.0f dB" % (d.ratio, d.threshold_db)})
    return y


def _loudness(x: np.ndarray, sr: int, prof: Profile, info: Dict[str, Any],
              src_lufs: Optional[float] = None) -> np.ndarray:
    l = prof.loudness
    o = prof.output
    # Lossy codecs overshoot the true-peak ceiling (AAC by up to +2.5 dB), so the
    # limiter aims lower and the *decoded file* still holds the ceiling.
    margin = codec_tp_margin_db(o.codec, bool(getattr(o, "codec_headroom", True)))
    ceiling = float(l.ceiling_dbtp) - margin
    info["codec_margin_db"] = round(margin, 2)
    info["ceiling_dbtp_effective"] = round(ceiling, 2)
    if not l.enabled or l.mode == "off":
        if l.limiter:
            res = limit(x, sr, LimiterSettings(ceiling_db=ceiling))
            info.update({"mode": "limiter only", "applied_db": 0.0,
                         "attenuation_db": round(res.attenuation_max_db, 2)})
            return res.audio
        info["skipped"] = True
        return x
    target = l.target_lufs
    if l.mode == "source":
        target = float(src_lufs) if (src_lufs is not None and np.isfinite(src_lufs)) else l.target_lufs
        info["mode"] = "source level"
    y, rep = normalize_loudness(
        x, sr, target_lufs=target, ceiling_dbtp=ceiling, dynamic=bool(l.dynamic),
        max_gain_db=l.max_gain_db, min_gain_db=l.min_gain_db,
        dynamic_strength=l.dynamic_strength,
        limiter=LimiterSettings(ceiling_db=ceiling) if l.limiter else None)
    info.update({"target_lufs": round(target, 2), "applied_db": rep.get("applied_db"),
                 "limiter_attenuation_db": rep.get("limiter_attenuation_db"),
                 "before": rep.get("before"), "after": rep.get("after"),
                 "dynamic": bool(l.dynamic),
                 "note": "%+.1f dB to %.1f LUFS, ceiling %.1f dBTP (%s headroom %.1f dB)"
                         % (rep.get("applied_db", 0.0), target, l.ceiling_dbtp, o.codec, margin)})
    return y


def _warnings(result: RenderResult) -> List[str]:
    w: List[str] = []
    b, a = result.before, result.after
    # Stage-level warnings must fire even for a fast render without analysis.
    for st_ in result.stages:
        info = st_.info or {}
        md = info.get("mono_deviation_db")
        if md is not None and md > 6.0:
            w.append("The 3D image is not mono compatible (L+R deviates %.1f dB) – it will sound "
                     "thin on a mono speaker. Lower the 3D amount, or use the crossfeed or wide "
                     "mode, which are mono safe." % md)
        if info.get("hrtf_error"):
            w.append("HRTF could not be loaded (%s) – fell back to the built-in model."
                     % info["hrtf_error"])
    if a:
        tp = a.get("true_peak_db")
        if tp is not None and tp > -0.5:
            w.append("True peak %.2f dBTP – the ceiling was not held." % tp)
        cl = (a.get("clipping") or {}).get("clipped_samples", 0)
        if cl:
            w.append("%d clipped sample(s) in the result." % cl)
        st = a.get("stereo") or {}
        if st.get("correlation") is not None and st["correlation"] < -0.1:
            w.append("Result is out of phase (correlation %.2f) – mono playback will cancel."
                     % st["correlation"])
        if b:
            dl = None
            if a.get("lufs_i") is not None and b.get("lufs_i") is not None:
                dl = a["lufs_i"] - b["lufs_i"]
            if dl is not None and abs(dl) > 8.0:
                w.append("Level changed by %+.1f LU – check the loudness target." % dl)
            if b.get("bandlimited") and (a.get("bandwidth_hz") or 0) < (b.get("bandwidth_hz") or 0) * 1.02:
                w.append("Source was band-limited to %.1f kHz but the result did not gain bandwidth."
                         % ((b.get("bandwidth_hz") or 0) / 1000))
            if b.get("target_deviation_db") is not None and a.get("target_deviation_db") is not None:
                if a["target_deviation_db"] > b["target_deviation_db"] + 3.0:
                    w.append("Tonal balance moved away from the target curve.")
    for s in result.stages:
        for k, v in (s.info or {}).items():
            if isinstance(v, str) and v.lower().startswith("warning"):
                w.append("%s: %s" % (s.title, v))
    return w


#: File extension -> output codec. Used to let an explicit destination win.
EXTENSION_CODEC = {
    ".mp3": "mp3", ".m4a": "m4a", ".mp4": "m4a", ".aac": "m4a", ".opus": "opus",
    ".ogg": "ogg", ".oga": "ogg", ".flac": "flac", ".wav": "wav", ".wave": "wav",
}


# ---------------------------------------------------------------------- render
def render(src: str, dst: Optional[str] = None, options: Optional[RenderOptions] = None,
           progress: Optional[ProgressFn] = None, profile: Optional[Profile] = None) -> RenderResult:
    """Enhance one file. Returns a full report; writes ``dst``."""
    t0 = time.time()
    opt = options or RenderOptions()
    prof = (profile or opt.resolved_profile()).sanitize()
    out = RenderResult(src=str(src), profile=prof.to_dict(), summary=prof.summary())
    pr = _Progress(progress)
    ff = FFMpeg()

    if dst is None:
        dst = os.path.join(os.path.dirname(os.path.abspath(src)),
                           output_filename(os.path.basename(src), prof.output))
    out.dst = str(dst)
    try:
        # The destination extension wins over the profile's codec: asking for
        # "out.m4a" must produce AAC and not an MP3 stream in an MP4 box (which
        # ffmpeg refuses to mux).
        ext_codec = EXTENSION_CODEC.get(Path(str(dst)).suffix.lower())
        if ext_codec and ext_codec != prof.output.codec:
            prof.output.codec = ext_codec
            out.summary = prof.summary()
        probe = ff.probe(src)
        if not probe.ok:
            raise RuntimeError(probe.error or "ffmpeg could not read the file")
        out.source_rate = int(probe.sample_rate)
        out.source_channels = int(probe.channels)
        out.source_duration_s = float(probe.duration or 0.0)
        src_rate = int(probe.sample_rate) or 44100
        work_rate = int(prof.working_rate) if prof.working_rate else src_rate
        out.working_rate = work_rate
        out_rate = src_rate
        if str(prof.output.sample_rate) != "source":
            out_rate = int(prof.output.sample_rate)
        out.output_rate = out_rate

        pr.stage("decode", "decoding %s" % os.path.basename(src))
        x, dec_rate = ff.decode(src, sample_rate=work_rate, channels=2,
                                start=float(opt.start or 0.0), duration=opt.duration)
        was_mono = int(probe.channels) == 1
        if was_mono:
            x = x[:, :1]
        sr = int(dec_rate or work_rate)
        out.working_rate = sr
        x = ensure_2d(np.asarray(x, dtype=np.float64))
        # what we are actually rendering – for a partial window this is *not* the
        # source duration, and the realtime factor printed by the CLI and the UI
        # is duration/seconds, so it has to be the honest number.
        out.duration_s = round(x.shape[0] / float(sr), 3) if sr else 0.0
        if x.size == 0:
            raise RuntimeError("the file decoded to zero samples")
        src_lufs: Optional[float] = None
        before: Optional[Dict[str, Any]] = None
        if opt.analysis:
            before = analysis.measure(x, sr, quick=opt.quick_analysis)
            src_lufs = before.get("lufs_i")
            out.before = before
        else:
            try:
                src_lufs = integrated_loudness(x, sr)
            except Exception:                            # pragma: no cover
                src_lufs = None
        pr.stage("decode", "decoded", 1.0)

        stages: List[StageResult] = []

        def run(key: str, title: str, fn: Callable[..., np.ndarray], *a, **kw) -> np.ndarray:
            nonlocal x
            st = StageResult(key=key, title=title)
            t = time.time()
            info: Dict[str, Any] = {}
            pr.stage(key, title)
            try:
                x = fn(x, sr, prof, info, *a, **kw)
            except Exception as exc:                     # a broken stage must not lose the file
                info["error"] = "%s: %s" % (type(exc).__name__, exc)
                out.warnings.append("%s failed (%s) – stage skipped." % (title, exc))
            st.info = info
            st.enabled = not info.get("skipped", False)
            st.note = str(info.get("note") or info.get("note_bw") or info.get("note_clip") or "")
            st.seconds = time.time() - t
            stages.append(st)
            pr.stage(key, title, 1.0)
            return x

        if was_mono and opt.mono_upmix:
            st = StageResult(key="upmix", title="Mono upmix")
            t = time.time()
            width = float(np.clip(0.35 + 0.45 * prof.spatial.amount, 0.0, 1.0))
            x = mono_to_stereo(x, sr, width=width)
            st.info = {"width": round(width, 2), "note": "mono decorrelated to stereo"}
            st.note = st.info["note"]
            st.seconds = time.time() - t
            stages.append(st)

        keep_mono = was_mono and not opt.mono_upmix
        run("repair", "Repair", _repair)
        run("tone", "Bass & tone", _tone)
        run("eq", "Tonal balance", _eq)
        if keep_mono:
            # 3D needs two ears. A mono file the user asked to keep mono gets no
            # image stage at all, rather than a duplicated "stereo" file that
            # measures as stereo and still sounds mono.
            st = StageResult(key="spatial", title="3D image", enabled=False)
            st.info = {"skipped": True, "note": "mono source kept mono"}
            st.note = st.info["note"]
            stages.append(st)
        else:
            run("spatial", "3D image", _spatial, was_mono=was_mono and opt.mono_upmix)
        run("dynamics", "Glue", _dynamics)
        run("loudness", "Loudness", _loudness, src_lufs=src_lufs)

        x = np.asarray(x, dtype=np.float64)
        if keep_mono and x.ndim == 2 and x.shape[1] > 1:
            x = x[:, :1]      # the only stage that widens here duplicates the mid
        x = clip_guard(x, 0.9995)
        if opt.preview_fades:
            x = fade_edges(x, sr, 0.006)

        if sr != out_rate:
            pr.stage("encode", "resampling %d -> %d Hz" % (sr, out_rate))
            x = resample_to(x, sr, out_rate)

        pr.stage("encode", "encoding %s" % prof.output.codec.upper())
        o = prof.output
        bitrate = (o.mp3_vbr if o.mp3_mode == "vbr" else o.mp3_cbr) if o.codec == "mp3" else "320k"
        os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
        t_enc = time.time()
        ff.encode(x, out_rate, dst, codec=o.codec, bitrate=bitrate,
                  metadata_source=(src if o.keep_metadata else None),
                  extra_tags=({"comment": "Enhanced with OptAudio Studio (%s)" % prof.name}
                              if o.keep_metadata else None))
        enc = StageResult(key="encode", title="Encode")
        enc.info = {"codec": o.codec, "bitrate": bitrate, "sample_rate": out_rate,
                    "channels": int(x.shape[1]), "bytes": int(os.path.getsize(dst))
                    if os.path.exists(dst) else 0,
                    "metadata": bool(o.keep_metadata),
                    "note": "%s %s @ %d Hz, %.2f MB" % (
                        o.codec.upper(), bitrate, out_rate,
                        (os.path.getsize(dst) / 1e6) if os.path.exists(dst) else 0.0)}
        enc.note = enc.info["note"]
        enc.seconds = time.time() - t_enc
        stages.append(enc)
        out.stages = stages
        pr.stage("encode", "encoded", 1.0)

        if opt.verify_output and os.path.exists(dst):
            pr.stage("verify", "measuring result")
            t_ver = time.time()
            y, y_rate = ff.decode(dst, channels=None)
            y = ensure_2d(np.asarray(y, dtype=np.float64))
            after = analysis.measure(y, int(y_rate), quick=opt.quick_analysis)
            out.after = after
            if before:
                out.delta = analysis.compare(before, after)
            n_in, n_out = x.shape[0] / float(out_rate or sr), y.shape[0] / float(y_rate or out_rate)
            if abs(n_in - n_out) > 0.05:
                out.warnings.append("Output length differs by %.0f ms." % ((n_out - n_in) * 1000))
            ver = StageResult(key="verify", title="Measure result")
            ver.info = {"decoded": True, "lufs_i": after.get("lufs_i"),
                        "true_peak_db": after.get("true_peak_db"),
                        "clipped_samples": (after.get("clipping") or {}).get("clipped_samples"),
                        "bandwidth_hz": after.get("bandwidth_hz"),
                        "length_delta_ms": round((n_out - n_in) * 1000, 1),
                        "note": "%.2f LUFS, %.2f dBTP, %s" % (
                            after.get("lufs_i") or 0.0, after.get("true_peak_db") or 0.0,
                            "no clipping" if not (after.get("clipping") or {}).get("clipped_samples")
                            else "%d clipped samples" % (after.get("clipping") or {}).get("clipped_samples"))}
            ver.note = ver.info["note"]
            ver.seconds = time.time() - t_ver
            stages.append(ver)
            out.stages = stages
            pr.stage("verify", "measured", 1.0)
        out.warnings.extend(_warnings(out))
        out.ok = True
    except Exception as exc:
        out.ok = False
        out.error = "%s: %s" % (type(exc).__name__, exc)
        out.stages = out.stages or []
    out.seconds = time.time() - t0
    pr.done(out.error or "finished")
    return out


def render_preview(src: str, out_dir: str, profile: Optional[Profile] = None,
                   start: float = 20.0, seconds: float = 20.0,
                   progress: Optional[ProgressFn] = None,
                   options: Optional[RenderOptions] = None) -> Dict[str, Any]:
    """Render a short window *and* the untouched source of the same window.

    Both files start at exactly the same source sample, are the same length,
    the same codec and the same level domain – which is what makes the A/B
    (and the blind ABX test) honest. Returned as two lossless WAVs.
    """
    opt = options or RenderOptions()
    prof = (profile or opt.resolved_profile()).sanitize()
    ff = FFMpeg()
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    safe = "".join(ch if (ch.isalnum() or ch in "._- ") else "_" for ch in stem)[:80]
    orig = os.path.join(out_dir, "%s.original.wav" % safe)
    enh = os.path.join(out_dir, "%s.enhanced.wav" % safe)
    base = RenderOptions(profile=prof, start=start, duration=seconds, analysis=True,
                         quick_analysis=True, verify_output=False, preview_fades=True,
                         mono_upmix=opt.mono_upmix)
    res = render(src, enh, base, progress=progress)
    # the reference side: decode the same window, no processing, same fades
    x, sr = ff.decode(src, sample_rate=res.working_rate or None, channels=2,
                      start=start, duration=seconds)
    x = ensure_2d(np.asarray(x, dtype=np.float64))
    x = fade_edges(x, sr, 0.006)
    ff.encode(x, sr, orig, codec="wav")
    # level-match the pair for blind testing: same integrated loudness
    lm = None
    try:
        from .dsp.util import from_db

        a = integrated_loudness(x, sr)
        y, ysr = ff.decode(enh)
        y = ensure_2d(np.asarray(y, dtype=np.float64))
        b = integrated_loudness(y, ysr)
        if np.isfinite(a) and np.isfinite(b):
            # Match by attenuating whichever side is louder, never by boosting.
            # The enhanced side sits under a true-peak ceiling, so pulling it up
            # to a hot source would just be undone again by the clip guard – and
            # an unmatched pair is not a fair blind test, because louder always
            # sounds better. Attenuating the other side needs no headroom.
            if a >= b:
                g = float(np.clip(b - a, -24.0, 0.0))
                x = x * from_db(g)
                ff.encode(x, sr, orig, codec="wav")
                lm = {"original_trim_db": round(g, 2), "enhanced_trim_db": 0.0,
                      "matched_to": "enhanced", "trim_db": round(g, 2)}
            else:
                g = float(np.clip(a - b, -24.0, 0.0))
                y = clip_guard(y * from_db(g), 0.9995)
                ff.encode(y, ysr, enh, codec="wav")
                lm = {"enhanced_trim_db": round(g, 2), "original_trim_db": 0.0,
                      "matched_to": "original", "trim_db": round(g, 2)}
    except Exception as exc:                              # pragma: no cover
        lm = {"level_match_error": str(exc)}
    before = analysis.measure(x, sr, quick=True)
    after = None
    try:
        y, ysr = ff.decode(enh)
        after = analysis.measure(ensure_2d(np.asarray(y, dtype=np.float64)), int(ysr), quick=True)
    except Exception:                                     # pragma: no cover
        pass
    return {
        "ok": res.ok, "error": res.error,
        "original": orig, "enhanced": enh,
        "start": float(start), "seconds": float(seconds),
        "level_match": lm,
        "stages": res.to_dict(heavy=False)["stages"],
        "warnings": res.warnings,
        "summary": res.summary,
        "before": before, "after": after,
        "delta": analysis.compare(before, after) if after else None,
        "seconds_taken": round(res.seconds, 2),
    }


def analyze_file(path: str, quick: bool = True) -> Dict[str, Any]:
    """Measure a file without touching it (library view / pre-check)."""
    ff = FFMpeg()
    probe = ff.probe(path)
    if not probe.ok:
        return {"ok": False, "error": probe.error or "unreadable"}
    x, sr = ff.decode(path, channels=None)
    m = analysis.measure(ensure_2d(np.asarray(x, dtype=np.float64)), int(sr), quick=quick)
    m["ok"] = True
    m["probe"] = {"codec": probe.codec_name, "bit_rate": probe.bit_rate,
                  "duration": probe.duration, "channels": probe.channels,
                  "sample_rate": probe.sample_rate, "format": probe.format_name,
                  "title": probe.tags.get("title", ""), "artist": probe.tags.get("artist", ""),
                  "album": probe.tags.get("album", "")}
    return m


def hrtf_choices() -> List[Dict[str, Any]]:
    return available_hrtfs()


def save_report(result: RenderResult, path: str) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2, ensure_ascii=False)
    return path


__all__ = ["RenderOptions", "RenderResult", "STAGES", "StageResult", "analyze_file",
           "hrtf_choices", "render", "render_preview", "save_report"]
