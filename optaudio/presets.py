"""Enhancement presets – the "sound" of OptAudio Studio.

A :class:`Profile` is the complete, serialisable description of one render:
repair, tone, EQ, 3D, dynamics, loudness and output format. The UI shows
presets as cards and every card is just a profile; all sliders write back into
the same structure, so "preset + your tweaks" and "your tweaks" are the same
thing.

Design notes
------------
* ``intensity`` scales the *creative* stages (tone, EQ, 3D, glue). Repair and
  loudness are corrective and stay as authored – fixing damage is not a style
  choice.
* Every numeric field is clamped by :meth:`Profile.sanitize`. The UI can send
  anything; the DSP only ever sees sane values.
* Nothing here needs a GPU or a model download. It is biquads, FFTs and
  envelope followers.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .dsp.spatial import SpatialSettings
from .dsp.tone import ToneSettings

CODECS = ("mp3", "m4a", "opus", "ogg", "flac", "wav")
TARGET_CURVES = ("harman_like", "sony_ult", "loud_pop", "flat")
SPATIAL_MODES = ("off", "wide", "crossfeed", "hybrid", "binaural")


def _to_dict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


def _from_dict(cls, data: Optional[Dict[str, Any]]):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        return cls()
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


def deep_merge(base: Dict[str, Any], over: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively overlay ``over`` onto ``base`` (used for UI overrides)."""
    out = copy.deepcopy(base)
    if not over:
        return out
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class RepairProfile:
    """Fix what the source got wrong (codec cuts, clipping, hum, noise)."""

    enabled: bool = True
    dc_block: bool = True
    highpass_hz: float = 22.0          # subsonic rumble guard, 4th order
    declip: bool = True                # rebuild samples glued to full scale
    clip_threshold_db: float = -0.3
    denoise_db: float = 0.0            # 0 = off, typical 4..10 for noisy rips
    dehum: bool = True                 # auto-detect 50/60 Hz mains hum
    dehum_amount_db: float = 24.0
    deess_db: float = 0.0              # 0 = off
    bandwidth_extend: bool = True      # rebuild treble a codec threw away
    bwe_strength: float = 0.7
    bwe_air: float = 0.35


@dataclass
class EqProfile:
    """Broad tonal balance towards a house curve + optional manual bands."""

    enabled: bool = True
    target: str = "harman_like"
    strength: float = 0.7              # 0..1
    max_boost_db: float = 5.0
    max_cut_db: float = 6.0
    bands: List[Dict[str, Any]] = field(default_factory=list)   # parametric EQ, manual


@dataclass
class DynamicsProfile:
    """Parallel "glue" compression – density without pumping."""

    glue: float = 0.0                  # 0..1 parallel mix
    threshold_db: float = -20.0
    ratio: float = 2.0
    attack_ms: float = 12.0
    release_ms: float = 180.0
    knee_db: float = 6.0


@dataclass
class LoudnessProfile:
    """EBU R128 normalisation with a true-peak limiter at the end."""

    enabled: bool = True
    mode: str = "target"               # target | source | off
    target_lufs: float = -14.0
    ceiling_dbtp: float = -1.0
    dynamic: bool = False              # time-varying gain (evens out quiet/loud parts)
    dynamic_strength: float = 0.5
    max_gain_db: float = 18.0
    min_gain_db: float = -24.0
    limiter: bool = True


#: Measured true-peak overshoot of each codec when the limiter is working hard
#: (20 s of music limited to -1.0 dBTP, encoded, decoded, re-measured):
#:
#:     wav/flac  +0.00 dB   ogg +0.33 dB   mp3 +0.80 dB (V0 +0.30, 320k +0.80)
#:     opus      +1.01 dB   m4a/AAC +2.48 dB (320k) / +0.84 dB (128k)
#:
#: AAC is by far the worst offender – without headroom an m4a export comes back
#: at +1.49 dBTP, i.e. audibly clipping on the phone it was made for. The margin
#: below is the measured worst case plus a little safety, and the loudness stage
#: limits to ``ceiling_dbtp - margin`` so the *decoded file* holds the ceiling.
CODEC_TP_MARGIN_DB = {
    "wav": 0.0, "flac": 0.0,
    "ogg": 0.5, "mp3": 1.0, "opus": 1.2, "m4a": 2.6, "aac": 2.6,
}


def codec_tp_margin_db(codec: str, headroom: bool = True) -> float:
    """Extra true-peak headroom a lossy codec needs (0 dB when disabled)."""
    if not headroom:
        return 0.0
    return float(CODEC_TP_MARGIN_DB.get(str(codec or "").lower().lstrip("."), 1.0))


@dataclass
class OutputProfile:
    codec: str = "mp3"                 # mp3 | m4a | opus | ogg | flac | wav
    mp3_mode: str = "vbr"              # vbr | cbr
    mp3_vbr: str = "V0"                # LAME V0 .. V9
    mp3_cbr: str = "320k"
    sample_rate: str = "source"        # source | 44100 | 48000 | 96000
    keep_metadata: bool = True         # copy tags + cover art from the source
    suffix: str = "opt"                # "<name>.<suffix>.mp3"
    codec_headroom: bool = True        # lower the limiter ceiling for lossy codecs


@dataclass
class Profile:
    key: str = "custom"
    name: str = "Custom"
    tagline: str = ""
    description: str = ""
    tags: List[str] = field(default_factory=list)
    working_rate: int = 0              # 0 = keep the source rate
    tone_enabled: bool = True
    intensity: float = 1.0             # master amount for the creative stages
    repair: RepairProfile = field(default_factory=RepairProfile)
    tone: ToneSettings = field(default_factory=ToneSettings)
    eq: EqProfile = field(default_factory=EqProfile)
    spatial: SpatialSettings = field(default_factory=SpatialSettings)
    dynamics: DynamicsProfile = field(default_factory=DynamicsProfile)
    loudness: LoudnessProfile = field(default_factory=LoudnessProfile)
    output: OutputProfile = field(default_factory=OutputProfile)

    # ------------------------------------------------------------- serialising
    def to_dict(self) -> Dict[str, Any]:
        d = _to_dict(self)
        return d

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Profile":
        data = data or {}
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in data.items() if k in names}
        for key, sub in (("repair", RepairProfile), ("eq", EqProfile), ("dynamics", DynamicsProfile),
                         ("loudness", LoudnessProfile), ("output", OutputProfile)):
            if key in kw:
                kw[key] = _from_dict(sub, kw[key])
        if "tone" in kw:
            kw["tone"] = _from_dict(ToneSettings, kw["tone"])
        if "spatial" in kw:
            kw["spatial"] = _from_dict(SpatialSettings, kw["spatial"])
        p = cls(**kw)
        return p.sanitize()

    # ------------------------------------------------------------------ tuning
    def scale(self, intensity: Optional[float] = None) -> "Profile":
        """Return a copy with the creative stages scaled by ``intensity``.

        Taste is scaled (bass/tone, EQ, glue, dynamic loudness shaping, 3D);
        damage repair and the loudness *contract* (target LUFS, ceiling) are
        not – you always get the fix and always get the level you asked for.
        """
        p = copy.deepcopy(self)
        k = float(np_clip(p.intensity if intensity is None else intensity, 0.0, 1.5))
        p.intensity = k
        t = p.tone
        for f_name in ("bass_db", "presence_db", "air_db", "tilt_db"):
            setattr(t, f_name, getattr(t, f_name) * k)
        for f_name in ("bass_punch", "bass_drive", "sub_amount", "exciter", "saturation"):
            setattr(t, f_name, getattr(t, f_name) * k)
        p.eq.strength = p.eq.strength * k
        # Repair is deliberately NOT scaled: intensity is a taste knob, and a
        # band-limited rip should get its treble back even at intensity 0.2.
        # Damage repair is not an opinion.
        p.dynamics.glue = p.dynamics.glue * k
        p.loudness.dynamic_strength = p.loudness.dynamic_strength * k
        s = p.spatial
        s.amount = s.amount * k
        s.width = 1.0 + (s.width - 1.0) * k
        s.ambience = s.ambience * k
        s.rear = s.rear * k
        s.height = s.height * k
        s.center = s.center * k
        s.room_size = s.room_size * k
        s.room_wet_db = s.room_wet_db + 20.0 * math.log10(max(k, 0.02)) if k < 1.0 else s.room_wet_db
        if s.amount <= 0.001 and s.mode != "off":
            s.mode = "off"
        return p.sanitize()

    def sanitize(self) -> "Profile":
        """Clamp everything into ranges the DSP is happy with."""
        r = self.repair
        r.enabled = bool(r.enabled)
        r.highpass_hz = float(np_clip(r.highpass_hz, 0.0, 120.0))
        r.clip_threshold_db = float(np_clip(r.clip_threshold_db, -6.0, 0.0))
        r.denoise_db = float(np_clip(r.denoise_db, 0.0, 30.0))
        r.dehum_amount_db = float(np_clip(r.dehum_amount_db, 0.0, 48.0))
        r.deess_db = float(np_clip(r.deess_db, 0.0, 18.0))
        r.bwe_strength = float(np_clip(r.bwe_strength, 0.0, 1.0))
        r.bwe_air = float(np_clip(r.bwe_air, 0.0, 1.0))
        t = self.tone
        t.bass_db = float(np_clip(t.bass_db, -12.0, 12.0))
        t.bass_freq_hz = float(np_clip(t.bass_freq_hz, 40.0, 200.0))
        t.bass_punch = float(np_clip(t.bass_punch, 0.0, 1.0))
        t.bass_punch_threshold_db = float(np_clip(t.bass_punch_threshold_db, -60.0, 0.0))
        t.bass_drive = float(np_clip(t.bass_drive, 0.0, 1.0))
        t.bass_drive_low_hz = float(np_clip(t.bass_drive_low_hz, 20.0, 200.0))
        t.bass_drive_high_hz = float(np_clip(t.bass_drive_high_hz, t.bass_drive_low_hz * 1.05, 500.0))
        t.sub_amount = float(np_clip(t.sub_amount, 0.0, 1.0))
        t.sub_low_hz = float(np_clip(t.sub_low_hz, 18.0, 60.0))
        t.sub_high_hz = float(np_clip(t.sub_high_hz, t.sub_low_hz * 1.2, 200.0))
        t.presence_db = float(np_clip(t.presence_db, -12.0, 12.0))
        t.air_db = float(np_clip(t.air_db, -12.0, 12.0))
        t.air_freq_hz = float(np_clip(t.air_freq_hz, 4000.0, 16000.0))
        t.exciter = float(np_clip(t.exciter, 0.0, 1.0))
        t.exciter_freq_hz = float(np_clip(t.exciter_freq_hz, 1500.0, 12000.0))
        t.saturation = float(np_clip(t.saturation, 0.0, 1.0))
        t.tilt_db = float(np_clip(t.tilt_db, -9.0, 9.0))
        e = self.eq
        e.target = e.target if e.target in TARGET_CURVES else "harman_like"
        e.strength = float(np_clip(e.strength, 0.0, 1.0))
        e.max_boost_db = float(np_clip(e.max_boost_db, 0.0, 12.0))
        e.max_cut_db = float(np_clip(e.max_cut_db, 0.0, 18.0))
        e.bands = [b for b in (e.bands or []) if isinstance(b, dict)][:24]
        s = self.spatial
        if s.mode not in SPATIAL_MODES:
            s.mode = "hybrid"
        s.amount = float(np_clip(s.amount, 0.0, 1.0))
        s.width = float(np_clip(s.width, 0.4, 2.0))
        s.mono_bass_hz = float(np_clip(s.mono_bass_hz, 0.0, 300.0))
        s.speaker_angle = float(np_clip(s.speaker_angle, 10.0, 90.0))
        s.ambience = float(np_clip(s.ambience, 0.0, 1.0))
        s.rear = float(np_clip(s.rear, 0.0, 1.0))
        s.height = float(np_clip(s.height, 0.0, 1.0))
        s.center = float(np_clip(s.center, 0.0, 1.0))
        s.room_size = float(np_clip(s.room_size, 0.0, 1.0))
        s.room_wet_db = float(np_clip(s.room_wet_db, -60.0, 0.0))
        s.room_pre_delay_ms = float(np_clip(s.room_pre_delay_ms, 0.0, 120.0))
        s.crossfeed_db = float(np_clip(s.crossfeed_db, -40.0, 0.0))
        s.crossfeed_cutoff_hz = float(np_clip(s.crossfeed_cutoff_hz, 100.0, 3000.0))
        s.crossfeed_delay_ms = float(np_clip(s.crossfeed_delay_ms, 0.0, 3.0))
        s.head_size = float(np_clip(s.head_size, 0.7, 1.4))
        s.pinna = float(np_clip(s.pinna, 0.0, 2.0))
        s.hrir_taps = int(np_clip(s.hrir_taps, 64, 1024))
        d = self.dynamics
        d.glue = float(np_clip(d.glue, 0.0, 1.0))
        d.threshold_db = float(np_clip(d.threshold_db, -60.0, 0.0))
        d.ratio = float(np_clip(d.ratio, 1.0, 12.0))
        d.attack_ms = float(np_clip(d.attack_ms, 0.3, 200.0))
        d.release_ms = float(np_clip(d.release_ms, 20.0, 2000.0))
        d.knee_db = float(np_clip(d.knee_db, 0.0, 24.0))
        l = self.loudness
        if l.mode not in ("target", "source", "off"):
            l.mode = "target"
        l.target_lufs = float(np_clip(l.target_lufs, -40.0, -5.0))
        l.ceiling_dbtp = float(np_clip(l.ceiling_dbtp, -9.0, -0.1))
        l.dynamic_strength = float(np_clip(l.dynamic_strength, 0.0, 1.0))
        l.max_gain_db = float(np_clip(l.max_gain_db, 0.0, 30.0))
        l.min_gain_db = float(np_clip(l.min_gain_db, -40.0, 0.0))
        o = self.output
        if o.codec not in CODECS:
            o.codec = "mp3"
        if o.mp3_mode not in ("vbr", "cbr"):
            o.mp3_mode = "vbr"
        if o.mp3_vbr not in ("V0", "V1", "V2", "V3"):
            o.mp3_vbr = "V0"
        if o.mp3_cbr not in ("128k", "192k", "256k", "320k"):
            o.mp3_cbr = "320k"
        if str(o.sample_rate) not in ("source", "44100", "48000", "96000"):
            o.sample_rate = "source"
        o.suffix = "".join(ch for ch in str(o.suffix or "opt") if ch.isalnum() or ch in "-_")[:16] or "opt"
        self.working_rate = int(self.working_rate) if self.working_rate in (0, 44100, 48000, 96000) else 0
        self.intensity = float(np_clip(self.intensity, 0.0, 1.5))
        return self

    # ----------------------------------------------------------------- summary
    def summary(self) -> List[str]:
        """Short human readable list of what this profile does (UI + report)."""
        out: List[str] = []
        r, t, e, s, d, l = self.repair, self.tone, self.eq, self.spatial, self.dynamics, self.loudness
        bits = []
        if r.declip:
            bits.append("de-clip")
        if r.bandwidth_extend and r.bwe_strength > 0:
            bits.append(f"bandwidth restore {int(r.bwe_strength * 100)}%")
        if r.denoise_db > 0:
            bits.append(f"denoise {r.denoise_db:.0f} dB")
        if r.dehum:
            bits.append("de-hum (auto)")
        if r.highpass_hz > 0:
            bits.append(f"rumble filter {r.highpass_hz:.0f} Hz")
        if bits:
            out.append("Repair: " + ", ".join(bits))
        if self.tone_enabled and (t.is_active() if hasattr(t, "is_active") else True):
            bits = []
            if abs(t.bass_db) > 0.05:
                bits.append(f"bass {t.bass_db:+.1f} dB @ {t.bass_freq_hz:.0f} Hz")
            if t.bass_drive > 0:
                bits.append(f"bass harmonics {int(t.bass_drive * 100)}%")
            if t.bass_punch > 0:
                bits.append(f"bass punch {int(t.bass_punch * 100)}%")
            if t.sub_amount > 0:
                bits.append(f"sub synth {int(t.sub_amount * 100)}%")
            if abs(t.presence_db) > 0.05:
                bits.append(f"presence {t.presence_db:+.1f} dB")
            if abs(t.air_db) > 0.05:
                bits.append(f"air {t.air_db:+.1f} dB")
            if t.exciter > 0:
                bits.append(f"exciter {int(t.exciter * 100)}%")
            if t.saturation > 0:
                bits.append(f"saturation {int(t.saturation * 100)}%")
            if bits:
                out.append("Tone: " + ", ".join(bits))
        if e.enabled and e.strength > 0:
            out.append(f"EQ: match “{e.target.replace('_', ' ')}” at {int(e.strength * 100)}%")
        if e.bands:
            out.append(f"EQ: {len(e.bands)} manual band(s)")
        if s.mode != "off" and s.amount > 0:
            out.append(f"3D: {s.mode} {int(s.amount * 100)}%, width ×{s.width:.2f}, "
                       f"room {int(s.room_size * 100)}%, HRTF {s.hrtf}")
        if d.glue > 0:
            out.append(f"Dynamics: glue {int(d.glue * 100)}% ({d.ratio:.1f}:1 @ {d.threshold_db:.0f} dB)")
        if l.enabled and l.mode != "off":
            tgt = "source level" if l.mode == "source" else f"{l.target_lufs:.1f} LUFS"
            extra = "dynamic" if l.dynamic else "static"
            out.append(f"Loudness: {tgt} ({extra}), ceiling {l.ceiling_dbtp:.1f} dBTP")
        o = self.output
        q = (f"{o.mp3_mode.upper()} {o.mp3_vbr if o.mp3_mode == 'vbr' else o.mp3_cbr}"
             if o.codec == "mp3" else o.codec.upper())
        out.append(f"Output: {q}, {o.sample_rate} Hz rate")
        return out


def np_clip(v: float, lo: float, hi: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = lo
    if not math.isfinite(v):
        v = lo
    return max(lo, min(hi, v))


# --------------------------------------------------------------------- presets
def _spatial(**kw) -> SpatialSettings:
    return SpatialSettings(**kw)


def _tone(**kw) -> ToneSettings:
    return ToneSettings(**kw)


def _preset(key: str, name: str, tagline: str, description: str, tags: List[str], **kw) -> Profile:
    base = Profile(key=key, name=name, tagline=tagline, description=description, tags=tags)
    for field_name, value in kw.items():
        if field_name in ("repair", "eq", "dynamics", "loudness", "output"):
            setattr(base, field_name, _from_dict(type(getattr(base, field_name)), value))
        elif field_name == "tone":
            base.tone = _tone(**value)
        elif field_name == "spatial":
            base.spatial = _spatial(**value)
        else:
            setattr(base, field_name, value)
    return base.sanitize()


PRESETS: Dict[str, Profile] = {
    p.key: p for p in [
        _preset(
            "sony_xm9", "Sony WH-1000XM9", "Bass-forward, big 3D stage – tuned for your headphones",
            "The house preset. Rebuilds what MP3/YouTube threw away, adds controlled bass weight "
            "and harmonics so the low end stays tight on a closed-back ANC headphone, matches the "
            "tonal balance to a bass-forward target and renders a hybrid 3D image with a small room "
            "around it. Level-normalised to -14 LUFS with a -1 dBTP ceiling.",
            ["recommended", "bass", "3d"],
            repair={"denoise_db": 0.0, "bwe_strength": 0.75, "highpass_hz": 24.0},
            tone={"bass_db": 3.5, "bass_freq_hz": 92.0, "bass_punch": 0.55, "bass_drive": 0.35,
                  "sub_amount": 0.18, "presence_db": 0.8, "air_db": 1.4, "exciter": 0.12,
                  "saturation": 0.10, "tilt_db": 0.4},
            eq={"target": "sony_ult", "strength": 0.6},
            spatial={"mode": "hybrid", "amount": 0.8, "width": 1.14, "ambience": 0.62, "rear": 0.32,
                     "height": 0.45, "room_size": 0.4, "room_wet_db": -16.5, "mono_bass_hz": 112.0,
                     "hrtf": "model", "hrir_taps": 256},
            dynamics={"glue": 0.35},
            loudness={"target_lufs": -14.0, "ceiling_dbtp": -1.0},
            output={"codec": "mp3", "mp3_mode": "vbr", "mp3_vbr": "V0"},
        ),
        _preset(
            "bass_head", "Bass Head", "Maximum low end, still clean",
            "For when the kick and the bassline are the point. Sub synthesis fills in fundamentals "
            "the small codec frames lost, harmonic drive makes the bass audible on anything, and a "
            "punch compressor keeps it from turning into a rumble. 3D is dialed back so the low end "
            "stays centred and phase-solid.",
            ["bass"],
            repair={"bwe_strength": 0.7, "highpass_hz": 20.0},
            tone={"bass_db": 5.5, "bass_freq_hz": 80.0, "bass_punch": 0.8, "bass_drive": 0.55,
                  "sub_amount": 0.45, "sub_low_hz": 26.0, "presence_db": 0.4, "air_db": 1.0,
                  "saturation": 0.18, "tilt_db": 1.0},
            eq={"target": "sony_ult", "strength": 0.5},
            spatial={"mode": "hybrid", "amount": 0.5, "width": 1.06, "ambience": 0.45, "rear": 0.2,
                     "height": 0.3, "room_size": 0.3, "mono_bass_hz": 140.0},
            dynamics={"glue": 0.5},
            loudness={"target_lufs": -13.0},
        ),
        _preset(
            "stage3d", "3D Stage", "Headphone 3D: sources around you, not inside you",
            "Renders the mix through a head-related transfer function into a virtual room: main pair "
            "in front, ambience to the sides, a bit of rear and height. In-head localisation is what "
            "makes headphones tiring – this pushes the image out. Tonally gentle so the spatial cues "
            "are not masked.",
            ["3d"],
            repair={"bwe_strength": 0.7},
            tone={"bass_db": 2.0, "bass_punch": 0.3, "air_db": 1.6, "presence_db": 0.6,
                  "exciter": 0.1, "saturation": 0.06},
            eq={"target": "harman_like", "strength": 0.5},
            spatial={"mode": "hybrid", "amount": 1.0, "width": 1.26, "ambience": 0.85, "rear": 0.45,
                     "height": 0.62, "room_size": 0.6, "room_wet_db": -14.5, "speaker_angle": 36.0,
                     "mono_bass_hz": 100.0, "hrir_taps": 384},
            dynamics={"glue": 0.25},
        ),
        _preset(
            "rescue", "YouTube / MP3 Rescue", "Repair first, colour last",
            "For bad rips: clipped peaks, 50 Hz hum, tape hiss, and the 16 kHz brick wall every "
            "YouTube audio track has. Detects each problem, fixes only what it finds, then adds a "
            "little air and a gentle 3D image. Nothing is pushed hard.",
            ["repair"],
            repair={"denoise_db": 6.0, "bwe_strength": 0.85, "bwe_air": 0.45, "dehum": True,
                    "highpass_hz": 28.0, "deess_db": 0.0},
            tone={"bass_db": 1.5, "bass_drive": 0.2, "air_db": 2.2, "exciter": 0.2,
                  "presence_db": 0.8, "saturation": 0.05},
            eq={"target": "harman_like", "strength": 0.8},
            spatial={"mode": "hybrid", "amount": 0.45, "width": 1.08, "ambience": 0.4,
                     "rear": 0.15, "height": 0.25, "room_size": 0.25},
            dynamics={"glue": 0.2},
        ),
        _preset(
            "balanced", "Balanced Polish", "One safe preset for a whole library",
            "A middle-of-the-road enhancement for batch processing: moderate bass, mild tonal "
            "matching, a subtle 3D image, -14 LUFS. It should make everything a bit better without "
            "making anything worse.",
            ["batch"],
            repair={"bwe_strength": 0.7, "highpass_hz": 24.0},
            tone={"bass_db": 2.0, "bass_punch": 0.35, "bass_drive": 0.22, "air_db": 1.2,
                  "presence_db": 0.5, "exciter": 0.1, "saturation": 0.07},
            eq={"target": "harman_like", "strength": 0.6},
            spatial={"mode": "hybrid", "amount": 0.55, "width": 1.1, "ambience": 0.5, "rear": 0.22,
                     "height": 0.35, "room_size": 0.3},
            dynamics={"glue": 0.3},
        ),
        _preset(
            "club", "Club / Loud", "Forward, bright, playlist energy",
            "Louder and closer: -10 LUFS, more glue compression, a brighter target curve. Use it for "
            "playlists where tracks have to compete. Dynamics are reduced on purpose – that is what "
            "loud means.",
            ["loud"],
            repair={"bwe_strength": 0.7},
            tone={"bass_db": 4.0, "bass_punch": 0.7, "bass_drive": 0.4, "sub_amount": 0.25,
                  "presence_db": 1.2, "air_db": 1.6, "exciter": 0.18, "saturation": 0.22},
            eq={"target": "loud_pop", "strength": 0.7},
            spatial={"mode": "hybrid", "amount": 0.4, "width": 1.08, "ambience": 0.35,
                     "rear": 0.12, "height": 0.2, "room_size": 0.2},
            dynamics={"glue": 0.8},
            loudness={"target_lufs": -10.0, "dynamic": False},
        ),
        _preset(
            "transparent", "Transparent", "Fix only what is broken – the honest A/B reference",
            "Repairs clipping and codec bandwidth, normalises loudness to the track's own level and "
            "limits peaks. No EQ colour, no bass, no 3D. Use this when you want to know exactly what "
            "the other presets added.",
            ["reference"],
            repair={"bwe_strength": 0.6, "highpass_hz": 20.0},
            tone_enabled=False,
            eq={"enabled": False, "strength": 0.0},
            spatial={"mode": "off", "amount": 0.0},
            dynamics={"glue": 0.0},
            loudness={"mode": "source"},
            output={"codec": "flac"},
        ),
    ]
}

DEFAULT_PRESET = "sony_xm9"


def get(key: Optional[str] = None) -> Profile:
    """A *copy* of a preset, so callers can tweak it freely."""
    p = PRESETS.get((key or DEFAULT_PRESET).lower(), PRESETS[DEFAULT_PRESET])
    return copy.deepcopy(p)


def list_presets() -> List[Dict[str, Any]]:
    """Preset cards for the UI (without the full parameter tree)."""
    return [{"key": p.key, "name": p.name, "tagline": p.tagline, "description": p.description,
             "tags": list(p.tags), "summary": p.summary(),
             "spatial_mode": p.spatial.mode, "target": p.eq.target,
             "loudness": p.loudness.target_lufs if p.loudness.mode == "target" else None,
             "codec": p.output.codec}
            for p in PRESETS.values()]


def build(key: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None,
          intensity: Optional[float] = None) -> Profile:
    """Preset + UI overrides + master intensity → the profile a render uses."""
    base = get(key).to_dict()
    data = deep_merge(base, overrides)
    # Naming a target loudness *is* a request for that loudness. Presets that
    # default to "match the source" (transparent) would otherwise swallow the
    # override silently, which is the worst kind of no-op.
    ov = (overrides or {}).get("loudness")
    if isinstance(ov, dict) and "target_lufs" in ov and "mode" not in ov:
        data.setdefault("loudness", {})["mode"] = "target"
    if intensity is not None:
        data["intensity"] = float(intensity)
    p = Profile.from_dict(data)
    return p.scale() if p.intensity != 1.0 else p


def output_extension(o: OutputProfile) -> str:
    return {"mp3": ".mp3", "m4a": ".m4a", "opus": ".opus", "ogg": ".ogg",
            "flac": ".flac", "wav": ".wav"}[o.codec]


def output_filename(src_name: str, o: OutputProfile) -> str:
    stem = src_name.rsplit(".", 1)[0] if "." in src_name else src_name
    return f"{stem}.{o.suffix or 'opt'}{output_extension(o)}"


__all__ = ["CODECS", "DEFAULT_PRESET", "DynamicsProfile", "EqProfile", "LoudnessProfile",
           "OutputProfile", "PRESETS", "Profile", "RepairProfile", "SPATIAL_MODES", "TARGET_CURVES",
           "build", "deep_merge", "get", "list_presets", "output_extension", "output_filename"]
