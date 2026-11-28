"""ffmpeg discovery + raw PCM decoding/encoding.

The studio prefers a real ``ffmpeg`` binary because it decodes *everything*
(m4a, opus, webm from yt-dlp, mp3 with weird tags ...) and can copy ID3
metadata + cover art into the rendered file.

Search order:
  1. ``OPTAUDIO_FFMPEG`` environment variable
  2. ``imageio-ffmpeg`` wheel (a self contained binary, installed by default)
  3. ``ffmpeg`` on ``PATH``

If nothing is found we fall back to ``soundfile`` (libsndfile), which covers
wav/flac/ogg/mp3 but not aac/m4a/opus/webm.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_FFMPEG_ENV = "OPTAUDIO_FFMPEG"
_FFMPEG_CACHE: Dict[str, Optional[str]] = {}


def get_ffmpeg() -> Optional[str]:
    """Return the path of a usable ffmpeg binary, or ``None``."""
    if "exe" in _FFMPEG_CACHE:
        return _FFMPEG_CACHE["exe"]
    exe: Optional[str] = None
    env = os.environ.get(_FFMPEG_ENV)
    if env and Path(env).is_file():
        exe = env
    if exe is None:
        try:  # imageio-ffmpeg ships a static build with libmp3lame/aac/opus/flac
            import imageio_ffmpeg  # type: ignore

            candidate = imageio_ffmpeg.get_ffmpeg_exe()
            if candidate and Path(candidate).is_file():
                exe = candidate
        except Exception:  # pragma: no cover - optional dependency
            exe = None
    if exe is None:
        exe = shutil.which("ffmpeg")
    _FFMPEG_CACHE["exe"] = exe
    return exe


def ffmpeg_info() -> Dict[str, Any]:
    """Small status dict for the UI (which backend do we have?)."""
    exe = get_ffmpeg()
    info: Dict[str, Any] = {
        "ffmpeg_available": bool(exe),
        "ffmpeg_path": exe,
        "ffmpeg_version": None,
        "ffmpeg_origin": None,
        "soundfile_available": False,
        "codecs": [],
    }
    try:
        import soundfile as sf  # type: ignore

        info["soundfile_available"] = True
        info["soundfile_formats"] = sorted(sf.available_formats().keys())
    except Exception:  # pragma: no cover
        pass
    if not exe:
        return info
    if str(exe).find("imageio_ffmpeg") >= 0:
        info["ffmpeg_origin"] = "imageio-ffmpeg (bundled)"
    elif os.environ.get(_FFMPEG_ENV) == str(exe):
        info["ffmpeg_origin"] = f"${_FFMPEG_ENV}"
    else:
        info["ffmpeg_origin"] = "system"
    try:
        out = _run([exe, "-hide_banner", "-version"], timeout=20)
        info["ffmpeg_version"] = out.splitlines()[0].split(" ")[2] if out else None
        codecs = _run([exe, "-hide_banner", "-encoders"], timeout=20)
        wanted = ("libmp3lame", "aac", "libopus", "flac", "pcm_s24le", "pcm_s16le", "libvorbis")
        info["codecs"] = [c for c in wanted if f" {c} " in codecs or codecs.rstrip().endswith(c)]
    except Exception as exc:  # pragma: no cover
        info["ffmpeg_error"] = str(exc)
    return info


def _run(cmd: Sequence[str], timeout: int = 60) -> str:
    proc = subprocess.run(
        [str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL
    )
    return (proc.stdout or "") + (proc.stderr or "")


@dataclass
class StreamInfo:
    codec_name: str = ""
    codec_long_name: str = ""
    sample_rate: int = 44100
    channels: int = 2
    channel_layout: str = ""
    bit_rate: Optional[int] = None
    bits_per_raw_sample: Optional[str] = None
    duration: Optional[float] = None
    nb_frames: Optional[int] = None
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class Probe:
    path: str
    ok: bool
    error: str = ""
    format_name: str = ""
    duration: float = 0.0
    size_bytes: int = 0
    bit_rate: Optional[int] = None
    sample_rate: int = 44100
    channels: int = 2
    codec_name: str = ""
    codec_long_name: str = ""
    has_cover: bool = False
    tags: Dict[str, str] = field(default_factory=dict)
    streams: List[StreamInfo] = field(default_factory=list)

    @property
    def extension(self) -> str:
        return Path(self.path).suffix.lower().lstrip(".")

    @property
    def kbps(self) -> Optional[float]:
        if self.bit_rate:
            return round(self.bit_rate / 1000.0, 1)
        if self.duration > 0 and self.size_bytes > 0:
            return round(self.size_bytes * 8 / self.duration / 1000.0, 1)
        return None


class FFmpegMissing(RuntimeError):
    pass


_LAYOUTS = {"mono": 1, "stereo": 2, "2.1": 3, "3.0": 3, "4.0": 4, "quad": 4,
            "5.0": 5, "5.1": 6, "6.1": 7, "7.1": 8, "octagonal": 8}
_NOT_TAGS = {"duration", "stream", "input", "output", "metadata", "encoder", "title-album"}


def _probe_from_banner(path: str, text: str) -> Probe:
    """Build a :class:`Probe` from ``ffmpeg -i`` stderr (no ffprobe needed)."""
    import re

    if "Input #" not in text:
        return Probe(path=path, ok=False, error="")
    tags: Dict[str, str] = {}
    in_meta = False
    fmt_name = ""
    duration = 0.0
    bit_rate: Optional[int] = None
    sample_rate = 44100
    channels = 2
    codec_name = ""
    has_cover = False
    streams: List[StreamInfo] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        m = re.match(r"Input #(\d+), ([^,]+),", stripped)
        if m:
            fmt_name = m.group(2).strip()
            in_meta = False
            continue
        if stripped == "Metadata:":
            in_meta = True
            continue
        m = re.match(r"Duration: (\d+):(\d+):([\d.]+)", stripped)
        if m:
            in_meta = False
            duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            mb = re.search(r"bitrate: (\d+) kb/s", stripped)
            if mb:
                bit_rate = int(mb.group(1)) * 1000
            continue
        m = re.match(r"Stream #(\d+):(\d+)(?:\([^)]*\))?\s*: (Audio|Video|Subtitle|Data): (.*)", stripped)
        if m:
            in_meta = False
            kind, rest = m.group(3), m.group(4)
            parts = [q.strip() for q in rest.split(",")]
            if kind == "Audio":
                codec_name = (parts[0] if parts else "").split(" (")[0].strip()
                rate = 0
                layout = ""
                ch = 2
                srate = None
                for part in parts:
                    mr = re.match(r"(\d+) Hz", part)
                    if mr:
                        rate = int(mr.group(1))
                    mc = re.match(r"(\d+) channels", part)
                    if mc:
                        ch = int(mc.group(1))
                    if part.lower() in _LAYOUTS:
                        layout = part.lower()
                        ch = _LAYOUTS[layout]
                sample_rate = rate or 44100
                channels = ch
                sbr = re.search(r"(\d+) kb/s", rest)
                srate = int(sbr.group(1)) * 1000 if sbr else None
                streams.append(StreamInfo(codec_name=codec_name, sample_rate=sample_rate,
                                          channels=channels, channel_layout=layout,
                                          bit_rate=srate))
            elif kind == "Video" and ("attached pic" in rest or codec_name in ("mjpeg", "png")
                                      or parts[:1] == ["mjpeg"] or parts[:1] == ["png"]):
                has_cover = True
            continue
        if in_meta:
            mt = re.match(r"([A-Za-z0-9 _\-]+)\s*:\s*(.*)", stripped)
            if mt:
                key = mt.group(1).strip().lower()
                if key not in _NOT_TAGS:
                    tags[key] = mt.group(2).strip()
    if not streams:
        streams = [StreamInfo(codec_name=codec_name, sample_rate=sample_rate, channels=channels)]
    size = 0
    try:
        size = int(Path(path).stat().st_size)
    except OSError:
        pass
    if bit_rate is None and streams and streams[0].bit_rate:
        bit_rate = streams[0].bit_rate
    return Probe(path=path, ok=True, format_name=fmt_name, duration=duration, size_bytes=size,
                 bit_rate=bit_rate, sample_rate=sample_rate, channels=channels,
                 codec_name=codec_name, has_cover=has_cover, tags=tags, streams=streams)


class FFMpeg:
    """Thin wrapper around one ffmpeg binary."""

    def __init__(self, exe: Optional[str] = None):
        self.exe = exe or get_ffmpeg()

    @property
    def available(self) -> bool:
        return bool(self.exe)

    def _base(self) -> List[str]:
        if not self.exe:
            raise FFmpegMissing(
                "No ffmpeg binary found. Install with `pip install imageio-ffmpeg` "
                f"or set ${_FFMPEG_ENV}=/path/to/ffmpeg."
            )
        return [str(self.exe), "-hide_banner", "-nostdin", "-v", "error"]

    # ------------------------------------------------------------------ probe
    def probe(self, path: str | os.PathLike) -> Probe:
        path = str(path)
        ffprobe = None
        if self.exe:
            cand = Path(self.exe).with_name("ffprobe" + (".exe" if os.name == "nt" else ""))
            ffprobe = str(cand) if cand.is_file() else shutil.which("ffprobe")
        if ffprobe:
            out = _run(
                [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                timeout=60,
            )
            try:
                return self._probe_from_json(path, json.loads(out))
            except Exception:
                pass
        # No ffprobe (imageio-ffmpeg does not ship one): parse ffmpeg's own
        # banner, which carries the same information for our purposes.
        if self.exe:
            out = _run([str(self.exe), "-hide_banner", "-i", path], timeout=60)
            probe = _probe_from_banner(path, out)
            if probe.ok:
                return probe
            if not Path(path).is_file():
                return Probe(path=path, ok=False, error="file not found")
            err = "".join(ln for ln in out.splitlines() if ln.strip()).strip()[-300:]
            return Probe(path=path, ok=False, error=err or "ffmpeg could not read the file")
        # No ffmpeg at all: libsndfile still covers wav/flac/ogg/mp3.
        try:
            import soundfile as sf  # type: ignore

            info = sf.info(path)
            return Probe(path=path, ok=True, format_name=str(info.format).lower(),
                         duration=float(info.duration or 0.0),
                         size_bytes=int(Path(path).stat().st_size),
                         sample_rate=int(info.samplerate), channels=int(info.channels),
                         codec_name=str(info.subtype).lower())
        except Exception as exc:
            return Probe(path=path, ok=False,
                         error=f"no ffmpeg/ffprobe and soundfile could not read it: {exc}")

    def _probe_from_json(self, path: str, data: Dict[str, Any]) -> Probe:
        fmt = data.get("format", {}) or {}
        streams_raw = data.get("streams", []) or []
        streams: List[StreamInfo] = []
        audio: Optional[StreamInfo] = None
        has_cover = False
        for s in streams_raw:
            st = StreamInfo(
                codec_name=s.get("codec_name", "") or "",
                codec_long_name=s.get("codec_long_name", "") or "",
                sample_rate=int(s.get("sample_rate") or 0) or 44100,
                channels=int(s.get("channels") or 0) or 2,
                channel_layout=s.get("channel_layout", "") or "",
                bit_rate=int(s["bit_rate"]) if s.get("bit_rate") else None,
                bits_per_raw_sample=s.get("bits_per_raw_sample"),
                duration=float(s["duration"]) if s.get("duration") else None,
                nb_frames=int(s["nb_frames"]) if s.get("nb_frames") else None,
                tags={str(k): str(v) for k, v in (s.get("tags") or {}).items()},
            )
            streams.append(st)
            disp = s.get("disposition") or {}
            if s.get("codec_type") == "audio" and audio is None:
                audio = st
            if s.get("codec_type") == "video" and (disp.get("attached_pic") or st.codec_name in ("mjpeg", "png")):
                has_cover = True
        if audio is None and streams:
            audio = streams[0]
        if audio is None:
            return Probe(path=path, ok=False, error="no audio stream")
        duration = float(fmt.get("duration") or audio.duration or 0.0)
        tags = {str(k): str(v) for k, v in (fmt.get("tags") or {}).items()}
        merged = dict(tags)
        for k, v in audio.tags.items():
            merged.setdefault(k, v)
        return Probe(
            path=path,
            ok=True,
            format_name=fmt.get("format_name", "") or "",
            duration=duration,
            size_bytes=int(fmt.get("size") or 0),
            bit_rate=int(fmt["bit_rate"]) if fmt.get("bit_rate") else audio.bit_rate,
            sample_rate=audio.sample_rate,
            channels=audio.channels,
            codec_name=audio.codec_name,
            codec_long_name=audio.codec_long_name,
            has_cover=has_cover or any(k.lower() in ("apic", "metadata_block_picture") for k in merged),
            tags=merged,
            streams=streams,
        )

    # ----------------------------------------------------------------- decode
    def decode(
        self,
        path: str | os.PathLike,
        sample_rate: Optional[int] = None,
        channels: Optional[int] = 2,
        start: float = 0.0,
        duration: Optional[float] = None,
        mono_mixdown: bool = False,
    ) -> tuple[np.ndarray, int]:
        """Decode to ``(frames, channels)`` float64 in [-1, 1].

        ``sample_rate=None`` keeps the source rate. ``channels=1`` sums to mono.
        ``channels=None`` (or ``<= 0``) keeps whatever the file actually has, so
        a mono file is not silently reported as duplicated stereo.
        Falls back to soundfile when ffmpeg is unavailable.
        """
        if channels is not None and int(channels) <= 0:
            channels = None
        if channels is None:
            channels = int(self.probe(path).channels or 2)
        if not self.available:
            return self._decode_soundfile(path, sample_rate, channels, start, duration, mono_mixdown)
        cmd = self._base()
        if start > 0:
            cmd += ["-ss", f"{start:.6f}"]
        cmd += ["-i", str(path)]
        if duration is not None:
            cmd += ["-t", f"{max(duration, 0.001):.6f}"]
        cmd += ["-map", "a:0", "-vn", "-sn", "-dn"]
        if mono_mixdown or channels == 1:
            cmd += ["-ac", "1"]
        elif channels:
            cmd += ["-ac", str(channels)]
        target_sr = sample_rate
        if target_sr is None:
            target_sr = self.probe(path).sample_rate or 44100
        cmd += ["-ar", str(int(target_sr)), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
        raw = self._capture_stdout(cmd)
        n_ch = 1 if (mono_mixdown or channels == 1) else channels
        data = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
        if n_ch > 1:
            data = data[: (len(data) // n_ch) * n_ch].reshape(-1, n_ch)
        else:
            data = data.reshape(-1, 1)
        if data.shape[1] == 1 and channels > 1:
            data = np.repeat(data, channels, axis=1)
        return data, int(target_sr)

    def _capture_stdout(self, cmd: Sequence[str], timeout: int = 600) -> bytes:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err_chunks: List[bytes] = []

        def _drain() -> None:
            assert proc.stderr is not None
            for chunk in iter(lambda: proc.stderr.read(4096), b""):  # type: ignore[union-attr]
                err_chunks.append(chunk)

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        assert proc.stdout is not None
        payload = proc.stdout.read()
        proc.wait(timeout=timeout)
        t.join(timeout=5)
        err = b"".join(err_chunks).decode("utf-8", "replace")
        if proc.returncode != 0 or not payload:
            raise RuntimeError(f"ffmpeg decode failed ({Path(str(cmd[5] if len(cmd) > 5 else '?')).name}): {err.strip()[:800]}")
        return payload

    @staticmethod
    def _decode_soundfile(
        path: str | os.PathLike,
        sample_rate: Optional[int],
        channels: int,
        start: float,
        duration: Optional[float],
        mono_mixdown: bool,
    ) -> tuple[np.ndarray, int]:
        import soundfile as sf  # type: ignore

        info = sf.info(str(path))
        sr = int(info.samplerate)
        frames = -1
        offset = 0
        if start > 0:
            offset = int(start * sr)
            frames = int(duration * sr) if duration is not None else -1
        elif duration is not None:
            frames = int(duration * sr)
        data, sr = sf.read(str(path), start=offset, frames=frames, dtype="float64", always_2d=True)
        if mono_mixdown or channels == 1:
            data = data.mean(axis=1, keepdims=True)
        if data.shape[1] < channels:
            data = np.repeat(data, channels, axis=1)
        elif data.shape[1] > channels:
            data = data[:, :channels]
        if sample_rate and int(sample_rate) != sr:
            data = resample_to(data, sr, int(sample_rate))
            sr = int(sample_rate)
        return np.ascontiguousarray(data), sr

    # ----------------------------------------------------------------- encode
    def encode(
        self,
        audio: np.ndarray,
        sample_rate: int,
        out_path: str | os.PathLike,
        codec: str = "mp3",
        bitrate: str = "320k",
        metadata_source: Optional[str | os.PathLike] = None,
        extra_tags: Optional[Dict[str, str]] = None,
        wav_codec: str = "pcm_s24le",
    ) -> str:
        """Render ``audio`` (float64, shape ``(n, ch)``) into ``out_path``.

        ``metadata_source`` copies ID3/Vorbis tags and cover art from an
        existing file, which keeps your library tidy.
        """
        if not self.available:
            return self._encode_soundfile(audio, sample_rate, out_path, codec)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        audio = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
        if audio.ndim == 1:
            audio = audio[:, None]
        n_ch = audio.shape[1]
        cmd = self._base() + [
            "-y",
            "-f", "f32le",
            "-ar", str(int(sample_rate)),
            "-ac", str(n_ch),
            "-i", "pipe:0",
        ]
        if metadata_source and Path(str(metadata_source)).is_file():
            cmd += ["-i", str(metadata_source)]
            cmd += ["-map", "0:a", "-map", "1:v?", "-c:v", "copy", "-map_metadata", "1", "-disposition:v", "attached_pic"]
        else:
            cmd += ["-map", "0:a"]
        codec = (codec or "mp3").lower()
        if extra_tags:
            for k, v in extra_tags.items():
                cmd += ["-metadata", f"{k}={v}"]
        if codec in ("mp3", "mp3vbr"):
            cmd += ["-c:a", "libmp3lame"]
            if codec == "mp3vbr" or str(bitrate).upper().startswith("V"):
                vbr = str(bitrate).upper().lstrip("V") or "0"
                cmd += ["-q:a", vbr]
            else:
                cmd += ["-b:a", str(bitrate)]
            cmd += ["-write_xing", "1", "-id3v2_version", "3"]
        elif codec in ("m4a", "aac", "mp4"):
            cmd += ["-c:a", "aac", "-b:a", str(bitrate), "-movflags", "+faststart"]
            out_path = out_path.with_suffix(".m4a") if out_path.suffix.lower() not in (".m4a", ".mp4", ".aac") else out_path
        elif codec in ("opus",):
            cmd += ["-c:a", "libopus", "-b:a", str(bitrate), "-vbr", "on", "-application", "audio"]
            if out_path.suffix.lower() not in (".opus", ".ogg", ".webm"):
                out_path = out_path.with_suffix(".opus")
        elif codec in ("flac",):
            cmd += ["-c:a", "flac", "-compression_level", "8"]
            out_path = out_path.with_suffix(".flac")
        elif codec in ("ogg", "vorbis"):
            cmd += ["-c:a", "libvorbis", "-q:a", "7"]
            out_path = out_path.with_suffix(".ogg")
        elif codec in ("wav",):
            cmd += ["-c:a", wav_codec]
            out_path = out_path.with_suffix(".wav")
        else:
            raise ValueError(f"unsupported output codec: {codec}")
        cmd += [str(out_path)]
        proc = subprocess.Popen([str(c) for c in cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        err_chunks: List[bytes] = []

        def _drain() -> None:
            assert proc.stderr is not None
            for chunk in iter(lambda: proc.stderr.read(4096), b""):  # type: ignore[union-attr]
                err_chunks.append(chunk)

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        try:
            proc.stdin.write(audio.tobytes())
        except BrokenPipeError:
            pass
        finally:
            proc.stdin.close()
        proc.wait(timeout=900)
        t.join(timeout=5)
        if proc.returncode != 0:
            err = b"".join(err_chunks).decode("utf-8", "replace")
            raise RuntimeError(f"ffmpeg encode failed: {err.strip()[:800]}")
        return str(out_path)

    @staticmethod
    def _encode_soundfile(audio: np.ndarray, sample_rate: int, out_path: str | os.PathLike, codec: str) -> str:
        import soundfile as sf  # type: ignore

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fmt = {"mp3": "MP3", "flac": "FLAC", "wav": "WAV", "ogg": "OGG", "vorbis": "OGG"}.get(codec.lower())
        if fmt is None:
            raise FFmpegMissing(f"codec {codec!r} needs ffmpeg (pip install imageio-ffmpeg)")
        if fmt == "MP3":
            out_path = out_path.with_suffix(".mp3")
        sf.write(str(out_path), np.asarray(audio, dtype=np.float32), int(sample_rate), format=fmt)
        return str(out_path)


def resample_to(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """High quality polyphase resample (scipy) with an anti-alias FIR."""
    src_sr, dst_sr = int(src_sr), int(dst_sr)
    if src_sr == dst_sr or audio.size == 0:
        return audio
    from math import gcd

    from scipy.signal import resample_poly, upfirdn

    g = gcd(src_sr, dst_sr)
    up, down = dst_sr // g, src_sr // g
    if up <= 512 and down <= 512:
        return np.asarray(resample_poly(audio, up, down, axis=0))
    # Exotic rates: two step via 192 kHz.
    inter = 192000
    a = np.asarray(resample_poly(audio, inter // gcd(src_sr, inter), src_sr // gcd(src_sr, inter), axis=0))
    _ = upfirdn
    return np.asarray(resample_poly(a, dst_sr // gcd(inter, dst_sr), inter // gcd(inter, dst_sr), axis=0))


__all__ = [
    "FFMpeg",
    "FFmpegMissing",
    "Probe",
    "StreamInfo",
    "ffmpeg_info",
    "get_ffmpeg",
    "resample_to",
]
