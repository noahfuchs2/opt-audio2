"""Local music library: folder roots, browsing, probing (with a disk cache)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .ffmpeg import FFMpeg, Probe

AUDIO_EXTENSIONS = {
    ".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".oga", ".opus",
    ".webm", ".mkv", ".mp4", ".aiff", ".aif", ".wma", ".alac", ".mka", ".ape", ".wv",
}

# Directories nobody wants to see in a music browser.
SKIP_DIRS = {
    ".git", ".svn", ".hg", "node_modules", "__pycache__", ".venv", "venv", ".tox",
    ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "$RECYCLE.BIN", "System Volume Information",
    ".Trash", ".Trash-1000", "AppData", "Library", ".cache",
}


def home() -> Path:
    return Path(os.environ.get("OPTAUDIO_HOME") or (Path.home() / ".optaudio")).expanduser()


@dataclass
class AudioFileInfo:
    path: str
    name: str
    folder: str
    ext: str
    size_bytes: int = 0
    duration: float = 0.0
    sample_rate: int = 0
    channels: int = 2
    codec: str = ""
    kbps: Optional[float] = None
    title: str = ""
    artist: str = ""
    album: str = ""
    has_cover: bool = False
    ok: bool = True
    error: str = ""
    modified: float = 0.0
    probed: bool = False          # a full ffmpeg probe ran (tags + cover are real)

    @property
    def id(self) -> str:
        return hashlib.sha1(f"{self.path}|{self.size_bytes}|{int(self.modified)}".encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["id"] = self.id
        return d


@dataclass
class Library:
    """Registry of browsable roots + a probe cache shared by CLI and server."""

    roots: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _probe_cache: Dict[str, AudioFileInfo] = field(default_factory=dict, repr=False)
    ffmpeg: FFMpeg = field(default_factory=FFMpeg, repr=False)

    # ------------------------------------------------------------------ state
    @classmethod
    def load(cls) -> "Library":
        cfg = home() / "config.json"
        lib = cls()
        if cfg.is_file():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                lib.roots = [str(p) for p in data.get("roots", [])]
                lib.outputs = [str(p) for p in data.get("outputs", [])]
            except Exception:
                pass
        if not lib.outputs:
            out = home() / "enhanced"
            out.mkdir(parents=True, exist_ok=True)
            lib.outputs = [str(out)]
        return lib

    def save(self) -> None:
        cfg_dir = home()
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "config.json").write_text(
            json.dumps({"roots": self.roots, "outputs": self.outputs}, indent=2), encoding="utf-8"
        )

    def add_root(self, path: str) -> str:
        p = Path(path).expanduser().resolve()
        if not p.is_dir():
            raise NotADirectoryError(f"not a directory: {path}")
        s = str(p)
        if s not in self.roots:
            self.roots.append(s)
            self.save()
        return s

    def remove_root(self, path: str) -> None:
        s = str(Path(path).expanduser().resolve())
        if s in self.roots:
            self.roots.remove(s)
            self.save()

    def add_output(self, path: str) -> str:
        p = Path(path).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        s = str(p.resolve())
        if s not in self.outputs:
            self.outputs.append(s)
            self.save()
        return s

    # ------------------------------------------------------------- validation
    def allowed_prefixes(self) -> List[Path]:
        prefixes = [Path(p) for p in list(self.roots) + list(self.outputs)]
        prefixes += [Path(tempdir()), home()]
        return prefixes

    def is_allowed(self, path: str | os.PathLike) -> bool:
        try:
            p = Path(path).expanduser().resolve()
        except Exception:
            return False
        return any(_is_relative_to(p, pref) for pref in self.allowed_prefixes())

    def ensure_allowed(self, path: str | os.PathLike) -> Path:
        p = Path(path).expanduser().resolve()
        if not self.is_allowed(p):
            raise PermissionError(
                f"Refusing to touch '{p}' – it is outside your library roots. "
                "Add the folder first (Library -> Add folder)."
            )
        return p

    # ---------------------------------------------------------------- scanning
    def browse(self, path: Optional[str] = None, limit: int = 4000) -> Dict[str, Any]:
        """One directory level: subfolders + audio files (fast, no decoding)."""
        if path in (None, "", "~"):
            folders = [{"path": r, "name": Path(r).name or r, "root": True} for r in self.roots]
            for out in self.outputs:
                folders.append({"path": out, "name": f"{Path(out).name} (output)", "root": True})
            return {"path": None, "parent": None, "folders": folders, "files": [], "roots": self.roots}
        base = Path(path).expanduser()
        if not base.is_dir():
            raise NotADirectoryError(str(base))
        folders: List[Dict[str, Any]] = []
        files: List[Dict[str, Any]] = []
        try:
            entries = sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            entries = []
        for entry in entries:
            if len(folders) + len(files) >= limit:
                break
            try:
                if entry.is_dir():
                    if entry.name in SKIP_DIRS or entry.name.startswith("."):
                        continue
                    folders.append({"path": str(entry), "name": entry.name})
                elif entry.suffix.lower() in AUDIO_EXTENSIONS:
                    files.append(self.info(str(entry), quick=True).to_dict())
            except OSError:
                continue
        parent = str(base.parent) if base.parent != base else None
        return {"path": str(base), "parent": parent, "folders": folders, "files": files, "roots": self.roots}

    def walk(self, root: str, max_files: int = 20000) -> List[AudioFileInfo]:
        out: List[AudioFileInfo] = []
        base = Path(root).expanduser()
        if base.is_file():
            return [self.info(str(base), quick=True)]
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            for fn in sorted(filenames):
                if Path(fn).suffix.lower() in AUDIO_EXTENSIONS:
                    out.append(self.info(os.path.join(dirpath, fn), quick=True))
                    if len(out) >= max_files:
                        return out
        return out

    # ------------------------------------------------------------------- probe
    def info(self, path: str, quick: bool = False) -> AudioFileInfo:
        with self._lock:
            cached = self._probe_cache.get(path)
        # A cached *quick* answer is only good enough for another quick request.
        # Serving it for a full probe is how a file you browsed ends up showing
        # its filename instead of its real title for the rest of the session.
        if cached is not None and (quick or cached.probed):
            return cached
        p = Path(path).expanduser()
        try:
            st = p.stat()
        except OSError as exc:
            return AudioFileInfo(path=str(p), name=p.name, folder=str(p.parent), ext=p.suffix.lower(), ok=False, error=str(exc))
        info = AudioFileInfo(
            path=str(p), name=p.name, folder=str(p.parent), ext=p.suffix.lower().lstrip("."),
            size_bytes=st.st_size, modified=st.st_mtime,
        )
        if not quick:
            try:
                probe: Probe = self.ffmpeg.probe(p)
                info.duration = probe.duration
                info.sample_rate = probe.sample_rate
                info.channels = probe.channels
                info.codec = probe.codec_name
                info.kbps = probe.kbps
                info.has_cover = probe.has_cover
                info.ok = probe.ok
                info.error = probe.error
                tags = {k.lower(): v for k, v in probe.tags.items()}
                info.title = tags.get("title", "")
                info.artist = tags.get("artist", "") or tags.get("album_artist", "")
                info.album = tags.get("album", "")
                info.probed = True
            except Exception as exc:
                info.ok = False
                info.error = str(exc)[:200]
        else:
            # "Quick" still has to be useful: a library view without durations
            # and bitrates is worthless. libsndfile reads the header of WAV,
            # FLAC, OGG *and* MP3 in about a millisecond without decoding any
            # audio, so browsing stays fast. Containers it cannot open (m4a,
            # opus) simply keep the empty fields until a full probe happens.
            info.title = p.stem
            try:
                import soundfile as sf  # type: ignore

                si = sf.info(str(p))
                info.duration = float(si.duration or 0.0)
                info.sample_rate = int(si.samplerate or 0)
                info.channels = int(si.channels or 0)
                info.codec = str(si.format or "").lower()
                if info.duration > 0 and info.size_bytes:
                    info.kbps = round(info.size_bytes * 8.0 / info.duration / 1000.0, 1)
                info.ok = True
            except Exception:
                pass
        with self._lock:
            self._probe_cache[path] = info
        return info

    def invalidate(self, path: Optional[str] = None) -> None:
        with self._lock:
            if path is None:
                self._probe_cache.clear()
            else:
                self._probe_cache.pop(path, None)


def tempdir() -> str:
    d = home() / "tmp"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def _is_relative_to(path: Path, other: Path) -> bool:
    try:
        path.relative_to(other)
        return True
    except ValueError:
        return False


def human_size(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num) < 1024:
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} TB"


def human_time(seconds: float) -> str:
    if seconds is None or seconds != seconds or seconds <= 0:
        return "0:00"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


__all__ = ["AUDIO_EXTENSIONS", "AudioFileInfo", "Library", "home", "human_size", "human_time", "tempdir"]
