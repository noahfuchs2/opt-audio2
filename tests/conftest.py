"""Shared fixtures: a tiny synthetic library, generated once per session.

Everything is synthesised locally so the suite needs no downloads, no network
and no licensed HRTF files.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optaudio.dsp.util import music_like                      # noqa: E402
from optaudio.media.ffmpeg import FFMpeg                       # noqa: E402

SR = 44100
SECONDS = 6.0


@pytest.fixture(scope="session")
def ff() -> FFMpeg:
    return FFMpeg()


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory) -> str:
    return str(tmp_path_factory.mktemp("media"))


@pytest.fixture(scope="session")
def clean_wav(ff, media_dir) -> str:
    """Full-bandwidth, unclipped, quiet stereo music."""
    path = os.path.join(media_dir, "clean.wav")
    x = music_like(int(SR * SECONDS), SR, seed=3) * 0.35
    ff.encode(x, SR, path, codec="wav")
    return path


@pytest.fixture(scope="session")
def narrow_wav(ff, media_dir) -> str:
    """A "stereo" file with almost no side energy – like most rips."""
    path = os.path.join(media_dir, "narrow.wav")
    x = music_like(int(SR * SECONDS), SR, seed=5)
    mid = x.mean(axis=1)
    rng = np.random.default_rng(1)
    side = rng.standard_normal(mid.shape[0]) * 0.004
    ff.encode(np.stack([mid + side, mid - side], axis=1), SR, path, codec="wav")
    return path


@pytest.fixture(scope="session")
def ripped_mp3(ff, media_dir) -> str:
    """Band-limited, clipped and quiet – the classic 128k YouTube rip."""
    path = os.path.join(media_dir, "rip.mp3")
    x = music_like(int(SR * SECONDS), SR, seed=7)
    # throw away everything above 16 kHz the way an mp3 encoder does
    n = x.shape[0]
    spec = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec[f > 16000, :] = 0.0
    x = np.fft.irfft(spec, n=n, axis=0)
    # ...and hot-master it into clipping the way a loud YouTube upload does.
    # Clip at 0.98 and leave it there: scaling back down afterwards would undo
    # the flat tops that declipping is supposed to find.
    x = np.clip(x * 2.0, -0.98, 0.98)
    ff.encode(x, SR, path, codec="mp3", bitrate="128k")
    return path


@pytest.fixture(scope="session")
def mono_wav(ff, media_dir) -> str:
    path = os.path.join(media_dir, "mono.wav")
    x = music_like(int(SR * SECONDS), SR, seed=11).mean(axis=1)
    ff.encode(x[:, None], SR, path, codec="wav")
    return path


@pytest.fixture(scope="session")
def tagged_mp3(ff, media_dir) -> str:
    """An mp3 with ID3 tags and an attached cover, for the metadata round trip."""
    src = os.path.join(media_dir, "tagged_src.wav")
    ff.encode(music_like(int(SR * 3), SR, seed=13), SR, src, codec="wav")
    cover = os.path.join(media_dir, "cover.png")
    _write_png(cover)
    ff.encode(music_like(int(SR * 3), SR, seed=13), SR, os.path.join(media_dir, "tmp.mp3"),
              codec="mp3", extra_tags={"title": "Neon Skyline", "artist": "Test Artist",
                                       "album": "OptAudio Tests", "date": "2026"})
    # attach the cover with one ffmpeg pass through the CLI wrapper
    path = os.path.join(media_dir, "tagged.mp3")
    import subprocess

    cmd = [str(ff.exe), "-y", "-hide_banner", "-loglevel", "error",
           "-i", os.path.join(media_dir, "tmp.mp3"), "-i", cover,
           "-map", "0:a", "-map", "1:v", "-c", "copy", "-disposition:v", "attached_pic",
           "-metadata", "title=Neon Skyline", "-metadata", "artist=Test Artist", path]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


def _write_png(path: str, size: int = 24) -> None:
    """A valid tiny PNG without needing an image library."""
    import struct
    import zlib

    raw = b"".join(b"\x00" + bytes([80, 140, 220] * size) for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)


@pytest.fixture()
def out_dir(tmp_path) -> str:
    d = tmp_path / "out"
    d.mkdir(exist_ok=True)
    return str(d)
