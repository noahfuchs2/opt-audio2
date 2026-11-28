# Optional AI: stem separation and object-based 3D

**You do not need any of this.** The default enhancer — repair, bass, EQ, 3D image,
loudness — is pure DSP, needs no model download, and runs several times faster than realtime
on a laptop CPU. Everything in this document is opt-in, off by default, and adds roughly
2 GB of dependencies (`pip install -e ".[ai]"` → Demucs + torch).

## Why it exists

File-level 3D puts the *whole mix* around your head. It cannot put the singer in front of you
and the guitars beside you, because a stereo file has already collapsed those positions into
two channels. If you separate the mix into stems first, each stem becomes an object you can
place — that is the same idea as Sony's 360 Reality Audio or Dolby Atmos music, done locally
and written out as an ordinary binaural file that plays on any player.

```bash
optaudio ai doctor                          # what this machine can do, and what it would cost
optaudio ai benchmark --seconds 10          # measure YOUR separation speed, do not trust a table
optaudio ai separate track.mp3 --out-dir stems/
optaudio ai enhance track.mp3 -o out.mp3    # separate → place → enhance, one command
optaudio ai render --stems-dir stems/ -o out.mp3 --hrtf model --room-size 0.4
```

Flags: `--model htdemucs_ft`, `--device cpu|cuda|cuda:0|mps`, `--two-stems vocals`,
`--layout layout.json`, `--head-size`, `--sample-rate`, `--keep-stems`, `-p/--preset`,
`-i/--intensity`, `--set k=v`.

## Cost, honestly

`optaudio ai doctor` prints a number for *your* machine before you commit to anything (the
same estimate is in `GET /api/status`, so the web studio shows it too). On this 2-thread
sandbox:

| device | × realtime (`htdemucs`) | 4-minute track |
| --- | --- | --- |
| 4-core CPU | 0.35 | **~686 s (11 min)** |
| 8-core CPU | 0.7 | ~343 s |
| 16-core CPU | 1.3 | ~185 s |
| entry GPU (GTX 1660 / RTX 3050) | 8 | ~30 s |
| mid GPU (RTX 3060 … 4070) | 18 | **~13 s** |
| high GPU (RTX 4090 / A100) | 40 | ~6 s |

Separation is the expensive half. Placing the stems is nearly free: `object_render()` did
6 s × 5 stems in **0.16 s (37.9× realtime)**.

**There is no cloud path and no GPU rental in this codebase.** No remote inference, no
vast.ai/RunPod client, no upload of your audio, no account. If you want a rented GPU, that
is a decision you make deliberately with your own money and your own provider — this tool
will not make it for you, and it will not send your music anywhere. `optaudio ai doctor`
reports what is installed locally and nothing else.

## Placement

`DEFAULT_LAYOUT` — azimuth clockwise, 0° = front, +90° = right:

| stem | azimuth | elevation | gain |
| --- | --- | --- | --- |
| vocals | 0° | +2° | 0.0 dB |
| drums | 0° | −2° | −0.5 dB |
| bass | 0° | −6° | +0.5 dB |
| other | 0° | 0° | 0.0 dB |
| guitar | −38° | 0° | 0.0 dB |
| piano | +38° | +4° | 0.0 dB |
| strings | −25° | +18° | 0.0 dB |
| synth | +25° | +12° | 0.0 dB |
| brass | −55° | +6° | 0.0 dB |
| woodwinds | +55° | +6° | 0.0 dB |

A stereo stem is spread ±14° (`STEREO_SPREAD`) around its own direction so it keeps some
width instead of collapsing to a point. The centre stack (vocals/drums/bass) is deliberately
tight and near the horizon — that is what makes the image read as a stage rather than as a
cloud. Override any of it with `--layout`:

```json
{"vocals": [0, 2, 0.0], "guitar": [-45, 0, -1.0], "synth": [30, 15, 0.5]}
```

Bass stays near the centre on purpose; a bass source off to the side is the fastest way to
make a mix feel broken on a phone speaker.

## API

```python
from optaudio.ai import (doctor, describe_environment, estimate, is_available, benchmark,
                         separate, object_render, separate_and_enhance,
                         DEFAULT_LAYOUT, STEREO_SPREAD, SPEED_HINTS, StemJob)

describe_environment()          # cpus, ram, device, torch/demucs presence, estimate
separate(src, out_dir, model="htdemucs", device="cpu", ...) -> StemJob
object_render(stems: dict[str, np.ndarray], sr, ...)        # place + HRTF + room
separate_and_enhance(src, dst, profile=None, ...)           # the whole thing
doctor(as_json=False) -> str                                # printable report
```

`StemJob` carries `stems`, `sample_rate`, `seconds_audio`, `seconds_taken`,
`realtime_factor` and `out_dir`, so a benchmark is a measurement of your machine rather than
a guess. The HTTP surface is `GET /api/ai/doctor` and `POST /api/ai/benchmark` (a polled
job, like every other long operation).

## Caveats worth knowing before you press the button

- Separation is **lossy in a way EQ is not**: stems sum back to approximately, not exactly,
  the original. Compare against the source with `optaudio preview` before you keep a result.
- Artefacts concentrate on reverb tails, cymbals and anything heavily processed.
- `htdemucs_ft` is better and roughly four times slower than `htdemucs`.
- A 4-minute track on CPU is minutes, not seconds. `optaudio ai benchmark` on a 10 s slice
  first.
- Demucs weights are downloaded by Demucs itself on first use — that is the only network
  traffic anywhere in this project, it is opt-in, and it is the model's own licence you are
  accepting, not ours.
