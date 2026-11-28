# OptAudio Studio

**Make compressed, quiet, narrow music sound like it was mastered for good headphones.**

OptAudio takes the file you actually have — a 128 kbps YouTube rip, an old MP3 with the
treble missing, a mono download, a track that is 6 dB quieter than everything else in the
queue — and renders a version that is repaired, tonally balanced, three-dimensional and
loudness-normalised, without ever touching the original.

Then it proves the result to you: a **sample-aligned, level-matched A/B player** and a
**blind ABX test**, so you can hear whether the enhancement is real or just louder.

No cloud, no account, no upload. Everything runs locally; the only optional network use is
`pip install`.

---

## What it does

| Problem in the source | What OptAudio does |
| --- | --- |
| Codec bandwidth ceiling (16 kHz on a 128k MP3) | Detects the cutoff to within ~3 %, then synthesises the missing treble by harmonic transposition — not by adding hiss |
| Clipped / inter-sample peaks from a hot upload | Reconstructs clipped peaks as sine arcs, then true-peak limits with codec-aware headroom |
| Mains hum, rumble, DC, tape hiss | 50/60 Hz notch with harmonics, 20 Hz rumble filter, soft spectral gate |
| Quiet, or inconsistent with the rest of your library | ITU-R BS.1770 integrated loudness to a target (default −14 LUFS) |
| Flat, "inside your head" stereo — or a mono file | HRTF-based 3D image with room ambience; synthesises a decorrelated side layer when the mix has none |
| Dull or harsh tonal balance | Auto-EQ to a house target curve plus a 7-band multiband stage |
| Mono file pretending to be stereo | Real mono → decorrelated stereo upmix, or leave it mono if you ask |

The chain, in order:

```
decode → mono upmix (if asked) → repair (declip, de-hum, denoise, rumble, bandwidth extension)
       → bass & tone → tonal balance (auto-EQ + manual bands) → 3D image (HRTF + room)
       → glue compression → loudness (BS.1770 + true-peak limiter, codec-aware ceiling)
       → clip guard → resample → encode → measure the result
```

Every stage is **level-neutral where it should be** and **zero-phase** — nothing shifts the
timeline, which is what makes the A/B comparison honest.

---

## Install

Python 3.9+. ffmpeg is bundled for you by `imageio-ffmpeg`, so there is nothing else to
install on most systems.

```bash
git clone https://github.com/noahfuchs2/opt-audio2 && cd opt-audio2
python3 -m venv .venv && . .venv/bin/activate
pip install -e .              # or: pip install -e ".[dev]" to run the tests
optaudio doctor               # confirm ffmpeg, codecs and HRTFs are all present
```

Optional extras: `pip install -e ".[sofa]"` for measured `.sofa` HRTFs,
`".[ai]"` for neural stem separation (Demucs + torch, ~2 GB, entirely opt-in).

---

## 60 seconds

```bash
# one file, the default preset, result next to it as <name>.opt.mp3
optaudio enhance track.mp3

# a whole folder of rips, into a folder, as FLAC, a little gentler
optaudio enhance ~/Music/rips/*.mp3 -o ~/Music/fixed/ -p sony_xm9 -i 0.7 --codec flac

# measure without changing anything
optaudio analyze track.mp3

# an honest A/B pair: same window, same length, same loudness
optaudio preview track.mp3 --start 30 --seconds 20
```

Or the web studio — a single dark page, no build step, no CDN:

```bash
optaudio serve --port 8787        # then open http://localhost:8787
```

It browses the folders you add, shows the spectrum / LUFS / stereo meters before and after,
streams both sides of the A/B pair with HTTP range requests (so seeking works), runs the
blind ABX test, and renders in the background with a live progress bar.

---

## Presets

| Key | For | Character |
| --- | --- | --- |
| `sony_xm9` *(default)* | headphones that like a lift | Sony "Ultimate" style bass tilt, hybrid 3D, −14 LUFS |
| `bass_head` | bass-first listening | more sub, tighter glue |
| `stage3d` | wide, enveloping | the full HRTF + room treatment (warns if it hurts mono) |
| `rescue` | badly damaged files | declip, de-hum, denoise, bandwidth extension first |
| `balanced` | neutral, safe | modest EQ, modest width |
| `club` | loud and forward | compressed, present, still legal on peaks |
| `transparent` | **the reference** | repairs only, no colour, matches the source's own level |

`-i/--intensity` scales the *taste* stages (tone, EQ, glue, 3D, dynamic loudness shaping)
from 0 to 1.5. It deliberately does **not** scale damage repair, the loudness target or the
peak ceiling: a band-limited rip gets its treble back even at `-i 0.2`.

Any parameter can be overridden:

```bash
optaudio enhance track.mp3 --set spatial.mode=binaural --set loudness.target_lufs=-16 \
                           --set tone.bass_db=3 --set output.codec=opus
```

Overrides that land inside a disabled stage are called out rather than silently ignored,
and naming a target loudness automatically switches the loudness mode to `target`.

`optaudio presets` lists them, `optaudio profile <key>` prints the whole parameter tree as
JSON.

---

## Hearing the difference

`optaudio preview` writes `<name>.original.wav` and `<name>.enhanced.wav`: the same source
window, the same length, the same codec, and **the same integrated loudness**. Matching is
done by attenuating whichever side is louder — never by boosting, because the enhanced side
sits under a true-peak ceiling and a boost would just be undone by the clip guard, leaving
you a pair that is 2 dB apart. A louder B always "wins" a blind test; that would be a lie.

The web player adds a *level match* switch so you can also hear the true level difference
the loudness stage introduced, and an ABX mode that shuffles A/B so you cannot cheat
yourself.

---

## What it will not do

- **No cloud, no GPU rental, no account.** Nothing is uploaded; there is no code path that
  sends your audio anywhere.
- **Neural stem separation is opt-in and off by default.** Enhancing never needs it. See
  [docs/AI.md](docs/AI.md) for what it costs before you install 2 GB of torch.
- **The EQ targets are our own approximations**, not the licensed Harman curve.
- **The built-in HRTF is a parametric model**, calibrated against MIT KEMAR — good enough
  for a convincing image, but it is not *your* ears. Drop in a measured `.sofa` file if you
  have one. See [docs/HRTF.md](docs/HRTF.md).
- **Lossy codecs are not transparent.** We budget real, measured headroom for their
  true-peak overshoot instead of pretending it isn't there. See [docs/LOUDNESS.md](docs/LOUDNESS.md).
- It will not make a 96 kbps voice memo sound like a master. It will make it clean,
  correctly loud and pleasant.

---

## Measured results

A 4-minute 128 kbps MP3 rip, `sony_xm9`, on 2 CPU cores:

| | before | after |
| --- | --- | --- |
| integrated loudness | −16.54 LUFS | −14.27 LUFS |
| true peak | −4.06 dBTP | **−1.77 dBTP** (decoded, after the codec had its way) |
| bandwidth | 16 602 Hz | 22 050 Hz |
| deviation from target curve | 18.12 dB | 11.01 dB |
| stereo width | 7.2 % | 15.2 % |
| clipped samples | 0 | 0 |
| warnings | — | none |

Render time **52 s for 4 minutes of audio** (4.6× realtime); 8.4 s for a 45 s clip through
the CLI (5.3× realtime). The 3D stage on a 4-minute track takes 0.7–1.8 s.

---

## Tests

135 tests, no network, no licensed media — the fixtures are synthesised:

```bash
pip install -e ".[dev]" && pytest -q
```

- `tests/test_dsp.py` — the invariants the sound depends on: the filter bank telescopes to
  <1e-6, the limiter holds its ceiling and adds zero delay, BS.1770 gives −6.06 LUFS for a
  1 kHz sine at 0.5, bandwidth detection is within 3 %, HRTF ITD/ILD signs and magnitudes,
  diffuse-field EQ preserves the interaural cues, a mode of `off` is bit-exact.
- `tests/test_pipeline.py` — real files through real ffmpeg: `transparent` is provably one
  gain plus a rumble filter, all seven presets render legal output, metadata and cover art
  survive, mono stays mono when you ask, a failed stage degrades instead of killing the
  render, codec true-peak margins are applied.
- `tests/test_cli.py` — exit codes, JSON mode, `--set` parsing, dead-override warnings.
- `tests/test_server.py` — the HTTP API the UI lives on, including HTTP Range (206) for
  seeking and the path sandbox (403 on anything outside your library).

`scripts/validate_hrtf.py` checks the parametric HRTF against MIT KEMAR measurements.

---

## Layout

```
optaudio/
  cli.py            command line: enhance, analyze, preview, presets, library, doctor, serve, ai
  pipeline.py       the render chain, stage bookkeeping, warnings, A/B previews
  presets.py        the seven presets, the profile tree, codec true-peak margins
  analysis.py       the measurement set (BS.1770, 1/3-octave, stereo, bandwidth)
  dsp/              util, repair, tone, eq, dynamics, loudness, hrtf, spatial
  media/            ffmpeg wrapper (bundled binary, banner probing) + the library sandbox
  server/           FastAPI app and the single-file studio UI
  ai/               opt-in Demucs stem separation and object-based 3D
docs/               HRTF.md, LOUDNESS.md, PIPELINE.md, AI.md
scripts/            validate_hrtf.py
tests/              135 tests
```

State lives in `~/.optaudio` (`config.json`, `enhanced/`, `reports/`, `tmp/`); set
`OPTAUDIO_HOME` to move it.

MIT licensed.
