# The render pipeline

`optaudio/pipeline.py` is the only place that knows the order things happen in. Everything
else is a pure function of `(audio, sample_rate, settings)`.

```python
STAGES = [("decode", .05), ("repair", .20), ("tone", .34), ("eq", .46), ("spatial", .68),
          ("dynamics", .74), ("loudness", .86), ("encode", .93), ("verify", 1.0)]
```

The numbers are the progress-bar positions the UI and the CLI share.

## Contract

```python
RenderOptions(preset=None, profile=None, overrides=None, intensity=None,
              start=0.0, duration=None, analysis=True, quick_analysis=True,
              verify_output=True, preview_fades=False, mono_upmix=True, threads=1)
RenderResult(ok, error, src, dst, seconds, source_rate, source_channels,
             source_duration_s, duration_s, working_rate, output_rate,
             stages, before, after, delta, warnings, profile, summary)
render(src, dst=None, options=None, progress=None, profile=None) -> RenderResult
render_preview(src, out_dir, profile=None, start=20.0, seconds=20.0, ...) -> dict
analyze_file(path, quick=True) -> dict        # in pipeline.py, NOT analysis.py
save_report(result, path) -> path
```

`RenderOptions.profile` takes a **`Profile` object**; preset *keys* (strings) go in
`preset=`. `duration_s` is what was actually rendered — for a partial window that is not the
source length, and the realtime factor the CLI and UI print is `duration_s / seconds`, so it
has to be the honest number.

**No stage may kill a render.** Each runs inside `run()`, which catches anything, records
`info["error"]`, appends a warning and carries on. `tests/test_pipeline.py` monkeypatches a
stage to raise and asserts the file still comes out.

## Repair

Only what is detected gets touched:

- **Bandwidth detection** — top-down 1/12-octave search on the averaged spectrum; within
  **3 %** of 11/14/16/18 kHz cutoffs in tests, and reports `limited=False` above 0.44·sr so
  a full-band file is never "repaired".
- **Bandwidth extension** — harmonic transposition of the top octave plus a per-track slope
  and a gain clamp, with an absolute cap (21.5 kHz, 21 kHz for lower rates). A fixed tilt
  was the first attempt and it just added hiss. Measured: lifts 16.5–21 kHz by more than
  12 dB while moving 200 Hz–2 kHz by less than 1.5 dB, bit-exact (< 1e-6) on full-range
  input, 4.5 s for 4 minutes (was 16.6 s), correlation 0.99977 with the input.
- **Declipping** — clipped runs are reconstructed as sine arcs from the cut level, the run
  length and the slew at the edges. Returns `(audio, ClipReport)`.
- **De-hum** — 50/60 Hz detected against a neighbourhood ratio, then removed with
  depth-limited peak filters and harmonics. Infinite notches punch holes in the bass.
- **Denoise** — soft spectral gate (`floor`, `oversubtraction`, `sensitivity`), gate smoothed
  over time to keep musical noise away, `amount_db=0` is bit-exact.
  *Regression note:* the noise profile used to be broadcast on the wrong axis
  (`noise[:, None, None]` against a `(frames, bins, ch)` spectrum), so every call raised
  `ValueError`. The pipeline swallowed it into a warning, which meant the `rescue` preset —
  the one preset that asks for denoising — silently never denoised. Fixed, and now tested
  for 1-D, mono and stereo inputs.
- **Rumble / DC** — 20 Hz zero-phase high-pass by default (28 Hz on `rescue`).

## Bass & tone

`apply_tone` does sub synthesis, bass punch, an exciter and saturation. Two details that
cost time to get right:

- `bass_punch` is **constant-RMS**, so adding punch does not add level.
- A pure `tanh` drive only makes odd harmonics and sounds hollow; `_asym_curve(u, drive,
  bias)` adds the even ones.

Zero-phase throughout: band deltas of +3.02 dB at 30–60 Hz and +2.02 dB at 9–16 kHz come
with **lag 0 samples**, and an inactive tone stage is 0.0e+00 different from the input.
3.22 s for 45 s of audio (was 5.86 s).

## Tonal balance (EQ)

Auto-EQ measures 28 1/3-octave bands against a house target and applies the correction with
a strength parameter, then any manual bands go on top.

```
eq._TARGETS: flat | harman_like | sony_ult (+9 dB @ 31.5 Hz, −8 dB @ 20 kHz) | loud_pop
```

`harman_like` is **our own approximation** — the licensed Harman target curve is not
something we can ship. All curves are referenced to 0 dB at 1 kHz, and `bands_db` values are
relative to the broadband mean, so read them as a shape, not as absolute levels.

`measured_spectrum_db(x, sr, centers, nfft=16384)` and `band_magnitude(band, freqs, sr)`
(note the argument order — one `Band`, positional sample rate) are the building blocks.

## Glue (dynamics)

A multiband stage and an optional glue compressor. The crossover had to be rewritten: a
**product-form** crossover cannot telescope — partial sums were off by up to 12 % in the
bass. The difference form (`lps = [zeros, LP(e)…, ones]`, `curves[i] = lps[i+1] − lps[i]`)
sums to the input with error 7.95e-08 and ≤ 0.14 dB of leakage between bands.

`BandSettings` defaults to an **active 3:1 compressor** — pass `CompSettings(ratio=1.0)` or
`enabled=False` when you want a flat band. Compression is confined to its own band, which
the tests check.

## 3D image

See [HRTF.md](HRTF.md) for the model, the mono-compatibility work and the neutrality
numbers. The layout, azimuth clockwise:

| source | azimuth | elevation |
| --- | --- | --- |
| main L / R | ±34° | 0° |
| ambience | ±104° | +10° |
| rear | ±152° | −4° |
| height | — | +62° |
| phantom centre | optional (`center`) | 0° |

Order of operations: if the mix is too narrow, `widen_narrow()` synthesises a side layer →
the image matrix is built and blended → the room IR is added (normalised before `wet_db`) →
`flatten_matrix` de-colourates the **blended** matrix. `mode="off"` is bit-exact,
`amount=0, width=1, mono_bass=0` is bit-exact, and level neutrality is +0.00 dB RMS in every
mode. A mono source with `mono_upmix=False` skips the stage entirely and stays one channel:
3D needs two ears, and a duplicated "stereo" file that still sounds mono is worse than an
honest mono file.

## Loudness

See [LOUDNESS.md](LOUDNESS.md).

## Output

`clip_guard(x, 0.9995)` → optional 6 ms `fade_edges` (previews only) → `resample_to` →
`ff.encode(..., metadata_source=src)`, which copies ID3/Vorbis tags **and cover art**
(`-i src -map 0:a -map 1:v? -c:v copy -map_metadata 1 -disposition:v attached_pic`).
Verified round trip: `codec=mp3 has_cover=True tags={title, artist, album, date}`.

## ffmpeg

All command construction lives in `optaudio/media/ffmpeg.py`.

- The binary comes from `imageio-ffmpeg` (n9.0.2 bundled), which ships **no `ffprobe`**.
  Probing therefore parses `ffmpeg -hide_banner -i path` stderr (`_probe_from_banner`, with
  `_LAYOUTS` and `_NOT_TAGS`), falling back to libsndfile. Codec strings arrive as
  `"mp3 (MP3 (MPEG audio layer 3))"` — split on `" ("`.
- Decode is `-map a:0 -vn -f f32le … pipe:1` with stderr drained on a thread (otherwise a
  chatty file deadlocks the pipe). `channels=None` keeps the file's native channel count,
  so a mono file is not reported as duplicated stereo.
- Encode is from `pipe:0`.

## The library sandbox

`Library` holds the roots the user added plus the OptAudio home and temp dir. Every path
that reaches the filesystem goes through `ensure_allowed()`, which resolves and checks
prefixes; the HTTP layer turns a rejection into **403**. Browsing uses `sf.info()` for the
header (~1 ms per file, no decode) and marks the result `probed=False`; the detail view does
a full ffmpeg probe for tags and cover art. A cached *quick* answer is never served for a
full probe — that bug made a browsed file show its filename instead of its real title for
the rest of the session.

## Performance discipline

Where the time went on a 4-minute render (52.4 s total, from 66.7 s):

| stage | seconds |
| --- | --- |
| repair | 5.77 |
| tone | 19.81 |
| eq | 3.05 |
| spatial | 2.28 |
| glue | 0.52 |
| loudness | 8.79 |
| encode + verify | ~1.2 |

The wins were zero-phase IIR helpers (`_zp_*`) replacing FFT round trips, `hop=nfft//2` in
the EQ, a streaming `power_spectrum_mean`, and vectorising `log_smooth`. Memory is budgeted
explicitly (`util._fit_chunk(budget_bytes=96e6)`); RSS on a 4-minute hybrid render is
~1063 MB.

**Never reintroduce a timeline shift.** Sample-aligned A/B depends on it: the limiter's
envelope is pre-rolled, high-passes are zero phase (`sosfiltfilt` / `_hp_zero_phase`),
`widen_narrow` and `scale_itd` are length preserving, and `align_fir` is applied where a
filter would otherwise delay. Tests assert zero lag, not just "sounds fine".

A note on array shapes, because it has bitten this codebase repeatedly: `expand_to_rate` can
return 1-D or `(n, ch≠2)`, and a blind `env[:, None]` will try to allocate hundreds of
gigabytes. Always check `ndim`. Keep STFT arrays as `(frames, nfft, ch)` and multiply with
`c[:, None]` when `spec.ndim == 3`.
