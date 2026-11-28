# Loudness, true peaks, and why lossy codecs need headroom

Two numbers decide whether a render is "correct": integrated loudness (how loud it is) and
true peak (whether it clips). Both are measured to ITU-R BS.1770, and both are enforced on
the **decoded output file**, not on the float array in memory — because that is the only
thing your player ever sees.

## Loudness

```
measure_loudness(x, sr) -> .lufs_i .lufs_s_max .lra .true_peak_db .plr .gain_to_target_db
normalize_loudness(x, sr, target_lufs, ceiling_dbtp, dynamic, limiter, ...) -> (audio, report)
```

`tests/test_dsp.py` pins the reference value everyone gets wrong: a stereo 1 kHz sine at
0.5 amplitude is **−6.06 LUFS**, not −6.71. Normalisation lands within 0.35 dB of −14/−16/−20
LUFS targets. The limiter holds −0.5/−1.0/−3.0 dBTP within 0.05 dB, adds **zero** delay (an
impulse at sample 1000 leaves at sample 1000, zero cross-correlation lag), and its envelope
is pre-rolled so the first block is not under-attenuated.

Default target is −14 LUFS (streaming-service parity) with a −1.0 dBTP ceiling. `intensity`
never moves either of them: they are a contract, not a taste.

## The problem: encoders overshoot the ceiling

Take music hard-limited to −1.0 dBTP, encode it, decode it, measure again. With the limiter
actually working (19.53 dB of attenuation):

| codec | bitrate | decoded true-peak overshoot |
| --- | --- | --- |
| wav / flac | — | **+0.00 dB** |
| ogg (vorbis) | 320k | +0.33 dB |
| mp3 (LAME) | V0 | +0.30 dB |
| mp3 (LAME) | 128k | +0.21 dB |
| mp3 (LAME) | 320k | **+0.80 dB** |
| opus | 128k | +0.86 dB |
| opus | 320k | **+1.01 dB** |
| m4a (AAC) | 320k | **+2.48 dB → decoded at +1.494 dBTP, i.e. clipping** |

AAC is by far the worst offender. Note the trap: when the limiter is *idle* (quiet source),
every codec overshoots by ≤ +0.31 dB and the problem is invisible. It only appears on
material that was actually limited — which is exactly the material you are rendering.

## The fix: a measured margin per codec

`presets.CODEC_TP_MARGIN_DB` holds the overshoot we measured, rounded up:

```python
CODEC_TP_MARGIN_DB = {"wav": 0.0, "flac": 0.0, "ogg": 0.5, "mp3": 1.0, "opus": 1.2,
                      "m4a": 2.6, "aac": 2.6}
codec_tp_margin_db(codec, headroom=True)      # 0.0 when headroom=False
OutputProfile.codec_headroom = True           # the default
```

The limiter then aims at `ceiling_dbtp − margin`, so the decoded file lands under the
ceiling you asked for. Lossless formats lose nothing at all. The trade is honest and
visible: an AAC render is ~2.6 dB quieter than it could be, and it does not clip. Each
render reports both numbers in the loudness stage:

```json
{"codec_margin_db": 1.0, "ceiling_dbtp_effective": -2.0,
 "note": "+5.5 dB to -14.0 LUFS, ceiling -1.0 dBTP (mp3 headroom 1.0 dB)"}
```

Verified after the fix, on a 4-minute 128 kbps rip with `sony_xm9` (decoded and re-measured):

| codec | true peak | loudness | clipped samples |
| --- | --- | --- | --- |
| mp3 | −1.77 dBTP | −14.27 LUFS | 0 |
| m4a | −2.47 dBTP | −14.75 LUFS | 0 |
| opus | −1.84 dBTP | −14.33 LUFS | 0 |
| flac | −0.99 dBTP | −14.08 LUFS | 0 |

## The container decides the codec

ffmpeg picks the container from the output extension and the codec from `-c:a`; when they
disagree the encode dies with something like
`Could not find tag for codec mp3 in stream #0 … [out#0/ipod]`. So `pipeline.EXTENSION_CODEC`
maps extensions to codecs and **the destination extension wins** over `output.codec`:

```
.mp3 → mp3   .m4a/.mp4/.aac → m4a   .opus → opus   .ogg/.oga → ogg   .flac → flac   .wav → wav
```

The CLI tells you when it overrides you:

```
note: output.codec=mp3 ignored – the destination extension .flac decides the container
```

## Warnings the pipeline will raise

`pipeline._warnings()` checks stage-level findings first (so they still fire on a fast
render where the "after" analysis is skipped), then the measured result:

- 3D mono deviation above 6.0 dB, or an HRTF that failed to load
- true peak above −0.5 dBTP, any clipped samples
- stereo correlation below −0.1 (out of phase)
- loudness moved by more than 8 LU
- a band-limited source that gained no bandwidth (the repair did not work)
- tonal balance that moved *away* from the target curve

A clean render returns `warnings: []`, and the tests assert that.
