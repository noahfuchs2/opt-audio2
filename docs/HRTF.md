# The HRTF: a parametric head model, calibrated against KEMAR

OptAudio renders 3D audio at file level: two channels, an impulse response per virtual
source, playable on any device. That means the HRTF has to be **built in** — there is no
player to hand it to, and no licence we can ship. So instead of bundling someone's
measurement set, `optaudio/dsp/hrtf.py` synthesises one from physics, and
`scripts/validate_hrtf.py` checks it against a real dummy head.

```
ModelHRTF(sr=48000, head_radius=DEFAULT_HEAD_RADIUS,  # 0.0935 m
          pinna=1.0, torso=1.0, taps=512, diffuse_eq=True, eq_limit_db=10.0)
    .hrir(azimuth_deg, elevation_deg, taps=256) -> (2, taps)   # [left ear, right ear]
    .itd(azimuth_deg, elevation_deg)            -> seconds     # > 0 => source on the RIGHT
    .diffuse_field(freqs)                       -> dB-ish gain # the colouration every direction shares
```

Azimuth is **clockwise**: +90° is to your right. Elevation +60° is above the horizon.

## What the model is made of

| Cue | Model | Note |
| --- | --- | --- |
| ITD | Woodworth rigid-sphere | head radius 0.0935 m, chosen so max ITD lands at 0.70–0.73 ms like KEMAR |
| ILD | rigid-sphere shadowing, frequency dependent | weaker than KEMAR's beyond ±60° (see below) |
| Pinna / elevation | direction-dependent spectral shaping | gives front/back and height |
| Torso | one direction-dependent reflection at ~2.2 ms | 0.24 amplitude, scaled by elevation |
| Colouration | diffuse-field EQ | removes what every direction shares |

## Calibration against MIT KEMAR

`scripts/validate_hrtf.py <KEMAR.sofa>` compares 710 directions, 512 taps, 44.1 kHz.
We ship no measurement data — KEMAR's licence is not ours to redistribute — so run the
script yourself if you have the file.

```
                       ITD (ms)              ILD (dB, + = right ear louder)
  az      KEMAR    model      KEMAR    model
  +30     +0.249   +0.279     +10.72    +5.61
  +60     +0.522   +0.522     +15.74   +12.87
  +90     +0.726   +0.701     +17.21   +13.94
 +135     +0.385   +0.407     +10.25    +7.93
 +180     +0.000   -0.000      +0.00   -2.10

mean |ITD error| 0.014 ms      mean |ILD error| 3.03 dB
```

ITD is essentially exact (14 µs mean error — under one sample at 48 kHz). ILD is the weak
axis: the rigid sphere shadows less than a real head and pinna at extreme angles, so at
±90° we produce 13.9 dB where KEMAR measures 17.2 dB. That is a known, accepted shortfall;
it makes the image slightly less "outside the head" at hard left/right, and it is the first
thing to improve if you want to.

**Front/back and height.** KEMAR's own elevation centroid is flat (7.6–10.7 kHz across
elevations) and its front-vs-back difference at 6 kHz is only −0.33 dB, so a KEMAR
comparison *cannot* validate height cues. Our model does produce them:

```
  6 kHz energy relative to 1 kHz:   front  +2.76 dB   back  −1.01 dB   difference −3.77 dB
  spectral centroid vs elevation:   −30° 11751 Hz  →  +60° 12627 Hz
```

The sign is what matters and it is correct (a source behind you is duller at 6 kHz).

## Diffuse-field EQ — and the bug it used to have

Every direction shares the same head colouration (the concha resonance). Dividing it out is
the standard "diffuse-field equalised" HRTF used for headphone rendering. Ours averages
`direction_magnitude()` over elevations {−30, 0, +30, +60} (cosine weighted) and 24
azimuths, 1/3-octave smooths it, clips it to ±10 dB around the median, and caches the
result.

Because it is one *common* curve, it must not change the cues. It didn't — until a test
proved otherwise: the curve was being divided into the **direct path only**, while the
torso reflection was added afterwards. That re-weights the reflection relative to the direct
sound and bends the interaural level curve by up to 1.85 dB, which is exactly the
localisation cue. The EQ is now applied to the complete transfer function, direct path and
reflection together, and `tests/test_dsp.py` asserts the per-bin ILD curve moves by less
than 0.05 dB and the arrival time of each ear by at most one sample.

## Keeping 3D from wrecking mono

Binaural rendering is a phase game, and phase games cancel when the two channels are summed.
Two mechanisms keep that in check.

**1. `flatten_matrix` — one scalar curve for the whole matrix.**
The blended 2×2 image matrix (main, ambience, rear, height, room) gets its mid/side response
averaged into a single 1/3-octave curve, divided by its median, clipped to ±9 dB, and then
the *entire matrix* is scaled by it. One scalar per frequency for all four entries means the
ILD, the ITD and the mid/side balance are preserved exactly — only the overall colouration
is removed. It is applied to the blended matrix, not to the wet path, and skipped for
`crossfeed` and `wide` (which are already flat by construction).

`mono_weight` — the temptation to add the mono-sum response to that objective — is a **dead
end, measured**. Sweeping it 0 → 1 monotonically worsened *both* axes:

| mono_weight | per-ear max deviation | mono-sum max deviation |
| --- | --- | --- |
| 0.0 | 2.43 dB | 4.88 dB |
| 1.0 | 3.68 dB | 7.57 dB |

A mono-sum dip is a phase cancellation; a 1/3-octave scalar curve cannot represent it, so
trying to fix it in the magnitude domain just smears the per-ear response. It stays at `0.0`.

**2. `scale_itd` / `ENVELOPE_ITD_SCALE = 0.35` — attack the comb in the time domain.**
The envelopment sources (ambience, rear, height) carry a reduced ITD: 0.708 ms → 0.250 ms,
length preserved, ILD bit-preserved. Sweeping the scale:

| ENVELOPE_ITD_SCALE | mono max deviation |
| --- | --- |
| 1.00 | 4.81 dB |
| **0.35** | **3.94 dB** |
| 0.00 | 5.09 dB |

0.35 is the measured optimum, not a guess. Fully removing the ITD is worse than scaling it,
because correlated envelopes then pile up in the centre.

Resulting neutrality of the shipping presets (1/3-octave, 32 Hz–16 kHz, per-ear max /
mono-sum max deviation in dB), on a narrow and on a wide input:

| preset | narrow input | wide input |
| --- | --- | --- |
| `sony_xm9` | +2.90 / +4.31 | +1.81 / +2.45 |
| `bass_head` | +1.99 / +3.53 | +0.94 / +1.60 |
| `stage3d` | **+4.69 / +8.23** | +4.53 / +3.68 |
| `rescue` | +1.69 / +3.24 | — |
| `balanced` | +1.94 / +3.93 | — |
| `club` | +1.73 / +2.55 | — |
| `transparent` | 0.00 / 0.00 | 0.00 / 0.00 |

`stage3d` exceeds the 6 dB mono threshold on a narrow input, and the pipeline says so in
`warnings` rather than hiding it. `mono_compatibility_db()` computes the number and it is
reported per render as `spatial.mono_deviation_db`.

Mode-level neutrality: `wide` is +0.06 / +0.00 dB on a narrow input and +1.37 / +0.42 on a
wide one; `crossfeed` +2.62 / +2.90; `binaural` and `hybrid` +2.9…+3.9 / +3.9…+7.4. Note
that **crossfeed is not mono-safe** — its interaural delay combs in mono just like binaural
does, which is measured and reported, not denied.

## Narrow mixes get something to widen

Most YouTube rips are technically stereo with almost no side energy (side/mid < 0.01), which
leaves every image matrix with nothing to act on: "3D" becomes a no-op. `widen_narrow()`
synthesises the missing side signal from the mid using two different all-pass chains (the
classic stereo-synthesiser trick) and adds it anti-symmetrically:

- L+R stays *exactly* the original mid — mono playback is untouched (error 2.2e-16),
- the layer is high-passed at 150 Hz with a steep zero-phase slope, so the bass image stays
  centred (it keeps ~40 dB less bass tilt than the programme itself),
- it fades in over 50 ms, because two all-pass chains starting from a zero state differ
  *most* exactly where they should be silent,
- it is not engaged on material that is already wide (side/mid 0.61 is left alone).

Measured: side/mid 0.0059 → 0.0259, correlation 0.988 → 0.953, dual mono 0.0000 → 0.0225.

## Measured HRTFs (SOFA)

`pip install -e ".[sofa]"` and pass a path or an id:

```bash
optaudio hrtfs                       # lists the model plus any .sofa files it can find
optaudio enhance t.mp3 --set spatial.hrtf=/path/to/MIT_KEMAR_normal_pinna.sofa
```

`SofaHRTF` reads AES69 SimpleFreeFieldHRIR, maps azimuth counter-clockwise→clockwise
(`az_sofa = (-az_app) % 360`), applies the same diffuse-field EQ, and `nearest(az, el)`
returns an **index** — use `hrir(az, el, taps=…)` for the impulse response.

## Exactness

The whole stage is folded into one 2×2 MIMO convolution (`mimo_convolve`, overlap-save):
relative error versus `scipy.signal.fftconvolve` is 3.35e-07, an STFT-WOLA implementation was
8.8e-3…3.7e-2 (rejected), `mode="off"` is bit-exact (0.00e+00), and RMS level neutrality is
+0.00 dB in every mode. `H[i, j]` means input *j* → output *i*. 0.05–0.29 s for 20 s of
audio.
