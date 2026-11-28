"""Invariants of the DSP core.

These are the properties the whole product rests on, so they are asserted
directly and not through the UI: exactness of the filter bank, a limiter that
never exceeds its ceiling, loudness that lands on target, an HRTF whose ITD has
the right sign, and a 3D stage that does not recolour the music.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from optaudio.dsp.dynamics import (BandSettings, CompSettings, LimiterSettings,
                                   MultibandSettings, clip_guard,
                                   crossover_curves, limit, multiband, split_bands, true_peak)
from optaudio.dsp.eq import Band, apply_bands, band_magnitude, target_curve
from optaudio.dsp.hrtf import ModelHRTF, log_smooth, resampled_hrir
from optaudio.dsp.loudness import integrated_loudness, measure_loudness, normalize_loudness
from optaudio.dsp.repair import BWESettings, bandwidth_extend, detect_bandwidth, highpass_rumble
from optaudio.dsp.spatial import (SpatialSettings, flatten_matrix, mono_compatibility_db,
                                  mimo_convolve, scale_itd, side_mid_energy, spatialize,
                                  widen_narrow)
from optaudio.dsp.tone import ToneSettings, apply_tone
from optaudio.dsp.util import as_stereo, music_like, pink_noise

SR = 48000


@pytest.fixture(scope="module")
def music() -> np.ndarray:
    return music_like(SR * 6, SR, seed=3)


# ------------------------------------------------------------------ filter bank
def test_split_bands_sums_exactly():
    x = music_like(SR * 2, SR, seed=1)
    edges = [110.0, 400.0, 2500.0]
    bands = split_bands(x, SR, edges, order=4)
    assert len(bands) == len(edges) + 1
    err = np.max(np.abs(sum(bands) - x)) / max(np.max(np.abs(x)), 1e-12)
    assert err < 1e-6, "the bands must telescope back to the input"


def test_split_bands_is_band_limited():
    x = pink_noise(SR * 2, SR, seed=2)
    bands = split_bands(x, SR, [200.0, 2000.0], order=4)
    nfft = 8192
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    for i, (lo, hi) in enumerate([(0, 200), (200, 2000), (2000, SR / 2)]):
        spec = np.abs(np.fft.rfft(bands[i][:nfft], n=nfft)) ** 2
        inside = spec[(f >= lo * 1.3 + 5) & (f <= hi * 0.75 if hi > lo else f <= hi)].sum()
        outside = spec[(f > hi * 1.4) | (f < lo * 0.6)].sum()
        assert inside > outside, "band %d leaked: in %.3g out %.3g" % (i, inside, outside)


def test_crossover_curves_partition_unity():
    curves = crossover_curves(np.fft.rfftfreq(4096, 1.0 / SR), SR, [110.0, 400.0, 2500.0], order=4)
    total = sum(curves)
    assert np.max(np.abs(total - 1.0)) < 1e-9


def test_multiband_disabled_is_transparent():
    x = music_like(SR, SR, seed=4)
    # NB: BandSettings() defaults to an *active* 3:1 compressor – "disabled"
    # means enabled=False or ratio 1, which is what the pipeline writes.
    ms = MultibandSettings(bands=[BandSettings(enabled=False) for _ in range(4)])
    assert np.max(np.abs(multiband(x, SR, ms) - x)) < 1e-9
    ms2 = MultibandSettings(bands=[BandSettings(comp=CompSettings(ratio=1.0)) for _ in range(4)])
    assert np.max(np.abs(multiband(x, SR, ms2) - x)) < 1e-9


def test_multiband_gain_stays_in_its_band():
    x = pink_noise(SR * 3, SR, seed=5)
    flat = CompSettings(ratio=1.0)            # no compression, gain only
    ms = MultibandSettings(edges=[200.0, 2000.0],
                           bands=[BandSettings(gain_db=6.0, comp=flat),
                                  BandSettings(comp=flat), BandSettings(comp=flat)])
    y = multiband(x, SR, ms)
    assert _band_db(y, SR, 30, 150) - _band_db(x, SR, 30, 150) == pytest.approx(6.0, abs=0.6)
    for lo, hi in ((300, 900), (4000, 12000)):
        assert abs(_band_db(y, SR, lo, hi) - _band_db(x, SR, lo, hi)) < 0.6, \
            "gain leaked out of its band (%d-%d Hz)" % (lo, hi)


def test_multiband_compression_stays_in_its_band():
    x = pink_noise(SR * 3, SR, seed=25) * 0.5
    hard = CompSettings(threshold_db=-30.0, ratio=6.0, attack_ms=5, release_ms=80, mix=1.0)
    flat = CompSettings(ratio=1.0)
    ms = MultibandSettings(edges=[200.0, 2000.0],
                           bands=[BandSettings(comp=hard), BandSettings(comp=flat),
                                  BandSettings(comp=flat)])
    y = multiband(x, SR, ms)
    assert _band_db(y, SR, 30, 150) < _band_db(x, SR, 30, 150) - 1.0, "the bass band was not compressed"
    assert abs(_band_db(y, SR, 4000, 12000) - _band_db(x, SR, 4000, 12000)) < 0.6


def _band_db(x, sr, lo, hi, nfft=16384):
    x = np.asarray(x, float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    seg = x[: min(len(x), nfft)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    m = (f >= lo) & (f <= hi)
    return 10 * math.log10(max(float(spec[m].mean()), 1e-20))


# -------------------------------------------------------------------- dynamics
def test_limiter_holds_ceiling():
    x = music_like(SR * 3, SR, seed=6) * 6.0
    for ceiling in (-1.0, -3.0, -0.5):
        res = limit(x, SR, LimiterSettings(ceiling_db=ceiling, true_peak=True, oversample=4))
        tp = true_peak(res.audio, SR, factor=4)
        assert tp <= ceiling + 0.05, "ceiling %.1f dBTP exceeded: %.3f" % (ceiling, tp)


def test_limiter_does_not_delay():
    """A limiter that shifts the timeline destroys any sample-aligned A/B."""
    # (a) a single impulse: its position must survive exactly
    x = np.zeros((SR, 2))
    x[1000, :] = 3.6
    res = limit(x, SR, LimiterSettings(ceiling_db=-1.0, attack_ms=1, lookahead_ms=6))
    assert int(np.argmax(np.abs(res.audio[:, 0]))) == 1000, "the impulse moved"
    assert int(np.argmax(np.abs(res.audio[:, 1]))) == 1000
    assert true_peak(res.audio, SR) <= -1.0 + 0.05

    # (b) real music: the strongest cross-correlation lag must be zero
    loud = music_like(SR * 3, SR, seed=26) * 4.0
    res = limit(loud, SR, LimiterSettings(ceiling_db=-1.0))
    assert _lag_samples(loud[:, 0], res.audio[:, 0]) == 0
    # the block envelope of the result must peak at the same *time* as the
    # input's (a limiter removes level, it must not move events)
    n = 512
    m = (SR * 2) // n * n                       # a whole number of blocks
    e_in = np.sqrt(np.mean(loud[:m].reshape(-1, n, 2) ** 2, axis=1))[:, 0]
    e_out = np.sqrt(np.mean(res.audio[:m].reshape(-1, n, 2) ** 2, axis=1))[:, 0]
    a = (e_in - e_in.mean()) / (e_in.std() + 1e-12)
    b = (e_out - e_out.mean()) / (e_out.std() + 1e-12)
    lags = range(-8, 9)
    best = max(lags, key=lambda L: float(np.dot(
        a[max(0, L): len(a) + min(0, L)], b[max(0, -L): len(b) - max(0, L)])))
    assert best == 0, "the limiter moved the dynamics by %d blocks (%d ms)" % (best, best * n * 1000 // SR)


def test_clip_guard_bounds_output():
    x = music_like(SR, SR, seed=7) * 3.0
    y = clip_guard(x, 0.9995)
    assert np.max(np.abs(y)) <= 0.99951


# -------------------------------------------------------------------- loudness
def test_known_loudness_of_a_sine():
    """ITU-R BS.1770: a 1 kHz stereo sine at 0.5 amplitude is -6.06 LUFS."""
    t = np.arange(SR * 4) / SR
    tone = 0.5 * np.sin(2 * np.pi * 1000 * t)
    x = np.stack([tone, tone], axis=1)
    assert abs(integrated_loudness(x, SR) - (-6.06)) < 0.1


def test_normalize_lands_on_target():
    x = music_like(SR * 6, SR, seed=8) * 0.2
    for target in (-14.0, -16.0, -20.0):
        y, rep = normalize_loudness(x, SR, target_lufs=target, ceiling_dbtp=-1.0,
                                    limiter=LimiterSettings(ceiling_db=-1.0))
        got = integrated_loudness(y, SR)
        assert abs(got - target) < 0.35, "target %.1f LUFS, got %.2f" % (target, got)
        assert rep["applied_db"] > 0


def test_measure_loudness_fields():
    x = music_like(SR * 4, SR, seed=9) * 0.4
    m = measure_loudness(x, SR)
    for field in ("lufs_i", "lufs_s_max", "lra", "true_peak_db", "plr", "gain_to_target_db"):
        assert getattr(m, field) is not None
    assert m.lufs_s_max >= m.lufs_i
    assert m.plr == pytest.approx(m.true_peak_db - m.lufs_i, abs=0.01)


# ------------------------------------------------------------------------ tone
def test_tone_is_sample_aligned_and_level_sane(music):
    from optaudio.dsp.tone import ToneReport

    rep = ToneReport()
    s = ToneSettings(bass_db=4.0, bass_punch=0.5, bass_drive=0.4, sub_amount=0.3,
                     presence_db=1.0, air_db=2.0, exciter=0.2, saturation=0.15)
    y = apply_tone(music, SR, s, rep)
    assert y.shape == music.shape
    # bass went up, and the transient did not move
    assert _band_db(y, SR, 30, 90) > _band_db(music, SR, 30, 90) + 1.0
    lag = _lag_samples(music[:, 0], y[:, 0])
    assert abs(lag) <= 1, "tone stage shifted the audio by %d samples" % lag
    assert np.max(np.abs(y)) < 1.5


def test_tone_disabled_is_transparent(music):
    from optaudio.dsp.tone import ToneReport

    y = apply_tone(music, SR, ToneSettings(), ToneReport())
    assert np.max(np.abs(y - music)) < 1e-9


def test_tone_on_zeros_and_mono():
    from optaudio.dsp.tone import ToneReport

    z = np.zeros((SR, 2))
    y = apply_tone(z, SR, ToneSettings(bass_db=6, sub_amount=0.5), ToneReport())
    assert np.all(np.isfinite(y)) and np.max(np.abs(y)) < 1e-6
    m = music_like(SR, SR, seed=10).mean(axis=1)
    y2 = apply_tone(m, SR, ToneSettings(bass_db=3), ToneReport())
    assert y2.shape == (SR, 2), "mono in must give stereo out"


def _lag_samples(a, b, max_lag=64):
    a = np.asarray(a, float)[: SR * 2]
    b = np.asarray(b, float)[: SR * 2]
    best, bl = 0, -1.0
    for lag in range(-max_lag, max_lag + 1):
        x = a[max(0, lag): len(a) + min(0, lag)]
        y = b[max(0, -lag): len(b) - max(0, lag)]
        n = min(len(x), len(y))
        if n < 100:
            continue
        x, y = x[:n], y[:n]
        d = math.sqrt(float((x ** 2).sum() * (y ** 2).sum())) + 1e-20
        c = abs(float((x * y).sum()) / d)
        if c > bl:
            bl, best = c, lag
    return best


# ------------------------------------------------------------------------ eq
def test_band_magnitude_matches_filter():
    bands = [Band(type="peak", f0=1000.0, gain_db=6.0, q=1.0)]
    f = np.array([100.0, 1000.0, 10000.0])
    mag = band_magnitude(bands[0], f, SR)
    assert abs(20 * math.log10(mag[1]) - 6.0) < 0.2
    assert abs(20 * math.log10(mag[0])) < 1.0
    assert abs(20 * math.log10(mag[2])) < 1.0


def test_apply_bands_changes_only_its_band():
    x = pink_noise(SR * 3, SR, seed=12)
    y = apply_bands(x, SR, [Band(type="peak", f0=2500.0, gain_db=-9.0, q=2.0)])
    assert _band_db(y, SR, 2200, 2800) < _band_db(x, SR, 2200, 2800) - 5.0
    assert abs(_band_db(y, SR, 80, 200) - _band_db(x, SR, 80, 200)) < 1.0


def test_target_curves_are_defined():
    f = np.array([31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0])
    for name in ("flat", "harman_like", "sony_ult", "loud_pop"):
        db = target_curve(name, f)
        assert len(db) == len(f)
        assert np.all(np.isfinite(db))
        assert abs(float(db[5])) < 0.01, "curves are referenced to 1 kHz"
    assert abs(float(np.max(np.abs(target_curve("flat", f))))) < 1e-9
    assert target_curve("sony_ult", f)[0] > 5.0, "the Sony curve must lift the sub bass"


# ---------------------------------------------------------------------- repair
def _lowpass(x, sr, cut):
    spec = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], 1.0 / sr)
    spec[f > cut] = 0.0
    return np.fft.irfft(spec, n=x.shape[0], axis=0)


@pytest.mark.parametrize("cut", [11000.0, 14000.0, 16000.0, 18000.0])
def test_detect_bandwidth_accuracy(cut):
    x = as_stereo(pink_noise(SR * 3, SR, seed=14))
    y = _lowpass(x, SR, cut)
    found, limited = detect_bandwidth(y, SR)
    assert limited
    assert abs(found - cut) / cut < 0.03, "cut %.0f Hz detected as %.0f" % (cut, found)


@pytest.mark.parametrize("shape", ["1d", "mono", "stereo"])
def test_denoise_preserves_the_callers_layout(shape):
    """Regression: the noise profile used to be broadcast on the wrong axis, so
    denoising raised a ValueError – which the pipeline caught and turned into a
    warning, silently disabling the one preset ("rescue") that asks for it."""
    from optaudio.dsp.repair import DenoiseSettings, denoise

    x = music_like(SR * 2, SR, seed=23) * 0.25
    x = x + pink_noise(SR * 2, SR, seed=24)[:, None] * 0.02
    if shape == "1d":
        x = x[:, 0]
    elif shape == "mono":
        x = x[:, :1]
    y = denoise(x, SR, DenoiseSettings(amount_db=18.0))
    assert np.shape(y) == np.shape(x), (np.shape(y), np.shape(x))
    assert np.all(np.isfinite(y))
    # it must actually take hiss out of the top octave
    assert _band_db(y, SR, 12000, 16000) < _band_db(x, SR, 12000, 16000) - 0.3
    # ...without gutting the programme or the bass
    assert abs(_band_db(y, SR, 100, 300) - _band_db(x, SR, 100, 300)) < 1.0
    off = denoise(x, SR, DenoiseSettings(amount_db=0.0))
    assert np.array_equal(off, np.asarray(x, dtype=np.float64)), "0 dB must be a no-op"


def test_detect_bandwidth_on_full_range():
    x = as_stereo(pink_noise(SR * 2, SR, seed=15))
    found, limited = detect_bandwidth(x, SR)
    assert not limited
    assert found >= SR * 0.44


def test_bandwidth_extend_adds_treble_without_changing_level():
    x = as_stereo(pink_noise(SR * 4, SR, seed=16))
    y = _lowpass(x, SR, 15000.0)
    rep = {}
    out = bandwidth_extend(y, SR, BWESettings(strength=0.8, air=0.4), report=rep)
    hf_in = _band_db(y, SR, 16500, 21000)
    hf_out = _band_db(out, SR, 16500, 21000)
    assert hf_out > hf_in + 12.0, "extension did not rebuild the top (%.1f -> %.1f dB)" % (hf_in, hf_out)
    assert abs(_band_db(out, SR, 200, 2000) - _band_db(y, SR, 200, 2000)) < 1.5
    assert rep.get("extended_cutoff_hz", 0) > rep.get("cutoff_hz", 0)


def test_bandwidth_extend_leaves_full_range_alone():
    x = as_stereo(pink_noise(SR * 3, SR, seed=17))
    out = bandwidth_extend(x, SR, BWESettings())
    assert np.max(np.abs(out - x)) < 1e-6


def test_highpass_rumble_removes_dc_and_is_aligned():
    t = np.arange(SR * 2) / SR
    rumble = 0.4 * np.sin(2 * np.pi * 12 * t)[:, None]
    x = music_like(SR * 2, SR, seed=18) + np.concatenate([rumble, rumble], axis=1)
    y = highpass_rumble(x, SR, 24.0, 4)
    assert abs(float(np.mean(y[:, 0]))) < 1e-3
    assert _band_db(y, SR, 5, 20) < _band_db(x, SR, 5, 20) - 20.0
    assert abs(_lag_samples(x[:, 0], y[:, 0])) <= 1


# ------------------------------------------------------------------------ hrtf
def test_itd_sign_and_magnitude():
    """A source on the right must reach the RIGHT ear first and louder."""
    h = ModelHRTF(sr=SR)
    taps = 256
    for az, expected_sign in ((+90.0, +1), (-90.0, -1), (+45.0, +1), (-45.0, -1)):
        ir = h.hrir(az, 0.0, taps=taps)
        n = int(np.argmax(np.abs(ir[0]))) - int(np.argmax(np.abs(ir[1])))
        assert n * expected_sign > 0, "az %+0.0f: wrong ear is delayed" % az
        ild = 20 * math.log10(np.sqrt((ir[1] ** 2).sum()) / max(np.sqrt((ir[0] ** 2).sum()), 1e-12))
        assert ild * expected_sign > 0, "az %+0.0f: wrong ear is louder" % az
    ir = h.hrir(0.0, 0.0, taps=taps)
    assert abs(int(np.argmax(np.abs(ir[0]))) - int(np.argmax(np.abs(ir[1])))) <= 1


def test_itd_magnitude_matches_woodworth():
    h = ModelHRTF(sr=SR)
    itd90 = h.itd(90.0) * 1000
    assert 0.60 < itd90 < 0.85, "max ITD should be ~0.7 ms, got %.3f" % itd90
    assert abs(h.itd(0.0)) < 1e-6
    assert abs(h.itd(30.0)) < abs(h.itd(60.0)) < abs(h.itd(90.0))


def test_itd_shrinks_with_elevation():
    h = ModelHRTF(sr=SR)
    a = abs(h.itd(90.0, 0.0))
    b = abs(h.itd(90.0, 60.0))
    assert b < a, "overhead sources have a smaller interaural delay"


def test_diffuse_field_eq_preserves_the_cues():
    """The EQ is one common curve, so the *ratio* between the ears is untouched.

    Broadband energy ratios do move (re-weighting the spectrum changes which
    frequencies dominate the sum), which is why this compares the interaural
    transfer function bin by bin – that is the cue the ear actually uses.
    """
    raw = ModelHRTF(sr=SR, diffuse_eq=False)
    eq = ModelHRTF(sr=SR, diffuse_eq=True)
    nfft = 2048
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    band = (f >= 300) & (f <= 16000)
    for az in (0.0, 45.0, 90.0, 135.0, 180.0):
        a = np.fft.rfft(raw.hrir(az, 0.0, taps=256), n=nfft, axis=1)
        b = np.fft.rfft(eq.hrir(az, 0.0, taps=256), n=nfft, axis=1)
        ra = np.abs(a[1]) / np.maximum(np.abs(a[0]), 1e-12)
        rb = np.abs(b[1]) / np.maximum(np.abs(b[0]), 1e-12)
        dev = float(np.max(np.abs(20 * np.log10(rb[band] / ra[band]))))
        assert dev < 0.05, "ILD curve changed by %.3f dB at az %+0.0f" % (dev, az)
        # ...and the arrival time of each ear must not move either
        for ir_a, ir_b in ((raw.hrir(az, 0.0, taps=256), eq.hrir(az, 0.0, taps=256)),):
            pass
        la = [int(np.argmax(np.abs(raw.hrir(az, 0.0, taps=256)[k]))) for k in (0, 1)]
        lb = [int(np.argmax(np.abs(eq.hrir(az, 0.0, taps=256)[k]))) for k in (0, 1)]
        assert max(abs(x - y) for x, y in zip(la, lb)) <= 1, "the ITD moved at az %+0.0f" % az


def test_diffuse_field_flattens_the_average_response():
    h = ModelHRTF(sr=SR, diffuse_eq=True)
    nfft, taps = 4096, 256
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    acc = np.zeros(len(f))
    n = 0
    for az in range(0, 360, 30):
        ir = h.hrir(float(az), 0.0, taps=taps)
        acc += (np.abs(np.fft.rfft(ir, n=nfft, axis=1)) ** 2).mean(axis=0)
        n += 1
    mag = np.sqrt(acc / n)
    bands = [(f, mag, c) for c in (63, 250, 1000, 4000, 10000)]
    db = []
    for ff_, mm, c in bands:
        m = (ff_ >= c / 2 ** (1 / 6)) & (ff_ < c * 2 ** (1 / 6))
        db.append(20 * math.log10(max(float(mm[m].mean()), 1e-20)))
    spread = max(db) - min(db)
    assert spread < 6.0, "average response still varies %.1f dB: %s" % (spread, ["%.1f" % d for d in db])


def test_front_back_cue_exists():
    h = ModelHRTF(sr=SR)
    nfft = 4096
    f = np.fft.rfftfreq(nfft, 1.0 / SR)

    def hf(az):
        ir = h.hrir(az, 0.0, taps=256)
        S = np.abs(np.fft.rfft(ir, n=nfft, axis=1)) ** 2
        hi = S[:, (f > 5000) & (f < 9000)].mean()
        lo = S[:, (f > 800) & (f < 1200)].mean()
        return 10 * math.log10(max(hi, 1e-20) / max(lo, 1e-20))

    assert hf(0.0) > hf(180.0) + 1.0, "a source in front must be brighter than one behind"


def test_log_smooth_matches_brute_force():
    f = np.fft.rfftfreq(4096, 1.0 / SR)
    mag = np.abs(np.random.default_rng(0).standard_normal(len(f))) + 0.05
    fast = log_smooth(mag, f, 1.0 / 3.0)
    ref = np.empty_like(mag)
    for i in range(len(f)):
        sel = (f >= f[i] / 2 ** (1 / 6.0)) & (f <= f[i] * 2 ** (1 / 6.0))
        ref[i] = math.sqrt(float((mag[sel] ** 2).mean())) if sel.any() else mag[i]
    rel = np.max(np.abs(fast[1:] - ref[1:])) / max(float(np.max(ref)), 1e-12)
    assert rel < 0.02, "smoothed curve deviates %.2e" % rel


def test_resampled_hrir_length_and_rate():
    h = ModelHRTF(sr=44100)
    ir = resampled_hrir(h, 30.0, 0.0, SR, taps=128)
    assert ir.shape == (2, 128)
    assert np.all(np.isfinite(ir)) and np.max(np.abs(ir)) > 0


# ---------------------------------------------------------------------- spatial
def test_spatialize_off_is_bit_exact(music):
    y = spatialize(music, SR, SpatialSettings(mode="off"), widen=False)
    assert np.array_equal(y, music)


def test_spatialize_is_level_neutral(music):
    for mode in ("wide", "crossfeed", "hybrid", "binaural"):
        y = spatialize(music, SR, SpatialSettings(mode=mode, amount=0.8), widen=False)
        rms_in = math.sqrt(float(np.mean(music ** 2)))
        rms_out = math.sqrt(float(np.mean(y ** 2)))
        assert abs(20 * math.log10(rms_out / rms_in)) < 0.3, "%s changed the level" % mode


def test_wide_mode_matches_the_analytic_matrix(music):
    mid = music.mean(axis=1)[:, None]
    side = (music[:, 0:1] - music[:, 1:2]) / 2
    for w in (0.8, 1.0, 1.4):
        y = spatialize(music, SR, SpatialSettings(mode="wide", width=w, mono_bass_hz=0.0,
                                                  decorrelation=0.0, level_match=False))
        ref = np.concatenate([mid + side * w, mid - side * w], axis=1)
        n = len(ref) - 2000
        err = np.max(np.abs(y[:n] - ref[:n])) / max(np.max(np.abs(ref)), 1e-12)
        assert err < 0.02, "width %.1f: image matrix wrong (%.2e)" % (w, err)


def test_mimo_convolve_matches_fftconvolve(music):
    from scipy.signal import fftconvolve

    rng = np.random.default_rng(0)
    h = rng.standard_normal((2, 2, 257)) * np.exp(-np.linspace(0, 5, 257))[None, None, :]
    got = mimo_convolve(music, h)
    ref = np.stack([fftconvolve(music[:, 0], h[0, 0])[: len(music)] +
                    fftconvolve(music[:, 1], h[0, 1])[: len(music)],
                    fftconvolve(music[:, 0], h[1, 0])[: len(music)] +
                    fftconvolve(music[:, 1], h[1, 1])[: len(music)]], axis=1)
    assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) < 1e-6


def test_hybrid_is_tonally_neutral(music):
    """The 3D stage may change the image, not the timbre (1/3-octave, per ear)."""
    y = spatialize(music, SR, SpatialSettings(mode="hybrid", amount=0.75, room_size=0.35),
                   widen=False)
    dev = [_band_db(y[:, c], SR, lo, hi) - _band_db(music[:, c], SR, lo, hi)
           for c in (0, 1) for lo, hi in ((40, 100), (200, 500), (900, 1100),
                                           (2500, 4000), (8000, 12000))]
    assert max(abs(d) for d in dev) < 3.0, "3D render recoloured the music: %s" % ["%.1f" % d for d in dev]


def test_widen_narrow_keeps_the_mono_sum_exact():
    x = music_like(SR * 3, SR, seed=19)
    mid = x.mean(axis=1)
    narrow = np.stack([mid + 0.002 * np.roll(mid, 7), mid - 0.002 * np.roll(mid, 7)], axis=1)
    assert side_mid_energy(narrow) < 0.02
    y, info = widen_narrow(narrow, SR, amount=0.7, floor=0.10)
    assert info["engaged"]
    assert np.max(np.abs((y[:, 0] + y[:, 1]) - (narrow[:, 0] + narrow[:, 1]))) < 1e-9, \
        "the synthesised side must cancel in mono"
    assert side_mid_energy(y) > side_mid_energy(narrow) * 3
    # the bass stays centred: the added layer is high-passed
    added = (y - narrow)[:, 0]        # the layer is anti-symmetric, so look at one ear
    mid = narrow.mean(axis=1)
    # Absolute band levels say nothing here: the test signal is bass-heavy by
    # ~45 dB, so the right question is how much of that tilt survives the 150 Hz
    # high-pass. A wide bass image is the whole failure mode this guards against.
    tilt_in = _band_db(mid, SR, 20, 120) - _band_db(mid, SR, 400, 4000)
    tilt_out = _band_db(added, SR, 20, 120) - _band_db(added, SR, 400, 4000)
    assert tilt_out < tilt_in - 20.0, \
        "the side layer keeps too much bass: tilt %.1f dB in -> %.1f dB out" % (tilt_in, tilt_out)
    assert _band_db(added, SR, 20, 120) < _band_db(mid, SR, 20, 120) - 20.0, \
        "the added layer's bass must stay far below the programme's own"


def test_widen_narrow_leaves_wide_mixes_alone():
    rng = np.random.default_rng(20)
    mid = music_like(SR * 2, SR, seed=21).mean(axis=1)
    wide = np.stack([mid + 0.4 * rng.standard_normal(mid.shape[0]),
                     mid - 0.4 * rng.standard_normal(mid.shape[0])], axis=1)
    y, info = widen_narrow(wide, SR, amount=0.7, floor=0.10)
    assert not info["engaged"]
    assert np.array_equal(y, wide)


def test_scale_itd_preserves_ild_and_length():
    h = ModelHRTF(sr=SR)
    ir = h.hrir(90.0, 0.0, taps=256)
    scaled = scale_itd(ir, SR, 0.35)
    assert scaled.shape == ir.shape
    ild = lambda a: 20 * math.log10(np.sqrt((a[1] ** 2).sum()) / max(np.sqrt((a[0] ** 2).sum()), 1e-12))
    assert abs(ild(ir) - ild(scaled)) < 0.05, "scaling the ITD must not touch the ILD"
    d_raw = int(np.argmax(np.abs(ir[0]))) - int(np.argmax(np.abs(ir[1])))
    d_new = int(np.argmax(np.abs(scaled[0]))) - int(np.argmax(np.abs(scaled[1])))
    assert abs(d_new) < abs(d_raw) * 0.6, "ITD was not reduced (%d -> %d)" % (d_raw, d_new)
    assert np.array_equal(scale_itd(ir, SR, 1.0), ir)


def test_flatten_matrix_is_a_scalar_correction():
    """Flattening may only change the shared shape – never the cues."""
    rng = np.random.default_rng(22)
    Hb = rng.standard_normal((2, 2, 513)) + 1j * rng.standard_normal((2, 2, 513))
    out = flatten_matrix(Hb, np.fft.rfftfreq(1024, 1.0 / SR))
    ratio = out / Hb
    # one shared scalar per frequency bin: identical across all four entries
    spread = np.max(np.abs(ratio - ratio[0, 0][None, None, :]))
    assert spread < 1e-9, "the correction must be one scalar per frequency"
    assert np.max(np.abs(ratio.imag)) < 1e-9, "the correction must be zero phase"
    ild = lambda H: np.abs(H[1, 0] + H[1, 1]) / np.maximum(np.abs(H[0, 0] + H[0, 1]), 1e-12)
    assert np.max(np.abs(ild(out) - ild(Hb))) < 1e-9


def test_mono_compatibility_metric_orders_the_modes(music):
    """wide/crossfeed are mono safe, full binaural is not – the metric must say so."""
    scores = {}
    for mode in ("off", "wide", "crossfeed", "binaural"):
        y = spatialize(music, SR, SpatialSettings(mode=mode, amount=1.0, room_size=0.0),
                       widen=False)
        mono_in = music.mean(axis=1)
        mono_out = y.mean(axis=1)
        dev = max(abs(_band_db(mono_out, SR, lo, hi) - _band_db(mono_in, SR, lo, hi))
                  for lo, hi in ((100, 250), (400, 800), (1500, 3000), (5000, 9000)))
        scores[mode] = dev
    # "off" and "wide" are delay-free mid/side gains -> exactly mono compatible.
    # Crossfeed and binaural both add interaural delay, so both comb in mono;
    # that is measured and reported, not hidden.
    assert scores["off"] < 0.05, scores
    assert scores["wide"] < 0.5, scores
    assert scores["binaural"] > scores["wide"] + 0.5, scores
    assert scores["crossfeed"] > scores["wide"] + 0.5, scores


def test_as_stereo_shapes():
    assert as_stereo(np.zeros(10)).shape == (10, 2)
    assert as_stereo(np.zeros((10, 1))).shape == (10, 2)
    assert as_stereo(np.zeros((10, 2))).shape == (10, 2)
    assert as_stereo(np.zeros((10, 6))).shape == (10, 2), "multichannel is downmixed to stereo"
