"""End-to-end render tests: real files, real ffmpeg, real measurements.

These are the tests that catch a broken contract between the stages – a limiter
ceiling that a codec then walks all over, metadata that vanishes on the way out,
a mono file that comes back silent in one ear. They render short synthetic clips
(no network, no licensed media) and assert on what comes out of the decoder.
"""

import json
import math
import os

import numpy as np
import pytest
import soundfile as sf

from optaudio import pipeline, presets
from optaudio.dsp.repair import highpass_rumble
from optaudio.dsp.util import third_octave_frequencies
from optaudio.media.ffmpeg import FFMpeg
from optaudio.pipeline import RenderOptions, analyze_file, render, render_preview, save_report

SR = 44100
ALL_PRESETS = ["sony_xm9", "bass_head", "stage3d", "rescue", "balanced", "club", "transparent"]


@pytest.fixture(scope="module")
def mod_dir(tmp_path_factory) -> str:
    return str(tmp_path_factory.mktemp("renders"))


def _dst(mod_dir, src, name, ext):
    return os.path.join(mod_dir, "%s_%s.%s" % (os.path.splitext(os.path.basename(src))[0], name, ext))


def _stage(result, key):
    for s in result.stages:
        if s.key == key:
            return s.info
    raise AssertionError("stage %r not in %r" % (key, [s.key for s in result.stages]))


def _has_stage(result, key) -> bool:
    return any(s.key == key for s in result.stages)


def _thirds_db(x, sr, nfft=1 << 16):
    """1/3-octave band levels, keyed by centre frequency."""
    x = np.asarray(x, float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    seg = x[: min(len(x), nfft)] * np.hanning(min(len(x), nfft))
    spec = np.abs(np.fft.rfft(seg, n=nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    out = {}
    for fc in third_octave_frequencies():
        fc = float(fc)
        m = (f >= fc / 2 ** (1 / 6.0)) & (f < fc * 2 ** (1 / 6.0))
        if m.sum() >= 2:
            out[round(fc)] = 10 * math.log10(max(float(spec[m].mean()), 1e-30))
    return out


# --------------------------------------------------------------------- no-ops
def test_transparent_leaves_clean_audio_alone(clean_wav, mod_dir):
    """The reference preset must not 'improve' audio that is already fine.

    ``transparent`` disables tone/EQ/3D/glue and normalises to the *source's* own
    level, so a clean, quiet, full-band WAV should come back essentially
    unchanged – that is what makes it a trustworthy A/B reference.
    """
    dst = _dst(mod_dir, clean_wav, "transparent", "wav")
    res = render(clean_wav, dst, RenderOptions(preset="transparent"))
    assert res.ok, res.error
    assert os.path.exists(dst)

    a, sra = sf.read(clean_wav, always_2d=True)
    b, srb = sf.read(dst, always_2d=True)
    assert sra == srb == SR
    assert b.shape == a.shape, "length or channel count changed"

    # Exactly two things are allowed to happen: the 20 Hz rumble filter (the
    # synthetic test signal really does carry subsonic energy) and one gain to
    # the source's own measured level. So the audible spectrum must differ by a
    # single constant – any tilt or dip means something else touched the audio.
    ta, tb = _thirds_db(a, SR), _thirds_db(b, SR)
    bands = sorted(fc for fc in ta if fc in tb and fc >= 100)
    devs = [ta[fc] - tb[fc] for fc in bands]
    assert len(devs) >= 20
    spread = max(devs) - min(devs)
    assert spread < 0.02, "transparent coloured the spectrum by %.3f dB peak to peak" % spread
    applied = _stage(res, "loudness")["applied_db"]
    assert abs(-float(np.mean(devs)) - applied) < 0.02, (np.mean(devs), applied)

    # The rumble filter is allowed to do exactly what it says on the tin: take
    # the subsonics out, and never add anything anywhere below the audible band.
    low = sorted(fc for fc in ta if fc in tb and fc < 100)
    for fc in low:
        assert ta[fc] - tb[fc] > -0.05, "transparent boosted %0.0f Hz" % fc
    assert ta[min(low)] - tb[min(low)] > 1.0, "the 20 Hz rumble filter did nothing"

    assert abs(res.after["lufs_i"] - res.before["lufs_i"]) < 0.15
    assert abs(res.after["true_peak_db"] - res.before["true_peak_db"]) < 0.15
    assert _stage(res, "eq").get("skipped")
    assert _stage(res, "spatial").get("skipped")
    assert _stage(res, "tone").get("skipped")
    assert _stage(res, "dynamics").get("skipped")
    assert res.warnings == [], res.warnings


def test_intensity_zero_disables_only_the_creative_stages():
    full = presets.build("sony_xm9", intensity=1.0).sanitize().to_dict()
    none = presets.build("sony_xm9", intensity=0.0).sanitize().to_dict()
    # Damage repair is not an opinion: intensity must not scale it back.
    assert full["repair"] == none["repair"], "repair must not depend on intensity"
    assert full["output"] == none["output"]
    # ...and neither may the loudness *contract*, only the dynamic shaping taste
    for key in ("target_lufs", "ceiling_dbtp", "mode", "limiter", "max_gain_db"):
        assert full["loudness"][key] == none["loudness"][key], key
    # the creative stages are scaled back, and 0 is a real no-op
    assert none["spatial"] != full["spatial"]
    assert none["eq"]["strength"] < full["eq"]["strength"]
    # the creative stages are scaled back, and a 0 intensity is a real no-op
    assert none["spatial"]["amount"] == pytest.approx(0.0, abs=1e-9)
    assert none["spatial"]["mode"] == "off", "0 intensity must switch the image stage off"
    assert none["eq"]["strength"] < full["eq"]["strength"]
    assert none["dynamics"]["glue"] == pytest.approx(0.0, abs=1e-9)


def test_output_filename_and_extension_map():
    o = presets.OutputProfile(codec="mp3", suffix="opt")
    assert presets.output_filename("track.flac", o) == "track.opt.mp3"
    assert presets.output_extension(o) == ".mp3"
    for ext, codec in pipeline.EXTENSION_CODEC.items():
        assert ext.startswith(".") and codec in presets.CODECS, (ext, codec)


@pytest.mark.parametrize("codec", ["mp3", "m4a", "opus", "ogg", "flac", "wav"])
def test_codec_true_peak_margins(codec):
    """Measured overshoot per codec is baked into the limiter ceiling.

    AAC is by far the worst offender (measured +2.48 dB on hard-limited music),
    and the margin only matters when the limiter is actually working.
    """
    m = presets.codec_tp_margin_db(codec)
    assert m >= 0.0
    assert presets.codec_tp_margin_db(codec, headroom=False) == 0.0
    if codec in ("wav", "flac"):
        assert m == 0.0, "lossless codecs must not lose loudness"
    else:
        assert m >= 0.4, codec
    assert m <= 3.0, "an over-cautious margin just makes the file quiet"


# ---------------------------------------------------------------- real renders
@pytest.fixture(scope="module")
def rip_render(ripped_mp3, mod_dir):
    """One full ``sony_xm9`` render of a clipped, band-limited MP3 rip."""
    dst = _dst(mod_dir, ripped_mp3, "sony", "mp3")
    res = render(ripped_mp3, dst, RenderOptions(preset="sony_xm9"))
    assert res.ok, res.error
    return res, dst


def test_rip_is_repaired_and_normalised(rip_render):
    res, dst = rip_render
    b, a = res.before, res.after
    assert a["bandwidth_hz"] > b["bandwidth_hz"] + 2000, (b["bandwidth_hz"], a["bandwidth_hz"])
    assert a["bandwidth_hz"] > SR * 0.44
    assert abs(a["lufs_i"] - (-14.0)) < 0.8, a["lufs_i"]
    # the decoded file must hold the ceiling even after the codec had its way
    assert a["true_peak_db"] <= -1.0, a["true_peak_db"]
    assert a["clipping"]["clipped_samples"] == 0, a["clipping"]
    assert b["clipping"]["clipped_samples"] > 0, "the fixture must actually be clipped"
    assert a["target_deviation_db"] < b["target_deviation_db"], "EQ moved away from the target"
    assert res.warnings == [], res.warnings
    assert os.path.getsize(dst) > 0


def test_loudness_stage_reports_the_codec_margin(rip_render):
    res, _ = rip_render
    info = _stage(res, "loudness")
    assert info["codec_margin_db"] == pytest.approx(presets.codec_tp_margin_db("mp3"))
    ceiling = res.profile["loudness"]["ceiling_dbtp"]
    assert info["ceiling_dbtp_effective"] == pytest.approx(ceiling - info["codec_margin_db"])
    assert info["ceiling_dbtp_effective"] < ceiling


def test_result_serialises_and_reports_are_writable(rip_render, mod_dir):
    res, _ = rip_render
    heavy = res.to_dict()
    light = res.to_dict(heavy=False)
    for key in ("ok", "stages", "warnings", "before", "after", "delta", "profile", "summary"):
        assert key in heavy, key
    assert "before" not in light and "after" not in light
    assert json.loads(json.dumps(heavy))["ok"] is True          # fully JSON round-trippable
    stage_keys = [s["key"] for s in heavy["stages"]]
    ordered = [k for k, _t, _w in pipeline.STAGES if k != "decode"]
    assert [k for k in stage_keys if k in ordered] == \
        [k for k in ordered if k in stage_keys], "stages ran out of order: %r" % (stage_keys,)
    assert stage_keys[-1] == "verify"
    assert heavy["duration_s"] > 0 and heavy["source_duration_s"] >= heavy["duration_s"]

    path = save_report(res, os.path.join(mod_dir, "report.json"))
    with open(path, encoding="utf-8") as fh:
        assert json.load(fh)["dst"] == res.dst


def test_progress_is_monotonic_and_covers_every_stage(clean_wav, mod_dir):
    seen = []
    res = render(clean_wav, _dst(mod_dir, clean_wav, "prog", "flac"),
                 RenderOptions(preset="balanced"),
                 progress=lambda frac, key, msg: seen.append((float(frac), key, msg)))
    assert res.ok, res.error
    fracs = [f for f, _k, _m in seen]
    assert fracs[0] >= 0.0 and fracs[-1] == 1.0
    assert all(y >= x - 1e-9 for x, y in zip(fracs, fracs[1:])), "progress went backwards"
    ordered = [k for _t, k, _w in pipeline.STAGES]
    walked = [k for _f, k, _m in seen if k != "done"]
    assert [k for k in walked if k in ordered] == sorted(
        (k for k in walked if k in ordered), key=ordered.index)


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_every_preset_renders_a_short_window(preset, clean_wav, mod_dir):
    """Smoke test for all seven presets: they must finish, stay sane, stay legal."""
    res = render(clean_wav, _dst(mod_dir, clean_wav, preset, "flac"),
                 RenderOptions(preset=preset, duration=3.0))
    assert res.ok, "%s: %s" % (preset, res.error)
    assert res.seconds > 0 and res.duration_s == pytest.approx(3.0, abs=0.35)
    a = res.after
    assert np.isfinite(a["lufs_i"]) and a["lufs_i"] < 0.0
    assert a["true_peak_db"] <= -0.5, (preset, a["true_peak_db"])
    assert a["clipping"]["clipped_samples"] == 0, preset
    for s in res.stages:
        assert "error" not in s.info, "%s: stage %s failed: %s" % (preset, s.key, s.info["error"])


# ------------------------------------------------------------------- mono/3D
def test_mono_source_is_upmixed_then_can_be_left_alone(mono_wav, mod_dir):
    up = render(mono_wav, _dst(mod_dir, mono_wav, "upmix", "wav"),
                RenderOptions(preset="balanced", duration=3.0))
    assert up.ok, up.error
    assert up.source_channels == 1
    x, sr = sf.read(up.dst, always_2d=True)
    assert x.shape[1] == 2, "a mono source must come back as stereo"
    assert _has_stage(up, "upmix")
    # ...and the two ears are not identical, i.e. something was actually done
    assert float(np.max(np.abs(x[:, 0] - x[:, 1]))) > 1e-4

    plain = render(mono_wav, _dst(mod_dir, mono_wav, "noupmix", "wav"),
                   RenderOptions(preset="balanced", duration=3.0, mono_upmix=False))
    assert plain.ok, plain.error
    assert not _has_stage(plain, "upmix")
    assert _stage(plain, "spatial").get("skipped") is True, "3D must not fake stereo from mono"
    y, _ = sf.read(plain.dst, always_2d=True)
    assert y.shape[1] == 1, "--no-upmix must leave a mono file mono"
    assert plain.after["channels"] == 1, "the report must not claim a mono file is stereo"


def test_narrow_mix_gets_side_energy_synthesised(narrow_wav, mod_dir):
    """A 'stereo' rip with no side content must not be a no-op for the 3D stage."""
    res = render(narrow_wav, _dst(mod_dir, narrow_wav, "wide", "wav"),
                 RenderOptions(preset="sony_xm9", duration=4.0))
    assert res.ok, res.error
    info = _stage(res, "spatial")
    assert info["decorrelated"] is True, info
    assert info["side_mid_after"] > info["side_mid_before"]
    assert res.after["stereo"]["width_percent"] > res.before["stereo"]["width_percent"]
    assert res.after["stereo"]["side_mid_db"] > res.before["stereo"]["side_mid_db"]


def test_heavy_3d_warns_about_mono_compatibility(narrow_wav, mod_dir):
    res = render(narrow_wav, _dst(mod_dir, narrow_wav, "stage3d", "wav"),
                 RenderOptions(preset="stage3d", duration=4.0))
    assert res.ok, res.error
    dev = _stage(res, "spatial")["mono_deviation_db"]
    if dev > 6.0:
        assert any("mono" in w.lower() for w in res.warnings), res.warnings


def test_a_failed_stage_does_not_kill_the_render(clean_wav, mod_dir, monkeypatch):
    """One broken stage must degrade gracefully: warn, and carry on."""
    def boom(x, sr, prof, info):
        raise RuntimeError("synthetic stage failure")

    monkeypatch.setattr(pipeline, "_tone", boom)
    res = render(clean_wav, _dst(mod_dir, clean_wav, "broken", "wav"),
                 RenderOptions(preset="sony_xm9", duration=3.0))
    assert res.ok, res.error
    info = _stage(res, "tone")
    assert "error" in info and "synthetic stage failure" in info["error"]
    assert any("tone" in w.lower() or "bass" in w.lower() for w in res.warnings), res.warnings
    assert os.path.exists(res.dst)


# ------------------------------------------------------------------- metadata
def test_tags_and_cover_art_survive(tagged_mp3, mod_dir):
    ff = FFMpeg()
    before = ff.probe(tagged_mp3)
    assert before.tags.get("title") == "Neon Skyline"
    assert before.has_cover

    dst = _dst(mod_dir, tagged_mp3, "meta", "mp3")
    res = render(tagged_mp3, dst, RenderOptions(preset="balanced", duration=4.0))
    assert res.ok, res.error
    after = ff.probe(dst)
    assert after.ok, after.error
    assert after.codec_name == "mp3"
    for tag in ("title", "artist", "album"):
        assert after.tags.get(tag) == before.tags.get(tag), tag
    assert after.has_cover, "the cover art was dropped"

    bare = _dst(mod_dir, tagged_mp3, "nometa", "mp3")
    res2 = render(tagged_mp3, bare, RenderOptions(preset="balanced", duration=4.0,
                                                  overrides={"output": {"keep_metadata": False}}))
    assert res2.ok, res2.error
    stripped = FFMpeg().probe(bare)
    assert not stripped.has_cover, "--no-metadata must strip the cover"


def test_the_destination_extension_beats_the_profile_codec(clean_wav, mod_dir):
    """ffmpeg picks the container from the extension, so the extension must win."""
    dst = _dst(mod_dir, clean_wav, "flac_not_mp3", "flac")
    res = render(clean_wav, dst, RenderOptions(preset="transparent", duration=3.0))
    assert res.ok, res.error
    assert res.dst.endswith(".flac")
    probe = FFMpeg().probe(dst)
    assert "flac" in (probe.format_name or "") or probe.codec_name == "flac", (
        probe.format_name, probe.codec_name)


# ------------------------------------------------------------------- A/B pair
def test_preview_pair_is_aligned_and_level_matched(ripped_mp3, mod_dir):
    out = os.path.join(mod_dir, "preview")
    info = render_preview(ripped_mp3, out, presets.get("sony_xm9"), start=1.0, seconds=3.0)
    assert info["ok"] is not False, info
    orig, enh = info["original"], info["enhanced"]
    assert os.path.exists(orig) and os.path.exists(enh)
    assert orig != enh

    a, sra = sf.read(orig, always_2d=True)
    b, srb = sf.read(enh, always_2d=True)
    assert sra == srb
    assert a.shape == b.shape, "the A/B pair must be sample-aligned for an honest comparison"
    assert a.shape[0] >= SR * 2

    assert info["before"] and info["after"]
    la, lb = info["before"]["lufs_i"], info["after"]["lufs_i"]
    assert abs(la - lb) < 0.8, "the pair is not level matched (%.2f vs %.2f LUFS)" % (la, lb)
    lm = info["level_match"]
    assert lm is not None and "level_match_error" not in lm, lm
    # the match is done by attenuating the louder side, never by boosting into
    # the clip guard – a pair that is 2 dB apart is not a blind test at all
    assert lm["trim_db"] <= 0.0, lm
    assert lm["matched_to"] in ("original", "enhanced"), lm
    # the pair is what the blind ABX test plays, so it must be usable as-is
    assert info["seconds_taken"] > 0


def test_analyze_file_measures_without_touching(ripped_mp3):
    m = analyze_file(ripped_mp3, quick=True)
    assert m["ok"] is True
    assert m["duration_s"] == pytest.approx(6.0, abs=0.4)
    assert m["sample_rate"] == SR
    assert m["channels"] == 2
    assert m["probe"]["codec"] == "mp3"
    assert m["bandwidth_hz"] < SR * 0.45, "a 16 kHz-limited rip must look band limited"
    assert len(m["thirds_db"]) == len(m["thirds_hz"]) == 31
    assert len(m["spectrum_db"]) == len(m["spectrum_hz"]) == 120     # quick mode
    full = analyze_file(ripped_mp3, quick=False)
    assert len(full["spectrum_db"]) == 192


def test_analyze_file_reports_unreadable_input(mod_dir):
    missing = os.path.join(mod_dir, "does-not-exist.mp3")
    m = analyze_file(missing)
    assert m["ok"] is False and m["error"]


def test_render_reports_failure_for_a_missing_source(mod_dir):
    res = render(os.path.join(mod_dir, "nope.mp3"), os.path.join(mod_dir, "x.wav"))
    assert res.ok is False
    assert res.error
    assert res.seconds >= 0.0
