"""CLI contract tests: exit codes, stdout/stderr, JSON mode, --set overrides.

The CLI is the interface most people will actually meet (``optaudio enhance *.mp3``),
so its exit codes and machine-readable output are part of the API.
"""

import json
import os

import pytest

from optaudio import __version__, cli
from optaudio.cli import _coerce, build_parser, main, parse_set


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real ~/.optaudio, and never inherit the user's roots."""
    monkeypatch.setenv("OPTAUDIO_HOME", str(tmp_path / "home"))
    yield


def _all(capfd):
    out, err = capfd.readouterr()
    return out + err


# ------------------------------------------------------------------ pure helpers
def test_coerce_types():
    assert _coerce("4.5") == 4.5
    assert _coerce("7") == 7
    assert _coerce("true") is True and _coerce("OFF") is False
    assert _coerce("none") is None
    assert _coerce("binaural") == "binaural"
    assert _coerce(" 320k ") == "320k"


def test_parse_set_builds_a_nested_tree():
    got = parse_set(["tone.bass_db=4.5", "spatial.mode=binaural", "output.codec=flac",
                     "loudness.target_lufs=-16", "repair.denoise_db=9"])
    assert got == {"tone": {"bass_db": 4.5}, "spatial": {"mode": "binaural"},
                   "output": {"codec": "flac"}, "loudness": {"target_lufs": -16},
                   "repair": {"denoise_db": 9}}
    assert parse_set(None) == {}


@pytest.mark.parametrize("bad", ["no_equals_sign", "=4.5", "a.=1", "a..b=2", ".=3"])
def test_parse_set_rejects_junk(bad):
    with pytest.raises(ValueError):
        parse_set([bad])


def test_parse_set_rejects_conflicting_keys():
    with pytest.raises(ValueError):
        parse_set(["tone=4.5", "tone.bass_db=1"])


def test_dead_overrides_are_called_out():
    """An override inside a disabled stage must not fail silently."""
    from optaudio.cli import dead_overrides
    from optaudio.presets import build

    transparent = build("transparent").sanitize()
    notes = dead_overrides(transparent, {"eq": {"strength": 0.9}, "tone": {"bass_db": 6.0},
                                         "spatial": {"width": 1.4}})
    assert len(notes) == 3, notes
    assert any("eq" in n for n in notes) and any("tone" in n for n in notes)
    assert any("spatial" in n for n in notes)
    # ...and nothing to complain about when the stages are live
    assert dead_overrides(build("sony_xm9").sanitize(), {"eq": {"strength": 0.4}}) == []


def test_setting_a_target_lufs_switches_the_loudness_mode():
    from optaudio.presets import build

    p = build("transparent", {"loudness": {"target_lufs": -20.0}}).sanitize()
    assert p.loudness.mode == "target", "an explicit target must win over 'match the source'"
    assert p.loudness.target_lufs == -20.0
    # an explicit mode is still respected
    q = build("sony_xm9", {"loudness": {"target_lufs": -20.0, "mode": "off"}}).sanitize()
    assert q.loudness.mode == "off"


def test_parser_covers_every_documented_command():
    parser = build_parser()
    text = parser.format_help()
    for cmd in ("enhance", "analyze", "preview", "presets", "profile", "hrtfs",
                "doctor", "serve", "library", "ai", "version"):
        assert cmd in text, cmd


# ------------------------------------------------------------------ read-only cmds
def test_version(capfd):
    assert main(["version"]) == 0
    assert __version__ in _all(capfd)
    capfd.readouterr()
    assert main(["--version"]) == 0
    assert __version__ in _all(capfd)


def test_no_command_prints_help(capfd):
    assert main([]) == 0
    assert "usage" in _all(capfd).lower()


def test_presets_table_and_json(capfd):
    assert main(["presets"]) == 0
    text = _all(capfd)
    for key in ("sony_xm9", "bass_head", "stage3d", "rescue", "balanced", "club", "transparent"):
        assert key in text, key
    capfd.readouterr()
    assert main(["presets", "--json"]) == 0
    out, _err = capfd.readouterr()
    data = json.loads(out)
    keys = [p["key"] for p in (data["presets"] if isinstance(data, dict) else data)]
    assert "sony_xm9" in keys and len(keys) == 7


def test_profile_dumps_the_whole_tree(capfd):
    assert main(["profile", "sony_xm9"]) == 0
    out, _err = capfd.readouterr()
    prof = json.loads(out)
    assert prof["key"] == "sony_xm9"
    for section in ("repair", "tone", "eq", "spatial", "dynamics", "loudness", "output"):
        assert section in prof, section
    capfd.readouterr()
    assert main(["profile"]) == 0, "a bare `profile` should fall back to the preset list"


def test_hrtfs_lists_the_model(capfd):
    assert main(["hrtfs"]) == 0
    text = _all(capfd).lower()
    assert "model" in text


def test_doctor_reports_the_environment(capfd):
    assert main(["doctor"]) == 0
    text = _all(capfd).lower()
    assert "ffmpeg" in text
    assert "sofa" in text or "hrtf" in text


def test_analyze_measures_without_rendering(ripped_mp3, capfd):
    assert main(["analyze", ripped_mp3]) == 0
    text = _all(capfd).lower()
    assert "lufs" in text and "dbtp" in text.replace("dBTP".lower(), "dbtp")
    capfd.readouterr()
    assert main(["analyze", ripped_mp3, "--json"]) == 0
    out, _err = capfd.readouterr()
    m = json.loads(out)
    assert m["ok"] is True
    assert m["sample_rate"] == 44100
    assert m["bandwidth_hz"] < 44100 * 0.45
    capfd.readouterr()
    assert main(["analyse", ripped_mp3, "--json"]) == 0, "the British alias must work"


def test_analyze_missing_file_fails_cleanly(tmp_path, capfd):
    rc = main(["analyze", str(tmp_path / "nope.mp3")])
    assert rc != 0
    assert "error" in _all(capfd).lower() or "nope" in _all(capfd).lower()


# ----------------------------------------------------------------------- enhance
def test_enhance_writes_a_file_and_reports(ripped_mp3, out_dir, capfd):
    dst = os.path.join(out_dir, "done.mp3")
    assert main(["enhance", ripped_mp3, "-o", dst, "-q", "--duration", "3"]) == 0
    assert os.path.getsize(dst) > 1000
    capfd.readouterr()
    assert main(["enhance", ripped_mp3, "-o", os.path.join(out_dir, "j.mp3"),
                 "--json", "--light-json", "--duration", "3"]) == 0
    out, _err = capfd.readouterr()
    res = json.loads(out)
    assert res["ok"] is True
    assert res["stages"] and res["warnings"] == []
    assert "before" not in res, "--light-json must drop the heavy spectra"


def test_enhance_honours_preset_intensity_and_set(ripped_mp3, out_dir, capfd):
    dst = os.path.join(out_dir, "set.flac")
    rc = main(["enhance", ripped_mp3, "-o", dst, "-p", "transparent", "-i", "0.5",
               "--set", "loudness.target_lufs=-20", "--set", "output.codec=flac",
               "--json", "--duration", "3"])
    assert rc == 0
    res = json.loads(capfd.readouterr()[0])
    assert res["ok"] is True
    assert res["profile"]["loudness"]["target_lufs"] == -20
    assert abs(res["after"]["lufs_i"] - (-20.0)) < 1.2, res["after"]["lufs_i"]


def test_enhance_report_file_and_no_metadata(tagged_mp3, out_dir, capfd):
    report = os.path.join(out_dir, "r.json")
    dst = os.path.join(out_dir, "tagged.mp3")
    assert main(["enhance", tagged_mp3, "-o", dst, "--report", report,
                 "--no-metadata", "-q", "--duration", "3"]) == 0
    with open(report, encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["ok"] is True and data["dst"] == dst
    from optaudio.media.ffmpeg import FFMpeg

    probe = FFMpeg().probe(dst)
    assert not probe.has_cover, "--no-metadata must strip the cover"


def test_enhance_to_a_folder_uses_the_suffix(ripped_mp3, out_dir, capfd):
    assert main(["enhance", ripped_mp3, "-o", out_dir, "-q", "--duration", "3"]) == 0
    names = os.listdir(out_dir)
    assert names == ["rip.opt.mp3"], names
    # a trailing separator on a folder that does not exist yet works too
    sub = os.path.join(out_dir, "sub", "dir")
    assert main(["enhance", ripped_mp3, "-o", sub + "/", "-q", "--duration", "3"]) == 0
    assert os.listdir(sub) == ["rip.opt.mp3"]


def test_enhance_multiple_files(ripped_mp3, clean_wav, out_dir, capfd):
    rc = main(["enhance", ripped_mp3, clean_wav, "-o", out_dir, "-q",
               "--duration", "2", "--codec", "flac"])
    assert rc == 0
    assert len([n for n in os.listdir(out_dir) if n.endswith(".flac")]) == 2


def test_enhance_missing_source_returns_an_error_code(tmp_path, out_dir, capfd):
    rc = main(["enhance", str(tmp_path / "ghost.mp3"), "-o", out_dir])
    assert rc != 0
    assert _all(capfd).strip()


def test_enhance_rejects_a_bad_set(ripped_mp3, out_dir, capfd):
    rc = main(["enhance", ripped_mp3, "-o", out_dir, "--set", "nonsense"])
    assert rc != 0


# ----------------------------------------------------------------------- preview
def test_preview_makes_an_ab_pair(ripped_mp3, out_dir, capfd):
    rc = main(["preview", ripped_mp3, "--start", "1", "--seconds", "2",
               "--out-dir", os.path.join(out_dir, "ab"), "-q"])
    assert rc == 0
    files = sorted(os.listdir(os.path.join(out_dir, "ab")))
    assert any(f.endswith(".original.wav") for f in files), files
    assert any(f.endswith(".enhanced.wav") for f in files), files
    capfd.readouterr()
    rc = main(["preview", ripped_mp3, "--start", "1", "--seconds", "2",
               "--out-dir", os.path.join(out_dir, "ab2"), "--json"])
    assert rc == 0
    res = json.loads(capfd.readouterr()[0])
    assert res["ok"] is True
    assert res["level_match"] and res["level_match"]["trim_db"] <= 0.0


# ----------------------------------------------------------------------- library
def test_library_add_scan_remove(media_dir, capfd):
    assert main(["library", "add", media_dir]) == 0
    assert media_dir in _all(capfd)
    capfd.readouterr()
    assert main(["library"]) == 0
    assert media_dir in _all(capfd)
    capfd.readouterr()
    assert main(["library", "scan", "--json"]) == 0
    files = json.loads(capfd.readouterr()[0])
    assert len(files) >= 4
    assert all("path" in f for f in files)
    capfd.readouterr()
    assert main(["library", "add-output", media_dir]) == 0
    capfd.readouterr()
    assert main(["library", "remove", media_dir]) == 0
    capfd.readouterr()
    assert main(["library", "--json"]) == 0
    assert json.loads(capfd.readouterr()[0])["roots"] == []


def test_library_add_needs_a_path(capfd):
    assert main(["library", "add"]) == 2
    assert "error" in _all(capfd).lower()


# --------------------------------------------------------------------------- ai
def test_ai_doctor_is_honest_about_a_missing_demucs(capfd):
    assert main(["ai", "doctor"]) == 0
    text = _all(capfd).lower()
    assert "demucs" in text
    capfd.readouterr()
    assert main(["ai", "doctor", "--json"]) == 0
    data = json.loads(capfd.readouterr()[0])
    assert "available" in data or "demucs" in json.dumps(data).lower()


def test_ai_without_an_action_is_an_error(capfd):
    # argparse exits before main() sees it – code 2, the usual "bad usage"
    with pytest.raises(SystemExit) as exc:
        main(["ai"])
    assert exc.value.code == 2
    assert "required" in _all(capfd).lower()
