"""HTTP API tests for the web studio.

Everything the browser UI relies on: browsing the library, measuring a file,
streaming audio with HTTP Range (so seeking works), rendering and A/B previews as
polled background jobs – and, above all, the path sandbox that keeps a request
from reading anything outside the folders the user added.
"""

import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from optaudio import __version__
from optaudio.server.app import create_app

SR = 44100


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTAUDIO_HOME", str(tmp_path / "home"))
    yield


@pytest.fixture()
def client(media_dir, out_dir):
    with TestClient(create_app(roots=[media_dir, out_dir])) as c:
        yield c


def _wait(client, jid, timeout=120.0):
    """Poll a job until it finishes; return the job dict."""
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = client.get("/api/job/%s" % jid)
        assert r.status_code == 200, r.text
        last = r.json()
        if last["state"] in ("done", "error"):
            return last
        assert 0.0 <= last["progress"] <= 1.0
        time.sleep(0.05)
    raise AssertionError("job %s did not finish in %.0f s (last: %s)" % (jid, timeout, last))


def _run(client, method, url, **kw):
    """POST that starts a job, then wait for it and return the result payload."""
    r = getattr(client, method)(url, **kw)
    assert r.status_code == 200, r.text
    jid = r.json()["job"]
    job = _wait(client, jid)
    assert job["state"] == "done", job.get("error") + "\n" + job.get("trace", "")
    return job["result"], job


# ----------------------------------------------------------------------- pages
def test_server_is_a_real_package():
    """Packaging footgun: without ``__init__.py`` setuptools' find_packages skips
    ``optaudio.server`` entirely, and an installed wheel ships no web studio at all
    (the editable install hides it, because the source tree is on the path)."""
    import optaudio.server as srv

    assert srv.__file__ and os.path.basename(srv.__file__) == "__init__.py", srv.__file__
    assert hasattr(srv, "create_app") and hasattr(srv, "app")
    here = os.path.dirname(srv.__file__)
    assert os.path.isfile(os.path.join(here, "static", "index.html"))


def test_index_is_the_studio_ui(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "OptAudio" in r.text
    # the sandboxed preview iframe has no network: nothing may point at a CDN
    for marker in ("http://", "https://"):
        for line in r.text.splitlines():
            if marker in line and ("src=" in line or "href=" in line):
                assert "w3.org" in line or "localhost" in line, "external asset: %s" % line.strip()[:120]


def test_openapi_is_served(client):
    r = client.get("/api/openapi.json")
    assert r.status_code == 200
    paths = r.json()["paths"]
    for p in ("/api/status", "/api/browse", "/api/media", "/api/render", "/api/preview"):
        assert p in paths, p


# ---------------------------------------------------------------------- status
def test_status_describes_the_environment(client, media_dir):
    r = client.get("/api/status")
    assert r.status_code == 200
    s = r.json()
    assert s["version"] == __version__
    assert s["ffmpeg"]["ffmpeg_available"] is True, s["ffmpeg"]
    assert s["ffmpeg"]["ffmpeg_version"] and "mp3" in json.dumps(s["ffmpeg"]["codecs"]).lower()
    assert len(s["presets"]) == 7 and s["default_preset"] == "sony_xm9"
    assert media_dir in s["roots"]
    assert s["hrtfs"] and any(h.get("id") == "model" or h.get("name") == "model" for h in s["hrtfs"])
    # the UI shows these margins next to the ceiling selector
    assert s["codec_headroom_db"]["m4a"] > s["codec_headroom_db"]["wav"] == 0.0
    assert os.path.isdir(s["home"])


def test_presets_and_profile(client):
    r = client.get("/api/presets")
    assert r.status_code == 200
    data = r.json()
    assert data["default"] == "sony_xm9"
    assert {p["key"] for p in data["presets"]} >= {"sony_xm9", "transparent", "stage3d"}
    for p in data["presets"]:
        assert p["tagline"] and p["summary"]

    prof = client.get("/api/profile/stage3d").json()
    assert prof["key"] == "stage3d"
    assert prof["spatial"]["mode"] in ("hybrid", "binaural", "wide", "crossfeed")
    # an unknown key falls back to the default rather than 500-ing
    assert client.get("/api/profile/not-a-preset").status_code == 200


# --------------------------------------------------------------------- library
def test_browse_the_library(client, media_dir, ripped_mp3):
    r = client.get("/api/browse")
    assert r.status_code == 200
    top = r.json()
    assert any(f["path"] == media_dir for f in top["folders"]), top

    r = client.get("/api/browse", params={"path": media_dir})
    assert r.status_code == 200
    listing = r.json()
    names = [f["name"] for f in listing["files"]]
    assert os.path.basename(ripped_mp3) in names, names
    for f in listing["files"]:
        assert f["size_bytes"] > 0 and f["duration"] > 0 and f["codec"]
    assert listing["parent"] is not None


def test_browse_rejects_anything_outside_the_roots(client):
    for path in ("/etc", "/", "/tmp"):
        r = client.get("/api/browse", params={"path": path})
        assert r.status_code == 403, (path, r.status_code)


def test_browse_a_file_is_a_404(client, ripped_mp3):
    assert client.get("/api/browse", params={"path": ripped_mp3}).status_code == 404


def test_roots_can_be_added_and_removed(client, media_dir, tmp_path):
    # a folder that is NOT already inside another root, or removal proves nothing
    sub = str(tmp_path / "extra-music")
    os.makedirs(sub, exist_ok=True)
    assert client.get("/api/browse", params={"path": sub}).status_code == 403
    before = set(client.get("/api/status").json()["roots"])

    r = client.post("/api/roots", json={"path": sub})
    assert r.status_code == 200 and r.json()["ok"] is True
    assert os.path.abspath(sub) in [os.path.abspath(x) for x in r.json()["roots"]]
    # ...and now it is browsable
    assert client.get("/api/browse", params={"path": sub}).status_code == 200

    r = client.request("DELETE", "/api/roots", json={"path": sub})
    assert r.status_code == 200
    assert os.path.abspath(sub) not in [os.path.abspath(x) for x in r.json()["roots"]]
    assert client.get("/api/browse", params={"path": sub}).status_code == 403
    assert before <= set(client.get("/api/status").json()["roots"])


def test_adding_a_root_validates_the_path(client, out_dir):
    assert client.post("/api/roots", json={}).status_code == 400
    assert client.post("/api/roots", json={"path": ""}).status_code == 400
    assert client.post("/api/roots", json={"path": os.path.join(out_dir, "nope")}).status_code == 404


def test_output_folder_can_be_added(client, out_dir):
    target = os.path.join(out_dir, "renders")
    r = client.post("/api/outputs", json={"path": target})
    assert r.status_code == 200 and r.json()["ok"] is True
    assert os.path.isdir(target)
    assert any(os.path.abspath(o) == os.path.abspath(target) for o in r.json()["outputs"])
    assert client.post("/api/outputs", json={}).status_code == 400


def test_info_reads_the_header(client, tagged_mp3):
    r = client.get("/api/info", params={"path": tagged_mp3, "quick": False})
    assert r.status_code == 200
    info = r.json()
    assert info["codec"] == "mp3"
    assert info["title"] == "Neon Skyline" and info["artist"] == "Test Artist"
    assert info["album"] == "OptAudio Tests"
    assert info["has_cover"] is True
    assert info["duration"] == pytest.approx(3.0, abs=0.4)
    assert info["kbps"] and info["kbps"] > 32
    assert client.get("/api/info", params={"path": "/etc/passwd"}).status_code == 403


def test_quick_info_is_fast_and_honest_about_missing_tags(client, tagged_mp3, out_dir):
    """Browsing thousands of files must not spawn ffmpeg per file.

    libsndfile reads the header in ~1 ms but cannot see ID3 tags, so the quick
    view falls back to the filename and the detail view (quick=false) fills in
    the real tags. Both are correct for what they are.
    """
    import shutil

    fresh = os.path.join(out_dir, "fresh-copy.mp3")
    shutil.copyfile(tagged_mp3, fresh)          # a path no earlier test has probed
    t0 = time.time()
    quick = client.get("/api/info", params={"path": fresh, "quick": True}).json()
    elapsed = time.time() - t0
    assert quick["duration"] == pytest.approx(3.0, abs=0.4)
    assert quick["sample_rate"] == SR and quick["channels"] == 2
    assert quick["codec"] == "mp3"
    assert quick["title"] == "fresh-copy"
    assert quick["probed"] is False
    assert quick["has_cover"] is False, "the quick probe must not claim a cover it did not read"
    assert elapsed < 1.0, "quick info took %.2f s – browsing would crawl" % elapsed

    # the detail view must then upgrade the same path – not return the stale
    # quick answer from the cache
    full = client.get("/api/info", params={"path": fresh, "quick": False}).json()
    assert full["title"] == "Neon Skyline", full
    assert full["artist"] == "Test Artist" and full["has_cover"] is True
    assert full["probed"] is True
    # ...and a later quick request may keep the richer answer
    again = client.get("/api/info", params={"path": fresh, "quick": True}).json()
    assert again["title"] == "Neon Skyline"


def test_analyze_runs_as_a_job(client, ripped_mp3):
    result, job = _run(client, "get", "/api/analyze", params={"path": ripped_mp3})
    assert result["ok"] is True
    assert result["sample_rate"] == SR
    assert result["bandwidth_hz"] < SR * 0.45, "a 16 kHz rip must look band limited"
    assert len(result["thirds_db"]) == 31
    assert job["kind"] == "analyze" and job["progress"] == 1.0


def test_analyze_a_missing_file(client, media_dir):
    missing = os.path.join(media_dir, "ghost.flac")
    assert client.get("/api/analyze", params={"path": missing}).status_code == 404
    assert client.get("/api/analyze", params={"path": "/etc/shadow"}).status_code == 403


# ----------------------------------------------------------------------- media
def test_media_streams_and_supports_range(client, clean_wav):
    r = client.get("/api/media", params={"path": clean_wav})
    assert r.status_code == 200
    whole = r.content
    assert len(whole) > 1000
    assert r.headers.get("accept-ranges") == "bytes"

    r2 = client.get("/api/media", params={"path": clean_wav},
                    headers={"Range": "bytes=0-1023"})
    assert r2.status_code == 206
    assert len(r2.content) == 1024
    assert r2.content == whole[:1024]
    assert r2.headers["content-range"].startswith("bytes 0-1023/")

    # a mid-file range – this is what seeking in the A/B player does
    mid = len(whole) // 2
    r3 = client.get("/api/media", params={"path": clean_wav},
                    headers={"Range": "bytes=%d-%d" % (mid, mid + 511)})
    assert r3.status_code == 206
    assert r3.content == whole[mid:mid + 512]


def test_media_download_sets_an_attachment(client, clean_wav):
    r = client.get("/api/media", params={"path": clean_wav, "download": True})
    assert r.status_code == 200
    assert "attachment" in r.headers.get("content-disposition", "")
    inline = client.get("/api/media", params={"path": clean_wav})
    assert "attachment" not in inline.headers.get("content-disposition", "")


def test_media_refuses_to_escape_the_library(client, media_dir):
    for path in ("/etc/passwd", "/etc/shadow", os.path.join(media_dir, "..", "..", "etc", "passwd"),
                 "file:///etc/passwd"):
        r = client.get("/api/media", params={"path": path})
        assert r.status_code in (403, 404), (path, r.status_code)
    missing = os.path.join(media_dir, "not-here.wav")
    assert client.get("/api/media", params={"path": missing}).status_code == 404


# ---------------------------------------------------------------------- render
def test_render_job_produces_a_measured_file(client, ripped_mp3, out_dir):
    dst = os.path.join(out_dir, "web.flac")
    payload = {"src": ripped_mp3, "dst": dst, "preset": "sony_xm9", "duration": 3.0}
    result, job = _run(client, "post", "/api/render", json=payload)
    assert result["ok"] is True
    assert os.path.getsize(dst) > 1000
    assert result["size_bytes"] == os.path.getsize(dst) and result["size_human"]
    assert job["kind"] == "render" and job["preset"] == "sony_xm9"
    assert result["after"]["true_peak_db"] <= -1.0
    assert result["after"]["bandwidth_hz"] > result["before"]["bandwidth_hz"]
    assert [s["key"] for s in result["stages"]][-1] == "verify"


def test_render_without_a_destination_uses_the_output_folder(client, clean_wav, out_dir):
    """What the studio UI sends: no dst, report true."""
    target = os.path.join(out_dir, "enhanced")
    client.post("/api/outputs", json={"path": target})
    result, _job = _run(client, "post", "/api/render", json={
        "src": clean_wav, "preset": "transparent", "duration": 2.0, "report": True})
    assert result["ok"] is True
    assert os.path.dirname(result["dst"]) == os.path.abspath(target), result["dst"]
    assert not os.path.exists(os.path.join(os.path.dirname(clean_wav),
                                           os.path.basename(result["dst"]))), \
        "the render must not land inside the music library"
    assert os.path.basename(result["dst"]).endswith(".flac")
    # report: true means "write one somewhere sane", not "write a file called True"
    assert not os.path.exists("True") and not os.path.exists(str(os.getcwd()) + "/True")
    rp = result.get("report_path")
    assert rp and os.path.isfile(rp), result.get("report_error")
    with open(rp, encoding="utf-8") as fh:
        assert json.load(fh)["dst"] == result["dst"]
    # it is downloadable through the sandboxed media endpoint
    r = client.get("/api/media", params={"path": result["dst"], "download": True})
    assert r.status_code == 200 and "attachment" in r.headers.get("content-disposition", "")


def test_render_accepts_overrides_and_intensity(client, clean_wav, out_dir):
    dst = os.path.join(out_dir, "ov.flac")
    result, _job = _run(client, "post", "/api/render", json={
        "src": clean_wav, "dst": dst, "preset": "transparent", "intensity": 0.4,
        "duration": 3.0, "overrides": {"loudness": {"target_lufs": -23.0}}})
    assert result["ok"] is True
    assert result["profile"]["loudness"]["target_lufs"] == -23.0
    assert result["profile"]["loudness"]["mode"] == "target"
    assert abs(result["after"]["lufs_i"] - (-23.0)) < 1.5


def test_render_validates_its_input(client, media_dir, out_dir):
    # outside the library
    r = client.post("/api/render", json={"src": "/etc/passwd", "dst": os.path.join(out_dir, "x.wav")})
    assert r.status_code == 403
    # missing
    r = client.post("/api/render", json={"src": os.path.join(media_dir, "ghost.wav")})
    assert r.status_code == 404
    # a destination outside both the library and the OptAudio home
    r = client.post("/api/render", json={"src": os.path.join(media_dir, "clean.wav"),
                                         "dst": "/tmp/escape.wav"})
    assert r.status_code == 403
    # a nonsense profile
    r = client.post("/api/render", json={"src": os.path.join(media_dir, "clean.wav"),
                                         "intensity": "loud"})
    assert r.status_code == 400


def test_render_failure_is_reported_on_the_job(client, mono_wav, out_dir):
    """A broken render must land as a job error, never as a hung request."""
    dst = os.path.join(out_dir, "bad.flac")
    r = client.post("/api/render", json={"src": mono_wav, "dst": dst, "preset": "sony_xm9",
                                         "duration": 2.0,
                                         "overrides": {"output": {"sample_rate": 44100}}})
    job = _wait(client, r.json()["job"])
    assert job["state"] == "done", job.get("error")


def test_preview_job_returns_an_ab_pair(client, ripped_mp3, out_dir):
    result, job = _run(client, "post", "/api/preview", json={
        "src": ripped_mp3, "out_dir": os.path.join(out_dir, "prev"),
        "preset": "sony_xm9", "start": 1.0, "seconds": 2.0})
    assert job["kind"] == "preview"
    assert os.path.isfile(result["original"]) and os.path.isfile(result["enhanced"])
    assert result["before"]["duration_s"] == pytest.approx(result["after"]["duration_s"], abs=0.05)
    lm = result["level_match"]
    assert lm and lm["trim_db"] <= 0.0
    assert abs(result["before"]["lufs_i"] - result["after"]["lufs_i"]) < 0.8
    # the player streams both sides through /api/media, so both must be readable
    for key in ("original", "enhanced"):
        rr = client.get("/api/media", params={"path": result[key]},
                        headers={"Range": "bytes=0-255"})
        assert rr.status_code == 206


def test_jobs_are_listed(client, clean_wav, out_dir):
    r = client.post("/api/render", json={"src": clean_wav, "dst": os.path.join(out_dir, "l.flac"),
                                         "preset": "transparent", "duration": 2.0})
    jid = r.json()["job"]
    _wait(client, jid)
    listed = client.get("/api/jobs").json()["jobs"]
    assert any(j["id"] == jid for j in listed)
    for j in listed:
        assert j["state"] in ("queued", "running", "done", "error")


def test_unknown_job_is_a_404(client):
    assert client.get("/api/job/deadbeef0000").status_code == 404


# -------------------------------------------------------------------------- ai
def test_ai_doctor_is_available_over_http(client):
    r = client.get("/api/ai/doctor")
    assert r.status_code == 200
    data = r.json()
    assert "demucs" in data["text"].lower()
    assert isinstance(data["json"], dict)
