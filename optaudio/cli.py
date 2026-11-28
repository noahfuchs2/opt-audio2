"""Command line interface.

Everything the web studio does is reachable from here, because a tool that only
works in a browser is not a tool you can put in a shell loop::

    optaudio enhance song.mp3                     # -> song.opt.mp3 next to it
    optaudio enhance -p stage3d --intensity 0.6 *.flac -o out/
    optaudio preview song.mp3 --start 30 --seconds 20      # honest A/B pair
    optaudio analyze song.mp3
    optaudio serve                                  # the web studio
    optaudio ai doctor                              # what your machine can do

Exit codes: 0 = everything worked, 1 = at least one file failed,
2 = usage error, 3 = environment problem (no ffmpeg).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__

# --------------------------------------------------------------------- helpers


def _eprint(*a: Any) -> None:
    print(*a, file=sys.stderr)


def _coerce(text: str) -> Any:
    """Turn a ``--set`` value into the Python type it looks like."""
    t = text.strip()
    low = t.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null", "~"):
        return None
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        pass
    if t.startswith("[") and t.endswith("]"):
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            pass
    return t


def dead_overrides(profile: Any, overrides: Optional[Dict[str, Any]]) -> List[str]:
    """Warn about overrides that land in a section the profile has switched off.

    Setting a parameter inside a disabled stage would otherwise be a silent
    no-op – and a silent no-op is how people lose an afternoon.
    """
    ov = overrides or {}
    notes: List[str] = []
    if profile.eq.enabled is False and any(k in ov.get("eq", {}) for k in ("strength", "target", "bands")):
        notes.append("eq.* ignored – set eq.enabled=true first (this preset has EQ off)")
    if profile.tone_enabled is False and ov.get("tone"):
        notes.append("tone.* ignored – set tone_enabled=true first (this preset has bass/tone off)")
    if str(profile.spatial.mode) == "off" and any(
            k in ov.get("spatial", {}) for k in
            ("amount", "width", "ambience", "rear", "height", "room_size", "room_wet_db")):
        notes.append("spatial.* ignored – set spatial.mode=hybrid (or binaural/wide) first")
    if profile.dynamics.glue <= 0.0 and any(k in ov.get("dynamics", {}) for k in ("threshold_db", "ratio")):
        notes.append("dynamics.* ignored – glue is 0 in this preset, set dynamics.glue first")
    if profile.repair.enabled is False and ov.get("repair"):
        notes.append("repair.* ignored – set repair.enabled=true first")
    return notes


def parse_set(items: Optional[Sequence[str]]) -> Dict[str, Any]:
    """``["tone.bass_db=4.5", "spatial.mode=binaural"]`` -> nested dict."""
    out: Dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("--set expects key.path=value, got %r" % item)
        key, _, value = item.partition("=")
        raw = [p for p in key.strip().split(".")]
        parts = [p for p in raw if p]
        if not parts or len(parts) != len(raw):
            raise ValueError("--set needs a key path without empty segments, got %r" % item)
        node = out
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError("--set key %r conflicts with an earlier value" % key)
        node[parts[-1]] = _coerce(value)
    return out


class _Bar:
    """A one-line progress bar that degrades gracefully when not a tty."""

    def __init__(self, label: str, enabled: bool = True, width: int = 28):
        self.label = label
        self.enabled = enabled and sys.stderr.isatty()
        self.width = width
        self.last = -1.0
        self.t0 = time.time()

    def __call__(self, frac: float, stage: str = "", message: str = "") -> None:
        if not self.enabled:
            return
        frac = max(0.0, min(1.0, float(frac)))
        if abs(frac - self.last) < 0.004 and frac < 1.0:
            return
        self.last = frac
        filled = int(round(frac * self.width))
        bar = "#" * filled + "-" * (self.width - filled)
        note = (message or stage or "")[:34]
        _eprint("\r  [%s] %3d%% %-12s %-34s" % (bar, int(frac * 100), stage[:12], note), end="")
        if frac >= 1.0:
            _eprint("")

    def close(self) -> None:
        if self.enabled and self.last < 1.0:
            _eprint("")


def _fmt_db(v: Any, unit: str = "dB") -> str:
    try:
        return "%+.2f %s" % (float(v), unit)
    except (TypeError, ValueError):
        return "-"


def _table(rows: List[Tuple[str, Any, Any]], head: Tuple[str, str, str] = ("metric", "before", "after")) -> str:
    w0 = max([len(head[0])] + [len(str(r[0])) for r in rows])
    w1 = max([len(head[1])] + [len(str(r[1])) for r in rows])
    lines = ["  %-*s  %*s  %*s" % (w0, head[0], w1, head[1], 10, head[2])]
    lines.append("  %s  %s  %s" % ("-" * w0, "-" * w1, "-" * 10))
    for name, b, a in rows:
        lines.append("  %-*s  %*s  %*s" % (w0, name, w1, b, 10, a))
    return "\n".join(lines)


def _num(d: Optional[Dict[str, Any]], *keys: str) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _r(v: Any, nd: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return "%.*f" % (nd, v)
    return str(v)


# -------------------------------------------------------------------- commands


def cmd_enhance(args: argparse.Namespace) -> int:
    from .pipeline import RenderOptions, render, save_report
    from .presets import build, output_filename

    try:
        overrides = parse_set(args.set)
    except ValueError as exc:
        _eprint("error: %s" % exc)
        return 2

    profile = build(args.preset, overrides or None, args.intensity)
    if args.codec:
        profile.output.codec = args.codec
    if args.bitrate:
        profile.output.mp3_mode = "cbr"
        profile.output.mp3_cbr = args.bitrate
    if args.sample_rate:
        profile.output.sample_rate = args.sample_rate
    if args.no_metadata:
        profile.output.keep_metadata = False
    profile = profile.sanitize()

    if not args.quiet:
        _eprint("OptAudio %s – preset “%s”%s" % (__version__, profile.name,
                "" if args.intensity is None else " @ intensity %.2f" % args.intensity))
        for line in profile.summary():
            _eprint("  · %s" % line)
    for note in dead_overrides(profile, overrides):
        _eprint("  note: %s" % note)

    failures = 0
    results: List[Dict[str, Any]] = []
    for src in args.src:
        if not os.path.isfile(src):
            _eprint("skip: %s (not a file)" % src)
            failures += 1
            continue
        # "-o folder/" means "put the usual <name>.<suffix>.<ext> in there",
        # whether you passed one file or fifty. Only a path that is not a folder
        # (and does not end in a separator) is taken as the destination file.
        out_is_dir = bool(args.out) and (os.path.isdir(args.out)
                                         or str(args.out).endswith((os.sep, "/")))
        if out_is_dir:
            os.makedirs(args.out, exist_ok=True)
            dst = os.path.join(args.out, output_filename(os.path.basename(src), profile.output))
        elif args.out:
            dst = args.out
        else:
            dst = os.path.join(os.path.dirname(os.path.abspath(src)),
                               output_filename(os.path.basename(src), profile.output))
        if os.path.abspath(dst) == os.path.abspath(src):
            _eprint("skip: %s would overwrite the source – use -o" % src)
            failures += 1
            continue
        from .pipeline import EXTENSION_CODEC

        ext_codec = EXTENSION_CODEC.get(os.path.splitext(dst)[1].lower())
        if ext_codec and ext_codec != profile.output.codec and not args.quiet:
            _eprint("  note: output.codec=%s ignored – the destination extension .%s decides "
                    "the container" % (profile.output.codec, ext_codec))
        bar = _Bar(src, enabled=not args.quiet and not args.json)
        opts = RenderOptions(profile=profile, start=args.start or 0.0, duration=args.duration,
                             analysis=not args.no_analysis, quick_analysis=True,
                             verify_output=not args.no_verify, threads=args.threads,
                             mono_upmix=not args.no_upmix)
        if not args.quiet:
            _eprint("\n%s -> %s" % (src, dst))
        res = render(src, dst, opts, progress=bar)
        bar.close()
        results.append(res.to_dict(heavy=not args.light_json))
        if args.report:
            path = args.report if len(args.src) == 1 else "%s.%s.json" % (
                args.report, os.path.splitext(os.path.basename(src))[0])
            save_report(res, path)
            if not args.quiet:
                _eprint("  report: %s" % path)
        if not args.quiet and not args.json:
            _print_render(res)
        if not res.ok:
            failures += 1
    if args.json:
        payload = results[0] if len(results) == 1 else results
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return 1 if failures else 0


def _print_render(res: Any) -> None:
    if not res.ok:
        _eprint("  FAILED: %s" % res.error)
        return
    _eprint("  done in %.1f s  (%.1fx realtime)  %d -> %d Hz"
            % (res.seconds, (res.duration_s / res.seconds) if res.seconds > 0 else 0.0,
               res.source_rate, res.output_rate))
    for s in res.stages:
        if not s.enabled:
            continue
        _eprint("    %-14s %5.2fs  %s" % (s.title, s.seconds, s.note or ""))
    b, a = res.before or {}, res.after or {}
    if a:
        rows = [
            ("integrated loudness", "%s LUFS" % _r(b.get("lufs_i")), "%s LUFS" % _r(a.get("lufs_i"))),
            ("loudness range", "%s LU" % _r(b.get("lra")), "%s LU" % _r(a.get("lra"))),
            ("true peak", "%s dBTP" % _r(b.get("true_peak_db")), "%s dBTP" % _r(a.get("true_peak_db"))),
            ("bandwidth", "%s Hz" % _r(b.get("bandwidth_hz"), 0), "%s Hz" % _r(a.get("bandwidth_hz"), 0)),
            ("crest factor", "%s dB" % _r(b.get("crest_db")), "%s dB" % _r(a.get("crest_db"))),
            ("target deviation", "%s dB" % _r(b.get("target_deviation_db")), "%s dB" % _r(a.get("target_deviation_db"))),
            ("stereo correlation", _r(_num(b, "stereo", "correlation"), 3), _r(_num(a, "stereo", "correlation"), 3)),
            ("stereo width", "%s %%" % _r(_num(b, "stereo", "width_percent"), 1),
             "%s %%" % _r(_num(a, "stereo", "width_percent"), 1)),
            ("clipped samples", _r(_num(b, "clipping", "clipped_samples"), 0),
             _r(_num(a, "clipping", "clipped_samples"), 0)),
        ]
        _eprint("")
        _eprint(_table(rows))
        size_in = os.path.getsize(res.src) if os.path.isfile(res.src) else 0
        size_out = os.path.getsize(res.dst) if os.path.isfile(res.dst) else 0
        if size_in and size_out:
            _eprint("  size %.2f MB -> %.2f MB" % (size_in / 1e6, size_out / 1e6))
    for w in res.warnings:
        _eprint("  ! %s" % w)


def cmd_analyze(args: argparse.Namespace) -> int:
    from .pipeline import analyze_file

    m = analyze_file(args.src, quick=not args.full)
    if args.json:
        print(json.dumps(m, indent=2, ensure_ascii=False, default=str))
        return 0 if m.get("ok") else 1
    if not m.get("ok"):
        _eprint("error: %s" % m.get("error"))
        return 1
    p = m.get("probe") or {}
    _eprint("%s" % args.src)
    _eprint("  %s  %s Hz  %s ch  %s  %s" % (p.get("codec", "?"), _r(p.get("sample_rate"), 0),
                                            _r(p.get("channels"), 0),
                                            "%.1f s" % (p.get("duration") or 0),
                                            "%s kbps" % _r((p.get("bit_rate") or 0) / 1000, 0)))
    if p.get("title") or p.get("artist"):
        _eprint("  %s – %s" % (p.get("artist", "?"), p.get("title", "?")))
    rows = [
        ("integrated loudness", "%s LUFS" % _r(m.get("lufs_i")), ""),
        ("max short term", "%s LUFS" % _r(m.get("lufs_s_max")), ""),
        ("loudness range", "%s LU" % _r(m.get("lra")), ""),
        ("true peak", "%s dBTP" % _r(m.get("true_peak_db")), ""),
        ("sample peak", "%s dBFS" % _r(m.get("sample_peak_db")), ""),
        ("crest factor", "%s dB" % _r(m.get("crest_db")), ""),
        ("peak-to-loudness", "%s dB" % _r(m.get("plr")), ""),
        ("bandwidth", "%s Hz" % _r(m.get("bandwidth_hz"), 0),
         "band-limited" if m.get("bandlimited") else "full range"),
        ("clipped samples", _r(_num(m, "clipping", "clipped_samples"), 0), ""),
        ("correlation", _r(_num(m, "stereo", "correlation"), 3), ""),
        ("side/mid", "%s dB" % _r(_num(m, "stereo", "side_mid_db")), ""),
        ("width", "%s %%" % _r(_num(m, "stereo", "width_percent"), 1), ""),
        ("DC offset", "%s dB" % _r(m.get("dc_db")), ""),
        ("target deviation", "%s dB" % _r(m.get("target_deviation_db")), ""),
    ]
    _eprint("")
    _eprint(_table(rows, head=("metric", "value", "note")))
    bands = m.get("bands_db") or {}
    if bands:
        _eprint("")
        _eprint("  balance vs broadband mean (dB): " +
                "  ".join("%s %+.1f" % (k, v) for k, v in bands.items()))
    hum = m.get("hum") or {}
    if hum:
        _eprint("  mains hum: " + ", ".join("%s %+.1f dB" % (k, v) for k, v in hum.items()))
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    from . import presets

    if args.json:
        print(json.dumps(presets.list_presets(), indent=2, ensure_ascii=False))
        return 0
    cards = presets.list_presets()
    w = max(len(c["key"]) for c in cards)
    for c in cards:
        mark = "*" if c["key"] == presets.DEFAULT_PRESET else " "
        _eprint("%s %-*s  %s" % (mark, w, c["key"], c["name"]))
        _eprint("%s %-*s  %s" % ("", w, "", c["tagline"]))
        for line in c["summary"]:
            _eprint("%s %-*s    · %s" % ("", w, "", line))
        _eprint("")
    _eprint("(* = default)   full parameter tree: optaudio profile <key>")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    from .presets import build

    try:
        overrides = parse_set(args.set)
    except ValueError as exc:
        _eprint("error: %s" % exc)
        return 2
    prof = build(args.key, overrides or None, args.intensity)
    text = json.dumps(prof.to_dict(), indent=2, ensure_ascii=False, default=str)
    print(text)
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    from .pipeline import RenderOptions, render_preview
    from .presets import build

    try:
        overrides = parse_set(args.set)
    except ValueError as exc:
        _eprint("error: %s" % exc)
        return 2
    profile = build(args.preset, overrides or None, args.intensity).sanitize()
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.src)), "optaudio-preview")
    bar = _Bar("preview", enabled=not args.quiet and not args.json)
    res = render_preview(args.src, out_dir, profile=profile, start=args.start, seconds=args.seconds,
                         progress=bar, options=RenderOptions(mono_upmix=not args.no_upmix))
    bar.close()
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
        return 0 if res.get("ok") else 1
    if not res.get("ok"):
        _eprint("FAILED: %s" % res.get("error"))
        return 1
    lm = res.get("level_match") or {}
    _eprint("A/B pair, %.0f s from %.1f s (%.1f s of processing)"
            % (res["seconds"], res["start"], res.get("seconds_taken") or 0.0))
    _eprint("  A original : %s" % res["original"])
    _eprint("  B enhanced : %s" % res["enhanced"])
    if lm.get("trim_db"):
        side = "A original" if lm.get("matched_to") == "enhanced" else "B enhanced"
        _eprint("  level matched for a blind test: %s trimmed %+.2f dB" % (side, lm["trim_db"]))
    elif lm.get("level_match_error"):
        _eprint("  level matching failed: %s" % lm["level_match_error"])
    b, a = res.get("before") or {}, res.get("after") or {}
    if a:
        _eprint("")
        _eprint(_table([
            ("integrated loudness", "%s LUFS" % _r(b.get("lufs_i")), "%s LUFS" % _r(a.get("lufs_i"))),
            ("true peak", "%s dBTP" % _r(b.get("true_peak_db")), "%s dBTP" % _r(a.get("true_peak_db"))),
            ("bandwidth", "%s Hz" % _r(b.get("bandwidth_hz"), 0), "%s Hz" % _r(a.get("bandwidth_hz"), 0)),
            ("correlation", _r(_num(b, "stereo", "correlation"), 3), _r(_num(a, "stereo", "correlation"), 3)),
            ("width", "%s %%" % _r(_num(b, "stereo", "width_percent"), 1),
             "%s %%" % _r(_num(a, "stereo", "width_percent"), 1)),
        ]))
    for w in res.get("warnings") or []:
        _eprint("  ! %s" % w)
    _eprint("\nBoth files start at the same source sample and are level matched,")
    _eprint("so an A/B switch is honest – load them in the web studio for a blind ABX.")
    return 0


def cmd_hrtfs(args: argparse.Namespace) -> int:
    from .dsp.hrtf import available_hrtfs, hrtf_search_paths

    found = available_hrtfs()
    if args.json:
        print(json.dumps({"search_paths": [str(p) for p in hrtf_search_paths()],
                          "hrtfs": found}, indent=2, ensure_ascii=False))
        return 0
    _eprint("Built-in: “model” – a parametric HRTF (Woodworth ITD + rigid-sphere ILD")
    _eprint("           + pinna cues + torso reflection), diffuse-field equalised and")
    _eprint("           validated against MIT KEMAR (mean ITD error 0.014 ms).")
    _eprint("")
    _eprint("Search paths for measured .sofa files:")
    for p in hrtf_search_paths():
        _eprint("  %s%s" % (p, "  (exists)" if os.path.isdir(str(p)) else ""))
    _eprint("")
    measured = [h for h in found if h.get("kind") == "measured"]
    for h in found:
        if h.get("kind") == "model":
            _eprint("  %-30s %s" % (h.get("name", "model"), "--set spatial.hrtf=model  (default)"))
        else:
            _eprint("  %-30s %s" % (h.get("name", "?"), "--set spatial.hrtf=%s" % h.get("path")))
    if not measured:
        _eprint("")
        _eprint("  No measured .sofa files found. Drop a SimpleFreeFieldHRIR file (KEMAR,")
        _eprint("  CIPIC, SADIE, your own measurement) into one of the paths above and it")
        _eprint("  shows up here – pip install 'optaudio[sofa]' provides the h5py reader.")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from .ai import describe_environment, estimate, is_available
    from .media.ffmpeg import ffmpeg_info

    ff = ffmpeg_info()
    env = describe_environment()
    ok = bool(ff.get("ffmpeg_available"))
    rows: List[Tuple[str, str, str]] = [
        ("optaudio", __version__, ""),
        ("python", sys.version.split()[0], ""),
        ("ffmpeg", str(ff.get("ffmpeg_version") or ("found" if ok else "MISSING")),
         str(ff.get("ffmpeg_origin") or ff.get("ffmpeg_path") or "") if ok
         else "install ffmpeg or: pip install imageio-ffmpeg"),
        ("ffprobe", "not used", "probing parses the ffmpeg banner, with a libsndfile fallback"),
        ("soundfile", "yes" if ff.get("soundfile_available") else "no", "WAV/FLAC/OGG fallback reader"),
        ("CPUs", str(env.get("cpus")), "recommended device: %s" % env.get("recommended_device")),
        ("RAM", "%s GB" % env.get("ram_gb") if env.get("ram_gb") else "unknown", ""),
        ("torch", str(env.get("torch_version") or "not installed"),
         "CUDA: " + (", ".join(env.get("gpu_names") or []) if env.get("cuda_available")
                     else "no" if not env.get("mps_available") else "Apple MPS")),
        ("demucs", "installed" if env.get("demucs_installed") else "not installed",
         "stem separation available" if is_available() else "optional: pip install 'optaudio[ai]'"),
    ]
    try:
        import h5py  # noqa: F401

        rows.append(("h5py", str(getattr(h5py, "__version__", "?")), "measured .sofa HRTFs supported"))
    except ImportError:
        rows.append(("h5py", "not installed", "optional: pip install 'optaudio[sofa]'"))
    try:
        import numpy, scipy

        rows.append(("numpy / scipy", "%s / %s" % (numpy.__version__, scipy.__version__), ""))
    except ImportError as exc:                            # pragma: no cover
        rows.append(("numpy / scipy", "MISSING", str(exc)))
    if args.json:
        print(json.dumps({"ok": ok, "ffmpeg": ff, "environment": env, "ai_available": is_available()},
                         indent=2, ensure_ascii=False, default=str))
        return 0 if ok else 3
    _eprint("OptAudio environment")
    _eprint(_table(rows, head=("component", "version", "note")))
    if not ok:
        _eprint("\nNo usable ffmpeg – decoding and encoding will fail.")
        return 3
    _eprint("\nSeparation cost for a 4 minute track (the enhancer itself needs none of this):")
    for device in ("cpu", "cuda"):
        e = estimate(240.0, device=device, cpus=env.get("cpus"))
        _eprint("  on %-26s ~%5.0f s   (%sx realtime)" % (e["on"], e["estimated_seconds"],
                                                          e["estimated_factor"]))
    _eprint("\nEnhancing a 4 minute track with the DSP pipeline takes about a minute on a")
    _eprint("2-core machine – no model download, no GPU, no network.")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        _eprint("error: the web studio needs uvicorn – pip install 'optaudio[server]'")
        return 3
    host = args.host or "0.0.0.0"
    _eprint("OptAudio Studio on http://%s:%d  (Ctrl-C to stop)" % (host, args.port))
    uvicorn.run("optaudio.server.app:app", host=host, port=args.port, reload=False,
                log_level="warning")
    return 0


def cmd_library(args: argparse.Namespace) -> int:
    from .media.library import Library, human_size, human_time

    lib = Library.load()
    if args.action == "add":
        if not args.path:
            _eprint("error: optaudio library add <folder>")
            return 2
        _eprint("added root %s" % lib.add_root(args.path))
        lib.save()
        return 0
    if args.action == "remove":
        if not args.path:
            _eprint("error: optaudio library remove <folder>")
            return 2
        lib.remove_root(args.path)
        lib.save()
        _eprint("removed %s" % args.path)
        return 0
    if args.action == "add-output":
        if not args.path:
            _eprint("error: optaudio library add-output <folder>")
            return 2
        _eprint("added output %s" % lib.add_output(args.path))
        lib.save()
        return 0
    if args.action == "scan":
        root = args.path or (lib.roots[0] if lib.roots else None)
        if not root:
            _eprint("error: no roots – optaudio library add <folder>")
            return 2
        files = lib.walk(root, max_files=args.limit)
        if args.json:
            print(json.dumps([f.to_dict() for f in files], indent=2, ensure_ascii=False, default=str))
            return 0
        total = sum(f.size_bytes or 0 for f in files)
        for f in files[: args.limit]:
            _eprint("  %-9s %-6s %7s %6s  %s" % (
                human_time(f.duration or 0).rjust(9), (f.codec or "?")[:6],
                human_size(f.size_bytes or 0).rjust(7),
                ("%d k" % round(f.kbps or 0)) if f.kbps else "-", f.path))
        _eprint("\n%d files, %s" % (len(files), human_size(total)))
        return 0
    # default: show roots
    if args.json:
        print(json.dumps({"roots": lib.roots, "outputs": lib.outputs}, indent=2))
        return 0
    _eprint("music roots:")
    for r in lib.roots or ["  (none – optaudio library add <folder>)"]:
        _eprint("  %s" % r)
    _eprint("output folders:")
    for o in lib.outputs or ["  (default: ~/.optaudio/enhanced)"]:
        _eprint("  %s" % o)
    return 0


def cmd_ai(args: argparse.Namespace) -> int:
    from . import ai

    if args.action == "doctor":
        out = ai.doctor(as_json=args.json)
        print(out)
        return 0

    if args.action == "benchmark":
        res = ai.benchmark(seconds=args.seconds, src=args.src, device=args.device or "cpu",
                           model=args.model or "htdemucs")
        print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
        return 0 if res.get("ok") else 1

    if not ai.is_available():
        _eprint("error: demucs is not installed, so `%s` cannot run." % args.action)
        _eprint("       pip install 'optaudio[ai]'   (pulls PyTorch, ~2 GB)")
        _eprint("       Run `optaudio ai doctor` first – it tells you what it would cost.")
        return 3

    if args.action == "separate":
        if not args.src:
            _eprint("error: optaudio ai separate <file> [--out-dir DIR]")
            return 2
        out_dir = args.out_dir or args.out or os.path.join(
            os.path.dirname(os.path.abspath(args.src)), "stems")
        bar = _Bar("separate", enabled=not args.json)
        job = ai.separate(args.src, out_dir, model=args.model or "htdemucs",
                          device=args.device or "cpu", progress=bar,
                          two_stems=args.two_stems)
        bar.close()
        if args.json:
            print(json.dumps({"ok": job.ok, "error": job.error, "stems": job.names(),
                              "out_dir": job.out_dir, "sample_rate": job.sample_rate,
                              "seconds_taken": round(job.seconds_taken, 2),
                              "realtime_factor": round(job.realtime_factor, 3)},
                             indent=2, ensure_ascii=False, default=str))
        elif job.ok:
            _eprint("separated in %.1f s (%.2fx realtime) -> %s" % (job.seconds_taken,
                    job.realtime_factor, job.out_dir))
            for name in job.names():
                _eprint("  %s" % name)
        else:
            _eprint("FAILED: %s" % job.error)
        return 0 if job.ok else 1

    if args.action == "enhance":
        if not args.src:
            _eprint("error: optaudio ai enhance <file> [-o out.mp3]")
            return 2
        from .presets import build, output_filename

        profile = build(args.preset, parse_set(args.set) or None, args.intensity).sanitize()
        dst = args.out or os.path.join(os.path.dirname(os.path.abspath(args.src)),
                                       output_filename(os.path.basename(args.src), profile.output))
        bar = _Bar("ai enhance", enabled=not args.json)
        res = ai.separate_and_enhance(args.src, dst, profile=profile,
                                      model=args.model or "htdemucs",
                                      device=args.device or "cpu", progress=bar,
                                      work_dir=args.work_dir)
        bar.close()
        print(json.dumps(res, indent=2, ensure_ascii=False, default=str) if args.json
              else "ok=%s -> %s" % (res.get("ok"), dst))
        return 0 if res.get("ok") else 1

    if args.action == "render":
        stems_dir = args.stems_dir or (os.path.dirname(os.path.abspath(args.src)) if args.src else None)
        if not stems_dir or not os.path.isdir(stems_dir):
            _eprint("error: optaudio ai render --stems-dir DIR -o out.wav")
            return 2
        from .media.ffmpeg import FFMpeg

        ff = FFMpeg()
        stems: Dict[str, Any] = {}
        sr = int(args.sample_rate or 48000)
        for name in sorted(os.listdir(stems_dir)):
            if not name.lower().endswith((".wav", ".flac")):
                continue
            x, fsr = ff.decode(os.path.join(stems_dir, name), channels=2)
            sr = int(fsr or sr)
            stems[os.path.splitext(name)[0]] = x
        if not stems:
            _eprint("error: no .wav/.flac stems in %s" % stems_dir)
            return 2
        layout = None
        if args.layout:
            with open(args.layout, "r", encoding="utf-8") as fh:
                layout = json.load(fh)
        import numpy as np

        from .dsp.util import clip_guard

        y = ai.object_render(stems, sr, layout=layout, hrtf=args.hrtf or "model",
                             head_size=args.head_size, room_size=args.room_size)
        dst = args.out or os.path.join(os.path.dirname(os.path.abspath(stems_dir.rstrip("/"))),
                                       "objects3d.wav")
        ff.encode(clip_guard(np.asarray(y, dtype=np.float64), 0.9995), sr, dst, codec="wav")
        _eprint("rendered %d stems as 3D objects -> %s" % (len(stems), dst))
        for name in sorted(stems):
            pos = (layout or ai.DEFAULT_LAYOUT).get(name)
            _eprint("  %-12s %s" % (name, ("az %+0.0f deg, el %+0.0f deg, %+.1f dB" % tuple(pos))
                                    if pos else "(default position)"))
        return 0

    _eprint("error: unknown ai action %r" % args.action)
    return 2


def cmd_version(_args: argparse.Namespace) -> int:
    print("OptAudio Studio %s" % __version__)
    return 0


# ----------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="optaudio",
        description="OptAudio Studio – repair, tune and spatialise compressed music.",
        epilog="Every knob is reachable with --set path.to.key=value; `optaudio profile <key>`\n"
               "prints the whole tree so you can see the paths.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="store_true", help="print the version and exit")
    sub = p.add_subparsers(dest="command")

    def add_profile_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-p", "--preset", default=None, help="preset key (optaudio presets)")
        sp.add_argument("-i", "--intensity", type=float, default=None,
                        help="master amount for the creative stages, 0..1.5")
        sp.add_argument("--set", action="append", metavar="K=V",
                        help="override any parameter, e.g. --set tone.bass_db=4.5 (repeatable)")

    e = sub.add_parser("enhance", aliases=["render"], help="enhance one or more files")
    e.add_argument("src", nargs="+", help="input file(s)")
    e.add_argument("-o", "--out", default=None, help="output file, or a folder for many inputs")
    add_profile_args(e)
    e.add_argument("--codec", default=None, choices=["mp3", "m4a", "opus", "ogg", "flac", "wav"],
                   help="override the output codec (the file extension also wins)")
    e.add_argument("--bitrate", default=None, help="CBR bitrate for mp3, e.g. 320k")
    e.add_argument("--sample-rate", default=None, help="source | 44100 | 48000 | 96000")
    e.add_argument("--start", type=float, default=None, help="start seconds (partial render)")
    e.add_argument("--duration", type=float, default=None, help="render only this many seconds")
    e.add_argument("--threads", type=int, default=1)
    e.add_argument("--no-metadata", action="store_true", help="do not copy tags/cover art")
    e.add_argument("--no-upmix", action="store_true", help="leave mono sources mono")
    e.add_argument("--no-analysis", action="store_true", help="skip the source measurement")
    e.add_argument("--no-verify", action="store_true", help="skip decoding+measuring the result")
    e.add_argument("--report", default=None, help="write the full JSON report to this path")
    e.add_argument("--json", action="store_true", help="print the report as JSON on stdout")
    e.add_argument("--light-json", action="store_true", help="with --json: omit the heavy spectra")
    e.add_argument("-q", "--quiet", action="store_true")
    e.set_defaults(func=cmd_enhance)

    a = sub.add_parser("analyze", aliases=["analyse", "measure"], help="measure a file, change nothing")
    a.add_argument("src")
    a.add_argument("--full", action="store_true", help="slower, more accurate loudness/bandwidth")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_analyze)

    pr = sub.add_parser("preview", aliases=["ab"], help="render a level-matched A/B pair")
    pr.add_argument("src")
    pr.add_argument("--start", type=float, default=20.0)
    pr.add_argument("--seconds", type=float, default=20.0)
    pr.add_argument("--out-dir", default=None)
    add_profile_args(pr)
    pr.add_argument("--no-upmix", action="store_true")
    pr.add_argument("--json", action="store_true")
    pr.add_argument("-q", "--quiet", action="store_true")
    pr.set_defaults(func=cmd_preview)

    ps = sub.add_parser("presets", help="list the presets")
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_presets)

    pf = sub.add_parser("profile", help="print a preset's full parameter tree as JSON")
    pf.add_argument("key", nargs="?", default=None)
    pf.add_argument("-i", "--intensity", type=float, default=None)
    pf.add_argument("--set", action="append", metavar="K=V")
    pf.set_defaults(func=cmd_profile)

    h = sub.add_parser("hrtfs", help="list HRTFs (built-in model + measured .sofa files)")
    h.add_argument("--json", action="store_true")
    h.set_defaults(func=cmd_hrtfs)

    d = sub.add_parser("doctor", help="environment and capability report")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("serve", help="run the web studio")
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=8787)
    s.set_defaults(func=cmd_serve)

    lib = sub.add_parser("library", help="manage the music folders the studio can see")
    lib.add_argument("action", nargs="?", default="show",
                     choices=["show", "add", "remove", "add-output", "scan"])
    lib.add_argument("path", nargs="?", default=None)
    lib.add_argument("--limit", type=int, default=200)
    lib.add_argument("--json", action="store_true")
    lib.set_defaults(func=cmd_library)

    ai = sub.add_parser("ai", help="opt-in neural stem separation (not needed for enhancing)")
    ai.add_argument("action", choices=["doctor", "benchmark", "separate", "enhance", "render"])
    ai.add_argument("src", nargs="?", default=None)
    ai.add_argument("-o", "--out", default=None)
    ai.add_argument("--out-dir", default=None)
    ai.add_argument("--stems", default=None, help="comma separated stem names for `separate`")
    ai.add_argument("--stems-dir", default=None, help="folder of stems for `render`")
    ai.add_argument("--model", default=None, help="demucs model, e.g. htdemucs_ft")
    ai.add_argument("--device", default=None, help="cpu | cuda | cuda:0")
    ai.add_argument("--layout", default=None, help="JSON layout file for `render`")
    ai.add_argument("--two-stems", default=None, help="`separate`: e.g. vocals (2-stem mode)")
    ai.add_argument("--work-dir", default=None, help="`enhance`: where to keep the stems")
    ai.add_argument("--hrtf", default=None, help="`render`: HRTF id or .sofa path")
    ai.add_argument("--head-size", type=float, default=1.0)
    ai.add_argument("--room-size", type=float, default=0.4)
    ai.add_argument("--sample-rate", type=int, default=48000)
    ai.add_argument("--seconds", type=float, default=30.0, help="benchmark clip length")
    ai.add_argument("--keep-stems", action="store_true")
    ai.add_argument("-p", "--preset", default=None)
    ai.add_argument("-i", "--intensity", type=float, default=None)
    ai.add_argument("--set", action="append", metavar="K=V")
    ai.add_argument("--json", action="store_true")
    ai.set_defaults(func=cmd_ai)

    v = sub.add_parser("version", help="print the version")
    v.set_defaults(func=cmd_version)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if getattr(args, "version", False):
        return cmd_version(args)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    if args.command == "profile" and not args.key:
        return cmd_presets(argparse.Namespace(json=False))
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        _eprint("\ninterrupted")
        return 130
    except BrokenPipeError:                                # piped into head, etc.
        return 0
    except Exception as exc:                               # noqa: BLE001 - CLI top level
        _eprint("error: %s: %s" % (type(exc).__name__, exc))
        return 1


if __name__ == "__main__":                                   # pragma: no cover
    raise SystemExit(main())
