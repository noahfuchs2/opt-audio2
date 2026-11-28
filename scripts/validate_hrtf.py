"""Validate the parametric HRTF against a measured SOFA set (MIT KEMAR).

The KEMAR file is *not* shipped with this project (its SOFA licence attribute
says "no license provided"), so this is a development check: point it at a
local .sofa file and it compares inter-aural time and level differences, ear by
ear, plus the pinna cues that tell front from back and up from down.

    python scripts/validate_hrtf.py /path/to/MIT_KEMAR_normal_pinna.sofa
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optaudio.dsp.hrtf import ModelHRTF, SofaHRTF, compare_model_with_measured  # noqa: E402


def itd_ms(ir: np.ndarray, sr: float) -> float:
    """Inter-aural time difference in ms, positive = LEFT ear delayed."""
    n = ir.shape[1]
    cc = np.correlate(ir[0], ir[1], mode="full")
    lag = int(np.argmax(cc)) - (n - 1)
    return lag / sr * 1000.0


def ild_db(ir: np.ndarray) -> float:
    """Peak inter-aural level difference in dB, positive = RIGHT ear louder."""
    return 20.0 * math.log10((np.abs(ir[1]).max() + 1e-12) / (np.abs(ir[0]).max() + 1e-12))


def centroid_hz(ir: np.ndarray, sr: float) -> float:
    spec = np.abs(np.fft.rfft(ir, n=4096)).mean(axis=0)
    f = np.fft.rfftfreq(4096, 1.0 / sr)
    p = spec ** 2
    return float((f * p).sum() / max(p.sum(), 1e-18))


def main(path: str) -> int:
    if not Path(path).is_file():
        print(f"no such file: {path}\nGet a measured set (KEMAR/CIPIC/SADIE/ARI) and pass its path.")
        return 2
    sofa = SofaHRTF.load(path)
    sr = float(sofa.sr)
    model = ModelHRTF(sr=int(sr))
    taps = int(sofa.ir.shape[2])
    print(f"{Path(path).name}: {sofa.ir.shape[0]} directions, {taps} taps, {sr:.0f} Hz")
    print("\nITD sign convention: positive = the LEFT ear is delayed (source on the right)")
    print("ILD sign convention: positive = the RIGHT ear is louder\n")
    print("  az   |  KEMAR ITD   model ITD  |  KEMAR ILD   model ILD")
    print("  -----+-------------------------+----------------------")
    err_t, err_l = [], []
    for az in (-90, -60, -30, 0, 30, 60, 90, 135, 180):
        m = sofa.hrir(az, 0.0, taps=taps)
        x = model.hrir(az, 0.0, taps=taps)
        m_t, x_t = itd_ms(m, sr), model.itd(az, 0.0) * 1000.0
        m_l, x_l = ild_db(m), ild_db(x)
        err_t.append(abs(m_t - x_t))
        err_l.append(abs(m_l - x_l))
        print(f"  {az:+5.0f}|   {m_t:+7.3f}     {x_t:+7.3f}   |  {m_l:+8.2f}    {x_l:+8.2f}")
    print(f"\n  mean |ITD error| {np.mean(err_t):.3f} ms   mean |ILD error| {np.mean(err_l):.2f} dB")

    print("\nElevation – spectral centroid of both ears in Hz. It should DROP as the")
    print("source rises: that notch shift is the cue for height and for front/back.")
    print("  el   |  KEMAR     model")
    for el in (-30, 0, 30, 60, 90):
        m = sofa.hrir(0.0, el, taps=taps)
        x = model.hrir(0.0, el, taps=taps)
        print(f"  {el:+4.0f} |  {centroid_hz(m, sr):7.0f}   {centroid_hz(x, sr):7.0f}")

    print("\nFront vs back (az 0 vs 180, 6 kHz energy relative to the 1 kHz level, dB):")
    for h, label in ((sofa, "KEMAR"), (model, "model")):
        front = h.hrir(0.0, 0.0, taps=taps)
        back = h.hrir(180.0, 0.0, taps=taps)

        def hf(ir):
            s = np.abs(np.fft.rfft(ir, n=4096)).mean(axis=0)
            f = np.fft.rfftfreq(4096, 1.0 / sr)
            hi = 20 * math.log10(max(float(s[(f > 5000) & (f < 8000)].mean()), 1e-12))
            mid = 20 * math.log10(max(float(s[(f > 800) & (f < 1200)].mean()), 1e-12))
            return hi - mid

        print(f"  {label:6s} front {hf(front):+6.2f} dB   back {hf(back):+6.2f} dB   "
              f"difference {hf(back) - hf(front):+6.2f} dB (must be negative)")
    print("\ncompare_model_with_measured():", compare_model_with_measured(model, sofa))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else "/tmp/lms/share/MIT_KEMAR_normal_pinna.sofa"))
