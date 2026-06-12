#!/usr/bin/env python3
"""
Stage 4a — build the SUB LAYER from the isolated instrument stems.

We proved (measure_lowend.py): the instrumental dies below 50 Hz. The kick body
(50-60 Hz) and bass fundamental (80-100 Hz) are REAL; everything under 50 Hz is
absent (15-25 dB down). So:

  kick_low  = drums low-passed ~75 Hz        -> REAL kick body, just needs lifting
  bass_sub  = bass low-passed 140 -> pitch -12 -> low-pass 62
              -> SYNTHESIZED sub-octave that tracks every bass note (fills 30-55 Hz)

Both rendered MONO (everything here is < 75 Hz; the app mono-basses < 120 Hz
anyway, and mono sub translates on real speakers). We write the two components
separately + their sum, and PRINT each one's band content so we can confirm the
synthesis actually produced 30-55 Hz energy before we blend anything.

The pitch shift is done at a decimated rate (11025 Hz) — nyquist 5.5 kHz is far
above our 140 Hz working band, so it's fast and HF-artifact-free.
"""
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfilt, resample_poly

SR = 44100
BASS = "rebuilt/inst_sep/htdemucs/stem_0_processed/bass.wav"
DRUMS = "rebuilt/inst_sep/htdemucs/stem_0_processed/drums.wav"
OUT = "outputs/645b5049-8cf9-468b-812a-439998717519/rebuilt"

KICK_LP_HZ = 75.0
BASS_PRE_LP_HZ = 140.0
BASS_SUB_LP_HZ = 62.0
DECIM_SR = 11025

BANDS = [(20, 30), (30, 40), (40, 50), (50, 60), (60, 80), (80, 100),
         (100, 120), (120, 160), (160, 200)]


def lp(x, sr, hz, order=4):
    sos = butter(order, min(hz, sr / 2 - 50), btype="low", fs=sr, output="sos")
    return sosfilt(sos, x)


def band_db(x, sr, lo, hi):
    hi = min(hi, sr / 2 - 100)
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, x)
    return 20 * np.log10(max(np.sqrt(np.mean(y * y)), 1e-12))


def report(label, x, sr):
    peak = 20 * np.log10(max(np.max(np.abs(x)), 1e-12))
    rms = 20 * np.log10(max(np.sqrt(np.mean(x * x)), 1e-12))
    bands = "  ".join(f"{lo}-{hi}={band_db(x, sr, lo, hi):.1f}" for lo, hi in BANDS)
    print(f"{label:14} peak={peak:6.1f} rms={rms:6.1f}  {bands}")


def main():
    bass, sr_b = sf.read(BASS, always_2d=True)
    drums, sr_d = sf.read(DRUMS, always_2d=True)
    assert sr_b == SR and sr_d == SR, (sr_b, sr_d)
    bass_m = bass.mean(axis=1).astype(np.float64)
    drums_m = drums.mean(axis=1).astype(np.float64)
    print("=" * 110)
    print("STAGE 4a — SUB LAYER synthesis")
    print("=" * 110)
    report("bass (raw)", bass_m, SR)
    report("drums (raw)", drums_m, SR)

    # --- kick body: real content, just isolate < 75 Hz ---
    kick_low = lp(drums_m, SR, KICK_LP_HZ)

    # --- bass sub-octave: low-pass, decimate, pitch -12, low-pass, upsample ---
    bp = lp(bass_m, SR, BASS_PRE_LP_HZ)
    # decimate 44100 -> 11025 (integer /4)
    bp_d = resample_poly(bp, 1, 4)
    shifted = librosa.effects.pitch_shift(bp_d.astype(np.float32), sr=DECIM_SR, n_steps=-12)
    shifted = lp(shifted.astype(np.float64), DECIM_SR, BASS_SUB_LP_HZ)
    bass_sub = resample_poly(shifted, 4, 1)
    # length align
    n = min(len(kick_low), len(bass_sub))
    kick_low = kick_low[:n]
    bass_sub = bass_sub[:n]

    print("\n-- components (unity gain) --")
    report("kick_low", kick_low, SR)
    report("bass_sub", bass_sub, SR)
    report("sum", kick_low + bass_sub, SR)

    sf.write(f"{OUT}/sublayer_kick.wav", kick_low.astype(np.float32), SR, subtype="FLOAT")
    sf.write(f"{OUT}/sublayer_bass.wav", bass_sub.astype(np.float32), SR, subtype="FLOAT")
    print(f"\nwrote {OUT}/sublayer_kick.wav  and  sublayer_bass.wav  (mono, FLOAT, {n/SR:.1f}s)")
    print("\nREAD: bass_sub should now show real energy in 30-50 Hz (it was -60..-76 before).")
    print("      kick_low should be dominated by 50-60 Hz. Next: blend + renormalize + relimit + measure.")


if __name__ == "__main__":
    main()
