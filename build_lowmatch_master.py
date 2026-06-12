#!/usr/bin/env python3
"""
Stage 4b — blend SUB LAYER into the approved master, renormalize, re-limit, MEASURE.

Surgical, not destructive: we start from master_delivered_balance.wav (the mix
Martin approved: winning balance, tight vocal, correct tone) and ONLY add the
missing bottom. Vocal/mids/top are untouched (the layer is < 75 Hz).

chain:  approved master
        + biquad PEAK on master @ ~80 Hz   (lifts EXISTING 60-110 Hz fundamental,
          a real filter so it can't phase-cancel like an additive copy would)
        + kick_low * g_kick   (real 50-60 Hz body, additive — band was lifted ok)
        + bass_sub * g_bass   (synth 20-55 Hz sub-octave, additive — band was empty)
        -> normalize to TARGET_LUFS  -> true-peak limit CEILING (app's real limiter)

Additive only where the band was EMPTY (no host content to cancel against); a
proper biquad where we lift EXISTING content (60-110). Then measure vs REFERENCE:
full master metrics + fine low bands. Iterate until sub(20-60)/bass(60-120) sit
near the reference WITHOUT inflating 200-400 Hz mud, crest/LUFS/TP stay sane.
"""
import sys
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from scipy.signal import butter, sosfilt
import audio_engine as ae
import audit_master as am

OUT = "outputs/645b5049-8cf9-468b-812a-439998717519/rebuilt"
MASTER = f"{OUT}/master_delivered_balance.wav"
KICK = f"{OUT}/sublayer_kick.wav"
BASS = f"{OUT}/sublayer_bass.wav"
REF = "reference_carinito.wav"
TARGET_LUFS = -9.5
CEILING = -1.0

# --- recipes ---
# Each: g_kick, g_bass (additive dB on the cached sub layers) + a list of EQ
# stages applied to the host master: (mode, gain_db, hz, Q). 'shelf' lifts the
# whole bottom; 'peak' builds the 60-100 fundamental hump the reference has.
PRESETS = {
    # restrained: nail the deep sub (20-60), keep 60-100 honest -> weight w/o boom
    "weight": dict(kick=20.0, bass=17.0, eq=[("shelf", 6.0, 115, 0.707)]),
    # full match: shelf + a fundamental bell @88 to chase the reference plateau
    "full":   dict(kick=22.0, bass=17.0, eq=[("shelf", 6.0, 120, 0.707),
                                             ("peak", 6.0, 88, 1.4)]),
}

# manual:  argv: kick bass eq_db eq_hz eq_q name [mode]
# preset:  argv: "preset" <name>
if len(sys.argv) > 1 and sys.argv[1] == "preset":
    NAME = sys.argv[2]
    _p = PRESETS[NAME]
    G_KICK, G_BASS, EQ_STAGES = _p["kick"], _p["bass"], _p["eq"]
else:
    G_KICK = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    G_BASS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    G_EQ = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    EQ_HZ = float(sys.argv[4]) if len(sys.argv) > 4 else 115.0
    EQ_Q = float(sys.argv[5]) if len(sys.argv) > 5 else 0.707
    NAME = sys.argv[6] if len(sys.argv) > 6 else "test"
    MODE = sys.argv[7] if len(sys.argv) > 7 else "shelf"
    EQ_STAGES = [(MODE, G_EQ, EQ_HZ, EQ_Q)]

BANDS = [(20, 30), (30, 40), (40, 50), (50, 60), (60, 80), (80, 100),
         (100, 120), (120, 160), (160, 200), (200, 400)]


def db(x):
    return 20 * np.log10(max(x, 1e-12))


def band_db(x, sr, lo, hi):
    hi = min(hi, sr / 2 - 100)
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, x)
    return 20 * np.log10(max(np.sqrt(np.mean(y * y)), 1e-12))


def biquad_peak(x, sr, f0, Q, gain_db):
    """RBJ cookbook peaking EQ — a TRUE filter (no additive self-cancellation).
    Lifts existing content in a band centered f0. Applied causally per channel."""
    if abs(gain_db) < 0.05:
        return x
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * Q)
    cw = np.cos(w0)
    b0, b1, b2 = 1 + alpha * A, -2 * cw, 1 - alpha * A
    a0, a1, a2 = 1 + alpha / A, -2 * cw, 1 - alpha / A
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    if x.ndim == 2:
        out = x.copy()
        for ch in range(x.shape[1]):
            out[:, ch] = sosfilt(sos, x[:, ch])
        return out
    return sosfilt(sos, x)


def biquad_lowshelf(x, sr, f0, Q, gain_db):
    """RBJ cookbook low shelf — true filter. Lifts everything below ~f0 evenly."""
    if abs(gain_db) < 0.05:
        return x
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * Q)
    cw = np.cos(w0)
    sa = 2 * np.sqrt(A) * alpha
    b0 = A * ((A + 1) - (A - 1) * cw + sa)
    b1 = 2 * A * ((A - 1) - (A + 1) * cw)
    b2 = A * ((A + 1) - (A - 1) * cw - sa)
    a0 = (A + 1) + (A - 1) * cw + sa
    a1 = -2 * ((A - 1) + (A + 1) * cw)
    a2 = (A + 1) + (A - 1) * cw - sa
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    if x.ndim == 2:
        out = x.copy()
        for ch in range(x.shape[1]):
            out[:, ch] = sosfilt(sos, x[:, ch])
        return out
    return sosfilt(sos, x)


def loud(a, sr):
    return float(pyln.Meter(sr).integrated_loudness(a))


def main():
    m, sr = sf.read(MASTER, always_2d=True)
    kick, _ = sf.read(KICK, always_2d=False)
    bass, _ = sf.read(BASS, always_2d=False)
    n = min(len(m), len(kick), len(bass))
    m = m[:n].astype(np.float64)
    kick = kick[:n].astype(np.float64)
    bass = bass[:n].astype(np.float64)

    # biquad-lift existing low fundamental (true filters, no self-cancel)
    m2 = m
    for mode, gain, hz, q in EQ_STAGES:
        if mode == "peak":
            m2 = biquad_peak(m2, sr, hz, q, gain)
        else:
            m2 = biquad_lowshelf(m2, sr, hz, q, gain)
    # build mono sub, place center (equal L/R)
    sub = kick * (10 ** (G_KICK / 20.0)) + bass * (10 ** (G_BASS / 20.0))
    aug = m2 + np.column_stack([sub, sub])

    # normalize to target LUFS
    g = TARGET_LUFS - loud(aug, sr)
    aug = aug * (10 ** (g / 20.0))
    # true-peak limit with the app's real limiter (channels-first)
    lim = ae.true_peak_limit(aug.T, sr, ceiling_db=CEILING, oversample=4)
    out = np.ascontiguousarray(lim.T).astype(np.float32)

    path = f"{OUT}/master_lowmatch_{NAME}.wav"
    sf.write(path, out, sr, subtype="PCM_24")

    # measure
    mm = am.measure_master(path)
    ref = am.measure_master(REF)
    eqdesc = "  ".join(f"{mo} {g:+.1f}@{h:.0f}Hz/Q{q}" for mo, g, h, q in EQ_STAGES)
    print(f"\n=== lowmatch '{NAME}'  (kick {G_KICK:+.1f}  bass {G_BASS:+.1f}  | {eqdesc}) ===")
    print(f"wrote {path}")
    print(f"{'':20}{'LUFS':>8}{'dBTP':>8}{'crest':>7}{'PLR':>7}")
    for lbl, x in [("REFERENCE", ref), ("delivered (orig)", am.measure_master(MASTER)), (f"lowmatch {NAME}", mm)]:
        print(f"{lbl:20}{x['lufs']:8.2f}{x['true_peak_dbtp']:8.2f}{x['crest_db']:7.2f}{x['plr_db']:7.2f}")

    # fine low bands vs reference
    mono_out = out.mean(axis=1).astype(np.float64)
    mono_ref, sr_r = sf.read(REF, always_2d=True)
    mono_ref = mono_ref.mean(axis=1).astype(np.float64)
    mono_dl = sf.read(MASTER, always_2d=True)[0].mean(axis=1).astype(np.float64)
    print(f"\nfine low bands (dB):   " + "".join(f"{f'{lo}-{hi}':>9}" for lo, hi in BANDS))
    rv = [band_db(mono_ref, sr_r, lo, hi) for lo, hi in BANDS]
    dv = [band_db(mono_dl, sr, lo, hi) for lo, hi in BANDS]
    ov = [band_db(mono_out, sr, lo, hi) for lo, hi in BANDS]
    print(f"  REFERENCE          " + "".join(f"{v:>9.1f}" for v in rv))
    print(f"  delivered (orig)   " + "".join(f"{v:>9.1f}" for v in dv))
    print(f"  lowmatch {NAME:9} " + "".join(f"{v:>9.1f}" for v in ov))
    print(f"  Δ lowmatch-ref     " + "".join(f"{o-r:>+9.1f}" for o, r in zip(ov, rv)))


if __name__ == "__main__":
    main()
