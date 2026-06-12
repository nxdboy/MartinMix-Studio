#!/usr/bin/env python3
"""
Stage 3 — LOW-END content audit (stem-level).

Goal: decide, from real numbers, what we can BOOST (real content present) vs
what needs sub-harmonic SYNTHESIS (band is effectively empty). A band-EQ boost
on an empty band just phase-cancels (we proved that on the master bus). So we
measure fine bands across 20-200 Hz for:
  - the demucs'd bass / drums / other of stem_0 (where ALL low end lives)
  - the original stem_0 (sanity: parts should ~sum back)
  - the REFERENCE (the target low-end shape)
  - the current delivered master (what we ship today)

Per file: sr, duration, peak dBFS, overall RMS dB, and per-band RMS dB.
We read the rolloff: where does usable energy die? That tells us the synth
crossover (e.g. if bass dies below 55 Hz, we synth 30-55 Hz from its fundamental).
"""
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

# fine low bands + a couple wide refs up top
BANDS = [
    (20, 30), (30, 40), (40, 50), (50, 60),
    (60, 80), (80, 100), (100, 120),
    (120, 160), (160, 200),
    (200, 400), (400, 1000),
]

FILES = [
    ("bass (stem_0)",   "rebuilt/inst_sep/htdemucs/stem_0_processed/bass.wav"),
    ("drums (stem_0)",  "rebuilt/inst_sep/htdemucs/stem_0_processed/drums.wav"),
    ("other (stem_0)",  "rebuilt/inst_sep/htdemucs/stem_0_processed/other.wav"),
    ("ORIG stem_0",     "outputs/645b5049-8cf9-468b-812a-439998717519/stem_0_processed.wav"),
    ("REFERENCE",       "reference_carinito.wav"),
    ("delivered master","outputs/645b5049-8cf9-468b-812a-439998717519/rebuilt/master_delivered_balance.wav"),
]


def mono(path):
    a, sr = sf.read(path, always_2d=True)
    return a.mean(axis=1).astype(np.float64), sr, a


def band_db(x, sr, lo, hi):
    hi = min(hi, sr / 2 - 100)
    if lo >= hi:
        return float("nan")
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, x)
    r = np.sqrt(np.mean(y * y))
    return 20.0 * np.log10(max(r, 1e-12))


def main():
    print("=" * 100)
    print("STAGE 3 — LOW-END CONTENT AUDIT  (per-band RMS dB; where does the bottom actually live?)")
    print("=" * 100)
    hdr = f"{'file':18}{'sr':>6}{'dur':>6}{'peak':>7}{'rms':>7}  " + "".join(f"{f'{lo}-{hi}':>8}" for lo, hi in BANDS)
    rows = []
    for label, path in FILES:
        try:
            x, sr, a = mono(path)
        except Exception as ex:
            print(f"{label:18} !! {type(ex).__name__}: {ex}")
            continue
        dur = len(x) / sr
        peak = 20 * np.log10(max(np.max(np.abs(a)), 1e-12))
        rms = 20 * np.log10(max(np.sqrt(np.mean(x * x)), 1e-12))
        bvals = [band_db(x, sr, lo, hi) for lo, hi in BANDS]
        rows.append((label, sr, dur, peak, rms, bvals))

    print("\n" + hdr)
    print("-" * len(hdr))
    for label, sr, dur, peak, rms, bvals in rows:
        line = f"{label:18}{sr:>6}{dur:>6.0f}{peak:>7.1f}{rms:>7.1f}  " + "".join(f"{v:>8.1f}" for v in bvals)
        print(line)

    # rolloff read for bass + drums: find the lowest band still within 12 dB of the file's own peak band
    print("\nrolloff read (lowest band within 12 dB of that file's strongest low band <=120Hz):")
    low_idx = [i for i, (lo, hi) in enumerate(BANDS) if hi <= 120]
    for label, sr, dur, peak, rms, bvals in rows:
        lowvals = [bvals[i] for i in low_idx]
        topband = max(lowvals)
        # walk from lowest band up; first band that is >= topband-12
        usable = None
        for i in low_idx:
            if bvals[i] >= topband - 12:
                usable = BANDS[i][0]
                break
        print(f"  {label:18} strongest-low={topband:6.1f}dB   usable down to ~{usable} Hz")

    # explicit sub vs bass deltas vs reference
    print("\nsub(20-60) and bass(60-120) integrated, and gap vs REFERENCE:")
    def integ(bvals, loidx, hiidx):
        # power-sum the covered bands
        lin = [10 ** (bvals[i] / 10.0) for i in range(loidx, hiidx)]
        return 10 * np.log10(sum(lin) + 1e-12)
    sub_i = (0, 4)   # 20-60
    bass_i = (4, 7)  # 60-120
    ref = next((r for r in rows if r[0] == "REFERENCE"), None)
    ref_sub = integ(ref[5], *sub_i) if ref else 0
    ref_bass = integ(ref[5], *bass_i) if ref else 0
    for label, sr, dur, peak, rms, bvals in rows:
        s = integ(bvals, *sub_i)
        b = integ(bvals, *bass_i)
        print(f"  {label:18} sub={s:6.1f}dB  bass={b:6.1f}dB   Δref sub={s-ref_sub:+5.1f}  bass={b-ref_bass:+5.1f}")


if __name__ == "__main__":
    main()
