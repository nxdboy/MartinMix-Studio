#!/usr/bin/env python3
"""
Identify the DEEP chorus vs the HIGHER-OCTAVE/FALSETTO chorus stem by measuring
pitch during a chorus window. The falsetto stem sits ~an octave (≈2x Hz, +12
semitones) above the deep stem. Also report each stem's level during that window
so we can see how far back the octave stem is being pushed right now.

Windows chosen inside chorus time (idx3 CHORUS is active 53–222s).
"""
import json, os, numpy as np, soundfile as sf, librosa
from scipy.signal import butter, sosfilt

S = "outputs/577ac4c9-c411-44e3-bd7d-6d7d8c332c21"
SESS = json.load(open(f"{S}/session.json"))
WINDOWS = [(55.0, 70.0), (100.0, 112.0)]   # two chorus slices
FMIN, FMAX = 65.0, 1200.0                   # C2 .. ~D6 (covers deep male to falsetto)

# scan the vocal stems that could be in the chorus stack
CAND = [0, 3, 4, 8, 9, 10, 11, 12]


def note_name(f):
    if f is None or not np.isfinite(f) or f <= 0:
        return "—"
    n = int(round(69 + 12 * np.log2(f / 440.0)))
    names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
    return f"{names[n%12]}{n//12 - 1}"


def stem_by_index(i):
    for st in SESS["stems"]:
        if st["index"] == i:
            return st
    return None


def median_f0_and_level(path, a, b):
    x, sr = sf.read(path, always_2d=True)
    m = x.mean(1).astype(np.float64)
    i0, i1 = int(a*sr), min(int(b*sr), len(m))
    if i1 - i0 < sr:  # need >=1s
        return None, None, 0.0
    seg = m[i0:i1]
    # level: band-limited RMS in the vocal range, in dBFS
    rms = 20*np.log10(max(np.sqrt(np.mean(seg**2)), 1e-12))
    try:
        f0, vflag, vprob = librosa.pyin(seg.astype(np.float32), sr=sr,
                                        fmin=FMIN, fmax=FMAX, frame_length=2048)
    except Exception as e:
        return None, rms, 0.0
    voiced = f0[np.isfinite(f0)]
    if voiced.size < 5:
        return None, rms, float(np.mean(np.isfinite(f0)))
    return float(np.median(voiced)), rms, float(np.mean(np.isfinite(f0)))


def main():
    print("=" * 84)
    print("CHORUS PITCH / LEVEL PROBE — find deep vs falsetto-octave chorus stems")
    print("=" * 84)
    for (a, b) in WINDOWS:
        print(f"\n--- chorus window {a:.0f}-{b:.0f}s ---")
        print(f"{'idx':>3} {'role':>16} {'name':28} {'medF0':>8} {'note':>5} {'rms dB':>8} {'voiced%':>8}")
        rows = []
        for i in CAND:
            st = stem_by_index(i)
            if not st:
                continue
            f0, rms, vf = median_f0_and_level(st["processed_path"], a, b)
            nm = os.path.basename(st["upload_path"]).split("_",1)[-1].replace("*","")[:28]
            rows.append((i, st["stem_type"], nm, f0, rms, vf))
            print(f"{i:>3} {st['stem_type']:>16} {nm:28} "
                  f"{(f'{f0:.1f}' if f0 else '—'):>8} {note_name(f0):>5} "
                  f"{(f'{rms:.1f}' if rms is not None else '—'):>8} {100*vf:>7.0f}%")
        # spotlight the two named chorus stems
        c_deep = next((r for r in rows if r[0] == 3), None)
        c_oct  = next((r for r in rows if r[0] == 4), None)
        if c_deep and c_oct and c_deep[3] and c_oct[3]:
            semis = 12*np.log2(c_oct[3]/c_deep[3])
            print(f"    idx4 vs idx3:  {semis:+.1f} semitones  "
                  f"({'≈ octave up = falsetto stack' if 9 < semis < 15 else 'NOT a clean octave — investigate'})"
                  f"   level gap {c_oct[4]-c_deep[4]:+.1f} dB (idx4 is {'quieter' if c_oct[4]<c_deep[4] else 'louder'})")


if __name__ == "__main__":
    main()
