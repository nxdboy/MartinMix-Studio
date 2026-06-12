#!/usr/bin/env python3
"""
Build reference-matched master CANDIDATES from the DELIVERED master
(tight vocal, zero delay) + the reference's tonal balance.

Two variants so Martin picks the low end by ear:
  FULL    — faithful matcher (sub +6, bass +5.8): closest to reference tilt
  MUSICAL — restrained sub (+3) / bass (+4.5): weight without boom
Both: app's own band-EQ engine, then normalize to ref LUFS, then OUR -1.0 dBTP
ceiling (NOT the matcher's +0.5 bug). Width left unchanged. Vocal space is
inherited tight from the delivered master (the delay fix), not re-touched.
"""
import numpy as np, soundfile as sf, librosa
import pyloudnorm as pyln
import reference_master as rm
import audit_master as am

MIX = "outputs/645b5049-8cf9-468b-812a-439998717519/rebuilt/master_delivered_balance.wav"
REF = "reference_carinito.wav"
OUTDIR = "outputs/645b5049-8cf9-468b-812a-439998717519/rebuilt"
TARGET_LUFS = -9.5
CEILING_DBTP = -1.0

GAINS = {
    "FULL":    {"sub": +6.0, "bass": +5.8, "low_mids": +0.7, "low_mids_high": +0.7,
                "mids": -1.8, "high_mids_low": -1.1, "high_mids": 0.0,
                "presence": -1.5, "brilliance": +1.9, "air": -1.3},
    "MUSICAL": {"sub": +3.0, "bass": +4.5, "low_mids": +0.7, "low_mids_high": +0.7,
                "mids": -1.8, "high_mids_low": -1.1, "high_mids": 0.0,
                "presence": -1.5, "brilliance": +1.9, "air": -1.3},
}


def loudness(audio, sr):
    return float(pyln.Meter(sr).integrated_loudness(audio))


def render(name, gains, mix, sr):
    eq = rm._apply_band_eq(mix, sr, gains)
    g = TARGET_LUFS - loudness(eq, sr)
    eq = eq * (10 ** (g / 20.0))
    out = rm._true_peak_limit(eq, CEILING_DBTP, sr)
    path = f"{OUTDIR}/master_refmatch_{name.lower()}.wav"
    sf.write(path, out, sr, subtype="PCM_24")
    return path


def main():
    mix, sr = sf.read(MIX, always_2d=False)
    print(f"source: delivered master {sr}Hz {mix.shape[0]/sr:.1f}s (tight vocal, no delay)\n")
    rows = []
    # reference + source baselines
    for label, path in [("REFERENCE", REF), ("delivered (source)", MIX)]:
        m = am.measure_master(path)
        rows.append((label, m))
    for name, gains in GAINS.items():
        p = render(name, gains, mix, sr)
        m = am.measure_master(p)
        rows.append((f"refmatch {name}", m))
        print(f"wrote {p}")

    def tilt(m):
        return am._relative_tilt(m["bands"])
    bands = ["sub", "low", "low_mid", "mid", "presence", "brilliance", "air"]
    print("\n" + "=" * 78)
    print(f"{'track':20} {'LUFS':>7} {'dBTP':>7} {'crest':>6} {'PLR':>6}")
    print("-" * 78)
    f = lambda v: f"{v:7.2f}" if isinstance(v, (int, float)) else f"{str(v):>7}"
    for label, m in rows:
        print(f"{label:20} {f(m['lufs'])} {f(m['true_peak_dbtp'])} {f(m['crest_db'])} {f(m['plr_db'])}")
    print("\nrelative tilt (dB vs own mid) — how close each gets to REFERENCE:")
    print(f"{'track':20} " + " ".join(f"{b:>9}" for b in bands))
    reftilt = None
    for label, m in rows:
        t = tilt(m)
        if label == "REFERENCE":
            reftilt = t
        print(f"{label:20} " + " ".join(f"{t.get(b,0):+9.1f}" for b in bands))
    print("\nΔ-to-reference (refmatch minus ref; ~0 = matched):")
    for label, m in rows:
        if "refmatch" not in label:
            continue
        t = tilt(m)
        print(f"{label:20} " + " ".join(f"{t.get(b,0)-reftilt.get(b,0):+9.1f}" for b in bands))


if __name__ == "__main__":
    main()
