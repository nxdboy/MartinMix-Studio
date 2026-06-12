#!/usr/bin/env python3
"""
Grounding probe: how far is the app's one-button master_mix from the master Martin
approved in the car (master_lowmatch_full.wav)?

Runs the REAL master_mix (pedalboard present via venv) on the current processed
stems, two ways:
  A) defaults, no reference (exactly what the app does today — session ref is None)
  B) defaults + reference_carinito.wav (turns on reference_spectral_match)

Then measures low bands + LUFS + peak for A, B, the approved winner, the approved
base, and the reference. No files shipped — everything goes to rebuilt/ probes.
"""
import json, numpy as np, soundfile as sf, pyloudnorm as pyln
from scipy.signal import butter, sosfilt
import audio_engine as ae

SESS = "outputs/645b5049-8cf9-468b-812a-439998717519"
REF  = "reference_carinito.wav"
WINNER  = f"{SESS}/rebuilt/master_lowmatch_full.wav"
BASE    = f"{SESS}/rebuilt/master_delivered_balance.wav"
OUT_A   = f"{SESS}/rebuilt/probe_app_master_noref.wav"
OUT_B   = f"{SESS}/rebuilt/probe_app_master_refmatch.wav"

BANDS = [(20, 60), (60, 120), (120, 160), (160, 400), (400, 1000),
         (1000, 4000), (4000, 12000)]


def band_db(x, sr, lo, hi):
    hi = min(hi, sr / 2 - 100)
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, x)
    return 20 * np.log10(max(np.sqrt(np.mean(y * y)), 1e-12))


def measure(path):
    x, sr = sf.read(path, always_2d=True)
    mono = x.mean(1).astype(np.float64)
    lufs = float(pyln.Meter(sr).integrated_loudness(x))
    peak = 20 * np.log10(max(np.max(np.abs(x)), 1e-12))
    bands = [band_db(mono, sr, lo, hi) for lo, hi in BANDS]
    return lufs, peak, bands


def main():
    s = json.load(open(f"{SESS}/session.json"))
    stem_paths, stems_meta = [], []
    for st in s["stems"]:
        p = st.get("processed_path")
        stem_paths.append(p)
        stems_meta.append({"stem_type": st.get("stem_type", "instrument"),
                           "original_filename": st.get("original_filename", "")})

    print("Running REAL master_mix (pedalboard via venv)...")
    ae.master_mix(stem_paths, OUT_A, params={}, reference_path=None, stems_meta=stems_meta)
    print("  A) app default, no reference -> done")
    ae.master_mix(stem_paths, OUT_B, params={}, reference_path=REF, stems_meta=stems_meta)
    print("  B) app + reference_carinito  -> done")

    rows = [
        ("REFERENCE (target)", REF),
        ("WINNER  full (approved)", WINNER),
        ("base delivered_balance", BASE),
        ("A) APP default no-ref", OUT_A),
        ("B) APP + refmatch", OUT_B),
    ]
    hdr = f"{'':26}{'LUFS':>7}{'peak':>7}  " + "".join(f"{f'{lo}-{hi}':>10}" for lo, hi in BANDS)
    print("\n" + hdr)
    data = {}
    for lbl, p in rows:
        lufs, peak, bands = measure(p)
        data[lbl] = bands
        print(f"{lbl:26}{lufs:7.2f}{peak:7.2f}  " + "".join(f"{b:>10.1f}" for b in bands))

    # deltas vs the winner for the two app options
    win = data["WINNER  full (approved)"]
    print(f"\n{'Δ vs WINNER (app should ~0)':26}{'':>7}{'':>7}  " + "".join(f"{f'{lo}-{hi}':>10}" for lo, hi in BANDS))
    for lbl in ("A) APP default no-ref", "B) APP + refmatch"):
        d = [a - w for a, w in zip(data[lbl], win)]
        print(f"{lbl:26}{'':>7}{'':>7}  " + "".join(f"{v:>+10.1f}" for v in d))
    print("\n(negative Δ in 60-120 = app is THINNER than the winner there — the bass Martin missed)")


if __name__ == "__main__":
    main()
