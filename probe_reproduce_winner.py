#!/usr/bin/env python3
"""
REPRODUCTION TEST — does the one-button app master now land on the bottom Martin
approved in the car (master_lowmatch_full.wav)?

This mirrors EXACTLY what app.py /api/master now does:
  1. measure lead_role_gain_db from the stems (data-driven balance, nudge 0)
  2. run the REAL master_mix (pedalboard via venv) with that gain and the new
     adaptive low-end development ON (default). Session reference_path is None,
     so develop_low_end uses the HOUSE curve = the winner's low-end shape.

No reference is passed (this session has none) — so this is the pure "future
upload, no reference" path: the hardest case, where only the house curve can
rebuild the bottom. If THIS matches the winner, reference-fed uploads only do better.

Writes to rebuilt/ only. Nothing shipped.
"""
import json, numpy as np, soundfile as sf, pyloudnorm as pyln
from scipy.signal import butter, sosfilt
import audio_engine as ae

SESS   = "outputs/645b5049-8cf9-468b-812a-439998717519"
WINNER = f"{SESS}/rebuilt/master_lowmatch_full.wav"
BASE   = f"{SESS}/rebuilt/master_delivered_balance.wav"
OUT    = f"{SESS}/rebuilt/probe_reproduce_winner.wav"

BANDS = [(20, 60), (60, 120), (120, 160), (160, 400), (400, 1000),
         (1000, 4000), (4000, 12000)]


def band_db(x, sr, lo, hi):
    hi = min(hi, sr / 2 - 100)
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return 20 * np.log10(max(np.sqrt(np.mean(sosfilt(sos, x) ** 2)), 1e-12))


def measure(path):
    x, sr = sf.read(path, always_2d=True)
    mono = x.mean(1).astype(np.float64)
    lufs = float(pyln.Meter(sr).integrated_loudness(x))
    peak = 20 * np.log10(max(np.max(np.abs(x)), 1e-12))
    return lufs, peak, [band_db(mono, sr, lo, hi) for lo, hi in BANDS]


def main():
    s = json.load(open(f"{SESS}/session.json"))
    stems = s["stems"]
    stem_paths, stems_meta = [], []
    for st in stems:
        p = st.get("processed_path") or st.get("upload_path")
        stem_paths.append(p)
        stems_meta.append({"stem_type": st.get("stem_type", "instrument"),
                           "original_filename": st.get("original_filename", "")})

    # 1) measure the data-driven lead balance exactly as app.py does
    g, ginfo = ae.compute_lead_role_gain_db(stems, nudge_db=0.0)
    print("measured lead_role_gain_db =", None if g is None else round(g, 2))
    print("   balance info:", {k: (round(v, 2) if isinstance(v, float) else v)
                               for k, v in ginfo.items()})
    params = {} if g is None else {"lead_role_gain_db": g}

    # 2) run the REAL master_mix — low_end_develop defaults ON, no reference => house curve
    print("\nRunning REAL master_mix (pedalboard via venv, low-end develop ON, house curve)...")
    ae.master_mix(stem_paths, OUT, params=params, reference_path=None, stems_meta=stems_meta)
    print("  -> wrote", OUT)

    rows = [("WINNER full (approved)", WINNER),
            ("base delivered_balance", BASE),
            ("APP one-button (NEW)", OUT)]
    hdr = f"{'':24}{'LUFS':>7}{'peak':>7}  " + "".join(f"{f'{lo}-{hi}':>10}" for lo, hi in BANDS)
    print("\n" + hdr)
    data = {}
    for lbl, p in rows:
        lufs, peak, bands = measure(p)
        data[lbl] = (lufs, peak, bands)
        print(f"{lbl:24}{lufs:7.2f}{peak:7.2f}  " + "".join(f"{b:>10.1f}" for b in bands))

    win_l, win_p, win_b = data["WINNER full (approved)"]
    app_l, app_p, app_b = data["APP one-button (NEW)"]
    print(f"\n{'Δ APP - WINNER':24}{app_l-win_l:>+7.2f}{app_p-win_p:>+7.2f}  "
          + "".join(f"{a-w:>+10.1f}" for a, w in zip(app_b, win_b)))

    # PASS criteria — the bottom (the thing Martin heard) must land near the winner,
    # and the master must stay on-spec.
    d_sub  = app_b[0] - win_b[0]            # 20-60
    d_low  = app_b[1] - win_b[1]            # 60-120
    d_ulow = app_b[2] - win_b[2]            # 120-160
    on_lufs = abs(app_l - (-9.5)) <= 1.0
    on_peak = app_p <= -1.0 + 0.2
    low_ok  = abs(d_sub) <= 4.0 and abs(d_low) <= 3.0 and abs(d_ulow) <= 3.5
    print("\nlow-end reproduction (vs winner):  20-60 Δ=%+.1f  60-120 Δ=%+.1f  120-160 Δ=%+.1f"
          % (d_sub, d_low, d_ulow))
    print("on-spec:  LUFS %.2f (%s)   peak %.2f (%s)"
          % (app_l, "ok" if on_lufs else "OFF", app_p, "ok" if on_peak else "OFF"))
    ok = low_ok and on_lufs and on_peak
    print("\n%s  one-button app master reproduces the approved bottom within tolerance"
          % ("PASS" if ok else "FAIL"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
