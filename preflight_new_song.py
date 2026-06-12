#!/usr/bin/env python3
"""
PRE-FLIGHT for the new song (session 577ac4c9) BEFORE Martin commits the master.

Mirrors exactly what app.py /api/master now does (measure lead balance, render with
adaptive low-end develop, no reference => house curve), but writes to rebuilt/ so the
shipped master.wav is never touched.

Adds a guard the app doesn't have: the lead is split into SECTION stems (verse /
pre-chorus / chorus / bridge). Those must share the song's t=0, otherwise summing
them stacks the sections on top of each other. We check the 4 pure section leads for
time overlap — if they're properly arranged they barely overlap; heavy overlap = a
misaligned export that would wreck the master regardless of any balance fix.
"""
import json, os, numpy as np, soundfile as sf, pyloudnorm as pyln
from scipy.signal import butter, sosfilt
import audio_engine as ae

S    = "outputs/577ac4c9-c411-44e3-bd7d-6d7d8c332c21"
SESS = json.load(open(f"{S}/session.json"))
OUT  = f"{S}/rebuilt/preflight_master.wav"
os.makedirs(f"{S}/rebuilt", exist_ok=True)

BANDS = [(20, 60), (60, 120), (120, 160), (160, 400), (400, 1000),
         (1000, 4000), (4000, 12000)]
PURE_SECTION_LEADS = {1, 2, 3, 5}   # exclude idx0 (the harmony double, overlaps by design)


def band_db(x, sr, lo, hi):
    hi = min(hi, sr / 2 - 100)
    return 20 * np.log10(max(np.sqrt(np.mean(sosfilt(butter(4, [lo, hi], btype="band", fs=sr, output="sos"), x) ** 2)), 1e-12))


def active_mask(path, hop=0.25, rel_db=35.0):
    """Per-frame active mask (RMS within rel_db of the stem's own peak frame)."""
    x, sr = sf.read(path, always_2d=True)
    m = x.mean(1).astype(np.float64)
    h = int(hop * sr); n = len(m) // h
    if n == 0: return np.array([]), hop
    frames = m[:n * h].reshape(n, h)
    rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
    thr = rms.max() * (10 ** (-rel_db / 20))
    return rms > thr, hop


def main():
    print("=" * 80)
    print("PRE-FLIGHT — new song (14 stems), no reference => house low-end curve")
    print("=" * 80)

    # ── 1. section-lead time alignment ──────────────────────────────────────────
    print("\n[1] SECTION-LEAD ALIGNMENT (do the verse/chorus/bridge leads share t=0?)")
    masks = {}
    maxlen = 0
    for st in SESS["stems"]:
        if st["index"] in PURE_SECTION_LEADS:
            mk, hop = active_mask(st["processed_path"])
            masks[st["index"]] = mk
            maxlen = max(maxlen, len(mk))
            nm = os.path.basename(st["upload_path"]).split("_", 1)[-1].replace("*", "")[:26]
            if mk.size:
                act = np.where(mk)[0]
                print(f"    idx{st['index']} {nm:26} active {act[0]*hop:6.1f}s -> {act[-1]*hop:6.1f}s  "
                      f"({100*mk.mean():4.0f}% of its length)")
    # pad masks, count frames where 2+ section leads are simultaneously active
    P = np.zeros((len(masks), maxlen), dtype=bool)
    for i, mk in enumerate(masks.values()):
        P[i, :len(mk)] = mk
    simul = P.sum(0)
    any_active = (simul >= 1).sum()
    overlap2 = (simul >= 2).sum()
    ov_frac = (overlap2 / any_active) if any_active else 0.0
    print(f"    -> frames with 2+ section leads active: {100*ov_frac:.1f}% of active time")
    if ov_frac < 0.15:
        print("    -> OK: section leads are largely time-disjoint (properly arranged, shared t=0)")
        align_ok = True
    elif ov_frac < 0.40:
        print("    -> CAUTION: moderate overlap — could be intentional doubling or slight misalignment")
        align_ok = True
    else:
        print("    -> WARNING: heavy overlap — section leads may be misaligned (not sharing song t=0)")
        align_ok = False

    # ── 2. data-driven lead balance (exactly what the app computes) ──────────────
    print("\n[2] LEAD BALANCE (what /api/master will measure & apply)")
    g, info = ae.compute_lead_role_gain_db(SESS["stems"], nudge_db=0.0)
    for k in ("n_lead", "n_inst", "delivered_lead", "delivered_inst", "processed_lead",
              "processed_inst", "delivered_rel", "processed_rel", "g"):
        v = info.get(k)
        print(f"    {k:16} = {round(v,2) if isinstance(v,float) else v}")
    print(f"    -> measured lead_role_gain_db = {None if g is None else round(g,2)} dB "
          f"(engine static default would be +8.0)")

    # ── 3. render the REAL master to rebuilt/ (mirrors the app) ──────────────────
    print("\n[3] RENDER preview master (pedalboard via venv, low-end develop ON)")
    stem_paths = [st["processed_path"] for st in SESS["stems"]]
    stems_meta = [{"stem_type": st["stem_type"], "original_filename": st.get("original_filename", ""),
                   "gain_trim_db": st.get("gain_trim_db", 0.0)}
                  for st in SESS["stems"]]
    params = {} if g is None else {"lead_role_gain_db": g}
    ae.master_mix(stem_paths, OUT, params=params, reference_path=None, stems_meta=stems_meta)
    print("    -> wrote", OUT)

    # ── 4. measure the master ───────────────────────────────────────────────────
    x, sr = sf.read(OUT, always_2d=True)
    mono = x.mean(1).astype(np.float64)
    lufs = float(pyln.Meter(sr).integrated_loudness(x))
    peak = 20 * np.log10(max(np.max(np.abs(x)), 1e-12))
    anchor = ae._band_rms_db_mono(mono, sr, *ae.LOW_END_ANCHOR_HZ)
    print("\n[4] MASTER MEASUREMENTS")
    print(f"    LUFS {lufs:.2f}   peak {peak:.2f} dBFS")
    print(f"    {'band':>10}{'abs dB':>9}{'rel-anchor':>12}{'house tgt':>11}")
    for lo, hi in BANDS:
        ab = band_db(mono, sr, lo, hi); rel = ab - anchor
        tgt = ae.HOUSE_LOW_END_TARGET_REL_DB.get((lo, hi))
        ts = f"{tgt:+.1f}" if tgt is not None else "   ·"
        print(f"    {f'{lo}-{hi}':>10}{ab:>9.1f}{rel:>12.1f}{ts:>11}")

    # ── verdict ─────────────────────────────────────────────────────────────────
    on_lufs = abs(lufs - (-9.5)) <= 1.2
    on_peak = peak <= -1.0 + 0.2
    print("\n" + "-" * 80)
    print("on-spec:  LUFS %s   peak %s   |   alignment %s   |   balance %s" % (
        "OK" if on_lufs else f"OFF({lufs:.1f})",
        "OK" if on_peak else f"OFF({peak:.1f})",
        "OK" if align_ok else "WARN",
        "measured" if g is not None else "FELL BACK TO DEFAULT"))
    print("preview master:", OUT)


if __name__ == "__main__":
    main()
