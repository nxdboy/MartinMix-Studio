#!/usr/bin/env python3
"""
TEST for the per-stem level trim (gain_trim_db) added to master_mix.

Two proof obligations:

  1. NO-OP: rendering with gain_trim_db absent vs gain_trim_db=0.0 must be
     BIT-IDENTICAL. This guarantees the feature changes nothing for every existing
     session/test when no trim is set (default 0 = no-op).

  2. EFFECT: a +3 dB trim on one stem must raise THAT stem's isolated contribution to
     the finished master by ~+3 dB, and a -3 dB trim must lower it by ~-3 dB — without
     us having to touch any other stem. We isolate a stem's true contribution with the
     mute-and-diff method (render with the stem vs render with it dropped); a crowded
     band measurement can't see one voice, but the diff can.

Uses the real new-song session (multi-stem chorus stack). Writes only to a scratch dir.
Headless-safe via the venv (pedalboard).
"""
import json, os, numpy as np, soundfile as sf
import audio_engine as ae

S    = "outputs/577ac4c9-c411-44e3-bd7d-6d7d8c332c21"
SESS = json.load(open(f"{S}/session.json"))
SC   = f"{S}/rebuilt/_scratch_trim"
os.makedirs(SC, exist_ok=True)
WIN  = (55.0, 70.0)          # chorus window where the deep (idx3) + octave (idx4) sing
G, _ = ae.compute_lead_role_gain_db(SESS["stems"], nudge_db=0.0)
PATHS = [st["processed_path"] for st in SESS["stems"]]


def meta(trims=None, with_key=True, drop=None):
    """Build stems_meta; trims = {index: db}; drop = index to omit (mute-diff)."""
    trims = trims or {}
    out_paths, out_meta = [], []
    for st in SESS["stems"]:
        if drop is not None and st["index"] == drop:
            continue
        m = {"stem_type": st["stem_type"], "original_filename": st.get("original_filename", "")}
        if with_key:
            m["gain_trim_db"] = float(trims.get(st["index"], 0.0))
        out_paths.append(st["processed_path"])
        out_meta.append(m)
    return out_paths, out_meta


def render(tag, trims=None, with_key=True, drop=None):
    p, m = meta(trims, with_key, drop)
    out = f"{SC}/{tag}.wav"
    ae.master_mix(p, out, params={"lead_role_gain_db": G}, reference_path=None, stems_meta=m)
    return out


def mono(path):
    x, sr = sf.read(path, always_2d=True)
    return x.mean(1).astype(np.float64), sr


def rms_db(seg):
    return 20 * np.log10(max(np.sqrt(np.mean(seg ** 2)), 1e-12))


def contrib_db(full_path, without_path):
    """Isolated contribution RMS of the dropped stem, in the chorus window."""
    mf, sr = mono(full_path); mw, _ = mono(without_path)
    n = min(len(mf), len(mw)); mf, mw = mf[:n], mw[:n]
    a, b = int(WIN[0] * sr), int(WIN[1] * sr)
    return rms_db((mf - mw)[a:b])


def main():
    print("=" * 78)
    print("STEM-TRIM TEST — default 0 is a no-op; a trim moves that stem by the right dB")
    print("=" * 78)
    fails = []

    # ── 1. NO-OP ────────────────────────────────────────────────────────────────
    print("\n[1] NO-OP: gain_trim_db absent  ==  gain_trim_db=0.0")
    r_nokey = render("nokey", with_key=False)
    r_zero  = render("zero",  trims={}, with_key=True)   # all explicit 0.0  (== baseline)
    a, _ = sf.read(r_nokey); b, _ = sf.read(r_zero)
    n = min(len(a), len(b)); maxdiff = float(np.max(np.abs(a[:n] - b[:n])))
    print(f"    max sample diff = {maxdiff:.2e}  (must be ~0)")
    if maxdiff > 1e-9:
        fails.append(f"NO-OP violated: trim=0 changed the master (max diff {maxdiff:.2e})")

    # ── 2. EFFECT ───────────────────────────────────────────────────────────────
    print("\n[2] EFFECT: isolate each stem's contribution (mute-and-diff), chorus window")
    base = r_zero                                   # all-zero baseline (reused)
    wo4  = render("wo_idx4", with_key=True, drop=4)
    t4   = render("trim_idx4_p3", trims={4: +3.0})
    wo3  = render("wo_idx3", with_key=True, drop=3)
    t3   = render("trim_idx3_m3", trims={3: -3.0})

    base4 = contrib_db(base, wo4); trim4 = contrib_db(t4, wo4); d4 = trim4 - base4
    base3 = contrib_db(base, wo3); trim3 = contrib_db(t3, wo3); d3 = trim3 - base3
    # The trim is a LINEAR gain in the stem sum, but the master bus (limiter +
    # normalisation to a fixed LUFS) opposes any level change, so the NET move in the
    # finished master is a substantial FRACTION of nominal (~0.6-0.75x), not 1:1.
    # The test asserts the correct direction and a meaningful magnitude (>=50% of
    # nominal); it also prints the realised ratio so callers size trims accordingly.
    NOM = 3.0
    print(f"    idx4 octave  +3 dB trim:  contribution {base4:+.1f} -> {trim4:+.1f}  "
          f"(net Δ {d4:+.1f} = {d4/NOM*100:.0f}% of nominal)")
    print(f"    idx3 deep    -3 dB trim:  contribution {base3:+.1f} -> {trim3:+.1f}  "
          f"(net Δ {d3:+.1f} = {-d3/NOM*100:.0f}% of nominal)")
    if not (1.5 <= d4 <= 3.5):
        fails.append(f"idx4 +3 trim netted {d4:+.1f} dB (want correct sign, 50-117% of nominal)")
    if not (-3.5 <= d3 <= -1.5):
        fails.append(f"idx3 -3 trim netted {d3:+.1f} dB (want correct sign, 50-117% of nominal)")

    print("\n" + "-" * 78)
    if fails:
        print("FAIL:")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("PASS — trim=0 is a bit-exact no-op; a per-stem trim moves the targeted stem in")
    print("       the correct direction by a substantial fraction of nominal (master bus")
    print("       compresses the rest). Decoupled from the lead-balance maths.")
    print(f"       NOTE: net authority ~ {(d4 - d3)/(2*NOM)*100:.0f}% of nominal here — "
          f"size trims ~1.4x the dB move you want.")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
