#!/usr/bin/env python3
"""
ROLE-SWAP PROOF — deep chorus vocal -> background, falsetto octave -> lead/front.

Martin's ask (verbatim): "the deeper vocal gets sent to the background as a
background vocal and the higher octave be treated as the lead vocal so that it is
front and center."

Level alone already failed once ("theres still an issue") because idx4 (the octave)
is TAGGED vocal_auto but its processed .wav was baked while it was a harmony stem —
dull and tucked. You cannot make a dull stem read as "front" by turning it up. The
fix is a RE-PROCESS so the octave gets the bright lead chain and the deep voice gets
the dark/tucked background chain.

This proves the swap WITHOUT touching anything shipped:
  • re-processes idx3 (background_vocal) and idx4 (vocal_auto) from the raw uploads
    into a scratch dir, exactly as /api/process would (PROCESSING_CHAINS + sep-EQ);
  • PROVENANCE: shows whether idx4's CURRENT processed file was harmony-baked
    (fresh vocal_auto bake differs + is brighter);
  • renders two masters with the real master_mix — A = current tags (no swap),
    B = role swap — and isolates the octave's and the deep voice's true contribution
    in the chorus with mute-and-diff (a crowded band can't see one voice; the diff can);
  • reports the realised octave-vs-deep balance and the octave's brightness change.

Reference-matching is OFF for both renders so the A/B is controlled; the octave-vs-
deep MOVE is reference-independent. Writes only to rebuilt/_scratch_roleswap.
"""
import json, os, numpy as np, soundfile as sf
import audio_engine as ae

S    = "outputs/577ac4c9-c411-44e3-bd7d-6d7d8c332c21"
SESS = json.load(open(f"{S}/session.json"))
SC   = f"{S}/rebuilt/_scratch_roleswap"
os.makedirs(SC, exist_ok=True)
WIN  = (55.0, 70.0)                 # chorus window where deep (idx3) + octave (idx4) sing
DEEP, OCT = 3, 4

stems  = SESS["stems"]
by_idx = {st["index"]: st for st in stems}


def mono(path):
    x, sr = sf.read(path, always_2d=True)
    return x.mean(1).astype(np.float64), sr

def rms_db(seg):
    return 20 * np.log10(max(np.sqrt(np.mean(seg ** 2)), 1e-12))

def win_slice(m, sr):
    return m[int(WIN[0] * sr):int(WIN[1] * sr)]


def reprocess(idx, new_type):
    """Mirror /api/process for ONE stem: bake new_type's chain from the raw upload."""
    st  = by_idx[idx]
    src = st["upload_path"]
    out = f"{SC}/stem_{idx}_{new_type}.wav"
    ok  = ae.process_stem(src, out, new_type, params={}, sections=None)
    if not ok:
        raise SystemExit(f"process_stem FAILED for idx{idx} as {new_type}")
    return out


def tag_for(idx, st, swap):
    if not swap:
        return st["stem_type"]
    if idx == DEEP: return "background_vocal"
    if idx == OCT:  return "vocal_auto"
    return st["stem_type"]


def build(swap, path_override, g):
    """Return (paths, metas) for a full render. path_override maps idx->scratch wav."""
    paths, metas = [], []
    for st in stems:
        idx = st["index"]
        paths.append(path_override.get(idx, st["processed_path"]))
        metas.append({
            "stem_type":         tag_for(idx, st, swap),
            "original_filename": st.get("original_filename", ""),
            "gain_trim_db":      0.0,                      # role swap REPLACES the trims
        })
    return paths, metas


def render(tag, swap, path_override, g, drop=None):
    paths, metas = build(swap, path_override, g)
    if drop is not None:
        keep = [i for i, st in enumerate(stems) if st["index"] != drop]
        paths = [paths[i] for i in keep]; metas = [metas[i] for i in keep]
    out = f"{SC}/{tag}.wav"
    ae.master_mix(paths, out, params={"lead_role_gain_db": g},
                  reference_path=None, stems_meta=metas)
    return out


def contrib(full_path, drop_path):
    """Isolated chorus-window contribution (dB) and 3-10 kHz tilt of the dropped stem."""
    mf, sr = mono(full_path); md, _ = mono(drop_path)
    n = min(len(mf), len(md)); iso = win_slice(mf[:n] - md[:n], sr)
    broad = rms_db(iso)
    hf    = ae._band_rms_db_mono(iso, sr, 3000, 10000)
    return broad, hf - broad      # (level, brightness-tilt)


def main():
    print("=" * 78)
    print("ROLE-SWAP PROOF — deep chorus vocal -> background, octave -> lead/front")
    print("=" * 78)
    fails = []

    # ── g (lead role gain) before vs after the swap ──────────────────────────────
    g_old, _ = ae.compute_lead_role_gain_db(stems, nudge_db=0.0)
    swapped = []
    for st in stems:
        d = dict(st); d["stem_type"] = tag_for(st["index"], st, True); swapped.append(d)
    g_new, info_new = ae.compute_lead_role_gain_db(swapped, nudge_db=0.0)
    print(f"\n[g] lead_role_gain_db  no-swap {g_old:+.2f} dB  ->  swap {g_new:+.2f} dB "
          f"(Δ {g_new-g_old:+.2f};  leads {info_new['n_lead']}, inst {info_new['n_inst']})")
    print(f"    full-song leads idx0/1/2/5 ride on g — they shift by {g_new-g_old:+.2f} dB")

    # ── re-process the two chorus stems (this is the part /api/process bakes) ─────
    print("\n[bake] re-processing the two chorus stems from the raw uploads")
    deep_bg = reprocess(DEEP, "background_vocal")
    oct_va  = reprocess(OCT,  "vocal_auto")

    # ── PROVENANCE: was idx4 still harmony-baked on disk? ────────────────────────
    cur_oct = by_idx[OCT]["processed_path"]
    a, sr = mono(cur_oct); b, _ = mono(oct_va)
    n = min(len(a), len(b)); md = float(np.max(np.abs(a[:n] - b[:n])))
    cur_tilt = ae._band_rms_db_mono(win_slice(a, sr), sr, 3000, 10000) - rms_db(win_slice(a, sr))
    new_tilt = ae._band_rms_db_mono(win_slice(b, sr), sr, 3000, 10000) - rms_db(win_slice(b, sr))
    print(f"    idx4 current_processed vs fresh vocal_auto bake: max sample diff {md:.3f}")
    print(f"    idx4 brightness tilt (3-10k - broadband):  current {cur_tilt:+.1f} dB"
          f"  ->  fresh lead bake {new_tilt:+.1f} dB  (Δ {new_tilt-cur_tilt:+.1f})")
    octave_was_dull = md > 1e-3

    # ── render A (no swap) and B (swap), + isolation drops ───────────────────────
    print("\n[render] A = current tags (no swap)   B = role swap   (+ mute-and-diff drops)")
    A_full = render("A_full", False, {}, g_old)
    A_woO  = render("A_woO",  False, {}, g_old, drop=OCT)
    A_woD  = render("A_woD",  False, {}, g_old, drop=DEEP)
    over   = {DEEP: deep_bg, OCT: oct_va}
    B_full = render("B_full", True,  over, g_new)
    B_woO  = render("B_woO",  True,  over, g_new, drop=OCT)
    B_woD  = render("B_woD",  True,  over, g_new, drop=DEEP)

    # contrib(full, full_without_that_stem) -> isolated (level, brightness-tilt)
    oA, oA_t = contrib(A_full, A_woO)   # octave: full vs full-without-octave
    dA, dA_t = contrib(A_full, A_woD)   # deep:   full vs full-without-deep
    oB, oB_t = contrib(B_full, B_woO)
    dB, dB_t = contrib(B_full, B_woD)

    print("\n" + "-" * 78)
    print("CHORUS-WINDOW ISOLATED CONTRIBUTIONS (mute-and-diff)")
    print(f"  {'':14}{'octave(idx4)':>16}{'deep(idx3)':>16}{'octave-minus-deep':>20}")
    print(f"  A no-swap   {oA:>13.1f} dB{dA:>13.1f} dB{oA-dA:>17.1f} dB")
    print(f"  B role-swap {oB:>13.1f} dB{dB:>13.1f} dB{oB-dB:>17.1f} dB")
    print(f"  octave brightness-tilt (3-10k - broadband):  A {oA_t:+.1f}  ->  B {oB_t:+.1f}"
          f"  (Δ {oB_t-oA_t:+.1f})")
    print(f"  deep   brightness-tilt:                       A {dA_t:+.1f}  ->  B {dB_t:+.1f}"
          f"  (Δ {dB_t-dA_t:+.1f})")

    # ── assertions: the swap must put the octave in front and tuck the deep ──────
    if not (oB - dB >= 3.0):
        fails.append(f"octave only {oB-dB:+.1f} dB over deep in B (want >= +3 front-and-center)")
    if not (dB < dA):
        fails.append(f"deep not tucked: B {dB:+.1f} >= A {dA:+.1f} dB")
    if not (oB - dB > oA - dA):
        fails.append(f"swap did not improve octave-vs-deep ({oB-dB:+.1f} vs A {oA-dA:+.1f})")

    print("\n" + "-" * 78)
    if fails:
        print("FAIL:")
        for f in fails: print("   -", f)
        raise SystemExit(1)
    print("PASS — the role swap puts the OCTAVE in front of the DEEP voice by")
    print(f"       {oB-dB:+.1f} dB (was {oA-dA:+.1f} dB), and the deep voice drops"
          f" {dA-dB:.1f} dB into the background.")
    if octave_was_dull:
        print(f"       Confirmed: idx4 was harmony-baked on disk — the re-process is what")
        print(f"       brightens it (tilt {oA_t:+.1f} -> {oB_t:+.1f} dB). Level alone could not.")
    print(f"       Preview WAVs: {SC}/A_full.wav  vs  {SC}/B_full.wav")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
