#!/usr/bin/env python3
"""
NO-BOOM GUARD TEST for develop_low_end.

The fix must be GAP-DRIVEN, not a fixed bass boost. Proof obligations:

  1. THIN input (base master, sub ~10 dB under target)  -> big lift toward target.
  2. ON-TARGET input (the approved winner itself, whose low-end shape IS the house
     curve)                                              -> near-zero change (no boom).
  3. OVER-FULL input (synthetic, lows pushed ABOVE target) -> NOT lifted; trimmed if
     anything (bounded), never pumped up further.

We measure each low band RELATIVE to the stable 1-4 kHz anchor (the same metric the
engine uses) before and after, and assert the gap to the house target shrinks for the
thin case while the already-full cases are left essentially alone.

Headless-safe: develop_low_end is pure scipy (no pedalboard needed).
"""
import numpy as np, soundfile as sf
import audio_engine as ae

SESS   = "outputs/645b5049-8cf9-468b-812a-439998717519"
WINNER = f"{SESS}/rebuilt/master_lowmatch_full.wav"
BASE   = f"{SESS}/rebuilt/master_delivered_balance.wav"
LOWS   = [(20, 60), (60, 120), (120, 160)]
TGT    = ae.HOUSE_LOW_END_TARGET_REL_DB


def rel_shape(audio, sr):
    """Each low band's level relative to the 1-4 kHz anchor (dB)."""
    mono = audio.mean(0) if audio.ndim == 2 else audio
    anchor = ae._band_rms_db_mono(mono, sr, *ae.LOW_END_ANCHOR_HZ)
    return {b: ae._band_rms_db_mono(mono, sr, *b) - anchor for b in LOWS}, anchor


def load(path):
    x, sr = sf.read(path, always_2d=True)
    return x.T.astype(np.float64), sr   # (ch, N)


def run_case(name, audio, sr):
    before, _ = rel_shape(audio, sr)
    out = ae.develop_low_end(audio, sr, reference_path=None).astype(np.float64)
    after, _ = rel_shape(out, sr)
    print(f"\n[{name}]  band: before_rel -> after_rel  (target)   gap_before -> gap_after")
    res = {}
    for b in LOWS:
        gb = before[b] - TGT[b]; ga = after[b] - TGT[b]
        res[b] = (before[b], after[b], gb, ga)
        print(f"   {str(b):>10}: {before[b]:7.1f} -> {after[b]:7.1f}  ({TGT[b]:+.1f})"
              f"     {gb:+6.1f} -> {ga:+6.1f}")
    return res


def main():
    print("=" * 78)
    print("NO-BOOM GUARD — develop_low_end is gap-driven, not a fixed bass boost")
    print("=" * 78)
    print("house target (low band rel to 1-4kHz anchor):", TGT)

    # ── Case 1: THIN (base master) — expect a real lift in 20-60 & 60-120 ────────
    base, sr = load(BASE)
    r_thin = run_case("THIN  base_delivered_balance", base, sr)

    # ── Case 2: ON-TARGET (the winner itself) — expect near-zero change ──────────
    win, srw = load(WINNER)
    r_full = run_case("FULL  winner (== house curve)", win, srw)

    # ── Case 3: OVER-FULL synthetic — lows pushed ABOVE target, expect no lift ───
    n = int(8.0 * sr); t = np.arange(n) / sr
    rng = np.random.default_rng(7)
    mid = 0.05 * rng.standard_normal(n)                      # ~flat mid for the anchor
    # strong low content well above the target shape
    low = (0.9 * np.sin(2*np.pi*45*t) + 1.0 * np.sin(2*np.pi*90*t)
           + 0.7 * np.sin(2*np.pi*140*t))
    sig = (mid + low).astype(np.float64)
    sig /= (np.max(np.abs(sig)) + 1e-9); sig *= 0.5
    over = np.stack([sig, sig])
    r_over = run_case("OVER  synthetic bass-heavy", over, sr)

    # ── Assertions ───────────────────────────────────────────────────────────────
    print("\n" + "-" * 78)
    fails = []

    # 1) thin: the two boostable bands must move UP meaningfully and the gap must shrink
    for b in [(20, 60), (60, 120)]:
        bef, aft, gb, ga = r_thin[b]
        if not (aft - bef > 3.0 and abs(ga) < abs(gb)):
            fails.append(f"THIN {b}: expected real lift & smaller gap, got "
                         f"{bef:.1f}->{aft:.1f} (gap {gb:+.1f}->{ga:+.1f})")

    # 2) on-target: every band must stay within 1.5 dB (no boom on an already-full mix)
    for b in LOWS:
        bef, aft, gb, ga = r_full[b]
        if abs(aft - bef) > 1.5:
            fails.append(f"FULL {b}: moved {aft-bef:+.1f} dB on an on-target mix (>1.5)")

    # 3) over-full: boostable bands must NOT be pushed further up (trim-only, <=0.5 up)
    for b in [(20, 60), (60, 120)]:
        bef, aft, gb, ga = r_over[b]
        if aft - bef > 0.5:
            fails.append(f"OVER {b}: pumped an already-loud band {aft-bef:+.1f} dB (>0.5)")

    if fails:
        print("FAIL — no-boom guard violated:")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("PASS — develop_low_end lifts the thin mix, leaves the on-target and")
    print("       over-full mixes essentially untouched (gap-driven, no boom).")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
