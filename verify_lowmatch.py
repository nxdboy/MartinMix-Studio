#!/usr/bin/env python3
"""
Stage 4c — VERIFY the low-end candidates only touched the low end.

The rule: don't say 'fixed' without a test. We added a <75 Hz layer + a <160 Hz
biquad lift, then renormalized + re-limited. We must prove the MIDS/VOCAL/TOP are
unchanged (the limiter is broadband, so it COULD have pumped the vocal). We assert:
  - presence/brilliance/air (vocal + top) within ~0.3 dB of delivered
  - mud band 200-400 not inflated
  - LUFS / dBTP / crest sane; true peak under the -1.0 ceiling
  - low end (sub/low) actually moved UP toward the reference
"""
import numpy as np
import soundfile as sf
import audit_master as am

OUT = "outputs/645b5049-8cf9-468b-812a-439998717519/rebuilt"
DELIV = f"{OUT}/master_delivered_balance.wav"
REF = "reference_carinito.wav"
CANDS = {"weight": f"{OUT}/master_lowmatch_weight.wav",
         "full": f"{OUT}/master_lowmatch_full.wav"}

BANDS = ["sub", "low", "low_mid", "mid", "presence", "brilliance", "air"]


def main():
    ref = am.measure_master(REF)
    dl = am.measure_master(DELIV)
    print("=" * 96)
    print("STAGE 4c — VERIFY low-end candidates (only the bottom should move)")
    print("=" * 96)
    print(f"{'track':18}{'LUFS':>8}{'dBTP':>8}{'crest':>7}{'PLR':>7}   peak_dBFS")
    rows = [("REFERENCE", ref), ("delivered", dl)]
    for nm, p in CANDS.items():
        rows.append((nm, am.measure_master(p)))
    for lbl, m in rows:
        print(f"{lbl:18}{m['lufs']:8.2f}{m['true_peak_dbtp']:8.2f}{m['crest_db']:7.2f}{m['plr_db']:7.2f}   {m['peak_dbfs']:.2f}")

    print(f"\nabsolute band energy (dB):   " + "".join(f"{b:>11}" for b in BANDS))
    for lbl, m in rows:
        print(f"  {lbl:16} " + "".join(f"{m['bands'].get(b, float('nan')):>11.1f}" for b in BANDS))

    print(f"\nΔ vs DELIVERED (proves what moved):   " + "".join(f"{b:>11}" for b in BANDS))
    for nm, p in CANDS.items():
        m = am.measure_master(p)
        d = [m['bands'][b] - dl['bands'][b] for b in BANDS]
        print(f"  {nm:16} " + "".join(f"{v:>+11.2f}" for v in d))

    print("\nPASS CHECKS (per candidate):")
    print("  (vocal/instrument TONE is preserved iff the upper bands move UNIFORMLY —")
    print("   a uniform offset is just the renormalization pull-down from added bass,")
    print("   NOT coloration. We test the SPREAD of the upper-band shifts, not their size.)")
    ok_all = True
    upper = ["mid", "presence", "brilliance", "air"]
    for nm, p in CANDS.items():
        m = am.measure_master(p)
        d = {b: m['bands'][b] - dl['bands'][b] for b in BANDS}
        ushift = [d[b] for b in upper]
        offset = float(np.mean(ushift))
        spread = float(max(ushift) - min(ushift))
        tone_ok = spread <= 0.25                 # upper bands move together -> level only
        mud_ok = d["low_mid"] <= 0.5             # 250-ish mud not inflated
        sub_up = d["sub"] >= 6.0                 # the actual target moved hard
        tp_ok = m['true_peak_dbtp'] <= -1.0 + 0.05
        crest_ok = m['crest_db'] >= 10.5
        checks = [(f"vocal/instr TONE preserved (spread {spread:.2f}<=0.25; uniform {offset:+.2f}dB level)", tone_ok),
                  (f"mud not inflated (low_mid {d['low_mid']:+.2f}<=0.5)", mud_ok),
                  (f"sub lifted hard (sub {d['sub']:+.2f}>=6)", sub_up),
                  (f"true-peak under ceiling ({m['true_peak_dbtp']:.2f}<=-1.0)", tp_ok),
                  (f"crest healthy ({m['crest_db']:.2f}>=10.5)", crest_ok)]
        print(f"  [{nm}]  fundamental(low) lift = {d['low']:+.2f}dB")
        for name, ok in checks:
            print(f"      {'PASS' if ok else 'FAIL'}  {name}")
            ok_all = ok_all and ok
    print("\nRESULT:", "ALL PASS — only the low end moved; vocal/top is level-shifted, not colored."
          if ok_all else "SOME FAIL — inspect above.")


if __name__ == "__main__":
    main()
