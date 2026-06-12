"""
test_scoring.py — proves the honest scorecard (scoring.py) actually GATES, i.e. it
fixes the exact lie that triggered the rebuild: the old frontend score handed a
clipped, bit-truncated master up to 100/100 on loudness + phase alone.

Proven here:
  1. The SHIPPED Carinito master (true peak +0.94 dBTP, hard-clipped, 16-bit from
     24-bit delivered) HARD-FAILS Technical Safety and the whole score is capped at
     <= 55 — it can NEVER read 90+ again.
  2. The REBUILT master passes Technical Safety (true-peak, no clip, 24-bit) — but
     with NO commercial reference it STILL cannot reach 90+ (you can't certify
     radio-ready blind). Honesty is in the number, not just the text.
  3. The new score ranks the clean rebuild ABOVE the clipped shipped master — the
     opposite of the old loudness-only score, which rated both ~equal/high.
  4. A genuinely strong master + a matching reference CAN reach 90+ — so the scorer
     isn't just uniformly pessimistic; it rewards real quality.
  5. Every category score stays in [0,100] and the scorer is deterministic.

Run:  venv/bin/python test_scoring.py
Exit 0 = all assertions pass.
"""
import os
import json
import tempfile
import numpy as np
import soundfile as sf

import audio_engine as ae
import audit_master as am
import scoring as sc

SID = "645b5049-8cf9-468b-812a-439998717519"
SHIPPED = f"outputs/{SID}/master.wav"
# The canonical rebuilt master = Martin's pick, the clean delivered-balance render.
REBUILT = f"outputs/{SID}/rebuilt/master_delivered_balance.wav"
PROJECT_JSON = f"projects/Carinito_Cover_{SID[:8]}.json"
SR = 44100


def _ctx_real(reference_tilt=None):
    """Context that matches the real Carinito delivery (24-bit, 44.1k, longest
    delivered stem length, a clean alignment verdict, preserved balance)."""
    return {
        'delivered_bit_depth': 24,
        'delivered_sr': 44100,
        'delivered_frames': 9994823,        # longest delivered stem (idx0 guitar)
        'vocal_alignment': {'verdict': 'ALIGNED', 'flags': []},
        'lead_vs_mix_db': 0.0,
        'balance_spread_delivered': 2.83,
        'balance_spread_mixed': 2.83,
        'collisions': 0,
        'target_lufs_range': (-12.0, -8.0),
        'reference_tilt': reference_tilt,
    }


def main():
    passed = failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        flag = "PASS" if cond else "FAIL"
        passed += 1 if cond else 0
        failed += 0 if cond else 1
        print(f"  {flag}  {name}  {detail}")

    print("honest scorecard gating test (Task #2)")

    # ── 1) SHIPPED master must hard-fail technical safety & be capped ────────────
    print("\n1. shipped Carinito master (clipped / 16-bit) must be capped")
    if os.path.exists(SHIPPED):
        card = sc.score_master(SHIPPED, _ctx_real())
        A = card['categories']['technical']
        tp_chk = next(c for c in A['checks'] if c['name'] == 'True peak')
        bd_chk = next(c for c in A['checks'] if c['name'] == 'Bit depth')
        check("technical safety HARD-FAILS", A['hard_fail'] is True,
              f"hard_fail={A['hard_fail']}")
        check("true-peak check FAILS (was +0.94 dBTP)", tp_chk['status'] == 'fail',
              tp_chk['detail'])
        check("bit-depth check FAILS (16-bit from 24-bit)", bd_chk['status'] == 'fail',
              bd_chk['detail'])
        check("technical score is low (<60)", A['score'] < 60, f"A={A['score']}")
        check("OVERALL capped <=55 (cannot read 90+ ever again)", card['overall'] <= 55,
              f"overall={card['overall']}")
        shipped_overall = card['overall']
    else:
        print("   (shipped master missing — skipping, not a failure)")
        shipped_overall = None

    # ── 2) REBUILT master: passes safety, but no reference => cannot reach 90+ ────
    print("\n2. rebuilt master: safe, but uncertifiable without a reference")
    rebuilt_overall = None
    if os.path.exists(REBUILT):
        card = sc.score_master(REBUILT, _ctx_real(reference_tilt=None))
        A = card['categories']['technical']
        D = card['categories']['commercial']
        tp_chk = next(c for c in A['checks'] if c['name'] == 'True peak')
        bd_chk = next(c for c in A['checks'] if c['name'] == 'Bit depth')
        check("technical safety does NOT hard-fail", A['hard_fail'] is False,
              f"hard_fail={A['hard_fail']}")
        check("true-peak check PASSES (now <= -1 dBTP)", tp_chk['status'] == 'pass',
              tp_chk['detail'])
        check("bit-depth check PASSES (24-bit preserved)", bd_chk['status'] == 'pass',
              bd_chk['detail'])
        check("technical score is high (>=85)", A['score'] >= 85, f"A={A['score']}")
        check("commercial readiness capped (no reference)", D.get('capped_no_reference') is True,
              f"D={D['score']}")
        check("OVERALL < 90 without a reference (can't certify blind)", card['overall'] < 90,
              f"overall={card['overall']}")
        check("a 'no reference' gate is reported", any('reference' in g.lower() for g in card['gates']),
              f"{len(card['gates'])} gate(s)")
        rebuilt_overall = card['overall']
    else:
        print("   (rebuilt master missing — run render_rebuild.py first; skipping)")

    # ── 3) new score ranks the clean rebuild ABOVE the clipped shipped master ────
    print("\n3. clean rebuild outranks the clipped shipped master")
    if shipped_overall is not None and rebuilt_overall is not None:
        check("rebuilt overall > shipped overall", rebuilt_overall > shipped_overall,
              f"rebuilt={rebuilt_overall} vs shipped={shipped_overall}")
    else:
        print("   (need both masters — skipping)")

    # ── 4) a genuinely strong master + matching reference CAN reach 90+ ──────────
    print("\n4. strong master + matching reference can reach 90+ (not just pessimistic)")
    rng = np.random.default_rng(5)
    L = rng.standard_normal(SR * 6).astype(np.float64)
    L = ae.bpf(L[None, :], SR, f_hi=16000.0)[0]
    R = 0.7 * L + 0.3 * ae.bpf(rng.standard_normal(SR * 6).astype(np.float64)[None, :],
                               SR, f_hi=16000.0)[0]
    st = np.stack([L, R])
    st *= 10 ** (-2.5 / 20.0) / np.max(np.abs(st))   # sample peak -2.5 dBFS -> true peak safely under -1
    d = tempfile.mkdtemp(prefix="score_perfect_")
    perfect = os.path.join(d, "perfect.wav")
    sf.write(perfect, st.T, SR, subtype='PCM_24')

    mp = am.measure_master(perfect)
    own_tilt = am._relative_tilt(mp['bands'])           # match the reference to itself
    ctx = {
        'delivered_bit_depth': 24, 'delivered_sr': 44100, 'delivered_frames': st.shape[1],
        'vocal_alignment': {'verdict': 'ALIGNED', 'flags': []}, 'lead_vs_mix_db': 0.0,
        'balance_spread_delivered': 2.0, 'balance_spread_mixed': 2.0, 'collisions': 0,
        'target_lufs_range': (mp['lufs'] - 1.0, mp['lufs'] + 1.0),
        'reference_tilt': own_tilt,
    }
    card = sc.score_master(perfect, ctx)
    cats = card['categories']
    check("technical = 100 (objectively clean)", cats['technical']['score'] == 100,
          f"A={cats['technical']['score']}")
    check("commercial NOT capped (reference supplied)",
          cats['commercial'].get('capped_no_reference') is False,
          f"D={cats['commercial']['score']}")
    check("all four lanes >= 80", min(c['score'] for c in cats.values()) >= 80,
          f"min lane={min(c['score'] for c in cats.values())}")
    check("OVERALL reaches 90+ when everything is genuinely strong", card['overall'] >= 90,
          f"overall={card['overall']}")

    # ── 5) ranges + determinism ──────────────────────────────────────────────────
    print("\n5. ranges and determinism")
    card2 = sc.score_master(perfect, ctx)
    check("scorer is deterministic", card2['overall'] == card['overall'],
          f"{card['overall']} == {card2['overall']}")
    in_range = all(0 <= c['score'] <= 100 for c in cats.values()) and 0 <= card['overall'] <= 100
    check("all scores within [0,100]", in_range)

    print(f"\nHONEST SCORECARD TEST: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
