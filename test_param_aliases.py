#!/usr/bin/env python3
"""
v10 param-alias PROOF (offline, no API, no pedalboard required).

Root cause of "Nova says it fixed it but nothing changed": Nova's documented DSP
keys did not match the keys the engine reads. app.py passes params straight
through with no aliasing, so a key like `de_essing_threshold_db` was silently
dropped and the de-esser kept its default — the "fix" never touched the audio.

These tests assert the alias layer (_normalize_param_aliases) both:
  A. rewrites legacy/Nova keys to engine keys (unit level), and
  B. actually CONNECTS — a legacy key passed into process_lead_vocal reaches the
     real engine stage with the requested value (behavioural, via monkeypatch).
"""
import numpy as np
import audio_engine as ae

SR = 44100


def sig():
    n = SR  # 1 s is enough; these tests don't measure loudness
    t = np.arange(n) / SR
    m = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return np.stack([m, m])  # (2, N)


def main():
    print("=" * 84)
    print("v10 PARAM-ALIAS PROOF — Nova's documented keys reach the engine")
    print("=" * 84)
    fails = []

    # ── A. unit: normalizer maps legacy -> canonical ─────────────────────────
    cases = [
        ("legacy de-ess key",
         {'de_essing_threshold_db': -20},
         {'deess_threshold_db': -20}),
        ("legacy reverb predelay key",
         {'reverb_predelay_s': 0.02},
         {'reverb_pre_delay_s': 0.02}),
        ("canonical key wins over legacy",
         {'de_essing_threshold_db': -20, 'deess_threshold_db': -14},
         {'deess_threshold_db': -14}),
        ("unrelated keys pass through",
         {'reverb_wet': 0.2, 'eq_air_db': 3.5},
         {'reverb_wet': 0.2, 'eq_air_db': 3.5}),
    ]
    print("\n[A] _normalize_param_aliases mapping:")
    for label, inp, expect in cases:
        got = ae._normalize_param_aliases(inp)
        ok = got == expect
        print(f"    {'PASS' if ok else 'FAIL'}  {label}: {inp} -> {got}")
        if not ok:
            fails.append(f"alias map: {label} gave {got}, expected {expect}")

    # idempotent
    once = ae._normalize_param_aliases({'de_essing_threshold_db': -20, 'reverb_predelay_s': 0.02})
    twice = ae._normalize_param_aliases(once)
    ok_idem = once == twice
    print(f"    {'PASS' if ok_idem else 'FAIL'}  idempotent: {once} == {twice}")
    if not ok_idem:
        fails.append("alias map not idempotent")

    # input not mutated
    src = {'de_essing_threshold_db': -20}
    _ = ae._normalize_param_aliases(src)
    ok_pure = src == {'de_essing_threshold_db': -20}
    print(f"    {'PASS' if ok_pure else 'FAIL'}  pure (input dict untouched): {src}")
    if not ok_pure:
        fails.append("alias map mutated its input")

    # ── B. behavioural: legacy key reaches the real engine stage ─────────────
    print("\n[B] legacy key reaches the engine stage with the requested value:")

    # de-esser threshold via legacy `de_essing_threshold_db`
    cap = {}
    orig_deess = ae.deess

    def fake_deess(audio, sr, threshold_db=-18.0, frequency_hz=6000.0, **kw):
        cap['threshold_db'] = threshold_db
        return audio

    ae.deess = fake_deess
    try:
        ae.process_lead_vocal(sig(), SR, {'de_essing_threshold_db': -25.0})
    finally:
        ae.deess = orig_deess
    ok_deess = abs(cap.get('threshold_db', 0) - (-25.0)) < 1e-9
    print(f"    {'PASS' if ok_deess else 'FAIL'}  de_essing_threshold_db=-25 -> "
          f"deess got threshold_db={cap.get('threshold_db')}")
    if not ok_deess:
        fails.append("legacy de_essing_threshold_db did not reach deess()")

    # reverb pre-delay via legacy `reverb_predelay_s`
    cap2 = {}
    orig_rev = ae.professional_reverb

    def fake_reverb(audio, sr, bpm=120.0, room_size=0.15, wet=0.0,
                    pre_delay_s=0.012, width=0.6, smooth=False, **kw):
        cap2['pre_delay_s'] = pre_delay_s
        return audio

    ae.professional_reverb = fake_reverb
    try:
        ae.process_lead_vocal(sig(), SR, {'reverb_wet': 0.2, 'reverb_predelay_s': 0.05})
    finally:
        ae.professional_reverb = orig_rev
    ok_rev = abs(cap2.get('pre_delay_s', 0) - 0.05) < 1e-9
    print(f"    {'PASS' if ok_rev else 'FAIL'}  reverb_predelay_s=0.05 -> "
          f"reverb got pre_delay_s={cap2.get('pre_delay_s')}")
    if not ok_rev:
        fails.append("legacy reverb_predelay_s did not reach professional_reverb()")

    print("\n" + "=" * 84)
    if fails:
        print("RESULT: FAIL —")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("RESULT: ALL PASS — legacy/Nova param keys now connect to the engine.")


if __name__ == "__main__":
    main()
