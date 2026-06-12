#!/usr/bin/env python3
"""
v10 fan-fix PROOF (offline, no API, no pedalboard required).

Martin's complaint: Nova claims it's fixing the voice, but the lead still sounds
like "singing through a fan." The fan is ADT doubling (vocal_stereo_widen) — two
micro-detuned copies beating against each other — firing on the LEAD because the
old trigger engaged on any stereo_width>0 OR ms_width>1.0, and section
automations (bridge) silently set width on the lead.

These tests assert the guardrails actually hold at the DSP level:

  1. LEAD CANNOT FAN: feed a mono (L==R) vocal-like signal through the real lead
     chain with WORST-CASE width params (the exact thing Nova/poisoned-profile
     would send). The output must stay centred — side energy ~0 — because the
     true lead never sets _allow_widen, so the ADT stage is skipped entirely.

  2. BACKGROUNDS STILL WIDEN: the same mono signal through process_background_vocal
     MUST gain real width (side energy >> 0). We didn't break the feature; we
     scoped it to where it belongs.

  3. PITCH CORRECTION CLAMPED: a request for pitch_correction=0.70 (metallic
     flutter, banned >0.20) must reach pitch_correct() clamped to <=0.20.

We measure WIDTH as the side/mid RMS ratio: side=(L-R)/2, mid=(L+R)/2. For a
mono source the only stage that can create side energy is the ADT widener (the
EQ/compressor/de-esser/gain stages are all channel-symmetric), so side energy is
a direct, unambiguous detector of "did the fan engage."
"""
import numpy as np
import audio_engine as ae

SR = 44100
rng = np.random.default_rng(7)


def vocal_like_mono(seconds=2.0):
    """Band-limited noise (100-8000 Hz), amplitude-enveloped — a stand-in for
    sung content that DECORRELATES under ADT (unlike a pure tone, where a Haas
    delay would stay correlated and hide the effect). Returned channels-first
    (2, N) with L == R exactly, so any output side energy is created downstream."""
    n = int(seconds * SR)
    x = rng.standard_normal(n)
    from scipy.signal import butter, sosfilt
    sos = butter(4, [100, 8000], btype="band", fs=SR, output="sos")
    x = sosfilt(sos, x)
    # slow tremolo envelope so it reads like phrases, not steady noise
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 1.3 * np.arange(n) / SR) ** 2
    x = (x * env).astype(np.float32)
    x *= 0.2 / (np.max(np.abs(x)) + 1e-9)
    return np.stack([x, x])  # (2, N), L == R


def width_ratio(stereo):
    """side/mid RMS ratio. 0 == perfectly centred; >0 == real L/R difference."""
    L, R = stereo[0].astype(np.float64), stereo[1].astype(np.float64)
    side = (L - R) * 0.5
    mid = (L + R) * 0.5
    return float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + 1e-12))


def corr(stereo):
    L, R = stereo[0].astype(np.float64), stereo[1].astype(np.float64)
    if np.std(L) < 1e-12 or np.std(R) < 1e-12:
        return 1.0
    return float(np.corrcoef(L, R)[0, 1])


def main():
    sig = vocal_like_mono()
    print("=" * 84)
    print("v10 FAN-FIX PROOF — lead cannot fan; backgrounds still widen; pitch clamped")
    print("=" * 84)
    print(f"input: mono vocal-like, L==R  (width_ratio={width_ratio(sig):.2e}, corr={corr(sig):.5f})")
    fails = []

    # ── 1. LEAD: worst-case width params Nova/poisoned-profile would send ──────
    worst = {'stereo_width': 1.2, 'ms_width': 1.2,
             'haas_pitch_cents': 5.0, 'haas_delay_ms': 10.0}
    lead = ae.process_lead_vocal(sig, SR, worst)
    lead_w = width_ratio(lead)
    lead_c = corr(lead)
    ok_lead = lead_w < 1e-4 and lead_c > 0.9999
    print(f"\n[1] LEAD + worst-case width {worst}")
    print(f"    -> width_ratio={lead_w:.2e}  corr(L,R)={lead_c:.6f}")
    print(f"    {'PASS' if ok_lead else 'FAIL'}  lead stayed CENTRED (no ADT fan) "
          f"[need width<1e-4 and corr>0.9999]")
    if not ok_lead:
        fails.append("lead fanned under worst-case width params")

    # also via vocal_auto (same chain, dispatched as a true lead)
    auto = ae.process_lead_vocal(sig, SR, {'ms_width': 1.5})
    auto_w = width_ratio(auto)
    ok_auto = auto_w < 1e-4
    print(f"    {'PASS' if ok_auto else 'FAIL'}  ms_width=1.5 alone also stayed centred "
          f"(width_ratio={auto_w:.2e})")
    if not ok_auto:
        fails.append("lead fanned on ms_width alone")

    # ── 2. BACKGROUND: must STILL widen (feature scoped, not deleted) ─────────
    bg = ae.process_background_vocal(sig, SR, None)
    bg_w = width_ratio(bg)
    bg_c = corr(bg)
    ok_bg = bg_w > 0.01 and bg_c < 0.999
    print(f"\n[2] BACKGROUND (defaults: stereo_width 0.25, ms_width 1.2, _allow_widen=True)")
    print(f"    -> width_ratio={bg_w:.3f}  corr(L,R)={bg_c:.5f}")
    print(f"    {'PASS' if ok_bg else 'FAIL'}  background STILL widens "
          f"[need width>0.01 and corr<0.999]")
    if not ok_bg:
        fails.append("background lost its width")

    print(f"\n    lead vs background width: {lead_w:.2e} vs {bg_w:.3f} "
          f"({bg_w / (lead_w + 1e-12):.0f}x more width on the backgrounds)")

    # ── 3. PITCH CORRECTION clamp: 0.70 request must reach engine <= 0.20 ─────
    print(f"\n[3] PITCH CORRECTION clamp (PITCH_CORRECT_MAX={ae.PITCH_CORRECT_MAX})")
    captured = {}
    orig_pc = ae.pitch_correct

    def fake_pc(audio, sr, strength=0.0, **kw):
        captured['strength'] = strength
        return audio  # passthrough (already stereo)

    ae.pitch_correct = fake_pc
    try:
        ae.process_lead_vocal(sig, SR, {'pitch_correction': 0.70})
        got_hi = captured.get('strength', None)
        captured.clear()
        ae.process_lead_vocal(sig, SR, {'pitch_correction': 0.15})
        got_lo = captured.get('strength', None)
        captured.clear()
        ae.process_lead_vocal(sig, SR, {'pitch_correction': 0.0})
        got_zero = captured.get('strength', '__not_called__')
    finally:
        ae.pitch_correct = orig_pc

    ok_clamp = got_hi is not None and got_hi <= ae.PITCH_CORRECT_MAX + 1e-9
    ok_passthru = got_lo is not None and abs(got_lo - 0.15) < 1e-9
    ok_off = got_zero == '__not_called__'
    print(f"    request 0.70 -> engine got {got_hi}   "
          f"{'PASS' if ok_clamp else 'FAIL'}  (clamped <= {ae.PITCH_CORRECT_MAX})")
    print(f"    request 0.15 -> engine got {got_lo}   "
          f"{'PASS' if ok_passthru else 'FAIL'}  (below clamp, passed through)")
    print(f"    request 0.00 -> pitch_correct {'NOT called' if ok_off else f'called w/ {got_zero}'}   "
          f"{'PASS' if ok_off else 'FAIL'}  (off stays off)")
    if not ok_clamp:
        fails.append("pitch_correction not clamped to <=0.20")
    if not ok_passthru:
        fails.append("pitch_correction below clamp was altered")
    if not ok_off:
        fails.append("pitch_correct ran when requested 0.0")

    print("\n" + "=" * 84)
    if fails:
        print("RESULT: FAIL —")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("RESULT: ALL PASS — the lead is structurally incapable of fanning, "
          "backgrounds still widen, pitch correction is clamped.")


if __name__ == "__main__":
    main()
