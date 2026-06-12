"""
test_lead_fx.py — proves Task #9: the FIRST-PASS lead "magic" preset adds audible
production (mono plate reverb + light tanh saturation) WITHOUT moving the vocal in
time and WITHOUT pulling the lead off-centre. These are Martin's two hard rules for
the produced variant:
  • "it is aligned from a timing perspective"  -> the words must not move.
  • "front and centre ... slightly louder"      -> the lead must stay mono-robust.

The preset under test is imported from render_rebuild.LEAD_FX_PRESET, so this test
always validates whatever is actually shipped — the two can never drift apart.

WHY THESE ASSERTIONS (and not a naive sample-diff or whole-file lag):
  • professional_reverb returns `dry + wet*tail`; the pre-delay only pushes the WET
    later, never the dry. So the DRY onset is structurally preserved. PART 1 proves
    this deterministically on clean synthetic signals (no normalisation / gap-fill
    confound): wet=0 is bit-identical, and a 50 ms window at the attack stays
    correlated ~1.0 through a wet pass — i.e. the transient does not move.
  • The pre-delay is now HONORED and TIGHT (~12 ms). It used to be ignored — the plate
    always baked a tempo-synced sixteenth (~125 ms at 120 BPM), the "late on the beat /
    muffled / a millisecond behind" smear Martin heard. PART 1 probes the WET (out-dry)
    energy in the first 30 ms after the onset: tight pre-delay puts real wet energy
    there; the old default leaves that window silent.
  • Reverb is added AFTER LUFS-normalization, so the wet tail (which fills the gaps
    between phrases) can't inflate the integrated loudness the normalizer targets and
    pull the dry vocal DOWN ("the vocals are silenced... the instrumental is louder").
    PART 2 proves the produced lead's level is NOT deflated vs the same chain with the
    reverb switched off.
  • The plate's stereo `width` knob barely moves mono fold-down (measured ~2.4 dB at
    any width), so the produced lead uses reverb_mono=True — the wet is summed to
    mono and sits behind the lead in the centre. PART 2 proves the produced lead
    stays essentially perfectly centred (phase corr ~1.0, fold-down ~0 dB) — the
    exact thing that makes it "front and centre" and phone/mono-safe.
  • Whole-file estimate_lag is deliberately NOT used as a gate: on a gappy lead the
    reverb tail fills the silences and the two independently LUFS-normalised renders
    jitter a frame-based onset detector — that measures the meter, not the music.

If outputs/<sid>/rebuilt/master_produced.wav exists, the produced MASTER artifact is
also validated (true-peak <= -1.0 dBTP, 24-bit, mono fold-down < 1.5 dB, mono-safe).

Run:  venv/bin/python test_lead_fx.py
Exit 0 = all assertions pass.
"""
import os
import tempfile
import numpy as np
import soundfile as sf

import audio_engine as ae
import alignment_audit as aa
import audit_master as am
from render_rebuild import LEAD_FX_PRESET

SID = "645b5049-8cf9-468b-812a-439998717519"
LEAD_IN = f"uploads/{SID}/VOCAL_MAIN_1.wav"
PRODUCED_MASTER = f"outputs/{SID}/rebuilt/master_produced.wav"
SR = 44100


def _synth_burst(sr=SR, seconds=4.0, onset_s=1.0, dur_s=1.5):
    """silence -> tone burst -> silence: a clean, isolated onset with NO prior
    content to ring into it — the ideal probe for onset preservation."""
    n = int(sr * seconds)
    x = np.zeros((2, n), dtype=np.float64)
    on = int(sr * onset_s)
    t = np.arange(int(sr * dur_s)) / sr
    burst = (0.3 * np.sin(2 * np.pi * 220 * t) * np.hanning(len(t))).astype(np.float64)
    x[0, on:on + len(burst)] = burst
    x[1, on:on + len(burst)] = burst
    return x, on


def _synth_vocalish(sr=SR, seconds=20.0):
    """Fallback for the real-lead path: vibrato'd, phrase-gated tone, silent intro."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    f0 = 180 + 8 * np.sin(2 * np.pi * 5.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
    env = (np.sin(2 * np.pi * 0.5 * t) > 0).astype(float)
    env = np.convolve(env, np.hanning(2048) / np.hanning(2048).sum(), mode='same')
    sig *= env
    sig[: int(sr * 6)] = 0.0
    return (0.2 * sig).astype(np.float64)


def _read_mono(path):
    a, _ = sf.read(path, always_2d=True)
    return aa._to_mono(a)


def _norm(x):
    return x / (np.max(np.abs(x)) + 1e-12)


def main():
    d = tempfile.mkdtemp(prefix="lead_fx_")
    passed, failed = 0, 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        flag = "PASS" if cond else "FAIL"
        passed, failed = (passed + (1 if cond else 0), failed + (0 if cond else 1))
        print(f"  {flag}  {name}  {detail}")

    print(f"lead-fx 'magic' preset test")
    print(f"  preset under test (render_rebuild.LEAD_FX_PRESET): {LEAD_FX_PRESET}")

    # ── 0) Preset shape: the magic must be REAL and centred-by-design ──────────
    check("preset enables reverb (reverb_wet > 0)",
          LEAD_FX_PRESET.get('reverb_wet', 0.0) > 0,
          f"reverb_wet={LEAD_FX_PRESET.get('reverb_wet', 0.0)}")
    check("preset enables saturation (saturation_drive > 0)",
          LEAD_FX_PRESET.get('saturation_drive', 0.0) > 0,
          f"saturation_drive={LEAD_FX_PRESET.get('saturation_drive', 0.0)}")
    check("preset reverb is MONO (reverb_mono=True — keeps lead centred/mono-safe)",
          LEAD_FX_PRESET.get('reverb_mono', False) is True, "")
    check("preset has NO stereo widening (would pull lead off-centre)",
          LEAD_FX_PRESET.get('stereo_width', 0.0) == 0
          and LEAD_FX_PRESET.get('ms_width', 1.0) <= 1.0, "")
    check("preset has NO pitch resynthesis (protects natural lead)",
          LEAD_FX_PRESET.get('pitch_correction', 0.0) == 0
          and LEAD_FX_PRESET.get('vocal_magic', 0.0) == 0, "")
    check("preset sets a TIGHT reverb pre-delay (<= 30 ms — not the 125 ms baked default)",
          LEAD_FX_PRESET.get('reverb_pre_delay_s') is not None
          and LEAD_FX_PRESET['reverb_pre_delay_s'] <= 0.030,
          f"reverb_pre_delay_s={LEAD_FX_PRESET.get('reverb_pre_delay_s')}")

    # ── 1) DSP-level timing guarantee (deterministic, no confounds) ────────────
    wet = float(LEAD_FX_PRESET['reverb_wet'])
    room = float(LEAD_FX_PRESET.get('reverb_room_size', 0.15))
    x, on = _synth_burst()

    # 1a) wet=0 is the identity — the dry path is untouched. professional_reverb
    #     returns float32, so the claim is bit-identity at the output's native
    #     precision (compare both as float32; a float64 compare would only show the
    #     harmless float32 round-trip of the input).
    y0 = ae.professional_reverb(x.copy(), SR, wet=0.0, room_size=room, width=0.6)
    d0 = float(np.max(np.abs(np.asarray(y0, dtype=np.float32) - x.astype(np.float32))))
    check("reverb wet=0 is bit-identical to input (dry path intact)",
          d0 == 0.0, f"max|Δ|={d0:.2e}")

    # 1b) wet>0: the 50 ms window AT the attack stays correlated ~1.0 — the dry
    #     transient is preserved, the wet only trails it.
    yw = ae.professional_reverb(x.copy(), SR, wet=wet, room_size=room, width=0.6)
    xm = aa._to_mono(x.T); ym = aa._to_mono(yw.T.astype(np.float64))
    w = int(SR * 0.05)
    a = xm[on:on + w] - xm[on:on + w].mean()
    b = ym[on:on + w] - ym[on:on + w].mean()
    attack = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    check("reverb preserves the attack transient (50 ms onset corr > 0.99)",
          attack > 0.99, f"attack_corr={attack:.6f}")
    check("reverb does not change length (no resampling / time-stretch)",
          yw.shape[1] == x.shape[1], f"{yw.shape[1]} vs {x.shape[1]}")

    # 1c) tanh saturation is memoryless — zero time shift, same length, monotonic.
    s = float(LEAD_FX_PRESET['saturation_drive'])
    a64 = x.astype(np.float64)
    sat = a64 + s * np.tanh(a64 * 1.5) - s * a64
    on_sat = aa.first_nonsilent_sample(aa._to_mono(sat.T), SR)
    on_dry = aa.first_nonsilent_sample(xm, SR)
    check("saturation introduces no time shift (onset Δ == 0)",
          on_sat == on_dry, f"dry={on_dry} sat={on_sat}")
    ramp = np.linspace(-1, 1, 4096)
    sat_ramp = ramp + s * np.tanh(ramp * 1.5) - s * ramp
    check("saturation is monotonic (order-preserving — no phase scramble)",
          bool(np.all(np.diff(sat_ramp) > 0)), "")

    # 1d) Pre-delay is HONORED and TIGHT. professional_reverb used to IGNORE
    #     pre_delay_s and always bake a tempo-synced sixteenth (~125 ms at 120 BPM) —
    #     the "late on the beat / muffled" smear. The preset now passes ~12 ms. Probe
    #     the WET (out - dry) energy in the first 30 ms after the dry onset: a tight
    #     pre-delay puts real wet energy there; the old ~125 ms default leaves that
    #     window silent. We render both (preset value vs pre_delay_s=None) to prove
    #     the param — not a baked constant — is what controls it.
    pre_s = float(LEAD_FX_PRESET.get('reverb_pre_delay_s', 0.012))
    w30 = int(SR * 0.030)
    y_tight = ae.professional_reverb(x.copy(), SR, wet=wet, room_size=room,
                                     pre_delay_s=pre_s, width=0.6)
    y_late = ae.professional_reverb(x.copy(), SR, wet=wet, room_size=room,
                                    pre_delay_s=None, width=0.6)   # old baked default
    wet_tight = aa._to_mono(y_tight.T.astype(np.float64)) - xm
    wet_late = aa._to_mono(y_late.T.astype(np.float64)) - xm
    e_tight = float(np.sqrt(np.mean(wet_tight[on:on + w30] ** 2)))
    e_late = float(np.sqrt(np.mean(wet_late[on:on + w30] ** 2)))
    check("pre_delay_s is HONORED — tight wet present, ~125 ms default window silent",
          e_tight > 5 * (e_late + 1e-12),
          f"early-wet RMS tight={e_tight:.2e} vs default={e_late:.2e}")
    # The tight and default wets are the SAME plate tail offset only by their pre-delay
    # difference, so cross-correlation recovers that offset directly: tight (~12 ms)
    # leads the old baked default (~125 ms) by ~113 ms. (estimate_lag(a,b) > 0 ⇒ b
    # lags a.) This measures the pre-delay, not a building-tail threshold crossing.
    lag, lc = aa.estimate_lag(wet_tight, wet_late, SR)
    lag_ms = lag / SR * 1000.0
    check("pre_delay_s sets the wet onset (tight leads the ~125 ms default by ~113 ms)",
          100.0 <= lag_ms <= 125.0, f"tight leads default by {lag_ms:.1f} ms (corr {lc:.2f})")

    # ── 2) Produced lead via the FULL app path (process_stem) on the real lead ─
    if os.path.exists(LEAD_IN):
        src_path = LEAD_IN; label = "real Carinito lead"
    else:
        src_path = os.path.join(d, "synth_lead.wav")
        sf.write(src_path, _synth_vocalish(), SR); label = "synthetic vocal"
    print(f"  full-path source: {label}")

    dry_out = os.path.join(d, "lead_dry.wav")
    prod_out = os.path.join(d, "lead_produced.wav")
    ae.process_stem(src_path, dry_out, 'lead_vocal', params={})
    ae.process_stem(src_path, prod_out, 'lead_vocal', params=dict(LEAD_FX_PRESET))

    dry_m, prod_m = _read_mono(dry_out), _read_mono(prod_out)
    n = min(len(dry_m), len(prod_m))
    dn, pn = _norm(dry_m[:n]), _norm(prod_m[:n])

    # 2a) FX is real — produced differs from dry (guards a silent no-op regression).
    rms_diff = float(np.sqrt(np.mean((pn - dn) ** 2)))
    check("produced lead differs from dry (FX actually applied)",
          rms_diff > 1e-2, f"rms_diff={rms_diff:.4f}")

    # 2b) FRONT-AND-CENTRE: the produced lead stem stays essentially perfectly
    #     centred and mono-robust — this is what reverb_mono buys (vs ~0.15 / 2.4 dB
    #     for the stereo plate). Dry lead is corr 1.0 / 0.0 dB; produced must match.
    prod_st, _ = sf.read(prod_out, always_2d=True)
    pc = ae.check_phase_correlation(prod_st.T)
    mc = ae.mono_compatibility_check(prod_st.T, SR)
    check("produced lead stays centred (L/R phase corr > 0.95)",
          pc['correlation'] > 0.95, f"corr={pc['correlation']:+.3f}")
    check("produced lead mono fold-down ~0 (< 0.5 dB)",
          mc['loss_db'] < 0.5, f"loss={mc['loss_db']} dB")

    # 2c) First-phrase onset sanity on the real signal (consistent threshold meter,
    #     peak-normalised so the meter isn't fooled by independent LUFS gain).
    on_dry2 = aa.first_nonsilent_sample(dn, SR)
    on_prod2 = aa.first_nonsilent_sample(pn, SR)
    on_ms = abs(on_prod2 - on_dry2) / SR * 1000.0
    check("first-phrase onset unchanged (|Δ| <= 15 ms — words don't move)",
          on_ms <= 15.0, f"dry={on_dry2} prod={on_prod2} (Δ {on_ms:.1f} ms)")

    # 2d) DRY LEVEL PRESERVED — the headline fix for "the vocals are silenced... the
    #     instrumental is louder". Reverb is added AFTER LUFS-normalization, so the wet
    #     tail can't inflate integrated loudness and pull the dry vocal down. Compare
    #     the produced lead to the SAME preset with reverb OFF (saturation/de-ess/
    #     normalize identical — ONLY the reverb differs): the produced near-peak must
    #     not sit below it. With the old order (reverb before normalize) the produced
    #     lead came out several dB quieter here.
    no_rev = dict(LEAD_FX_PRESET); no_rev['reverb_wet'] = 0.0
    norev_out = os.path.join(d, "lead_norev.wav")
    ae.process_stem(src_path, norev_out, 'lead_vocal', params=no_rev)
    norev_m = _read_mono(norev_out)

    def _near_peak_db(sig):
        return 20.0 * np.log10(np.percentile(np.abs(sig), 99.9) + 1e-12)

    pk_norev = _near_peak_db(norev_m)
    pk_prod = _near_peak_db(prod_m)
    check("reverb does NOT deflate the dry vocal (produced >= reverb-off - 0.5 dB)",
          pk_prod >= pk_norev - 0.5,
          f"reverb-off {pk_norev:.2f} dBFS, produced {pk_prod:.2f} dBFS "
          f"(Δ {pk_prod - pk_norev:+.2f} dB)")

    # 2e) REVERB IS TASTEFUL, NOT A WASH — the other half of "muffled / verses
    #     inaudible". The plate IR is unit-energy so `wet` is a true send level; isolate
    #     the added wet (produced − reverb-off, identical up to the reverb) and prove it
    #     sits well UNDER the dry vocal. A peak-normalized IR regression would put the
    #     wet ABOVE the dry (it measured +8 dB before this fix) and fail here.
    nL = min(len(prod_m), len(norev_m))
    wet_only = prod_m[:nL] - norev_m[:nL]
    wet_rms = 20.0 * np.log10(np.sqrt(np.mean(wet_only ** 2)) + 1e-12)
    dry_rms = 20.0 * np.log10(np.sqrt(np.mean(norev_m[:nL] ** 2)) + 1e-12)
    check("reverb sits BELOW the vocal — tasteful tail, not a wash (wet RMS <= dry - 6 dB)",
          wet_rms <= dry_rms - 6.0,
          f"wet {wet_rms:.1f} dB vs dry {dry_rms:.1f} dB (wet is {wet_rms - dry_rms:+.1f} dB under)")

    # ── 3) Produced MASTER artifact (the real ship gate), if rendered ──────────
    if os.path.exists(PRODUCED_MASTER):
        m = am.measure_master(PRODUCED_MASTER)
        mst, _ = sf.read(PRODUCED_MASTER, always_2d=True)
        mmc = ae.mono_compatibility_check(mst.T, m['sr'])
        mpc = ae.check_phase_correlation(mst.T)
        print(f"  [produced master on disk] LUFS {m['lufs']}  TP {m['true_peak_dbtp']} dBTP"
              f"  {m['subtype']}  phase {mpc['correlation']:+.3f}  mono-loss {mmc['loss_db']} dB")
        check("produced master true-peak safe (<= -1.0 dBTP)",
              m['true_peak_dbtp'] <= -1.0, f"{m['true_peak_dbtp']} dBTP")
        check("produced master is 24-bit (no bit-depth truncation)",
              m['subtype'] == 'PCM_24', f"subtype={m['subtype']}")
        check("produced master mono-safe (fold-down < 1.5 dB)",
              mmc['mono_safe'], f"loss={mmc['loss_db']} dB")
        check("produced master lead stays centred (phase corr >= 0.3)",
              mpc['mono_safe'], f"corr={mpc['correlation']:+.3f}")
    else:
        print(f"  [info] produced master not rendered yet ({PRODUCED_MASTER}) "
              f"— stem-level proof only this run")

    print(f"\nLEAD-FX TEST: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
