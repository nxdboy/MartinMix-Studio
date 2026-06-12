"""
render_rebuild.py — the clean end-to-end render Martin asked for, plus an honest
before/after scorecard (Task #6: before/after harness + readiness report).

What it does, for one project JSON:
  1. Re-runs the FULL rebuilt pipeline on the DELIVERED stems:
       process_stem(...)  -> conservative lead chain + preserved per-stem format
       master_mix(...)    -> group-balance preservation + true-peak limiter + 24-bit
     ...writing every file into outputs/<sid>/rebuilt/ — a NEW folder that never
     touches the shipped outputs/<sid>/master.wav or stem_*_processed.wav evidence.
  2. Measures the SHIPPED master vs the REBUILT master with the same meters the
     audit uses (audit_master.measure_master): LUFS, true-peak dBTP, sample peak,
     crest, PLR, bit depth, band tilt.
  3. Runs the vocal alignment integrity check (alignment_audit.vocal_alignment_report)
     on the REBUILT vocal stems — proves the rebuild didn't shift the lead/bg/adlib
     relative to each other.

This is a measurement + render tool. It makes NO claims the meters don't support.

Run:  venv/bin/python render_rebuild.py
"""
import os
import sys
import json
import shutil

import numpy as np
import soundfile as sf
import pyloudnorm as pyln

import audio_engine as ae
import audit_master as am
import alignment_audit as aa

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT = os.path.join(HERE, "projects", "Carinito_Cover_645b5049.json")

# stem_type -> vocal role for the alignment report (non-vocals excluded)
ROLE_MAP = {
    'lead_vocal': 'lead', 'lead_primary': 'lead', 'lead_double': 'double',
    'harmony_vocal': 'harmony', 'background_vocal': 'background',
    'adlib_vocal': 'adlib',
}

# Vocal stem types — everything NOT in here counts as "the instrumental track"
# for the lead-vs-track balance measurement.
VOCAL_TYPES = {
    'lead_vocal', 'lead_primary', 'lead_double', 'lead_chorus_support',
    'adlib_vocal', 'harmony_vocal', 'background_vocal', 'vocal_auto',
}
LEAD_TYPES = {'lead_vocal', 'lead_primary'}

# How far OVER the artist's DELIVERED lead-vs-track balance to place the lead.
# MEASURED delivered balance for Carinito is +3.46 dB (lead -8.31 LUFS vs inst
# -11.76) — already a healthy "lead forward" balance Martin printed himself. Because
# the lead is gappy (silence between phrases drags its integrated LUFS down), that
# reads as even more forward DURING phrases. So the nudge is SMALL: +1 dB integrated
# = clearly "slightly louder than the track" while staying faithful to the balance
# he made, and ~11 dB below the +16 dB he flagged as several notches too loud.
# Single transparent knob — adjust to taste. (render() can sweep several at once.)
LEAD_NUDGE_DB = 1.0

# Tasteful FIRST-PASS lead "production" preset — the sheen Martin said was missing
# ("completely raw, unedited"). professional_reverb returns dry + wet*tail, so the
# vocal ONSET (timing) is untouched; light tanh saturation adds harmonic "expensive"
# richness. NO stereo widening / ADT (it folds to mono and rebuilds the waveform,
# pulling the lead off-center — he wants it centered) and NO pitch correction.
# Amounts are deliberately conservative — this sets a VIBE for Martin to steer
# (more space? a delay throw? brighter?), it is NOT a baked-in final decision.
LEAD_FX_PRESET = {
    # MONO-COMPATIBLE plate. Measured the plate's stereo `width` knob and it barely
    # moves mono fold-down — at ANY width the wet decorrelated the soloed lead to
    # ~0.15 phase / ~2.4 dB fold-down, pushing the master to the 1.5 dB limit. That
    # is the wrong sound for a lead that must stay FRONT-AND-CENTRE. So reverb_mono
    # sums the wet to mono: the plate still adds depth/tail behind the lead, but
    # dead-centre with ~0 dB fold-down (measured: soloed lead corr stays 1.000).
    # Because mono wet has no stereo cost, the wet can be a touch more generous so
    # the "magic" is clearly audible (Martin: "completely raw, unedited"). tanh
    # saturation is mono too — harmonic "expensive" richness at no stereo cost.
    # First-pass VIBE for Martin to steer (more space? a delay throw? brighter?).
    #
    # reverb_pre_delay_s 12 ms: keeps the wet TIGHT behind the vocal onset. The old
    # default smeared the plate ~125 ms late (tempo-synced sixteenth at 120 BPM) —
    # Martin's "late on the beat / muffled / a millisecond behind" complaint.
    #
    # reverb_wet 0.20: a TRUE send level now that the plate IR is unit-energy (it used
    # to be peak-normalized, making the wet ~8 dB LOUDER than the dry — the "muffled /
    # verses inaudible" wash). Measured: 0.20 sits the mono wet ~17 dB UNDER the dry —
    # clearly audible space, vocal stays upfront. Steer up (lusher) / down (drier).
    'reverb_wet': 0.20, 'reverb_room_size': 0.20, 'reverb_width': 0.6,
    'reverb_mono': True, 'reverb_pre_delay_s': 0.012, 'saturation_drive': 0.08,
}

# Variants rendered by default: (nudge_db, output_name, label, full_report, lead_fx).
# Both rebase on the DELIVERED balance (nudge 0) Martin picked as the winner —
# "balanced, loudness perfect" — and the rejected +1 dB nudge is dropped. The A/B
# is now CLEAN vs MAGIC on that same balance:
#   • master_delivered_balance.wav — the winning clean mix (no fx)
#   • master_produced.wav          — same balance + the FIXED magic (tight 12 ms
#                                    pre-delay reverb, dry vocal level preserved)
# lead_fx=None => dry lead; a dict => re-process the lead with that fx preset. The
# loudness gain is measured against the DRY lead (see _variant_inputs) so the
# reverb tail can no longer deflate where the vocal fader sits.
DEFAULT_VARIANTS = [
    (0.0, "master_delivered_balance.wav",
     "DELIVERED BALANCE — your pick, clean (no fx)",
     True, None),
    (0.0, "master_produced.wav",
     "PRODUCED — your pick + fixed magic (tight reverb, dry vocal level preserved)",
     True, LEAD_FX_PRESET),
]


def _lufs_sum(paths):
    """Integrated LUFS of the SUM of a set of stems (padded to common length).
    Returns None if the group is empty or measures below the gate (too quiet)."""
    arrs, sr0 = [], None
    for p in paths:
        try:
            a, sr = sf.read(p, always_2d=True)   # (N, ch)
        except Exception as e:
            print(f"   ! LUFS read failed for {os.path.basename(p)}: {e}")
            continue
        if sr0 is None:
            sr0 = sr
        if a.shape[1] == 1:
            a = np.repeat(a, 2, axis=1)
        arrs.append(a[:, :2].astype(np.float64))
    if not arrs or sr0 is None:
        return None
    n = max(a.shape[0] for a in arrs)
    mix = np.zeros((n, 2), dtype=np.float64)
    for a in arrs:
        mix[:a.shape[0]] += a
    try:
        l = pyln.Meter(sr0).integrated_loudness(mix)
    except Exception as e:
        print(f"   ! LUFS meter failed: {e}")
        return None
    if l is None or np.isnan(l) or np.isinf(l) or l < -70:
        return None
    return float(l)


def _compute_lead_gain(tracks, nudge=LEAD_NUDGE_DB):
    """Data-driven lead role gain: measure the lead-vs-instrumental balance the
    artist DELIVERED and the balance the processing chain produced, then return the
    role gain G that lands the master's lead at (delivered balance + LEAD_NUDGE_DB).

    Model: in the mix bus, lead-vs-inst (pre-limiter) = processed_rel + G (the group
    offset and the uniform -3 dB headroom apply to every stem, so they cancel in the
    relative balance). We solve G = (delivered_rel + nudge) - processed_rel.

    Returns (G, info_dict) or (None, info_dict) if any measurement is missing — in
    which case the caller must NOT fake a balance, it should abort.
    """
    lead = [t for t in tracks if t['st'] in LEAD_TYPES]
    inst = [t for t in tracks if t['st'] not in VOCAL_TYPES]
    info = {'n_lead': len(lead), 'n_inst': len(inst)}
    if not lead or not inst:
        info['reason'] = f"need >=1 lead and >=1 instrumental stem (got {len(lead)}/{len(inst)})"
        return None, info

    dl = _lufs_sum([t['up'] for t in lead]);  di = _lufs_sum([t['up'] for t in inst])
    pl = _lufs_sum([t['out'] for t in lead]); pi = _lufs_sum([t['out'] for t in inst])
    info.update(delivered_lead=dl, delivered_inst=di, processed_lead=pl, processed_inst=pi)
    if None in (dl, di, pl, pi):
        info['reason'] = "one or more LUFS measurements failed (stem too quiet/invalid)"
        return None, info

    delivered_rel = dl - di
    processed_rel = pl - pi
    target_rel    = delivered_rel + nudge
    g_raw         = target_rel - processed_rel
    g             = float(np.clip(g_raw, -12.0, 8.0))
    info.update(delivered_rel=delivered_rel, processed_rel=processed_rel,
                nudge=nudge, target_rel=target_rel, g_raw=g_raw, g=g,
                expected_master_rel=processed_rel + g)
    return g, info


def _fmt(v, width=7, prec=2):
    if v is None:
        return " " * (width - 4) + "n/a"
    return f"{v:>{width}.{prec}f}"


def _delta(old, new, prec=2, unit=""):
    """Signed old->new delta string, or '' when either side is missing."""
    if old is None or new is None:
        return ""
    d = new - old
    return f"  (Δ {d:+.{prec}f}{unit})"


def _corr_str(pc):
    """Format check_phase_correlation() -> 'corr (mono-safe/PHASE RISK)'."""
    if isinstance(pc, dict) and pc.get('correlation') is not None:
        return f"{pc['correlation']:+.2f} ({'mono-safe' if pc.get('mono_safe') else 'PHASE RISK'})"
    return "n/a"


def _mono_str(mc):
    """Format mono_compatibility_check() -> 'loss dB (OK/CHECK)'. Pro < 1.5 dB."""
    if isinstance(mc, dict) and mc.get('loss_db') is not None:
        return f"{mc['loss_db']:+.2f} dB fold-down loss ({'OK' if mc.get('mono_safe') else 'CHECK'})"
    return "n/a"


def _variant_inputs(tracks, rebuilt_dir, lead_fx, suffix):
    """Build (processed_paths, stems_meta, vtracks) for one variant, in stem order.

    Non-lead stems reuse the DRY processed stems already on disk. If lead_fx is a
    params dict, the lead stem(s) are RE-processed through process_stem with that
    fx preset to a suffixed path. Two outputs are kept DECOUPLED per lead:
      • mix_out  — the fx (dry+wet) stem, fed INTO master_mix.
      • bal_out  — the DRY stem, used to MEASURE the lead-vs-track balance.
    The reverb is an additive tail (process_lead_vocal locks the dry level, then adds
    wet on top). Measuring balance from the dry stem keeps the wet tail — which fills
    the gaps between phrases — from inflating the lead's integrated LUFS and pulling
    its fader DOWN ("the vocals are silenced... the instrumental is louder")."""
    processed_paths, stems_meta, vtracks = [], [], []
    for t in tracks:
        mix_out = t['out']   # goes into the master mix
        bal_out = t['out']   # the lead balance is measured from this (DRY, no tail)
        if lead_fx is not None and t['st'] in LEAD_TYPES:
            fx_out = os.path.join(rebuilt_dir, f"stem_{t['idx']}_processed_{suffix}.wav")
            ok = ae.process_stem(t['up'], fx_out, t['st'], params=dict(lead_fx))
            if ok and os.path.exists(fx_out):
                mix_out = fx_out                     # reverb/sat into the MIX only
                print(f"   [fx ] idx{t['idx']} {t['st']:<14} reverb/sat -> {os.path.basename(fx_out)}"
                      f"  (balance measured from DRY stem)")
            else:
                print(f"   ! lead fx FAILED idx{t['idx']} — falling back to dry stem")
        processed_paths.append(mix_out)
        stems_meta.append({'stem_type': t['st'], 'original_filename': t.get('fn', '')})
        vtracks.append({**t, 'out': bal_out})
    return processed_paths, stems_meta, vtracks


def _print_lead_balance(tracks, nudge):
    """Compute + print the data-driven lead role gain for one nudge. Returns g|None."""
    g, gi = _compute_lead_gain(tracks, nudge)
    if g is None:
        print(f"   ! cannot measure lead/instrumental balance: {gi.get('reason')}")
        return None
    print(f"   delivered:  lead {_fmt(gi['delivered_lead'])} LUFS   "
          f"inst {_fmt(gi['delivered_inst'])} LUFS   -> rel {gi['delivered_rel']:+.2f} dB")
    print(f"   processed:  lead {_fmt(gi['processed_lead'])} LUFS   "
          f"inst {_fmt(gi['processed_inst'])} LUFS   -> rel {gi['processed_rel']:+.2f} dB")
    print(f"   target rel: {gi['target_rel']:+.2f} dB  (delivered {gi['delivered_rel']:+.2f} + "
          f"nudge {nudge:+.1f})")
    clip_note = "" if abs(gi['g_raw'] - gi['g']) < 1e-6 else f"  (clamped from {gi['g_raw']:+.2f})"
    print(f"   => lead_role_gain_db = {gi['g']:+.2f} dB{clip_note}   "
          f"(was +8.00 → expected master lead-vs-inst {gi['expected_master_rel']:+.2f} dB pre-limiter)")
    return g


def _print_dynamics(old, new, brief=False):
    """Shipped-vs-rebuilt master format/dynamics table."""
    print("\n  MASTER FORMAT / DYNAMICS")
    print(f"  {'metric':<22}{'shipped':>12}{'rebuilt':>12}   notes")
    rows = [
        ('integrated LUFS', 'lufs', 'dB', "Martin wants -9..-10, loud"),
        ('true peak', 'true_peak_dbtp', 'dBTP', "must be <= -1.0 (no overs)"),
        ('sample peak', 'peak_dbfs', 'dBFS', "< -0.3 = not hard-clipped"),
        ('crest factor', 'crest_db', 'dB', "higher = more dynamic"),
        ('PLR', 'plr_db', 'dB', "peak-to-loudness ratio"),
    ]
    for label, key, unit, note in rows:
        ov = old.get(key) if old else None
        nv = new.get(key)
        print(f"  {label:<22}{_fmt(ov)}{_fmt(nv)}   {note}{_delta(ov, nv, unit=unit)}")
    obit = old.get('subtype') if old else 'n/a'
    print(f"  {'bit depth':<22}{str(obit):>12}{str(new.get('subtype')):>12}   "
          f"24-bit preserves delivered depth")
    if brief:
        return
    print(f"  {'sample rate':<22}{str(old.get('sr') if old else 'n/a'):>12}"
          f"{str(new.get('sr')):>12}")
    print(f"  {'channels':<22}{str(old.get('channels') if old else 'n/a'):>12}"
          f"{str(new.get('channels')):>12}")
    print(f"  {'duration (s)':<22}{_fmt(old.get('duration_s') if old else None)}"
          f"{_fmt(new.get('duration_s'))}")


def _print_full_scorecard(old, new, stems, processed_paths):
    """Full before/after: dynamics + spectral tilt + vocal alignment integrity."""
    _print_dynamics(old, new, brief=False)

    # spectral tilt (relative to mid) — for context only; tone work is DEFERRED
    print("\n  SPECTRAL TILT vs mid (context only — tone changes are DEFERRED)")
    ot = am._relative_tilt(old['bands']) if old else {}
    nt = am._relative_tilt(new['bands'])
    print(f"  {'band':<22}{'shipped':>12}{'rebuilt':>12}")
    for b in new['bands']:
        print(f"  {b:<22}{_fmt(ot.get(b), prec=1)}{_fmt(nt.get(b), prec=1)}")

    # ── vocal alignment integrity on the REBUILT stems ───────────────────────────
    print("\n  VOCAL ALIGNMENT INTEGRITY (rebuilt vocal stems vs lead)")
    vocal_layers = []
    for s, p in zip([s for s in stems if s['index'] in
                     [int(os.path.basename(pp).split('_')[1]) for pp in processed_paths]],
                    processed_paths):
        st = s.get('stem_type', '')
        role = ROLE_MAP.get(st)
        if role is None:
            continue  # skip instrumental
        vocal_layers.append({'name': s.get('original_filename', os.path.basename(p)),
                            'role': role, 'path': p})
    if len(vocal_layers) >= 2:
        rep = aa.vocal_alignment_report(vocal_layers)
        print(aa.format_alignment_text(rep))
    else:
        print("   (fewer than 2 vocal layers — skipping)")


def render(project_json, variants=None):
    """Process the delivered stems ONCE, then master a small A/B bracket of
    lead-balance variants from the SAME processed stems (stem processing is
    nudge-independent, so we never re-run it). Shipped evidence is never touched."""
    if variants is None:
        variants = DEFAULT_VARIANTS
    meta = json.load(open(project_json))
    sid = meta['session_id']
    stems = sorted(meta['stems'], key=lambda s: s['index'])

    shipped_dir = os.path.join(HERE, "outputs", sid)
    shipped_master = os.path.join(shipped_dir, "master.wav")
    rebuilt_dir = os.path.join(shipped_dir, "rebuilt")
    os.makedirs(rebuilt_dir, exist_ok=True)

    print("=" * 80)
    print(f"CLEAN REBUILD RENDER — {meta.get('project_name', sid)}")
    print(f"session {sid}")
    print(f"shipped (untouched): {shipped_master}")
    print(f"rebuilt dir (fresh): {rebuilt_dir}")
    print("=" * 80)

    # ── 1) process every delivered stem ONCE (nudge-independent) ─────────────────
    print("\n[1/3] processing delivered stems with the rebuilt chain")
    processed_paths, stems_meta, missing, tracks = [], [], [], []
    for s in stems:
        up = s['upload_path']
        st = s.get('stem_type', 'instrument')
        idx = s['index']
        out = os.path.join(rebuilt_dir, f"stem_{idx}_processed.wav")
        if not os.path.exists(up):
            print(f"   ! stem {idx} MISSING upload: {up}")
            missing.append(up)
            continue
        ok = ae.process_stem(up, out, st, params={})
        status = "ok " if ok and os.path.exists(out) else "FAIL"
        print(f"   [{status}] idx{idx} {st:<16} -> {os.path.basename(out)}")
        if ok and os.path.exists(out):
            processed_paths.append(out)
            stems_meta.append({'stem_type': st,
                               'original_filename': s.get('original_filename', '')})
            tracks.append({'idx': idx, 'st': st, 'up': up, 'out': out,
                           'fn': s.get('original_filename', '')})

    if not processed_paths:
        print("   no stems processed — aborting")
        return 1

    old = am.measure_master(shipped_master) if os.path.exists(shipped_master) else None

    # ── 2) master each lead-balance variant from the SAME processed stems ────────
    # Martin heard the lead ~"several notches" too loud: the +8 dB hardcoded lead
    # role gain stacked on the instrument chain's attenuation put it ~+16 dB over
    # the instrumental. Each variant solves for the gain that lands the lead at his
    # DELIVERED balance + a chosen nudge — measured, not guessed.
    written, rc = [], 0
    for vi, (nudge, out_name, label, full, lead_fx) in enumerate(variants, 1):
        out_master = os.path.join(rebuilt_dir, out_name)
        suffix = os.path.splitext(out_name)[0]   # e.g. "master_produced"
        print("\n" + "-" * 80)
        print(f"[2/3] VARIANT {vi}/{len(variants)} — {label}")
        fx_note = "tasteful reverb+saturation on lead" if lead_fx else "dry lead (no added fx)"
        print(f"      nudge {nudge:+.1f} dB over delivered  |  {fx_note}  ->  {out_name}")

        # build this variant's stem set (re-process the lead with fx if requested)
        vpaths, vmeta, vtracks = _variant_inputs(tracks, rebuilt_dir, lead_fx, suffix)

        g = _print_lead_balance(vtracks, nudge)
        if g is None:
            print("   ! refusing to render an unverified lead level — skipping variant.")
            rc = 1
            continue
        res = ae.master_mix(vpaths, out_master,
                            params={'lead_role_gain_db': g}, stems_meta=vmeta)
        if not res or not os.path.exists(out_master):
            print("   master_mix FAILED")
            rc = 1
            continue
        fl = res.get('final_lufs') if isinstance(res, dict) else res
        print(f"   reported final_lufs = {fl}")
        if isinstance(res, dict):
            print(f"   stereo phase: {_corr_str(res.get('phase_correlation'))}   "
                  f"mono: {_mono_str(res.get('mono_compatibility'))}")
        print(f"   wrote {out_master}")

        # ── 3) before/after scorecard (full for the anchor + produced, brief alt) ─
        new = am.measure_master(out_master)
        if full:
            _print_full_scorecard(old, new, stems, vpaths)
        else:
            _print_dynamics(old, new, brief=True)
        written.append((label, out_master))

    print("\n" + "=" * 80)
    print("LISTEN / COMPARE — renders of the same song (shipped evidence untouched):")
    for label, p in written:
        print(f"  • {label}\n      {p}")
    print("\n  CLEAN vs MAGIC — both on your winning DELIVERED balance:")
    print("    master_delivered_balance.wav   vs   master_produced.wav")
    print("    (your pick, clean / no fx)          (same balance + fixed magic:")
    print("                                         tight 12 ms reverb, dry level kept)")
    print("\nShipped evidence left untouched at:", shipped_master)
    print("=" * 80)
    return rc


if __name__ == "__main__":
    pj = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROJECT
    raise SystemExit(render(pj))
