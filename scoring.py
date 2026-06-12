"""
scoring.py — the HONEST mix scorecard that replaces the single fake "Radio Ready"
number (templates/index.html updateMixHealth, which handed a clipped/truncated
master up to 100/100 on loudness+phase alone).

The corrective-rebuild mandate: separate TECHNICAL COMPLIANCE from MUSICAL POLISH,
score four lanes honestly, and never claim 90+ unless every lane earns it.

Four categories:
  A. Technical Safety   — objective, fully measurable. True-peak, hard-clipping,
                          bit-depth vs delivered, sample-rate, length/truncation,
                          stereo phase, DC. THIS is the only lane that can reach 100.
  B. Vocal Quality      — PROXY (measured indicators, not ears). Alignment integrity
                          + a buried/harsh sanity check. Capped at 85.
  C. Instrument Mix     — PROXY. Delivered-balance preservation + collisions. Cap 88.
  D. Commercial Ready   — PROXY, lowest confidence. Loudness-in-range + dynamics, and
                          a REFERENCE comparison. With NO reference it is capped at 70,
                          which makes a 90+ overall mathematically impossible — you
                          cannot certify "radio-ready" blind.

Honesty is encoded in the NUMBERS, not just the text:
  • per-category measurement caps (only objective Technical Safety reaches 100),
  • a hard-failure gate (clipping/overs/truncation caps the WHOLE score at 55 — not
    safe to ship at any musical quality),
  • the mandate gate: no 90+ overall unless all four lanes are >= 80.

This module is pure/testable. The app feeds it a master path + a context dict; missing
context degrades to UNKNOWN (lowers the score / confidence) rather than passing silently.

See test_scoring.py for the proofs (shipped Carinito must NOT reach the old 90+, etc.).
"""
import os
import numpy as np
import soundfile as sf

import audit_master as am

SUBTYPE_BITS = {'PCM_16': 16, 'PCM_24': 24, 'PCM_32': 32, 'FLOAT': 32, 'DOUBLE': 64}
PASS, WARN, FAIL, UNKNOWN = 'pass', 'warn', 'fail', 'unknown'

# Measurement ceilings — the score a lane can reach from metering ALONE.
# Only Technical Safety is objective enough to certify to 100 without ears.
CAP_TECHNICAL      = 100
CAP_VOCAL          = 85
CAP_INSTRUMENT     = 88
CAP_COMMERCIAL_REF = 85   # with a commercial reference to compare against
CAP_COMMERCIAL_NOREF = 70 # without one — cannot certify commercial readiness blind


def _check(name, status, detail):
    return {'name': name, 'status': status, 'detail': detail}


def _aggregate(checks, fail_hit=40, warn_hit=12, unknown_hit=8, cap=100):
    score = 100.0
    for c in checks:
        if c['status'] == FAIL:
            score -= fail_hit
        elif c['status'] == WARN:
            score -= warn_hit
        elif c['status'] == UNKNOWN:
            score -= unknown_hit
    return int(max(0.0, min(float(cap), round(score))))


def _stereo(path):
    d, sr = sf.read(path, always_2d=True)
    return d, sr


def _clip_fingerprint(d):
    """Distinguish HARD CLIPPING from legitimate limiting.

    Hard clipping (np.clip at full scale) flat-tops the waveform AT the digital
    ceiling: consecutive samples sit at ±~1.0 and are nearly identical to each
    other. A true-peak LIMITER also parks many samples near ITS ceiling, but (a)
    that ceiling is below full scale and (b) the samples still vary sample-to-
    sample — it scales, it doesn't slice. So the fingerprint is: near DIGITAL
    full-scale AND part of a flat run.

    Returns (flat_top_ratio, peak_linear).
    """
    peak = float(np.max(np.abs(d))) if d.size else 0.0
    if peak <= 0:
        return 0.0, peak
    NEAR_FS = 0.98               # ~ -0.18 dBFS — only true full-scale pins count
    FLAT = 1.0 / 32768.0        # consecutive samples ~identical (16-bit LSB)
    ratios = []
    for ch in (d.T if d.ndim == 2 else d[None, :]):
        a = np.abs(ch)
        near = a >= NEAR_FS
        if ch.size < 2:
            ratios.append(0.0)
            continue
        flat = np.abs(np.diff(ch)) < FLAT
        clip_mask = near[:-1] & near[1:] & flat     # flat-top AT full scale
        ratios.append(float(np.mean(clip_mask)))
    return (max(ratios) if ratios else 0.0), peak


# ── A. TECHNICAL SAFETY (objective) ───────────────────────────────────────────
def technical_safety(master_path, m, ctx):
    checks = []
    d, sr = _stereo(master_path)

    tp = m['true_peak_dbtp']
    if tp <= -1.0:
        checks.append(_check('True peak', PASS, f'{tp:+.2f} dBTP (within -1.0 ceiling)'))
    elif tp <= 0.0:
        checks.append(_check('True peak', WARN, f'{tp:+.2f} dBTP (over the -1 dBTP ceiling)'))
    else:
        checks.append(_check('True peak', FAIL,
                             f'{tp:+.2f} dBTP — inter-sample OVERS, clips on lossy encode'))

    flat_ratio, peak = _clip_fingerprint(d)
    sp = 20 * np.log10(peak + 1e-12)
    if flat_ratio > 1e-4 and sp >= -0.5:
        checks.append(_check('Hard clipping', FAIL,
                             f'{flat_ratio*100:.3f}% flat-topped at full-scale (hard-clipped)'))
    elif sp >= -0.3:
        checks.append(_check('Hard clipping', WARN, f'sample peak {sp:+.2f} dBFS — no headroom'))
    else:
        checks.append(_check('Hard clipping', PASS, f'sample peak {sp:+.2f} dBFS — clean headroom'))

    out_bits = SUBTYPE_BITS.get(m['subtype'])
    dvd = ctx.get('delivered_bit_depth')
    if dvd and out_bits:
        if out_bits >= dvd:
            checks.append(_check('Bit depth', PASS, f'{m["subtype"]} >= delivered {dvd}-bit'))
        else:
            checks.append(_check('Bit depth', FAIL,
                                 f'{m["subtype"]} — truncated from delivered {dvd}-bit'))
    else:
        checks.append(_check('Bit depth', UNKNOWN, f'output {m["subtype"]}, delivered depth unknown'))

    dsr = ctx.get('delivered_sr')
    if dsr and m['sr'] != dsr:
        checks.append(_check('Sample rate', WARN, f'{m["sr"]} Hz vs delivered {dsr} Hz'))
    else:
        checks.append(_check('Sample rate', PASS, f'{m["sr"]} Hz'))

    dfr = ctx.get('delivered_frames')
    if dfr:
        diff = m['frames'] - dfr
        if abs(diff) <= int(0.05 * m['sr']):
            checks.append(_check('Length', PASS, f'{m["frames"]} smp matches delivered'))
        elif diff < 0:
            checks.append(_check('Length', FAIL,
                                 f'{abs(diff)} smp SHORTER than delivered — truncated'))
        else:
            checks.append(_check('Length', WARN, f'{diff} smp longer than delivered'))
    else:
        checks.append(_check('Length', UNKNOWN, f'{m["frames"]} smp, delivered length unknown'))

    if d.shape[1] >= 2:
        L, R = d[:, 0], d[:, 1]
        denom = np.std(L) * np.std(R)
        corr = float(np.mean((L - L.mean()) * (R - R.mean())) / denom) if denom > 1e-12 else 1.0
        if corr >= 0.3:
            checks.append(_check('Stereo phase', PASS, f'L/R corr {corr:+.2f} (mono-safe)'))
        elif corr >= 0.0:
            checks.append(_check('Stereo phase', WARN, f'L/R corr {corr:+.2f} — very wide, check mono'))
        else:
            checks.append(_check('Stereo phase', FAIL, f'L/R corr {corr:+.2f} — phase inversion'))
    else:
        checks.append(_check('Stereo phase', PASS, 'mono master'))

    dc = float(np.mean(d)) if d.size else 0.0
    if abs(dc) < 1e-3:
        checks.append(_check('DC offset', PASS, f'{dc:+.5f} (negligible)'))
    else:
        checks.append(_check('DC offset', WARN, f'{dc:+.5f} — DC present'))

    hard_fail = any(c['status'] == FAIL for c in checks
                    if c['name'] in ('True peak', 'Hard clipping', 'Bit depth', 'Length'))
    return {'label': 'A. Technical Safety', 'confidence': 'measured',
            'score': _aggregate(checks, fail_hit=45, warn_hit=12, cap=CAP_TECHNICAL),
            'checks': checks, 'hard_fail': hard_fail}


# ── B. VOCAL QUALITY (proxy) ──────────────────────────────────────────────────
def vocal_quality(m, ctx):
    checks = []
    va = ctx.get('vocal_alignment')   # {'verdict': 'ALIGNED'|..., 'flags':[...]} or None
    if va is None:
        checks.append(_check('Lead/layer alignment', UNKNOWN, 'no alignment report supplied'))
    else:
        verdict = (va.get('verdict') or '').upper()
        flags = va.get('flags') or []
        if verdict.startswith('ALIGN') and not flags:
            checks.append(_check('Lead/layer alignment', PASS, 'vocal layers aligned, formats consistent'))
        elif flags:
            checks.append(_check('Lead/layer alignment', FAIL, f'{len(flags)} alignment flag(s): {flags[0]}'))
        else:
            checks.append(_check('Lead/layer alignment', WARN, f'verdict {verdict or "unknown"}'))

    # Harsh/essy sanity (proxy) — presence/high band excess vs mid in the MASTER.
    tilt = am._relative_tilt(m['bands'])
    hi = max(tilt.get('presence', -99), tilt.get('high', -99))
    if hi > 8.0:
        checks.append(_check('Harshness (proxy)', WARN, f'presence/high +{hi:.1f} dB vs mid — possibly harsh'))
    else:
        checks.append(_check('Harshness (proxy)', PASS, f'presence/high {hi:+.1f} dB vs mid — not spiky'))

    # Lead presence (proxy) — supplied as lead-stem LUFS minus master LUFS.
    lvb = ctx.get('lead_vs_mix_db')
    if lvb is None:
        checks.append(_check('Lead presence (proxy)', UNKNOWN, 'lead-vs-mix level not supplied'))
    elif lvb < -14:
        checks.append(_check('Lead presence (proxy)', WARN, f'lead {lvb:.1f} dB under mix — may be buried'))
    elif lvb > 3:
        checks.append(_check('Lead presence (proxy)', WARN, f'lead {lvb:+.1f} dB over mix — may dominate'))
    else:
        checks.append(_check('Lead presence (proxy)', PASS, f'lead {lvb:+.1f} dB vs mix — in pocket'))

    return {'label': 'B. Vocal Quality', 'confidence': 'proxy — needs your ears',
            'score': _aggregate(checks, fail_hit=35, warn_hit=12, unknown_hit=10, cap=CAP_VOCAL),
            'checks': checks, 'hard_fail': False}


# ── C. INSTRUMENT MIX (proxy) ─────────────────────────────────────────────────
def instrument_mix(m, ctx):
    checks = []
    sd, sm = ctx.get('balance_spread_delivered'), ctx.get('balance_spread_mixed')
    if sd is not None and sm is not None:
        if abs(sm - sd) <= 1.0:
            checks.append(_check('Delivered balance', PASS,
                                 f'inter-stem spread preserved ({sd:.2f}->{sm:.2f} dB)'))
        else:
            checks.append(_check('Delivered balance', WARN,
                                 f'spread shifted {sd:.2f}->{sm:.2f} dB (flattened?)'))
    else:
        checks.append(_check('Delivered balance', UNKNOWN, 'balance spread not supplied'))

    coll = ctx.get('collisions')
    if coll is None:
        checks.append(_check('Frequency collisions', UNKNOWN, 'collision scan not supplied'))
    elif coll == 0:
        checks.append(_check('Frequency collisions', PASS, 'no unresolved stem collisions'))
    elif coll <= 2:
        checks.append(_check('Frequency collisions', WARN, f'{coll} collision(s) — minor masking'))
    else:
        checks.append(_check('Frequency collisions', FAIL, f'{coll} collisions — stems masking'))

    # Low-end sanity (proxy). Thin OR boomy both flagged as WARN (tone work is deferred).
    tilt = am._relative_tilt(m['bands'])
    low = tilt.get('low', 0.0)
    if low < -4.0:
        checks.append(_check('Low-end (proxy)', WARN, f'low band {low:+.1f} dB vs mid — thin'))
    elif low > 8.0:
        checks.append(_check('Low-end (proxy)', WARN, f'low band {low:+.1f} dB vs mid — boomy'))
    else:
        checks.append(_check('Low-end (proxy)', PASS, f'low band {low:+.1f} dB vs mid'))

    return {'label': 'C. Instrument Mix', 'confidence': 'proxy — needs your ears',
            'score': _aggregate(checks, fail_hit=30, warn_hit=12, unknown_hit=10, cap=CAP_INSTRUMENT),
            'checks': checks, 'hard_fail': False}


# ── D. COMMERCIAL READINESS (proxy, lowest confidence) ────────────────────────
def commercial_readiness(m, ctx):
    checks = []
    lufs = m['lufs']
    lo, hi = ctx.get('target_lufs_range', (-12.0, -8.0))
    if lufs is None:
        checks.append(_check('Loudness', UNKNOWN, 'LUFS unmeasurable'))
    elif lo <= lufs <= hi:
        checks.append(_check('Loudness', PASS, f'{lufs:.1f} LUFS in target {lo:.0f}..{hi:.0f}'))
    elif lo - 1.5 <= lufs <= hi + 1.5:
        checks.append(_check('Loudness', WARN, f'{lufs:.1f} LUFS just outside {lo:.0f}..{hi:.0f}'))
    else:
        checks.append(_check('Loudness', FAIL, f'{lufs:.1f} LUFS far from target {lo:.0f}..{hi:.0f}'))

    crest = m['crest_db']
    if crest is None:
        checks.append(_check('Dynamics', UNKNOWN, 'crest unmeasurable'))
    elif crest < 6:
        checks.append(_check('Dynamics', WARN, f'crest {crest:.1f} dB — squashed'))
    elif crest > 18:
        checks.append(_check('Dynamics', WARN, f'crest {crest:.1f} dB — very dynamic for a master'))
    else:
        checks.append(_check('Dynamics', PASS, f'crest {crest:.1f} dB — healthy'))

    ref = ctx.get('reference_tilt')   # dict band->dB vs mid, from a commercial reference
    capped_no_ref = False
    if ref is None:
        checks.append(_check('Reference match', UNKNOWN,
                             'NO commercial reference supplied — cannot certify radio-ready blind'))
        capped_no_ref = True
    else:
        tilt = am._relative_tilt(m['bands'])
        dev = float(np.mean([abs(tilt.get(b, 0) - ref.get(b, 0)) for b in ref]))
        if dev <= 2.0:
            checks.append(_check('Reference match', PASS, f'avg band dev {dev:.1f} dB vs reference'))
        elif dev <= 4.0:
            checks.append(_check('Reference match', WARN, f'avg band dev {dev:.1f} dB vs reference'))
        else:
            checks.append(_check('Reference match', FAIL, f'avg band dev {dev:.1f} dB vs reference'))

    cap = CAP_COMMERCIAL_NOREF if capped_no_ref else CAP_COMMERCIAL_REF
    out = {'label': 'D. Commercial Readiness', 'confidence': 'proxy — needs ears + reference',
           'score': _aggregate(checks, fail_hit=30, warn_hit=12, unknown_hit=12, cap=cap),
           'checks': checks, 'hard_fail': False, 'capped_no_reference': capped_no_ref}
    return out


# ── OVERALL (gated) ───────────────────────────────────────────────────────────
def _verdict(overall, hard_fail):
    if hard_fail:
        return "NOT SAFE TO SHIP — failing technical checks below, regardless of how it sounds."
    if overall >= 90:
        return "Strong on every lane — still confirm by ear against a commercial reference."
    if overall >= 75:
        return "Technically sound; the musical polish lanes are proxies — trust your ears."
    if overall >= 55:
        return "Usable draft with clear weaknesses listed below."
    return "Not ready — multiple weak lanes."


def score_master(master_path, ctx=None):
    """Top-level: return the honest four-lane scorecard for a finished master.

    ctx (all optional, degrade to UNKNOWN if missing):
      delivered_bit_depth, delivered_sr, delivered_frames,
      vocal_alignment {'verdict','flags'}, lead_vs_mix_db,
      balance_spread_delivered, balance_spread_mixed, collisions,
      target_lufs_range (lo,hi), reference_tilt {band: dB vs mid}
    """
    ctx = ctx or {}
    if not os.path.exists(master_path):
        return {'error': f'master not found: {master_path}'}
    m = am.measure_master(master_path)

    A = technical_safety(master_path, m, ctx)
    B = vocal_quality(m, ctx)
    C = instrument_mix(m, ctx)
    D = commercial_readiness(m, ctx)
    cats = {'technical': A, 'vocal': B, 'instrument': C, 'commercial': D}

    weighted = 0.30 * A['score'] + 0.30 * B['score'] + 0.20 * C['score'] + 0.20 * D['score']
    overall = int(round(weighted))
    gates = []

    if A['hard_fail']:
        if overall > 55:
            overall = 55
        gates.append('Technical Safety hard-failed (clipping / inter-sample overs / '
                     'bit-depth truncation / truncated length) — not safe to ship at any '
                     'musical quality, capped at 55.')

    lowest = min(A['score'], B['score'], C['score'], D['score'])
    if lowest < 80 and overall >= 90:
        overall = 89
        gates.append(f'No 90+ overall unless ALL four lanes are >= 80 (weakest lane = {lowest}).')

    if D.get('capped_no_reference'):
        gates.append('Commercial Readiness capped at 70 — no commercial reference was '
                     'provided, so radio-readiness cannot be certified by measurement.')

    return {
        'overall': overall,
        'gates': gates,
        'verdict': _verdict(overall, A['hard_fail']),
        'needs_listening': True,
        'caveat': 'Lanes B/C/D are measured PROXIES, not a substitute for listening '
                  'against a commercial reference.',
        'categories': cats,
        'master_metrics': {k: m[k] for k in
                           ('lufs', 'true_peak_dbtp', 'peak_dbfs', 'crest_db',
                            'plr_db', 'subtype', 'sr', 'frames')},
    }


VOCAL_ROLE_MAP = {
    'lead_vocal': 'lead', 'lead_primary': 'lead', 'lead_double': 'double',
    'harmony_vocal': 'harmony', 'background_vocal': 'background', 'adlib_vocal': 'adlib',
}


def _safe_lufs(path):
    """Integrated LUFS of a file, or None. Never raises."""
    try:
        import pyloudnorm as pyln
        d, sr = sf.read(path, always_2d=True)
        v = float(pyln.Meter(sr).integrated_loudness(d.astype(np.float64)))
        return v if np.isfinite(v) else None
    except Exception:
        return None


def build_context(stems, collisions=0, ref_path=None, mix_lufs=None,
                  target_lufs_range=(-12.0, -8.0)):
    """Assemble a score_master() context from a normalized stem list. Best-effort:
    anything unmeasurable is simply omitted (-> UNKNOWN in the scorecard) rather
    than faked. SINGLE source of truth shared by the Flask route and offline tools.

    stems: list of dicts with keys upload_path, processed_path, stem_type,
           original_filename, index (any may be missing).
    """
    import alignment_audit
    ctx = {'target_lufs_range': target_lufs_range, 'collisions': collisions}
    max_bits, sr0, max_frames = 0, None, 0
    deliv, proc, vocals = [], [], []
    for s in sorted(stems, key=lambda x: x.get('index', 0)):
        up, pp = s.get('upload_path'), s.get('processed_path')
        if up and os.path.exists(up):
            try:
                info = sf.info(up)
                max_bits = max(max_bits, SUBTYPE_BITS.get(info.subtype, 0))
                sr0 = sr0 or info.samplerate
                max_frames = max(max_frames, info.frames)
                deliv.append(_safe_lufs(up))
            except Exception:
                pass
        if pp and os.path.exists(pp):
            proc.append(_safe_lufs(pp))
        role = VOCAL_ROLE_MAP.get(s.get('stem_type', ''))
        vpath = pp if (pp and os.path.exists(pp)) else (up if (up and os.path.exists(up)) else None)
        if role and vpath:
            vocals.append({'name': s.get('original_filename') or os.path.basename(vpath),
                           'role': role, 'path': vpath})

    if max_bits:
        ctx['delivered_bit_depth'] = max_bits
    if sr0:
        ctx['delivered_sr'] = sr0
    if max_frames:
        ctx['delivered_frames'] = max_frames

    def _spread(vals):
        v = [x for x in vals if x is not None and np.isfinite(x)]
        return float(np.std(v)) if len(v) >= 2 else None
    sd, sm = _spread(deliv), _spread(proc if proc else deliv)
    if sd is not None:
        ctx['balance_spread_delivered'] = sd
    if sm is not None:
        ctx['balance_spread_mixed'] = sm

    lead = next((v for v in vocals if v['role'] == 'lead'), None)
    if lead and mix_lufs is not None:
        ll = _safe_lufs(lead['path'])
        if ll is not None:
            ctx['lead_vs_mix_db'] = float(ll - mix_lufs)

    if len(vocals) >= 2:
        try:
            rep = alignment_audit.vocal_alignment_report(vocals)
            ctx['vocal_alignment'] = {'verdict': rep.get('verdict', 'CHECK'),
                                      'flags': rep.get('flags', [])}
        except Exception as e:
            print(f"[scoring.build_context] alignment failed: {e}")

    if ref_path and os.path.exists(ref_path):
        try:
            d, sr = sf.read(ref_path, always_2d=True)
            ctx['reference_tilt'] = am._relative_tilt(
                am.band_energy_db(d.mean(axis=1).astype(np.float64), sr))
        except Exception as e:
            print(f"[scoring.build_context] reference tilt failed: {e}")
    return ctx


def format_scorecard_text(card):
    """Plain-text scorecard for CLI / reports."""
    if 'error' in card:
        return f"SCORECARD ERROR: {card['error']}"
    lines = []
    lines.append(f"OVERALL: {card['overall']}/100   {card['verdict']}")
    for key in ('technical', 'vocal', 'instrument', 'commercial'):
        c = card['categories'][key]
        lines.append(f"\n  {c['label']}: {c['score']}/100  ({c['confidence']})")
        for ch in c['checks']:
            mark = {'pass': 'OK  ', 'warn': 'WARN', 'fail': 'FAIL', 'unknown': '? '}[ch['status']]
            lines.append(f"      [{mark}] {ch['name']}: {ch['detail']}")
    if card['gates']:
        lines.append("\n  GATES APPLIED:")
        for g in card['gates']:
            lines.append(f"      • {g}")
    lines.append(f"\n  {card['caveat']}")
    return "\n".join(lines)
