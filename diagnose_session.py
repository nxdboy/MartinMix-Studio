"""
diagnose_session.py — point the audit tools at a REAL Martin Mix Studio session
and report hard numbers. Reusable across the multiple failed runs.

Usage:
    venv/bin/python diagnose_session.py projects/Carinito_Cover_645b5049.json

It reads a project JSON (upload paths + stem types + indices), finds the matching
processed stems in outputs/<session_id>/stem_<i>_processed.wav, and reports:

  A. Per-stem inventory: sample rate, channels, samples, duration, peak, RMS,
     integrated LUFS (real measurement, not the cached value), % non-silent,
     first onset.
  B. INPUT vocal alignment — were the vocal stems delivered aligned to each other?
  C. INPUT -> OUTPUT per-stem alignment — did processing shift/stretch/truncate?
  D. OUTPUT vocal alignment — are the processed vocals still aligned to each other?
  E. Balance check — what the per-stem -20 LUFS normalization does to the
     loudness relationships the artist actually delivered.

Nothing here modifies audio.
"""

import os
import sys
import json
import numpy as np

import soundfile as sf
import pyloudnorm as pyln

import alignment_audit as aa

VOCAL_TYPES = {'lead_vocal', 'harmony_vocal', 'background_vocal', 'adlib_vocal', 'vocal_auto'}
STEM_NORMALIZE_LUFS = -20.0   # mirrors audio_engine.master_mix


def _stem_stats(path):
    """Objective stats for one file. Returns dict (no heavy arrays kept)."""
    data, sr = sf.read(path, always_2d=True)            # (N, ch)
    n, ch = data.shape
    mono = data.mean(axis=1)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    rms = float(np.sqrt(np.mean(data ** 2))) if data.size else 0.0

    meter = pyln.Meter(sr)
    try:
        lufs = float(meter.integrated_loudness(data))
        if not np.isfinite(lufs):
            lufs = float('-inf')
    except Exception:
        lufs = float('-inf')

    # % of 50 ms frames above a -60 dBFS floor → tells us if a stem is mostly silent
    fr = max(1, int(sr * 0.05))
    nfr = max(1, n // fr)
    active = 0
    for i in range(nfr):
        seg = mono[i * fr:(i + 1) * fr]
        if seg.size and np.sqrt(np.mean(seg ** 2)) > 10 ** (-60 / 20):
            active += 1
    pct_active = 100.0 * active / nfr

    return {
        'sr': sr, 'channels': ch, 'samples': n,
        'duration_s': round(n / sr, 3),
        'peak_dbfs': round(20 * np.log10(peak + 1e-12), 2),
        'rms_dbfs': round(20 * np.log10(rms + 1e-12), 2),
        'lufs': (round(lufs, 2) if np.isfinite(lufs) else None),
        'pct_active': round(pct_active, 1),
        'first_onset_s': round(aa.first_transient_sample(mono, sr) / sr, 3),
    }


def diagnose(project_json):
    meta = json.load(open(project_json))
    sid = meta['session_id']
    stems = meta['stems']
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, 'outputs', sid)

    print("=" * 78)
    print(f"SESSION DIAGNOSTIC — {meta.get('project_name')}  [{sid[:8]}]")
    print("=" * 78)

    # ── A. Inventory ──────────────────────────────────────────────────────────
    print("\nA. PER-STEM INVENTORY (input stems, as delivered)")
    print(f"{'idx':>3} {'type':<17} {'sr':>6} {'ch':>2} {'dur':>7} "
          f"{'LUFS':>7} {'peak':>7} {'act%':>5}  file")
    rows = []
    for s in stems:
        ip = s['upload_path']
        if not os.path.exists(ip):
            print(f"{s['index']:>3} {s['stem_type']:<17}  MISSING: {ip}")
            continue
        st = _stem_stats(ip)
        rows.append((s, st))
        lufs_str = f"{st['lufs']:>7.1f}" if st['lufs'] is not None else "   -inf"
        print(f"{s['index']:>3} {s['stem_type']:<17} {st['sr']:>6} {st['channels']:>2} "
              f"{st['duration_s']:>6.1f}s {lufs_str} {st['peak_dbfs']:>6.1f} "
              f"{st['pct_active']:>5.0f}  {os.path.basename(ip)}")

    # Sample-rate / channel consistency
    srs = {st['sr'] for _, st in rows}
    chs = {st['channels'] for _, st in rows}
    print(f"\n   sample rates present: {sorted(srs)}   channel counts: {sorted(chs)}")
    if len(srs) > 1:
        print("   ⚠ MIXED SAMPLE RATES — alignment & loudness comparisons are unreliable")

    # Flag what the -20 LUFS normalizer would actually do, and distinguish a
    # genuinely silent stem from a SPARSE-but-loud accent vocal. (An earlier
    # version of this warning wrongly called these "near-silent ... huge gain";
    # they are loud short shouts, and the normalizer ATTENUATES them.)
    for s, st in rows:
        name = os.path.basename(s['upload_path'])
        if st['lufs'] is None:
            print(f"   ⚠ idx {s['index']} '{name}': LUFS unmeasurable (silent stem)")
            continue
        gain = STEM_NORMALIZE_LUFS - st['lufs']
        if st['pct_active'] < 5:
            print(f"   • idx {s['index']} '{name}': SPARSE accent — only {st['pct_active']}% "
                  f"active but peak {st['peak_dbfs']}dBFS, integrated {st['lufs']} LUFS. "
                  f"The -20 LUFS normalizer would apply {gain:+.1f} dB; integrated-LUFS "
                  f"targeting is unreliable on sparse content (gating ignores the silence).")
        elif abs(gain) > 12:
            print(f"   ⚠ idx {s['index']} '{name}': normalizing {st['lufs']} LUFS -> "
                  f"{STEM_NORMALIZE_LUFS} LUFS applies {gain:+.1f} dB — extreme gain change")

    # ── B. INPUT vocal alignment ──────────────────────────────────────────────
    print("\nB. INPUT VOCAL ALIGNMENT (were the vocals delivered in sync?)")
    vocal_stems_in = [
        {'name': os.path.basename(s['upload_path']),
         'role': 'lead' if s['stem_type'] == 'lead_vocal' else s['stem_type'],
         'path': s['upload_path']}
        for s, _ in rows if s['stem_type'] in VOCAL_TYPES
    ]
    if len(vocal_stems_in) >= 2:
        rep_in = aa.vocal_alignment_report(vocal_stems_in)
        print(aa.format_alignment_text(rep_in))
    else:
        print("   (not enough vocal stems to compare)")

    # ── C. INPUT -> OUTPUT per-stem alignment ────────────────────────────────
    print("\nC. INPUT -> OUTPUT PER-STEM ALIGNMENT (did processing move it?)")
    out_paths = {}
    for s, _ in rows:
        op = os.path.join(out_dir, f"stem_{s['index']}_processed.wav")
        if os.path.exists(op):
            out_paths[s['index']] = op
            r = aa.stem_alignment_report(s['upload_path'], op)
            flags = "; ".join(r['flags']) if r['flags'] else "clean"
            print(f"   idx {s['index']} [{s['stem_type']}] {r['verdict']:<6} "
                  f"lag={r['lag_ms']:+.1f}ms corr={r['correlation']:.2f} "
                  f"len_delta={r['length_delta_samples']} :: {flags}")
        else:
            print(f"   idx {s['index']} [{s['stem_type']}] no processed output found")

    # ── D. OUTPUT vocal alignment ─────────────────────────────────────────────
    print("\nD. OUTPUT VOCAL ALIGNMENT (are processed vocals still in sync?)")
    vocal_stems_out = [
        {'name': f"stem_{s['index']}_{s['stem_type']}",
         'role': 'lead' if s['stem_type'] == 'lead_vocal' else s['stem_type'],
         'path': out_paths[s['index']]}
        for s, _ in rows
        if s['stem_type'] in VOCAL_TYPES and s['index'] in out_paths
    ]
    if len(vocal_stems_out) >= 2:
        rep_out = aa.vocal_alignment_report(vocal_stems_out)
        print(aa.format_alignment_text(rep_out))
    else:
        print("   (not enough processed vocal stems to compare)")

    # ── E. Balance distortion from per-stem -20 LUFS normalization ────────────
    print("\nE. BALANCE CHECK — delivered loudness vs forced -20 LUFS normalization")
    print("   (positive 'gain' = how much the normalizer would push the stem)")
    measured = [(s, st) for s, st in rows if st['lufs'] is not None]
    if measured:
        loudest = max(measured, key=lambda x: x[1]['lufs'])
        for s, st in measured:
            gain = STEM_NORMALIZE_LUFS - st['lufs']
            rel = st['lufs'] - loudest[1]['lufs']
            print(f"   idx {s['index']:>1} [{s['stem_type']:<16}] "
                  f"delivered {st['lufs']:>6.1f} LUFS "
                  f"({rel:+5.1f} dB vs loudest) -> normalizer gain {gain:+5.1f} dB")
        print("   The artist's delivered balance (the +/- dB column) is discarded;")
        print("   every stem is yanked to -20 LUFS then re-gained by a fixed table.")

    print("\n" + "=" * 78)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python diagnose_session.py <project_json>")
        raise SystemExit(2)
    diagnose(sys.argv[1])
