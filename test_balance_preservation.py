"""
test_balance_preservation.py — proves Task #4: the mix bus PRESERVES the artist's
delivered inter-stem balance instead of flattening every stem to equal loudness.

The bug: master_mix normalized EVERY stem independently to -20 LUFS, so the
relative loudness the artist exported (e.g. a deliberately-hot adlib sitting above
the lead) was discarded before the role-gain table even ran.

The fix: a SINGLE group offset, anchored to the lead vocal (else the loudest stem),
shifts the whole group so the anchor lands near -20 LUFS while every stem keeps its
delivered level *relative to the lead*.

We prove it three ways:
  1. Synthetic stems at KNOWN dB offsets — group offset keeps the spread, per-stem
     normalization collapses it to ~0.
  2. The REAL Carinito stems — same contrast on the actual delivered balance.
  3. End-to-end smoke — master_mix runs the new path on the processed stems into a
     TEMP dir (never overwriting the shipped outputs/ evidence) and emits valid
     stereo.

Run:  venv/bin/python test_balance_preservation.py
Exit 0 = all assertions pass.
"""
import os
import json
import tempfile
import numpy as np
import soundfile as sf

import audio_engine as ae

SID = "645b5049-8cf9-468b-812a-439998717519"
PROJECT_JSON = f"projects/Carinito_Cover_{SID[:8]}.json"
SR = 44100


def _per_stem_normalized(arrays, sr, target=-20.0):
    """Replicate the OLD behavior: normalize each stem independently to `target`
    (silent/unmeasurable stems left unchanged, gain clamped ±20 dB)."""
    out = []
    for a in arrays:
        l = ae._measure_lufs(a, sr)
        if l is None:
            out.append(a)
        else:
            g = float(np.clip(target - l, -20.0, 20.0))
            out.append((a * ae.db_to_lin(g)).astype(a.dtype))
    return out


def _group_normalized(arrays, types, sr, target=-20.0):
    off = ae._group_normalize_offset(arrays, types, sr, target)
    scale = ae.db_to_lin(off)
    return [(a * scale).astype(a.dtype) for a in arrays], off


def _lufs_vec(arrays, sr):
    """Measured LUFS per stem; None where unmeasurable."""
    return [ae._measure_lufs(a, sr) for a in arrays]


def _spread(vec):
    """Std-dev of the measurable LUFS values (dB). 0 == fully flattened."""
    m = [v for v in vec if v is not None]
    return float(np.std(m)) if len(m) >= 2 else 0.0


def main():
    passed = failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        flag = "PASS" if cond else "FAIL"
        passed += 1 if cond else 0
        failed += 0 if cond else 1
        print(f"  {flag}  {name}  {detail}")

    print("balance-preservation test (Task #4)")

    # ── 1) SYNTHETIC: known dB offsets, lead deliberately NOT the loudest ────────
    print("\n1. synthetic stems at known offsets")
    rng = np.random.default_rng(7)
    base = rng.standard_normal((2, SR * 8)).astype(np.float64) * 0.05
    syn_types = ['lead_vocal', 'background_vocal', 'adlib_vocal', 'guitar']
    syn_off_db = {'lead_vocal': -6.0, 'background_vocal': -12.0,
                  'adlib_vocal': 0.0, 'guitar': -9.0}   # adlib hottest, lead middle
    syn = [(base * ae.db_to_lin(syn_off_db[t])).astype(np.float64) for t in syn_types]

    delivered = _lufs_vec(syn, SR)
    lead_i = syn_types.index('lead_vocal')

    grp, off = _group_normalized(syn, syn_types, SR)
    grp_lufs = _lufs_vec(grp, SR)
    per = _per_stem_normalized(syn, SR)
    per_lufs = _lufs_vec(per, SR)

    # delivered relationship to the lead, preserved exactly by a uniform offset
    rel_in = [d - delivered[lead_i] for d in delivered]
    rel_out = [g - grp_lufs[lead_i] for g in grp_lufs]
    max_rel_err = max(abs(a - b) for a, b in zip(rel_in, rel_out))
    check("group offset preserves every stem's level vs the lead (<0.3 dB)",
          max_rel_err < 0.3, f"max rel err={max_rel_err:.3f} dB")
    check("group offset lands the lead at -20 LUFS (±0.5)",
          abs(grp_lufs[lead_i] + 20.0) < 0.5, f"lead={grp_lufs[lead_i]:.2f} LUFS")
    check("group offset keeps the delivered spread",
          abs(_spread(grp_lufs) - _spread(delivered)) < 0.3,
          f"delivered std={_spread(delivered):.2f} -> group std={_spread(grp_lufs):.2f} dB")
    check("per-stem normalization FLATTENS the spread (proves old bug)",
          _spread(per_lufs) < 0.5,
          f"per-stem std={_spread(per_lufs):.2f} dB (was {_spread(delivered):.2f})")
    check("adlib stays above lead after group offset (delivered order kept)",
          grp_lufs[syn_types.index('adlib_vocal')] > grp_lufs[lead_i],
          f"adlib={grp_lufs[syn_types.index('adlib_vocal')]:.1f} lead={grp_lufs[lead_i]:.1f}")

    # ── 2) REAL Carinito delivered stems ────────────────────────────────────────
    print("\n2. real Carinito delivered stems")
    if os.path.exists(PROJECT_JSON):
        meta = json.load(open(PROJECT_JSON))
        stems = sorted(meta['stems'], key=lambda s: s['index'])
        arrs, types, names = [], [], []
        for s in stems:
            p = s['upload_path']
            if not os.path.exists(p):
                continue
            a, sr = sf.read(p, always_2d=True)
            arrs.append(ae.ensure_stereo(a.T).astype(np.float64))
            types.append(s['stem_type'])
            names.append(os.path.basename(p))
        if len(arrs) >= 3 and 'lead_vocal' in types:
            lead_i = types.index('lead_vocal')
            delivered = _lufs_vec(arrs, SR)
            grp, off = _group_normalized(arrs, types, SR)
            grp_lufs = _lufs_vec(grp, SR)
            per = _per_stem_normalized(arrs, SR)
            per_lufs = _lufs_vec(per, SR)

            print(f"   anchor=lead  group offset={off:+.2f} dB")
            for t, n, d, g in zip(types, names, delivered, grp_lufs):
                ds = f"{d:6.1f}" if d is not None else "  -inf"
                gs = f"{g:6.1f}" if g is not None else "  -inf"
                print(f"     [{t:<16}] delivered {ds} LUFS -> group {gs} LUFS  {n}")

            # relative-to-lead preserved for every measurable stem
            errs = [abs((d - delivered[lead_i]) - (g - grp_lufs[lead_i]))
                    for d, g in zip(delivered, grp_lufs)
                    if d is not None and g is not None]
            max_rel_err = max(errs) if errs else 0.0
            check("real: every measurable stem keeps its level vs the lead (<0.75 dB)",
                  max_rel_err < 0.75, f"max rel err={max_rel_err:.3f} dB")
            check("real: lead anchored to -20 LUFS (±0.75)",
                  grp_lufs[lead_i] is not None and abs(grp_lufs[lead_i] + 20.0) < 0.75,
                  f"lead={grp_lufs[lead_i]} LUFS")
            check("real: group offset keeps delivered spread (Δstd <0.75 dB)",
                  abs(_spread(grp_lufs) - _spread(delivered)) < 0.75,
                  f"delivered std={_spread(delivered):.2f} -> group std={_spread(grp_lufs):.2f}")
            check("real: per-stem normalization FLATTENS delivered balance",
                  _spread(per_lufs) < _spread(delivered) - 1.0,
                  f"per-stem std={_spread(per_lufs):.2f} vs delivered {_spread(delivered):.2f}")
        else:
            check("real Carinito stems available", False,
                  f"only {len(arrs)} stems / lead present={'lead_vocal' in types}")
    else:
        print(f"   (project json {PROJECT_JSON} not found — skipping real-stem checks)")

    # ── 3) END-TO-END smoke (writes to TEMP, never overwrites outputs/) ─────────
    print("\n3. master_mix end-to-end smoke (temp output)")
    proc = [f"outputs/{SID}/stem_{i}_processed.wav" for i in range(6)]
    if all(os.path.exists(p) for p in proc) and os.path.exists(PROJECT_JSON):
        meta = json.load(open(PROJECT_JSON))
        stems = sorted(meta['stems'], key=lambda s: s['index'])
        smeta = [{'stem_type': s['stem_type'],
                  'original_filename': s['original_filename']} for s in stems]
        d = tempfile.mkdtemp(prefix="balance_master_")
        out = os.path.join(d, "master.wav")
        res = ae.master_mix(proc, out, params={}, stems_meta=smeta)
        ok = bool(res) and os.path.exists(out)
        info = sf.info(out) if ok else None
        check("master_mix returns a result dict", isinstance(res, dict),
              f"final_lufs={res.get('final_lufs') if isinstance(res, dict) else None}")
        check("master output exists, stereo, non-empty",
              bool(info) and info.channels == 2 and info.frames > 0,
              f"{info.channels}ch {info.frames}smp" if info else "no file")
    else:
        print("   (processed stems not all present — skipping e2e smoke, not a failure)")

    print(f"\nBALANCE-PRESERVATION TEST: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
