"""
audit_master.py — Task #5: audit the mix/master bus for ACCUMULATED HARSHNESS,
over-limiting, and format/integrity drift input→output. Reports hard numbers only;
modifies nothing.

Four parts:
  A. FORMAT INTEGRITY  — sample rate / channels / bit-depth / length consistency
                         from the delivered stems to the rendered master.
  B. DYNAMICS          — integrated LUFS, true-peak (4× oversampled dBTP), crest
                         factor, and PLR (peak-to-loudness). Low crest / low PLR =
                         the master was squashed into a limiter.
  C. SPECTRAL HARSHNESS— 7-band balance of the master vs the SUM of the delivered
                         stems (each normalized to its own energy), so we see how
                         much presence/brilliance/air the pipeline ADDED on top of
                         what the artist delivered.
  D. EQ-STACK PROOF    — deterministically pushes flat noise through the EXACT EQ
                         stages the lead vocal hits (per-stem chain EQ → separation
                         EQ → master EQ) and measures the CUMULATIVE boost at the
                         harshness centers. Proves the stacking is real, not a
                         linear hand-tally.

Usage:
    venv/bin/python audit_master.py projects/Carinito_Cover_645b5049.json
"""
import os
import sys
import json
import numpy as np
import soundfile as sf
import librosa
import pyloudnorm as pyln

import alignment_audit as aa

try:
    from pedalboard import (Pedalboard, PeakFilter, HighShelfFilter,
                            LowShelfFilter, HighpassFilter)
    PB = True
except Exception:
    PB = False

BANDS = {
    'sub':       (20,    80),
    'low':       (80,    250),
    'low_mid':   (250,   500),
    'mid':       (500,   2000),
    'presence':  (2000,  5000),    # bite / harshness zone
    'brilliance':(5000,  10000),   # sibilance / edge
    'air':       (10000, 20000),
}


def _read(path):
    d, sr = sf.read(path, always_2d=True)
    return d, sr


def _mono(d):
    return d.mean(axis=1).astype(np.float64)


def true_peak_dbtp(x, sr, oversample=4):
    """4× oversampled true-peak in dBTP (catches inter-sample peaks)."""
    up = librosa.resample(x.astype(np.float64), orig_sr=sr, target_sr=sr * oversample,
                          res_type='kaiser_fast')
    pk = float(np.max(np.abs(up))) if up.size else 0.0
    return 20 * np.log10(pk + 1e-12)


def band_energy_db(mono, sr):
    """Per-band mean magnitude (dB) of the average spectrum."""
    D = np.abs(librosa.stft(mono.astype(np.float32), n_fft=4096, hop_length=1024))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    spec = np.mean(D, axis=1)
    out = {}
    for nm, (fl, fh) in BANDS.items():
        m = (freqs >= fl) & (freqs < fh)
        out[nm] = float(20 * np.log10(np.mean(spec[m]) + 1e-12)) if m.any() else -120.0
    return out


def _relative_tilt(bands):
    """Each band relative to the mid band (dB). Positive presence/air = brighter."""
    ref = bands['mid']
    return {k: round(v - ref, 1) for k, v in bands.items()}


def measure_master(path):
    d, sr = _read(path)
    mono = _mono(d)
    info = sf.info(path)
    peak = float(np.max(np.abs(d))) if d.size else 0.0
    rms = float(np.sqrt(np.mean(d ** 2))) if d.size else 0.0
    crest = 20 * np.log10((peak + 1e-12) / (rms + 1e-12))
    meter = pyln.Meter(sr)
    try:
        lufs = float(meter.integrated_loudness(d.astype(np.float64)))
    except Exception:
        lufs = float('-inf')
    tp = true_peak_dbtp(mono, sr)
    plr = (tp - lufs) if np.isfinite(lufs) else float('inf')
    return {
        'sr': sr, 'channels': info.channels, 'subtype': info.subtype,
        'frames': info.frames, 'duration_s': round(info.frames / sr, 2),
        'lufs': round(lufs, 2) if np.isfinite(lufs) else None,
        'peak_dbfs': round(20 * np.log10(peak + 1e-12), 2),
        'true_peak_dbtp': round(tp, 2),
        'crest_db': round(crest, 2),
        'plr_db': round(plr, 2) if np.isfinite(plr) else None,
        'bands': band_energy_db(mono, sr),
    }


def input_sum_bands(stem_paths, sr_ref):
    """Sum delivered stems (mono) and return the band balance of the raw sum."""
    longest = 0
    monos = []
    for p in stem_paths:
        if not os.path.exists(p):
            continue
        d, sr = _read(p)
        m = _mono(d)
        if sr != sr_ref:
            m = librosa.resample(m, orig_sr=sr, target_sr=sr_ref, res_type='kaiser_fast')
        monos.append(m)
        longest = max(longest, len(m))
    if not monos:
        return None
    acc = np.zeros(longest)
    for m in monos:
        acc[:len(m)] += m
    return band_energy_db(acc, sr_ref)


def eq_stack_response(sr=44100):
    """
    Push flat-spectrum noise through the EXACT EQ the LEAD VOCAL hits, stage by
    stage, and measure the cumulative band gain. Stages mirror audio_engine:
      1. per-stem chain EQ (process_lead_vocal, defaults)
      2. separation EQ      (_separation_eq_for_stem['lead_vocal'])
      3. master EQ          (master_mix, defaults)
    Returns cumulative dB delta per band after each stage.
    """
    if not PB:
        return None
    rng = np.random.default_rng(3)
    x = rng.standard_normal(sr * 4).astype(np.float32) * 0.1
    base = band_energy_db(x, sr)

    chain_eq = Pedalboard([
        PeakFilter(cutoff_frequency_hz=250.0,   gain_db=-2.0, q=1.5),
        PeakFilter(cutoff_frequency_hz=1200.0,  gain_db=-1.5, q=2.0),
        PeakFilter(cutoff_frequency_hz=3000.0,  gain_db=+2.0, q=1.5),   # presence
        PeakFilter(cutoff_frequency_hz=5500.0,  gain_db=+1.0, q=1.5),   # clarity
        HighShelfFilter(cutoff_frequency_hz=10000.0, gain_db=+3.5),     # air
    ])
    sep_eq = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=80),
        PeakFilter(cutoff_frequency_hz=2500, gain_db=+3.0, q=1.5),      # presence #2
        PeakFilter(cutoff_frequency_hz=5000, gain_db=+2.0, q=2.0),      # sibilance
    ])
    master_eq = Pedalboard([
        LowShelfFilter(cutoff_frequency_hz=120,    gain_db=+1.0),
        PeakFilter(cutoff_frequency_hz=250,        gain_db=-1.5, q=2.0),
        PeakFilter(cutoff_frequency_hz=3000,       gain_db=+1.0, q=1.5),  # presence #3
        HighShelfFilter(cutoff_frequency_hz=10000, gain_db=+0.5),         # air #2
    ])

    stages = {}
    y = chain_eq(x, sr)
    stages['after chain EQ'] = {k: round(v - base[k], 1) for k, v in band_energy_db(y, sr).items()}
    y = sep_eq(y, sr)
    stages['+ separation EQ'] = {k: round(v - base[k], 1) for k, v in band_energy_db(y, sr).items()}
    y = master_eq(y, sr)
    stages['+ master EQ (cumulative)'] = {k: round(v - base[k], 1) for k, v in band_energy_db(y, sr).items()}
    return stages


def main(project_json):
    meta = json.load(open(project_json))
    sid = meta['session_id']
    stems = sorted(meta['stems'], key=lambda s: s['index'])
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, 'outputs', sid)
    master_path = os.path.join(out_dir, 'master.wav')

    print("=" * 78)
    print(f"MASTER-BUS AUDIT — {meta.get('project_name')}  [{sid[:8]}]")
    print("=" * 78)

    in_paths = [s['upload_path'] for s in stems]
    proc_paths = [os.path.join(out_dir, f"stem_{s['index']}_processed.wav") for s in stems]

    # ── A. FORMAT INTEGRITY ──────────────────────────────────────────────────
    print("\nA. FORMAT INTEGRITY (delivered stems → master)")
    in_srs, in_chs, in_subs = set(), set(), set()
    for p in in_paths:
        if os.path.exists(p):
            i = sf.info(p)
            in_srs.add(i.samplerate); in_chs.add(i.channels); in_subs.add(i.subtype)
    print(f"   input stems : sr={sorted(in_srs)} ch={sorted(in_chs)} subtype={sorted(in_subs)}")
    if os.path.exists(master_path):
        mi = sf.info(master_path)
        print(f"   master.wav  : sr={mi.samplerate} ch={mi.channels} subtype={mi.subtype} "
              f"dur={round(mi.frames/mi.samplerate,2)}s")
        if len(in_srs) == 1 and mi.samplerate not in in_srs:
            print(f"   ⚠ sample-rate drift: stems {sorted(in_srs)} → master {mi.samplerate}")
        if len(in_srs) > 1:
            print(f"   ⚠ MIXED input sample rates {sorted(in_srs)} — resampling occurred")
    else:
        print("   master.wav not found")

    # ── B. DYNAMICS ──────────────────────────────────────────────────────────
    print("\nB. DYNAMICS (over-limiting check)")
    m = None
    if os.path.exists(master_path):
        m = measure_master(master_path)
        print(f"   integrated LUFS : {m['lufs']}")
        print(f"   true peak       : {m['true_peak_dbtp']} dBTP   (sample peak {m['peak_dbfs']} dBFS)")
        print(f"   crest factor    : {m['crest_db']} dB   (peak − RMS; <6 = squashed, >10 healthy)")
        print(f"   PLR             : {m['plr_db']} dB   (true peak − LUFS; <8 = hyper-compressed)")
        if m['crest_db'] is not None and m['crest_db'] < 6:
            print("   ⚠ LOW CREST FACTOR — master is heavily limited (loss of transients/dynamics)")
        if m['plr_db'] is not None and m['plr_db'] < 8:
            print("   ⚠ LOW PLR — little headroom between loudness and peak; over-compressed")
        if m['true_peak_dbtp'] > -1.0:
            print(f"   ⚠ TRUE-PEAK over -1 dBTP ({m['true_peak_dbtp']}) — inter-sample clipping risk on lossy encode")

    # ── C. SPECTRAL HARSHNESS ────────────────────────────────────────────────
    print("\nC. SPECTRAL HARSHNESS (master tilt vs delivered-stem sum)")
    sr_ref = m['sr'] if m else 44100
    in_bands = input_sum_bands(in_paths, sr_ref)
    if m and in_bands:
        mt = _relative_tilt(m['bands'])
        it = _relative_tilt(in_bands)
        print(f"   {'band':<11} {'delivered':>10} {'master':>9} {'added':>8}   (dB relative to mid)")
        for b in BANDS:
            added = round(mt[b] - it[b], 1)
            flag = "  <== brighter" if (b in ('presence', 'brilliance', 'air') and added > 1.5) else ""
            print(f"   {b:<11} {it[b]:>+9.1f} {mt[b]:>+8.1f} {added:>+7.1f}{flag}")
        harsh_added = (mt['presence'] - it['presence'])
        if harsh_added > 1.5:
            print(f"   ⚠ pipeline ADDED {harsh_added:+.1f} dB in the 2–5 kHz presence band vs delivered — harshness accumulation")
    else:
        print("   (master or input stems unavailable)")

    # ── D. EQ-STACK PROOF ────────────────────────────────────────────────────
    print("\nD. EQ-STACK PROOF — cumulative LEAD-VOCAL EQ gain (flat noise → stages)")
    st = eq_stack_response(sr_ref)
    if st:
        cols = ['low_mid', 'mid', 'presence', 'brilliance', 'air']
        print(f"   {'stage':<26} " + " ".join(f"{c:>10}" for c in cols))
        for stage, deltas in st.items():
            print(f"   {stage:<26} " + " ".join(f"{deltas[c]:>+9.1f}" for c in cols) + "  dB")
        final = list(st.values())[-1]
        print(f"\n   → lead vocal nets {final['presence']:+.1f} dB @2–5k, "
              f"{final['brilliance']:+.1f} dB @5–10k, {final['air']:+.1f} dB air "
              f"by master out — stacked across 3 independent stages.")
    else:
        print("   (pedalboard unavailable — skipped)")

    print("\n" + "=" * 78)
    print("AUDIT COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python audit_master.py <project_json>")
        raise SystemExit(2)
    main(sys.argv[1])
