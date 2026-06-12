"""
alignment_audit.py — Stem & vocal alignment integrity checks for Martin Mix Studio.

This module is PURE MEASUREMENT. It never alters audio. Its job is to answer the
questions that the old pipeline never asked:

  • Did processing a stem shift, stretch, pad, or truncate it relative to its source?
  • Are the vocal layers (lead / doubles / harmonies / bg / adlibs) still aligned
    to each other, or have they drifted apart and started comb-filtering?

Sign convention for lag (documented + proven by the self-test at the bottom):
    estimate_lag(ref, other) -> lag_samples
    lag > 0  ==>  `other` occurs LATER than `ref` (other is delayed / starts late)
    lag < 0  ==>  `other` occurs EARLIER than `ref` (other is advanced / starts early)
    To align `other` onto `ref`, advance `other` by `lag` samples.

Run `python alignment_audit.py` to execute the self-test.
"""

from __future__ import annotations

import os
import numpy as np

try:
    import soundfile as sf
    _SF = True
except Exception:
    _SF = False

try:
    from scipy.signal import correlate
    _SCIPY = True
except Exception:
    _SCIPY = False

try:
    import librosa
    _LIBROSA = True
except Exception:
    _LIBROSA = False


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers (operate on 1-D mono float arrays)
# ─────────────────────────────────────────────────────────────────────────────

def _to_mono(audio: np.ndarray) -> np.ndarray:
    """Accept (N,), (N, ch) or (ch, N); return 1-D mono float64."""
    a = np.asarray(audio, dtype=np.float64)
    if a.ndim == 1:
        return a
    # Put channels on axis 0
    if a.shape[0] > a.shape[1]:
        a = a.T
    return a.mean(axis=0)


def _frame_rms(mono: np.ndarray, frame: int, hop: int) -> np.ndarray:
    """Short-time RMS envelope. Cheap, robust coarse representation for lag search."""
    if len(mono) < frame:
        return np.sqrt(np.mean(mono ** 2, keepdims=True) + 1e-12)
    n = 1 + (len(mono) - frame) // hop
    out = np.empty(n, dtype=np.float64)
    sq = mono * mono
    for i in range(n):
        s = i * hop
        out[i] = np.sqrt(np.mean(sq[s:s + frame]) + 1e-12)
    return out


def first_nonsilent_sample(mono: np.ndarray, sr: int,
                           rel_threshold: float = 0.02,
                           abs_floor: float = 1e-4) -> int:
    """Index of the first sample where short-time RMS rises above the noise floor."""
    mono = _to_mono(mono)
    if len(mono) == 0:
        return 0
    frame = max(1, int(sr * 0.005))      # 5 ms
    hop = max(1, frame // 2)
    env = _frame_rms(mono, frame, hop)
    peak = float(env.max()) if env.size else 0.0
    thr = max(peak * rel_threshold, abs_floor)
    idx = np.argmax(env > thr) if np.any(env > thr) else 0
    return int(idx * hop)


def first_transient_sample(mono: np.ndarray, sr: int) -> int:
    """First onset (librosa). Falls back to first_nonsilent if onset detection fails."""
    mono = _to_mono(mono).astype(np.float32)
    if _LIBROSA and len(mono) > sr // 10:
        try:
            onsets = librosa.onset.onset_detect(
                y=mono, sr=sr, units='samples', backtrack=True)
            if len(onsets) > 0:
                return int(onsets[0])
        except Exception:
            pass
    return first_nonsilent_sample(mono, sr)


def _xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int, positive_only: bool = True):
    """
    Cross-correlation lag between two 1-D signals, restricted to |lag| <= max_lag.

    Returns (lag, norm_corr) where:
      lag > 0  ==>  b is delayed relative to a (b occurs `lag` samples later)

    positive_only=True picks the strongest POSITIVE correlation peak. This is the
    right choice when a and b are the same content (their true alignment is
    positively correlated); it avoids locking onto an anti-phase neighbour, which
    is a real failure mode on pitched/periodic material. Set False only when you
    deliberately want to catch polarity inversion via the peak sign.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0, 0.0

    if _SCIPY:
        c = correlate(a, b, mode='full', method='fft')
    else:
        c = np.correlate(a, b, mode='full')
    # Lag axis: index k -> lag = k - (len(b) - 1)
    lags = np.arange(-(len(b) - 1), len(a))
    if max_lag is not None and max_lag < len(a):
        mask = np.abs(lags) <= max_lag
        c = c[mask]
        lags = lags[mask]
    if c.size == 0:
        return 0, 0.0
    idx = int(np.argmax(c if positive_only else np.abs(c)))
    # scipy/numpy correlate peaks at the negative of our convention (a value of
    # `m` from the lag axis means `a` leads). Negate so that lag > 0 == b later.
    best_lag = -int(lags[idx])
    norm_corr = float(c[idx] / (na * nb))
    return best_lag, norm_corr


def _pearson_at_lag(ref: np.ndarray, other: np.ndarray, lag: int,
                    sr: int = 44100, max_samples: int = 44100 * 180) -> float:
    """
    Signed Pearson correlation of the two signals aligned at `lag`
    (lag > 0 => other is later, so advance other by lag). Captures polarity:
    an inverted copy returns ≈ -1.

    Measured over CONTENT, not the head of the file. If the aligned overlap is
    longer than max_samples we anchor the window at the first non-silent sample,
    so a silent intro (very common in songs) cannot collapse the correlation to
    ~0 over an all-silence head window. This guards a real bug: a sparse / late-
    entry stem was reported as "barely resembles source" when it was simply fine.
    """
    ref = _to_mono(ref)
    other = _to_mono(other)
    if lag >= 0:
        o = other[lag:]
        r = ref[:len(o)]
    else:
        r = ref[-lag:]
        o = other[:len(r)]
    n = min(len(r), len(o))
    if n < 16:
        return 0.0
    r = r[:n]
    o = o[:n]
    if n > max_samples:
        start = first_nonsilent_sample(r, sr)
        start = int(min(max(start, 0), n - max_samples))
        r = r[start:start + max_samples]
        o = o[start:start + max_samples]
    r = r - np.mean(r)
    o = o - np.mean(o)
    nr = np.linalg.norm(r)
    no = np.linalg.norm(o)
    if nr < 1e-12 or no < 1e-12:
        return 0.0
    return float(np.dot(r, o) / (nr * no))


def estimate_lag(ref: np.ndarray, other: np.ndarray, sr: int,
                 max_lag_ms: float = 250.0):
    """
    Robust lag estimate: coarse search on RMS envelopes, then sample-accurate
    refine on raw audio around the coarse estimate.

    Returns (lag_samples, correlation). See module docstring for sign convention.
    """
    ref = _to_mono(ref)
    other = _to_mono(other)
    if len(ref) == 0 or len(other) == 0:
        return 0, 0.0

    max_lag = int(sr * max_lag_ms / 1000.0)

    # ── Coarse: envelope cross-correlation (fast, ms resolution) ──────────────
    # The RMS envelope follows the performance rhythm, not the pitch period, so
    # it gives an UNAMBIGUOUS lag even on highly pitched material where the raw
    # waveform would lock onto a neighbouring period.
    hop = max(1, int(sr * 0.001))            # ~1 ms
    frame = hop * 4
    env_r = _frame_rms(ref, frame, hop)
    env_o = _frame_rms(other, frame, hop)
    coarse_frames, _ = _xcorr_lag(env_r, env_o, max_lag // hop + 2, positive_only=True)
    coarse = coarse_frames * hop

    # ── Refine: raw cross-correlation in a TIGHT ±1 ms window ──────────────────
    # Kept under a half-period of typical vocal pitch so it can only nudge the
    # envelope lag to sample accuracy, never jump to another period.
    start = first_transient_sample(ref, sr)
    win = min(int(sr * 2.0), len(ref) - start, len(other))
    if win >= sr // 20:                      # >= 50 ms of usable content
        r_slice = ref[start:start + win]
        o_start = int(np.clip(start + coarse, 0, max(0, len(other) - win)))
        o_slice = other[o_start:o_start + win]
        if len(o_slice) < win:
            o_slice = np.pad(o_slice, (0, win - len(o_slice)))
        refine_search = max(int(sr * 0.001), 1)     # +/- 1 ms
        # abs-peak is safe in this sub-half-period window and lets a genuine
        # polarity inversion stay put (its |corr| peak is at the true lag).
        local_lag, _ = _xcorr_lag(r_slice, o_slice, refine_search, positive_only=False)
        lag = coarse + local_lag
    else:
        lag = coarse

    # Final correlation is a SIGNED Pearson at the resolved lag — this is what
    # reveals polarity inversion and genuine dissimilarity.
    corr = _pearson_at_lag(ref, other, int(lag), sr=sr)
    return int(lag), float(corr)


def measure_drift(ref: np.ndarray, other: np.ndarray, sr: int,
                  base_lag: int, chunks: int = 6):
    """
    Estimate how much the lag changes across the file. A constant offset is a
    fixed delay; a lag that grows/shrinks across chunks means time-stretch or a
    sample-rate mismatch (true drift). Returns dict with per-chunk lags + spread.
    """
    ref = _to_mono(ref)
    other = _to_mono(other)
    n = min(len(ref), len(other) - base_lag) if base_lag >= 0 else min(len(ref) + base_lag, len(other))
    if n < sr:                                # need >= 1 s of overlap
        return {'chunk_lags_ms': [], 'spread_ms': 0.0, 'drift': False}

    seg = n // chunks
    if seg < sr // 4:                         # chunks too small to be reliable
        return {'chunk_lags_ms': [], 'spread_ms': 0.0, 'drift': False}

    search = int(sr * 0.05)                   # +/- 50 ms local search
    lags = []
    for i in range(chunks):
        rs = i * seg
        r_seg = ref[rs:rs + seg]
        os_ = rs + base_lag
        if os_ < 0 or os_ + seg > len(other):
            continue
        o_seg = other[os_:os_ + seg]
        ll, c = _xcorr_lag(r_seg - r_seg.mean(), o_seg - o_seg.mean(), search,
                           positive_only=True)
        if abs(c) > 0.2:                      # ignore unreliable (silent) chunks
            lags.append((base_lag + ll) * 1000.0 / sr)

    if len(lags) < 3:
        return {'chunk_lags_ms': [round(x, 2) for x in lags], 'spread_ms': 0.0, 'drift': False}
    spread = float(max(lags) - min(lags))
    # Drift if the lag wanders > ~3 ms across the song and trends monotonically.
    trend = abs(lags[-1] - lags[0])
    drift = spread > 3.0 and trend > 2.0
    return {
        'chunk_lags_ms': [round(x, 2) for x in lags],
        'spread_ms': round(spread, 2),
        'trend_ms': round(trend, 2),
        'drift': bool(drift),
    }


# ─────────────────────────────────────────────────────────────────────────────
# File-level analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_file(path: str) -> dict:
    """Read a file and report its raw, objective properties (no processing)."""
    if not _SF:
        raise RuntimeError("soundfile not available")
    data, sr = sf.read(path, always_2d=True)        # (N, ch)
    mono = data.mean(axis=1)
    return {
        'path': path,
        'sample_rate': int(sr),
        'channels': int(data.shape[1]),
        'n_samples': int(data.shape[0]),
        'duration_s': round(data.shape[0] / sr, 4),
        'peak': round(float(np.max(np.abs(data))) if data.size else 0.0, 6),
        'rms': round(float(np.sqrt(np.mean(data ** 2))) if data.size else 0.0, 6),
        'first_nonsilent_sample': first_nonsilent_sample(mono, sr),
        'first_transient_sample': first_transient_sample(mono, sr),
        '_mono': mono,
        '_sr': sr,
    }


def stem_alignment_report(input_path: str, output_path: str,
                          align_tolerance_ms: float = 1.0) -> dict:
    """
    Compare a PROCESSED stem against its SOURCE. Flags any timing/format change
    that the processing introduced. This is the check that was missing.
    """
    src = analyze_file(input_path)
    out = analyze_file(output_path)

    lag, corr = estimate_lag(src['_mono'], out['_mono'], src['_sr'])
    lag_ms = lag * 1000.0 / src['_sr']
    drift = measure_drift(src['_mono'], out['_mono'], src['_sr'], lag)

    tol = int(src['_sr'] * align_tolerance_ms / 1000.0)
    len_delta = out['n_samples'] - src['n_samples']
    # Length change beyond a resample's rounding (a few samples) is real.
    len_changed = abs(len_delta) > max(8, tol)

    flags = []
    if src['sample_rate'] != out['sample_rate']:
        flags.append(f"SAMPLE_RATE_CHANGED {src['sample_rate']}->{out['sample_rate']}")
    if src['channels'] != out['channels']:
        flags.append(f"CHANNELS_CHANGED {src['channels']}->{out['channels']}")
    if abs(lag) > tol:
        flags.append(f"{'DELAYED' if lag > 0 else 'ADVANCED'} {abs(lag_ms):.2f}ms")
    if drift.get('drift'):
        flags.append(f"TIME_DRIFT spread={drift['spread_ms']}ms (stretch/SR mismatch)")
    if len_changed:
        kind = 'LONGER' if len_delta > 0 else 'SHORTER'
        flags.append(f"LENGTH_{kind} by {abs(len_delta)} samples "
                     f"({abs(len_delta)*1000.0/src['sample_rate']:.1f}ms)")
    if abs(corr) < 0.5:
        flags.append(f"LOW_CORRELATION {corr:.2f} (output barely resembles source)")
    if corr < -0.5:
        flags.append("POLARITY_INVERTED")

    sample_aligned = (abs(lag) <= tol and not len_changed
                      and not drift.get('drift')
                      and src['sample_rate'] == out['sample_rate'])

    # strip heavy arrays before returning
    for d in (src, out):
        d.pop('_mono', None)
        d.pop('_sr', None)

    return {
        'input': src,
        'output': out,
        'lag_samples': int(lag),
        'lag_ms': round(lag_ms, 3),
        'correlation': round(corr, 3),
        'length_delta_samples': int(len_delta),
        'drift': drift,
        'sample_aligned': bool(sample_aligned),
        'flags': flags,
        'verdict': 'ALIGNED' if sample_aligned and not flags else 'CHECK',
    }


# ─────────────────────────────────────────────────────────────────────────────
# Vocal-layer alignment
# ─────────────────────────────────────────────────────────────────────────────

# Comb-filtering happens when two near-identical signals are summed a short time
# apart. These bounds capture audible doubling/comb territory.
_COMB_MIN_MS = 0.1
_COMB_MAX_MS = 35.0
_COMB_CORR = 0.6        # they must actually be similar content to comb

# Below this |correlation| the two layers are DIFFERENT parts (other words/notes),
# so a cross-correlation lag is meaningless and must not be reported as LATE/EARLY.
_TIMING_CORR_MIN = 0.5


def comb_risk(ref: np.ndarray, other: np.ndarray, sr: int, lag: int, corr: float) -> dict:
    """
    Decide whether ref+other will comb-filter when summed. Two-part test:
      1) similar content (|corr| high) AND a small non-zero offset, OR
      2) a measured spectral-notch deficit in the summed signal.
    """
    lag_ms = abs(lag) * 1000.0 / sr
    heuristic = (abs(corr) >= _COMB_CORR and _COMB_MIN_MS <= lag_ms <= _COMB_MAX_MS)

    notch_db = 0.0
    try:
        ref = _to_mono(ref)
        other = _to_mono(other)
        # align other onto ref
        if lag > 0:
            o = other[lag:]
            r = ref[:len(o)]
        elif lag < 0:
            r = ref[-lag:]
            o = other[:len(r)]
        else:
            n = min(len(ref), len(other))
            r, o = ref[:n], other[:n]
        n = min(len(r), len(o))
        if n > sr // 2:
            r, o = r[:n], o[:n]
            summed = r + o
            ref_e = np.sqrt(np.mean(r ** 2)) + 1e-12
            sum_e = np.sqrt(np.mean(summed ** 2)) + 1e-12
            # Two IDENTICAL signals sum to ~+6 dB; a comb robs energy from that.
            # (Uncorrelated signals only sum to ~+3 dB, so this metric is only
            #  meaningful when the two are actually similar content — gated below.)
            expected = 2.0 * ref_e
            notch_db = 20.0 * np.log10(sum_e / expected)
    except Exception:
        pass

    # The notch deficit only indicates combing when the layers are correlated;
    # otherwise a -3 dB incoherent sum would masquerade as a comb.
    notch_comb = (abs(corr) >= _COMB_CORR and notch_db < -1.5)
    risk = heuristic or notch_comb
    return {
        'comb_risk': bool(risk),
        'lag_ms': round(lag_ms, 3),
        'correlation': round(float(corr), 3),
        'sum_energy_db_vs_expected': round(float(notch_db), 2),
    }


def vocal_alignment_report(stems: list) -> dict:
    """
    stems: list of dicts, each {'name', 'role', 'path'} where role is one of
           lead / double / harmony / background / adlib (free-form; the layer
           whose role starts with 'lead' or 'primary' is used as the reference).

    Compares every vocal layer to the lead and flags drift, late/early entries,
    truncation, and comb/phasey stacks.
    """
    loaded = []
    for s in stems:
        try:
            info = analyze_file(s['path'])
            info['name'] = s.get('name', os.path.basename(s['path']))
            info['role'] = (s.get('role') or '').lower()
            loaded.append(info)
        except Exception as e:
            loaded.append({'name': s.get('name', s.get('path')), 'role': s.get('role', ''),
                           'error': str(e)})

    good = [x for x in loaded if 'error' not in x]
    if not good:
        return {'reference': None, 'layers': loaded, 'flags': ['NO_READABLE_VOCALS']}

    # Choose reference: explicit lead/primary, else the longest vocal.
    ref = next((x for x in good if x['role'].startswith(('lead', 'primary'))), None)
    if ref is None:
        ref = max(good, key=lambda x: x['n_samples'])
    sr = ref['_sr']

    layers = []
    global_flags = []
    for x in good:
        if x is ref:
            layers.append({'name': x['name'], 'role': x['role'] or 'lead',
                           'is_reference': True})
            continue
        if x['_sr'] != sr:
            global_flags.append(f"SAMPLE_RATE_MISMATCH {x['name']} {x['_sr']} vs lead {sr}")
        lag, corr = estimate_lag(ref['_mono'], x['_mono'], sr)
        lag_ms = lag * 1000.0 / sr
        drift = measure_drift(ref['_mono'], x['_mono'], sr, lag)
        comb = comb_risk(ref['_mono'], x['_mono'], sr, lag, corr)

        layer_flags = []
        layer_notes = []
        reliable = abs(corr) >= _TIMING_CORR_MIN
        if reliable:
            # Same performance as the lead (a double / copied layer): the waveform
            # lag is a trustworthy timing measure, so a non-zero offset is a real
            # problem worth flagging.
            if abs(lag_ms) > 10.0:
                layer_flags.append(f"{'LATE' if lag > 0 else 'EARLY'} {abs(lag_ms):.1f}ms vs lead")
            if drift.get('drift'):
                layer_flags.append(f"DRIFT spread={drift['spread_ms']}ms (stretched?)")
            if comb['comb_risk']:
                layer_flags.append(
                    f"COMB/PHASEY vs lead (offset {comb['lag_ms']}ms, "
                    f"corr {comb['correlation']}, sum {comb['sum_energy_db_vs_expected']}dB)")
        else:
            # Low correlation => a DIFFERENT part (sings other words / notes than
            # the lead). Cross-correlation lag is meaningless here, so we must NOT
            # cry "LATE/EARLY". Onset + length are the only honest cross-checks.
            layer_notes.append(
                f"different part from lead (corr {corr:+.2f}) — relative timing not "
                f"measurable by correlation; only sample-rate/length checked")
        dur_ratio = x['duration_s'] / ref['duration_s'] if ref['duration_s'] else 1.0
        if dur_ratio < 0.5:
            layer_notes.append(f"SHORT ({x['duration_s']}s vs lead {ref['duration_s']}s) "
                               f"— ok if chorus-only/adlib")

        layers.append({
            'name': x['name'], 'role': x['role'] or 'vocal', 'is_reference': False,
            'lag_ms': round(lag_ms, 2), 'correlation': round(corr, 3),
            'reliable_timing': bool(reliable),
            'drift': drift, 'comb': comb, 'flags': layer_flags, 'notes': layer_notes,
        })

    n_problem = sum(1 for l in layers if l.get('flags'))
    return {
        'reference': ref['name'],
        'reference_role': ref['role'] or 'lead',
        'layers': layers,
        'flags': global_flags,
        'n_layers': len(good),
        'n_with_issues': n_problem,
        'verdict': 'ALIGNED' if n_problem == 0 and not global_flags else 'CHECK',
    }


def format_alignment_text(report: dict) -> str:
    """Human-readable rendering of a vocal_alignment_report."""
    lines = []
    lines.append(f"VOCAL ALIGNMENT — reference: {report.get('reference')} "
                 f"[{report.get('reference_role')}]  verdict: {report.get('verdict')}")
    for f in report.get('flags', []):
        lines.append(f"  ! {f}")
    for l in report.get('layers', []):
        if l.get('is_reference'):
            lines.append(f"  • {l['name']} [{l['role']}] — REFERENCE")
            continue
        head = (f"  • {l['name']} [{l['role']}] lag={l['lag_ms']}ms "
                f"corr={l['correlation']}")
        lines.append(head)
        for fl in l.get('flags', []):
            lines.append(f"      ⚠ {fl}")
        for nt in l.get('notes', []):
            lines.append(f"      · {nt}")
        if not l.get('flags') and not l.get('notes'):
            lines.append("      ✓ aligned, no comb risk")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# SELF-TEST — proves each detector before we trust it on real audio.
# ─────────────────────────────────────────────────────────────────────────────

def _make_plucks(sr=44100, seconds=3.0, f0=220.0, every=0.5):
    """A series of decaying sine 'plucks' — gives clear onsets + content to align."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    sig = np.zeros(n)
    k = 0.0
    while k < seconds:
        s = int(k * sr)
        dur = int(sr * 0.4)
        idx = np.arange(min(dur, n - s))
        env = np.exp(-idx / (sr * 0.12))
        sig[s:s + len(idx)] += np.sin(2 * np.pi * f0 * (idx / sr)) * env
        k += every
    sig += 0.002 * np.random.RandomState(0).randn(n)   # tiny noise floor
    return sig.astype(np.float64)


def _run_self_test():
    if not (_SCIPY and _SF):
        print("SELF-TEST SKIPPED — scipy/soundfile required")
        return False

    sr = 44100
    base = _make_plucks(sr)
    passed, failed = 0, 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  PASS  {name}  {detail}")
        else:
            failed += 1
            print(f"  FAIL  {name}  {detail}")

    print("estimate_lag sign + magnitude:")
    # other delayed by 441 samples (10 ms) => lag should be +441
    delayed = np.concatenate([np.zeros(441), base])[:len(base)]
    lag, corr = estimate_lag(base, delayed, sr)
    check("delayed +10ms -> lag≈+441", abs(lag - 441) <= 5, f"lag={lag} corr={corr:.2f}")

    # other advanced by 220 samples => lag should be -220
    advanced = np.concatenate([base[220:], np.zeros(220)])
    lag, corr = estimate_lag(base, advanced, sr)
    check("advanced -5ms -> lag≈-220", abs(lag + 220) <= 5, f"lag={lag} corr={corr:.2f}")

    # identical => lag 0, corr ~1
    lag, corr = estimate_lag(base, base.copy(), sr)
    check("identical -> lag≈0, corr≈1", abs(lag) <= 2 and corr > 0.95, f"lag={lag} corr={corr:.2f}")

    # polarity inverted => negative correlation
    lag, corr = estimate_lag(base, -base, sr)
    check("inverted -> corr<0", corr < -0.5, f"lag={lag} corr={corr:.2f}")

    print("drift detection:")
    # time-stretched copy (1.5% longer) => drift True
    if _LIBROSA:
        stretched = librosa.effects.time_stretch(base.astype(np.float32), rate=1.0 / 1.015)
        stretched = np.asarray(stretched, dtype=np.float64)
        lag0, _ = estimate_lag(base, stretched, sr)
        dr = measure_drift(base, stretched, sr, lag0)
        check("1.5% stretch -> drift flagged", dr['drift'], f"spread={dr['spread_ms']}ms")
    else:
        print("  SKIP  drift (librosa missing)")

    # constant 10 ms delay => NOT drift (fixed offset)
    dr = measure_drift(base, delayed, sr, 441)
    check("fixed delay -> NOT drift", not dr['drift'], f"spread={dr['spread_ms']}ms")

    print("comb risk:")
    # a 'double': base delayed 5 ms at 0.9 gain => comb risk True
    dbl = 0.9 * np.concatenate([np.zeros(int(sr * 0.005)), base])[:len(base)]
    lag, corr = estimate_lag(base, dbl, sr)
    cr = comb_risk(base, dbl, sr, lag, corr)
    check("5ms double -> comb risk", cr['comb_risk'], str(cr))

    # an unrelated signal (different f0, noise) => no comb risk
    other = _make_plucks(sr, f0=330.0, every=0.37) + 0.05 * np.random.RandomState(7).randn(len(base))
    lag, corr = estimate_lag(base, other, sr)
    cr = comb_risk(base, other, sr, lag, corr)
    check("unrelated -> no comb risk", not cr['comb_risk'], str(cr))

    print("file-level stem_alignment_report (round-trip via WAV):")
    import tempfile
    d = tempfile.mkdtemp(prefix="align_test_")
    src_p = os.path.join(d, "src.wav")
    out_aligned = os.path.join(d, "out_aligned.wav")
    out_delayed = os.path.join(d, "out_delayed.wav")
    out_trunc = os.path.join(d, "out_trunc.wav")
    sf.write(src_p, base, sr)
    sf.write(out_aligned, base * 0.7, sr)                       # gain change only
    sf.write(out_delayed, np.concatenate([np.zeros(882), base])[:len(base)] * 0.7, sr)
    sf.write(out_trunc, base[:len(base) - sr // 2] * 0.7, sr)   # 0.5 s shorter

    r = stem_alignment_report(src_p, out_aligned)
    check("gain-only -> ALIGNED", r['sample_aligned'] and r['verdict'] == 'ALIGNED', str(r['flags']))

    r = stem_alignment_report(src_p, out_delayed)
    check("delayed -> flagged not aligned", (not r['sample_aligned']) and
          any('DELAYED' in f for f in r['flags']), str(r['flags']))

    r = stem_alignment_report(src_p, out_trunc)
    check("truncated -> LENGTH flag", any('LENGTH' in f for f in r['flags']), str(r['flags']))

    # REGRESSION: a 12 s silent intro (both source and output) must NOT read as
    # "barely resembles source". The old 10 s head window measured only silence
    # and returned corr 0.00 — a false alarm seen on real sparse/late-entry stems.
    src_intro = os.path.join(d, "src_intro.wav")
    out_intro = os.path.join(d, "out_intro.wav")
    intro_pad = np.zeros(int(sr * 12))
    sf.write(src_intro, np.concatenate([intro_pad, base]), sr)
    sf.write(out_intro, np.concatenate([intro_pad, base * 0.7]), sr)
    r = stem_alignment_report(src_intro, out_intro)
    check("silent intro -> still high corr (no false LOW_CORRELATION)",
          r['correlation'] > 0.9 and not any('LOW_CORRELATION' in f for f in r['flags']),
          f"corr={r['correlation']} flags={r['flags']}")

    print("vocal_alignment_report:")
    lead_p = os.path.join(d, "lead.wav")
    harm_p = os.path.join(d, "harm_late.wav")
    sf.write(lead_p, base, sr)
    sf.write(harm_p, np.concatenate([np.zeros(int(sr * 0.03)), base * 0.8])[:len(base)], sr)  # 30 ms late
    rep = vocal_alignment_report([
        {'name': 'lead', 'role': 'lead', 'path': lead_p},
        {'name': 'harm_late', 'role': 'harmony', 'path': harm_p},
    ])
    late_flagged = any('LATE' in f for l in rep['layers'] for f in l.get('flags', []))
    check("late harmony (same content) -> LATE flag", rep['verdict'] == 'CHECK' and late_flagged,
          format_alignment_text(rep).replace("\n", " | "))

    # REGRESSION: a DIFFERENT part (other pitch + rhythm than the lead) must NOT
    # produce a false LATE/EARLY — its cross-correlation lag is meaningless. It
    # should be reported as a note, not a problem flag.
    diff_p = os.path.join(d, "diff_part.wav")
    sf.write(diff_p, _make_plucks(sr, f0=294.0, every=0.37), sr)
    rep2 = vocal_alignment_report([
        {'name': 'lead', 'role': 'lead', 'path': lead_p},
        {'name': 'diff', 'role': 'harmony', 'path': diff_p},
    ])
    dl = next(l for l in rep2['layers'] if l['name'] == 'diff')
    no_false_timing = not any(('LATE' in f or 'EARLY' in f) for f in dl.get('flags', []))
    noted = any('different part' in n for n in dl.get('notes', []))
    check("different content -> no false LATE/EARLY (noted instead)",
          no_false_timing and noted,
          f"corr={dl['correlation']} flags={dl['flags']} notes={dl['notes']}")

    print(f"\nSELF-TEST: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    ok = _run_self_test()
    raise SystemExit(0 if ok else 1)
