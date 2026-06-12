#!/usr/bin/env python3
"""
SONG STRUCTURE — sections + per-stem activity (Phase 4, analysis only).

Two honest, deterministic measurements. Nothing here touches rendering.

  detect_sections(path)   energy-novelty segmentation of (usually) the
                          instrumental. Labels are ENERGY TIERS ('high', 'mid',
                          'low'), not musical guesses — calling something a
                          "chorus" is Martin's call, not a heuristic's.
  stem_activity(path)     time ranges where a stem is actually sounding
                          (RMS gate relative to its own peak). The basis for
                          section-aware alignment pairing: two sectioned vocal
                          exports can only be timing-compared where BOTH sing.
"""
import numpy as np
import soundfile as sf

_HOP_S = 0.25            # analysis hop (s)


def _frame_rms_db(path, hop_s=_HOP_S):
    """(times, rms_db, duration_s) at hop_s resolution, mono."""
    x, sr = sf.read(path, always_2d=True)
    mono = x.mean(axis=1)
    hop = max(1, int(sr * hop_s))
    n = max(1, (len(mono) - hop) // hop)
    rms = np.array([np.sqrt(np.mean(mono[i * hop:(i + 1) * hop] ** 2) + 1e-20)
                    for i in range(n)])
    db = 20 * np.log10(np.maximum(rms, 1e-10))
    t = np.arange(n) * hop_s
    return t, db, len(mono) / sr


def _smooth(a, k):
    if k <= 1 or len(a) < k:
        return a.copy()
    pad = np.pad(a, (k // 2, k - k // 2 - 1), mode='edge')
    return np.convolve(pad, np.ones(k) / k, mode='valid')


def detect_sections(path, min_section_s=8.0):
    """
    Segment a track by energy novelty.

    Returns {'sections': [{'start_s','end_s','label','energy_db'}],
             'duration_s': float}
    Labels are energy tiers ('high'/'mid'/'low') + an index ('high 1').
    """
    t, db, dur = _frame_rms_db(path)
    if len(db) < 8:
        return {'sections': [{'start_s': 0.0, 'end_s': round(dur, 2),
                              'label': 'whole', 'energy_db': round(float(np.mean(db)), 1)}],
                'duration_s': round(dur, 2)}

    smooth = _smooth(db, int(2.0 / _HOP_S))          # ~2 s smoothing
    novelty = np.abs(np.diff(smooth))
    min_gap = int(min_section_s / _HOP_S)

    # Boundary candidates: novelty peaks above the 90th percentile, greedily
    # accepted strongest-first with a minimum section length between them.
    thresh = np.percentile(novelty, 90)
    cands = sorted(np.where(novelty >= thresh)[0], key=lambda i: -novelty[i])
    bounds = []
    for i in cands:
        if all(abs(i - b) >= min_gap for b in bounds) \
           and i >= min_gap and (len(novelty) - i) >= min_gap:
            bounds.append(i)
    bounds = sorted(bounds)

    edges = [0] + [b + 1 for b in bounds] + [len(db)]
    seg_db = [float(np.mean(db[a:b])) for a, b in zip(edges[:-1], edges[1:])]

    # Energy tiers over the segment means: top third high, bottom third low.
    order = np.argsort(seg_db)
    tier = {}
    n = len(seg_db)
    for rank, idx in enumerate(order):
        tier[idx] = 'low' if rank < n / 3 else ('high' if rank >= 2 * n / 3 else 'mid')
    counters = {'low': 0, 'mid': 0, 'high': 0}

    sections = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        tr = tier[k] if n > 1 else 'whole'
        if tr in counters:
            counters[tr] += 1
            label = f"{tr} {counters[tr]}"
        else:
            label = tr
        sections.append({'start_s': round(float(t[a]), 2),
                         'end_s':   round(float(t[b - 1] + _HOP_S), 2),
                         'label':   label,
                         'energy_db': round(seg_db[k], 1)})
    if sections:
        sections[-1]['end_s'] = round(dur, 2)
    return {'sections': sections, 'duration_s': round(dur, 2)}


def stem_activity(path, gate_db=35.0, min_gap_s=1.0, min_run_s=0.5):
    """
    Ranges where the stem is sounding: frames within gate_db of ITS OWN peak,
    gaps shorter than min_gap_s merged, runs shorter than min_run_s dropped.

    Returns {'ranges': [[start_s, end_s], ...], 'active_s': float,
             'duration_s': float}
    """
    t, db, dur = _frame_rms_db(path)
    if not len(db):
        return {'ranges': [], 'active_s': 0.0, 'duration_s': round(dur, 2)}
    active = db >= (float(np.max(db)) - gate_db)

    ranges = []
    start = None
    for i, on in enumerate(active):
        if on and start is None:
            start = t[i]
        elif not on and start is not None:
            ranges.append([start, t[i]])
            start = None
    if start is not None:
        ranges.append([start, dur])

    merged = []
    for r in ranges:
        if merged and (r[0] - merged[-1][1]) < min_gap_s:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    merged = [[round(a, 2), round(b, 2)] for a, b in merged if (b - a) >= min_run_s]
    return {'ranges': merged,
            'active_s': round(sum(b - a for a, b in merged), 2),
            'duration_s': round(dur, 2)}


def overlap_ranges(r1, r2):
    """Intersection of two range lists; returns (ranges, total_seconds)."""
    out = []
    for a1, b1 in r1:
        for a2, b2 in r2:
            lo, hi = max(a1, a2), min(b1, b2)
            if hi - lo > 0:
                out.append([round(lo, 2), round(hi, 2)])
    return out, round(sum(b - a for a, b in out), 2)
