#!/usr/bin/env python3
"""
Stage 2 — vocal SPACE measurement (blind, FREE-DECAY method, v2).

v1 failed: a -25 dB gate caught inter-syllable dips, so each "tail" contained
the next sung note (RT60=nan, late/near=400). Fix: only count an offset if it
is followed by a genuine free decay — energy must fall monotonically (within
tolerance) and reach >=12 dB down with NO re-onset inside the window. We average
only those clean tails, then read the reverb off the averaged decay.

Per track: N valid decays, decay checkpoints (dB at fixed ms), EDT-based RT60,
tail energy centroid, late/near energy ratio, discrete echo bump. Reference=target.
"""
import json
import numpy as np
import soundfile as sf

HOP_MS = 2.0
WIN_MS = 10.0
TAIL_MS = 320.0
FUSE_MS = 30.0
ACTIVE_DB_BELOW_PEAK = 22.0
MIN_PHRASE_MS = 80.0
MIN_GAP_MS = 140.0
CHECKPOINTS = [20, 40, 60, 100, 150, 200, 260]

# free-decay validation
NEED_DROP_DB = 12.0          # tail must fall at least this much...
NEED_DROP_BY_MS = 200.0      # ...within this time
REONSET_DB = -4.0            # reject if tail climbs back above this (rel offset)
MONO_TOL_DB = 1.5            # per-step rise tolerance when checking "decreasing"
MONO_FRAC = 0.80             # >=80% of steps must be non-increasing (within tol)


def load_mono(path):
    a, sr = sf.read(path, always_2d=True)
    return a.mean(axis=1).astype(np.float64), sr


def envelope(x, sr):
    hop = max(1, int(round(sr * HOP_MS / 1000.0)))
    win = max(hop, int(round(sr * WIN_MS / 1000.0)))
    xs = x * x
    cs = np.concatenate(([0.0], np.cumsum(xs)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(n) * hop
    e = np.sqrt((cs[idx + win] - cs[idx]) / win + 1e-12)
    edb = 20.0 * np.log10(e + 1e-12)
    return e, edb


def candidates(edb):
    peak = np.max(edb)
    gate = peak - ACTIVE_DB_BELOW_PEAK
    active = edb > gate
    falls = np.where(active[:-1] & ~active[1:])[0]
    minph = int(round(MIN_PHRASE_MS / HOP_MS))
    mingap = int(round(MIN_GAP_MS / HOP_MS))
    tail = int(round(TAIL_MS / HOP_MS))
    out, last = [], -10 ** 9
    for i in falls:
        if i - last < mingap or i + tail >= len(edb) or i - minph < 0:
            continue
        if np.mean(active[i - minph:i]) < 0.6:   # sustained voice before offset
            continue
        out.append(i)
        last = i
    return out


def is_free_decay(e, i):
    tail = int(round(TAIL_MS / HOP_MS))
    seg = e[i:i + tail].astype(np.float64)
    d0 = max(seg[0], np.max(e[max(0, i - 3):i + 1]))
    if d0 <= 1e-7:
        return None
    tdb = 20.0 * np.log10(seg / d0 + 1e-12)
    by = int(round(NEED_DROP_BY_MS / HOP_MS))
    if np.min(tdb[:by]) > -NEED_DROP_DB:        # never really decays -> sustained
        return None
    skip = int(round(12 / HOP_MS))               # ignore first ~12ms (direct)
    if np.max(tdb[skip:]) > REONSET_DB:          # re-onset (next note) -> reject
        return None
    steps = np.diff(tdb[:by])
    if np.mean(steps <= MONO_TOL_DB) < MONO_FRAC:  # mostly non-increasing
        return None
    return (seg / d0) ** 2                        # unit-energy-at-offset linear tail


def best_tail(e, edb):
    """Single cleanest free-decay in the track (e.g. the outro ringout):
    the offset whose tail decays the furthest before any re-onset."""
    peak = np.max(edb); gate = peak - ACTIVE_DB_BELOW_PEAK
    active = edb > gate
    falls = np.where(active[:-1] & ~active[1:])[0]
    tail = int(round(TAIL_MS / HOP_MS)); skip = int(round(12 / HOP_MS))
    best, best_drop, best_at = None, -1.0, None
    for i in falls:
        if i + tail >= len(e) or i < 3:
            continue
        seg = e[i:i + tail].astype(np.float64)
        d0 = max(seg[0], np.max(e[i - 3:i + 1]))
        if d0 <= 1e-7:
            continue
        tdb = 20.0 * np.log10(seg / d0 + 1e-12)
        ro = np.where(tdb[skip:] > REONSET_DB)[0]
        span = (ro[0] + skip) if len(ro) else len(tdb)
        if span < int(round(140 / HOP_MS)):
            continue
        steps = np.diff(tdb[:span])
        if np.mean(steps <= MONO_TOL_DB) < MONO_FRAC:
            continue
        drop = float(-np.min(tdb[:span]))
        if drop > best_drop:
            best_drop, best, best_at = drop, (seg / d0) ** 2, i * HOP_MS
    if best is None:
        return None
    return {"clean_span_db": round(best_drop, 1), "at_s": round(best_at / 1000.0, 1),
            "centroid_ms": round(float(np.sum(np.arange(len(best)) * HOP_MS * best) /
                                       (np.sum(best) + 1e-12)), 1),
            "rt60_edt_ms": edt_rt60(best), "echo_bump": echo_bump(best)}


def db_at(tail_lin, ms):
    k = int(round(ms / HOP_MS))
    k = min(k, len(tail_lin) - 1)
    return round(float(10 * np.log10(tail_lin[k] + 1e-12)), 1)


def edt_rt60(tail_lin):
    edc = np.cumsum(tail_lin[::-1])[::-1]
    edc = 10.0 * np.log10(edc / edc[0] + 1e-12)
    t = np.arange(len(edc)) * HOP_MS
    try:
        i10 = np.where(edc <= -10.0)[0][0]
        return round(float(t[i10] * 6.0), 0)     # EDT*6
    except IndexError:
        return float("nan")


def echo_bump(tail_lin):
    start = int(round((FUSE_MS + 6) / HOP_MS))
    seg = tail_lin[start:]
    if len(seg) < 5:
        return None
    cand = [(seg[k], (start + k) * HOP_MS) for k in range(1, len(seg) - 1)
            if seg[k] > seg[k - 1] and seg[k] >= seg[k + 1]]
    if not cand:
        return None
    lvl, tms = max(cand, key=lambda c: c[0])
    if 10 * np.log10(lvl + 1e-12) < -22:         # too quiet to be heard as a slap
        return None
    return {"time_ms": round(float(tms), 1), "level_db": round(float(10 * np.log10(lvl)), 1)}


def analyze(path, label):
    x, sr = load_mono(path)
    e, edb = envelope(x, sr)
    cand = candidates(edb)
    tails = [t for t in (is_free_decay(e, i) for i in cand) if t is not None]
    conf = "high" if len(tails) >= 12 else "med" if len(tails) >= 7 else "LOW"
    res = {"label": label, "path": path, "sr": sr,
           "n_candidates": len(cand), "n_valid": len(tails), "confidence": conf,
           "best_single_tail": best_tail(e, edb)}
    if len(tails) < 4:
        res["error"] = f"only {len(tails)}/{len(cand)} clean decays — averaged metric unusable"
        return res
    tail = np.mean(np.stack(tails), axis=0)
    t = np.arange(len(tail)) * HOP_MS
    near = np.sum(tail[t <= FUSE_MS]); late = np.sum(tail[t > FUSE_MS])
    res.update({
        "checkpoints_db": {str(ms): db_at(tail, ms) for ms in CHECKPOINTS},
        "rt60_edt_ms": edt_rt60(tail),
        "tail_centroid_ms": round(float(np.sum(t * tail) / (np.sum(tail) + 1e-12)), 1),
        "late_over_near": round(float(late / (near + 1e-12)), 3),
        "echo_bump": echo_bump(tail),
    })
    return res


def main():
    tracks = [
        ("REFERENCE vocal (demucs)", "rebuilt/ref_sep/htdemucs/reference_carinito/vocals.wav"),
        ("YOUR PRODUCED lead",        "outputs/645b5049-8cf9-468b-812a-439998717519/rebuilt/stem_4_processed_master_produced.wav"),
        ("YOUR DELIVERED lead",       "outputs/645b5049-8cf9-468b-812a-439998717519/rebuilt/stem_4_processed.wav"),
    ]
    print("=" * 70)
    print("STAGE 2 — VOCAL SPACE  (free-decay method; reference = target)")
    print("=" * 70)
    out = []
    for label, path in tracks:
        try:
            r = analyze(path, label)
        except Exception as ex:
            r = {"label": label, "path": path, "error": f"{type(ex).__name__}: {ex}"}
        out.append(r)
        print(f"\n{label}")
        bt = r.get("best_single_tail")
        if bt:
            eb = bt["echo_bump"]
            print(f"  cleanest single tail @ {bt['at_s']}s : centroid={bt['centroid_ms']}ms "
                  f"RT60~{bt['rt60_edt_ms']}ms span={bt['clean_span_db']}dB "
                  f"echo={'%sms@%sdB' % (eb['time_ms'], eb['level_db']) if eb else 'none'}")
        if "error" in r:
            print(f"  !! {r['error']}  [confidence={r['confidence']}]")
            continue
        cps = r["checkpoints_db"]
        print(f"  clean decays used : {r['n_valid']}/{r['n_candidates']} candidates  [confidence={r['confidence']}]  (sr {r['sr']})")
        print(f"  decay shape (dB)  : " + "  ".join(f"{ms}ms={cps[str(ms)]}" for ms in CHECKPOINTS))
        print(f"  RT60 (EDT-based)  : {r['rt60_edt_ms']} ms")
        print(f"  tail centroid     : {r['tail_centroid_ms']} ms   (lower = fuses sooner)")
        print(f"  late/near (>{FUSE_MS:.0f}ms) : {r['late_over_near']}   (lower = less late smear)")
        b = r["echo_bump"]
        print(f"  echo bump         : " + (f"{b['time_ms']} ms @ {b['level_db']} dB  <- slap/delay tell"
                                           if b else "none (smooth decay)"))
    json.dump(out, open("vocal_space.json", "w"), indent=2)
    print("\n-> wrote vocal_space.json")
    print("NOTE: reference is demucs-isolated -> its tail is an UPPER bound (separation")
    print("smears, never tightens). Your leads are clean renders. A 'reference tighter'")
    print("result is therefore conservative — biased against us, not for us.")


if __name__ == "__main__":
    main()
