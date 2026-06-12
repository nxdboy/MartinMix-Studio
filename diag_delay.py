"""
diag_delay.py — CONTROLLED diagnosis of the "actual delay / slowed-down version
trying to keep up with the beat and falls short" that Martin hears ONLY in
master_produced.wav (not in master_delivered_balance.wav).

Nothing is "fixed" here — this only MEASURES, with controls, so the fix targets
the real artifact. Four independent probes:

  A. MASTER A/B (gold standard): residual = produced - a*delivered (best-fit gain).
     That residual is EXACTLY what Martin's ears compared. Characterize it.
  B. GLOBAL LAG + DRIFT on the lead: does the produced lead sit late, or DRIFT
     progressively vs the dry lead? Drift == "slowed down, falls short".
  C. PITCH CONTROL: autocorrelation of the DRY lead over 8-100 ms. If the dry
     alone peaks ~11.7 ms as strongly as the produced-vs-dry cross-corr did, that
     peak is the vocal's own pitch period (F0~180Hz -> 5.5ms), NOT a reverb echo.
  D. ISOLATED WET: residual = produced_lead - a*dry_lead. Where does its energy
     sit in time, how loud is it, and is it a COHERENT delayed copy (slap) or a
     diffuse tail (proper reverb)?
"""
import os
import numpy as np
import soundfile as sf

import alignment_audit as aa

SID = "645b5049-8cf9-468b-812a-439998717519"
RB = f"outputs/{SID}/rebuilt"
M_DELIV = f"{RB}/master_delivered_balance.wav"
M_PROD = f"{RB}/master_produced.wav"
LEAD_DRY = f"{RB}/stem_4_processed.wav"
LEAD_FX = f"{RB}/stem_4_processed_master_produced.wav"
SR = 44100


def _mono(path):
    a, sr = sf.read(path, always_2d=True)
    return aa._to_mono(a).astype(np.float64), sr


def _bestfit_residual(target, source):
    """Return (a, residual, fit_db) where a minimizes ||target - a*source|| and
    residual = target - a*source. fit_db = how much of target's energy the
    scaled source explains (lower residual = source explains more)."""
    n = min(len(target), len(source))
    t = target[:n]; s = source[:n]
    a = float(np.dot(t, s) / (np.dot(s, s) + 1e-18))
    resid = t - a * s
    return a, resid, n


def _db(x):
    return 20.0 * np.log10(x + 1e-18)


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-18)


def _xcorr_profile(a, b, sr, lo_ms, hi_ms):
    """Normalized cross-correlation of b vs a for lags lo..hi ms (b delayed by
    lag relative to a). Returns (lags_ms, corr) where corr is Pearson-like
    (normalized by the per-lag norms)."""
    lo = int(sr * lo_ms / 1000.0)
    hi = int(sr * hi_ms / 1000.0)
    a = a - a.mean()
    b = b - b.mean()
    n = min(len(a), len(b))
    a = a[:n]; b = b[:n]
    na = np.linalg.norm(a)
    out_lags, out_corr = [], []
    for lag in range(lo, hi + 1):
        # b delayed by `lag`: compare a[lag:] with b[:-lag]
        aw = a[lag:]
        bw = b[:len(aw)]
        m = min(len(aw), len(bw))
        aw = aw[:m]; bw = bw[:m]
        denom = (np.linalg.norm(aw) * np.linalg.norm(bw) + 1e-18)
        out_lags.append(lag * 1000.0 / sr)
        out_corr.append(float(np.dot(aw, bw) / denom))
    return np.array(out_lags), np.array(out_corr)


def main():
    print("=" * 74)
    print("CONTROLLED DELAY DIAGNOSIS  (measure only — no fix here)")
    print("=" * 74)

    # Use a long active window so envelope/drift stats are stable.
    for p in (M_DELIV, M_PROD, LEAD_DRY, LEAD_FX):
        if not os.path.exists(p):
            print(f"MISSING: {p}")
            return

    # ── A. MASTER A/B (gold standard) ─────────────────────────────────────────
    print("\n[A] MASTER A/B  — residual = produced - a*delivered  (what Martin compared)")
    md, _ = _mono(M_DELIV)
    mp, _ = _mono(M_PROD)
    lag_m, corr_m = aa.estimate_lag(md, mp, SR)
    print(f"    global lag (delivered->produced): {lag_m} samp"
          f" = {lag_m*1000/SR:+.2f} ms   corr={corr_m:+.3f}")
    a, resid, n = _bestfit_residual(mp, md)
    res_vs_master_db = _db(_rms(resid) / _rms(mp))
    print(f"    best-fit gain a={a:.4f}  ({_db(a):+.2f} dB)")
    print(f"    RESIDUAL level = {res_vs_master_db:+.1f} dB vs produced master"
          f"  (this is everything the produced version ADDS)")
    # Is the residual a coherent delayed copy of the master (a slap), or diffuse?
    lags, corr = _xcorr_profile(md, resid, SR, 1.0, 120.0)
    k = int(np.argmax(np.abs(corr)))
    print(f"    residual vs delivered: strongest coherence at {lags[k]:.1f} ms"
          f"  corr={corr[k]:+.3f}  (high+discrete=slap, low=diffuse reverb)")

    # ── B. GLOBAL LAG + DRIFT on the lead ─────────────────────────────────────
    print("\n[B] LEAD LAG + DRIFT  — does the produced lead sit late or DRIFT vs dry?")
    dry, _ = _mono(LEAD_DRY)
    fx, _ = _mono(LEAD_FX)
    lag_l, corr_l = aa.estimate_lag(dry, fx, SR)
    print(f"    global lag (dry->produced lead): {lag_l} samp"
          f" = {lag_l*1000/SR:+.2f} ms   corr={corr_l:+.3f}")
    drift = aa.measure_drift(dry, fx, SR, lag_l, chunks=8)
    print(f"    per-chunk lags (ms): {drift.get('chunk_lags_ms')}")
    print(f"    lag spread across file: {drift.get('spread_ms')} ms"
          f"   trend={drift.get('trend_ms')} ms"
          f"   DRIFT={drift.get('drift')}")
    print(f"    -> spread ~0 == no drift (not literally slowing down);"
          f" drift=True == true time-stretch/falls-behind")

    # ── C. PITCH CONTROL (disambiguate the 11.7 ms peak) ──────────────────────
    print("\n[C] PITCH CONTROL — dry-lead AUTOcorrelation vs produced-vs-dry CROSS-corr")
    # pick a strongly-voiced 30 s window
    start = aa.first_transient_sample(dry, SR)
    w = min(int(SR * 30), len(dry) - start, len(fx) - start)
    dseg = dry[start:start + w]
    fseg = fx[start:start + w]
    lags_a, corr_a = _xcorr_profile(dseg, dseg, SR, 8.0, 100.0)   # dry autocorr
    lags_x, corr_x = _xcorr_profile(dseg, fseg, SR, 8.0, 100.0)   # produced vs dry
    ka = int(np.argmax(corr_a)); kx = int(np.argmax(corr_x))
    print(f"    DRY autocorr  peak: {lags_a[ka]:.1f} ms  corr={corr_a[ka]:+.3f}  (pitch baseline)")
    print(f"    PROD x DRY    peak: {lags_x[kx]:.1f} ms  corr={corr_x[kx]:+.3f}")
    # Compare at the 11.7 ms bin specifically
    def at(lags, corr, ms):
        j = int(np.argmin(np.abs(lags - ms)))
        return corr[j]
    print(f"    @11.7ms:  dry-autocorr={at(lags_a,corr_a,11.7):+.3f}"
          f"   prod-x-dry={at(lags_x,corr_x,11.7):+.3f}")
    verdict_pitch = ("PITCH (dry alone explains the 11.7ms peak)"
                     if at(lags_a, corr_a, 11.7) >= 0.8 * at(lags_x, corr_x, 11.7)
                     else "ECHO (produced shows coherence the dry does NOT)")
    print(f"    -> {verdict_pitch}")

    # ── D. ISOLATED WET (the added reverb component, by itself) ───────────────
    print("\n[D] ISOLATED WET — residual = produced_lead - a*dry_lead")
    aL, residL, _ = _bestfit_residual(fseg, dseg)
    wet_vs_dry_db = _db(_rms(residL) / _rms(dseg))
    print(f"    best-fit dry gain a={aL:.4f} ({_db(aL):+.2f} dB)")
    print(f"    WET level = {wet_vs_dry_db:+.1f} dB vs dry lead (integrated)")
    # energy-weighted delay of the wet relative to dry: cross-corr wet vs dry
    lags_w, corr_w = _xcorr_profile(dseg, residL, SR, 1.0, 150.0)
    kw = int(np.argmax(np.abs(corr_w)))
    # how 'peaky' (coherent/slap) vs 'flat' (diffuse) is the wet's coherence?
    peak = np.abs(corr_w).max()
    med = float(np.median(np.abs(corr_w)))
    print(f"    wet vs dry: peak coherence {corr_w[kw]:+.3f} @ {lags_w[kw]:.1f} ms;"
          f"  median|corr|={med:.3f}  peak/median={peak/(med+1e-9):.1f}x")
    print(f"    -> wet peak/median >> 1 AND a clear lag == a discrete SLAP;"
          f"  ~flat low corr == proper diffuse reverb")

    print("\n" + "=" * 74)
    print("READ-OUT: B drift verdict + C pitch/echo + D slap/diffuse together say")
    print("whether the 'delay' is (1) true drift, (2) a reverb slap, (3) pitch")
    print("self-correlation (artifact-free), or (4) the wet level/coherence itself.")
    print("=" * 74)


if __name__ == "__main__":
    main()
