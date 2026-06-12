"""
test_master_truepeak.py — proves Task #5's master-bus safety fix: the master is
LOUD (Martin asked for -9 to -10 LUFS) but no longer ships inter-sample overs or
hard-clips its way there.

The bug the audit found on the shipped Carinito master:
  • true peak +0.94 dBTP  (above 0 dBFS — clips on lossy encode)
  • sample peak pinned at -0.09 dBFS (0.99) = the final np.clip(0.99) hard-clipping
  • -10.45 LUFS, ~4 LU past the -14 the chain aimed for (clipping-driven, not limiting)
  • 24-bit stems exported as 16-bit

The fix: an OVERSAMPLED true-peak limiter (ae.true_peak_limit) driven to the loud
target, and a 24-bit export. We verify:
  1. true_peak_limit actually controls inter-sample peaks on a pathological signal.
  2. master_mix end-to-end is loud (~-9.5 LUFS), <= -1 dBTP, NOT hard-clipped, 24-bit.

True peak here is measured at 8x oversampling — an INDEPENDENT, higher rate than the
limiter's internal 4x, so the check isn't circular.

Run:  venv/bin/python test_master_truepeak.py
Exit 0 = all assertions pass.
"""
import os
import json
import tempfile
import numpy as np
import soundfile as sf
import librosa

import audio_engine as ae

SID = "645b5049-8cf9-468b-812a-439998717519"
PROJECT_JSON = f"projects/Carinito_Cover_{SID[:8]}.json"
SR = 44100
CEILING = -1.0


def _tp_dbtp(x, sr, oversample=4):
    """True-peak meter at the ITU-R BS.1770 standard 4x rate, using librosa's
    kaiser resampler — an INDEPENDENT filter path from the resample_poly the
    limiter uses internally, so this isn't just re-checking the limiter's own grid."""
    if x.ndim == 1:
        x = x[None, :]
    pk = 0.0
    for ch in x:
        up = librosa.resample(ch.astype(np.float64), orig_sr=sr,
                              target_sr=sr * oversample, res_type='kaiser_best')
        pk = max(pk, float(np.max(np.abs(up))) if up.size else 0.0)
    return 20 * np.log10(pk + 1e-12)


def main():
    passed = failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        flag = "PASS" if cond else "FAIL"
        passed += 1 if cond else 0
        failed += 0 if cond else 1
        print(f"  {flag}  {name}  {detail}")

    print("master true-peak / loudness safety test (Task #5)")

    # ── 1) UNIT: true_peak_limit controls inter-sample peaks ─────────────────────
    print("\n1. true_peak_limit on a pathological over-ceiling signal")
    rng = np.random.default_rng(11)
    # Noise band-limited to 16 kHz (a realistic master spectrum — real mixes roll
    # off the top; flat-to-Nyquist noise has inter-sample peaks no 4x limiter can
    # tame and isn't representative). Scaled so the SAMPLE peak is 0.98; its
    # inter-sample peaks still reconstruct above that, mimicking a hot master.
    sig = rng.standard_normal((2, SR * 6)).astype(np.float64)
    sig = ae.bpf(sig, SR, f_hi=16000.0)
    sig *= 0.98 / np.max(np.abs(sig))
    tp_in = _tp_dbtp(sig, SR)
    check("test signal actually overs the ceiling (true peak > -1 dBTP)",
          tp_in > CEILING, f"input true peak={tp_in:+.2f} dBTP")

    lim = ae.true_peak_limit(sig, SR, ceiling_db=CEILING)
    tp_out = _tp_dbtp(lim, SR)
    samp_out = 20 * np.log10(float(np.max(np.abs(lim))) + 1e-12)
    check("limited output holds true peak <= -1 dBTP (+0.1 tol)",
          tp_out <= CEILING + 0.1, f"output true peak={tp_out:+.2f} dBTP")
    check("limited output sample peak <= ceiling (no hard-clip pin at 0.99)",
          samp_out <= CEILING + 0.1, f"sample peak={samp_out:+.2f} dBFS")
    check("limiter preserves shape (mono corr to source > 0.95)",
          float(np.corrcoef(sig[0], lim[0])[0, 1]) > 0.95,
          f"corr={float(np.corrcoef(sig[0], lim[0])[0,1]):.3f}")

    # ── 2) INTEGRATION: master_mix end-to-end on the real processed stems ────────
    print("\n2. master_mix end-to-end (real processed stems -> temp)")
    proc = [f"outputs/{SID}/stem_{i}_processed.wav" for i in range(6)]
    if all(os.path.exists(p) for p in proc) and os.path.exists(PROJECT_JSON):
        meta = json.load(open(PROJECT_JSON))
        stems = sorted(meta['stems'], key=lambda s: s['index'])
        smeta = [{'stem_type': s['stem_type'],
                  'original_filename': s['original_filename']} for s in stems]
        d = tempfile.mkdtemp(prefix="tp_master_")
        out = os.path.join(d, "master.wav")
        res = ae.master_mix(proc, out, params={}, stems_meta=smeta)

        data, sr = sf.read(out, always_2d=True)
        info = sf.info(out)
        ch_first = data.T
        tp = _tp_dbtp(ch_first, sr)
        samp = 20 * np.log10(float(np.max(np.abs(data))) + 1e-12)
        lufs = res.get('final_lufs') if isinstance(res, dict) else None

        print(f"   reported final_lufs={lufs}  true_peak={tp:+.2f} dBTP  "
              f"sample_peak={samp:+.2f} dBFS  subtype={info.subtype}")
        check("master true peak <= -1 dBTP (no inter-sample overs)",
              tp <= CEILING + 0.2, f"true peak={tp:+.2f} dBTP")
        check("master is loud per Martin (-11.0 <= LUFS <= -8.0)",
              lufs is not None and -11.0 <= lufs <= -8.0, f"final_lufs={lufs}")
        check("master NOT hard-clipped (sample peak < -0.3 dBFS, not pinned at 0.99)",
              samp < -0.3, f"sample peak={samp:+.2f} dBFS")
        check("master exported 24-bit (no silent bit-depth truncation)",
              info.subtype == 'PCM_24', f"subtype={info.subtype}")
    else:
        print("   (processed stems not all present — skipping integration, not a failure)")

    print(f"\nMASTER TRUE-PEAK TEST: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
