"""
test_master_dcblock.py — proves the master-bus DC block (audio_engine.dc_block,
wired into master_mix) removes the chain-introduced DC offset WITHOUT touching any
audible frequency.

Audit finding: delivered Carinito stems are DC-clean (<= -66 dBFS DC) but both the
shipped and rebuilt masters carried ~-43 dBFS DC — introduced by the asymmetric
tape/warmth saturation in the master chain. DC wastes limiter headroom, clicks on
edits, and stresses woofers.

Proven:
  1. dc_block is TONE-NEUTRAL — it nulls only the 0 Hz bin; every other rFFT bin is
     unchanged and the AC waveform correlates 1.000 with the (centered) input.
  2. dc_block removes a known injected DC offset to < -120 dBFS.
  3. master_mix end-to-end emits a master with |DC| < 1e-4 (~ -80 dBFS) even when
     fed stems with a deliberate DC offset.

Run:  venv/bin/python test_master_dcblock.py
Exit 0 = all assertions pass.
"""
import os
import tempfile
import numpy as np
import soundfile as sf

import audio_engine as ae

SR = 44100


def main():
    passed = failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        flag = "PASS" if cond else "FAIL"
        passed += 1 if cond else 0
        failed += 0 if cond else 1
        print(f"  {flag}  {name}  {detail}")

    print("master DC-block test (Task #5 safety)")

    # ── 1) tone-neutrality: only the 0 Hz bin changes ───────────────────────────
    print("\n1. dc_block nulls DC but leaves every audible frequency untouched")
    rng = np.random.default_rng(3)
    ac = rng.standard_normal((2, SR * 4)).astype(np.float64)
    ac = ae.bpf(ac, SR, f_lo=30.0, f_hi=18000.0)        # realistic band-limited content
    dc_true = np.array([[0.02], [-0.015]])               # known per-channel DC
    sig = ac + dc_true

    out = ae.dc_block(sig)
    # AC content (input with its own mean removed) must be preserved exactly
    ac_centered = sig - np.mean(sig, axis=-1, keepdims=True)
    corr = float(np.corrcoef(ac_centered[0], out[0])[0, 1])
    check("DC removed from output (|mean| < 1e-9)",
          np.max(np.abs(np.mean(out, axis=-1))) < 1e-9,
          f"max|mean|={np.max(np.abs(np.mean(out, axis=-1))):.2e}")
    check("AC waveform preserved (corr 1.000)", corr > 0.999999, f"corr={corr:.6f}")

    # spectrum identical above DC: compare rFFT magnitudes for bins >= 1
    FA = np.abs(np.fft.rfft(ac_centered[0]))
    FO = np.abs(np.fft.rfft(out[0]))
    rel = np.max(np.abs(FA[1:] - FO[1:]) / (FA[1:] + 1e-9))
    check("all non-DC rFFT bins unchanged (max rel diff < 1e-9)", rel < 1e-9,
          f"max rel bin diff={rel:.2e}")

    # ── 2) removes a large injected DC ───────────────────────────────────────────
    print("\n2. dc_block crushes a known injected DC offset")
    x = ae.bpf(rng.standard_normal((2, SR * 2)).astype(np.float64), SR, f_hi=16000.0)
    x = x + 0.05                                          # +0.05 DC ( -26 dBFS )
    y = ae.dc_block(x)
    dc_db = 20 * np.log10(np.max(np.abs(np.mean(y, axis=-1))) + 1e-12)
    check("injected +0.05 DC removed to < -120 dBFS", dc_db < -120, f"residual DC={dc_db:.1f} dBFS")

    # ── 3) master_mix end-to-end emits a DC-clean master ─────────────────────────
    print("\n3. master_mix output is DC-clean even from DC-offset stems")
    d = tempfile.mkdtemp(prefix="dcblock_")
    stem_paths, smeta = [], []
    specs = [('lead_vocal', 'VOCAL_MAIN.wav', 0.012),
             ('background_vocal', 'bg.wav', -0.008),
             ('guitar', 'inst.wav', 0.010)]
    for i, (stype, name, dc) in enumerate(specs):
        s = ae.bpf(rng.standard_normal((2, SR * 3)).astype(np.float64), SR, f_lo=40, f_hi=15000)
        s = (s / np.max(np.abs(s)) * 0.3) + dc           # scale + inject DC
        p = os.path.join(d, f"stem_{i}.wav")
        sf.write(p, s.T, SR, subtype='PCM_24')
        stem_paths.append(p)
        smeta.append({'stem_type': stype, 'original_filename': name})

    out_master = os.path.join(d, "master.wav")
    res = ae.master_mix(stem_paths, out_master, params={}, stems_meta=smeta)
    data, sr = sf.read(out_master, always_2d=True)
    master_dc = float(np.max(np.abs(np.mean(data, axis=0))))
    master_dc_db = 20 * np.log10(master_dc + 1e-12)
    check("master_mix returns a result", isinstance(res, dict),
          f"final_lufs={res.get('final_lufs') if isinstance(res, dict) else None}")
    check("master |DC| < 1e-4 (< ~-80 dBFS)", master_dc < 1e-4,
          f"master DC={master_dc:.2e} ({master_dc_db:.1f} dBFS)")

    print(f"\nMASTER DC-BLOCK TEST: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
