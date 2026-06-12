"""
test_lead_conservative.py — proves Task #3: the lead vocal chain is conservative
BY DEFAULT (preserves the source waveform) while the colouring/decorrelating
stages still work when explicitly opted in.

This tests the FULL per-stem path (process_stem → on-disk WAV), i.e. exactly what
the app writes, including the separation EQ and clip. It measures the processed
output against the source two ways:
  • time_corr     — sample-waveform Pearson at best lag (phase-sensitive)
  • spectral_corr — log-magnitude STFT Pearson (perceptual, phase-blind)

A conservative chain keeps BOTH high. A "rebuilt"/phase-scrambled chain (the bug)
shows time_corr ~0 with spectral_corr still high.

Run:  venv/bin/python test_lead_conservative.py
Exit 0 = all assertions pass.
"""
import os
import tempfile
import numpy as np
import soundfile as sf
import librosa

import audio_engine as ae
import alignment_audit as aa

SID = "645b5049-8cf9-468b-812a-439998717519"
LEAD_IN = f"uploads/{SID}/VOCAL_MAIN_1.wav"


def _synth_vocalish(sr=44100, seconds=20.0):
    """Fallback test signal if the real lead stem isn't present: a pitched,
    vibrato'd, amplitude-shaped tone with a silent intro (mimics a vocal)."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    f0 = 180 + 8 * np.sin(2 * np.pi * 5.5 * t)          # vibrato
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
    env = (np.sin(2 * np.pi * 0.5 * t) > 0).astype(float)  # phrase on/off
    env = np.convolve(env, np.hanning(2048) / np.hanning(2048).sum(), mode='same')
    sig *= env
    sig[: int(sr * 6)] = 0.0                              # 6 s silent intro
    return (0.2 * sig).astype(np.float64)


def _corrs(src_mono, out_path):
    out, _ = sf.read(out_path, always_2d=True)
    b = aa._to_mono(out)
    a = src_mono
    lag, _ = aa.estimate_lag(a, b, 44100)
    if lag >= 0:
        bb = b[lag:]; aa_ = a[:len(bb)]
    else:
        aa_ = a[-lag:]; bb = b[:len(aa_)]
    n = min(len(aa_), len(bb))
    x = aa_[:n] - aa_[:n].mean(); y = bb[:n] - bb[:n].mean()
    td = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    Sa = np.abs(librosa.stft(x.astype(np.float32), n_fft=2048, hop_length=512))
    Sb = np.abs(librosa.stft(y.astype(np.float32), n_fft=2048, hop_length=512))
    m = min(Sa.shape[1], Sb.shape[1])
    fa = np.log1p(Sa[:, :m]).ravel(); fb = np.log1p(Sb[:, :m]).ravel()
    fa -= fa.mean(); fb -= fb.mean()
    sd = float(np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))
    return td, sd


def main():
    d = tempfile.mkdtemp(prefix="lead_cons_")
    if os.path.exists(LEAD_IN):
        src_path = LEAD_IN
        src, _ = sf.read(src_path, always_2d=True)
        src_mono = src.mean(axis=1).astype(np.float64)
        label = "real Carinito lead"
    else:
        src_path = os.path.join(d, "synth_lead.wav")
        sig = _synth_vocalish()
        sf.write(src_path, sig, 44100)
        src_mono = sig
        label = "synthetic vocal (real lead not found)"

    passed, failed = 0, 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        flag = "PASS" if cond else "FAIL"
        passed, failed = (passed + (1 if cond else 0), failed + (0 if cond else 1))
        print(f"  {flag}  {name}  {detail}")

    print(f"lead conservative-by-default test  [{label}]")

    # 0) ensure_stereo must expand every orientation to channels-first stereo.
    for shape_in, arr in [("(N,)", np.zeros(800)), ("(1,N)", np.zeros((1, 800))),
                          ("(N,1)", np.zeros((800, 1))), ("(N,2)", np.zeros((800, 2))),
                          ("(2,N)", np.zeros((2, 800)))]:
        st = ae.ensure_stereo(arr)
        check(f"ensure_stereo {shape_in} -> (2, N)", st.shape == (2, 800), f"got {st.shape}")

    # 1) DEFAULT chain must preserve the waveform AND output real stereo.
    out_def = os.path.join(d, "lead_default.wav")
    ae.process_stem(src_path, out_def, 'lead_vocal', params={})
    td, sd = _corrs(src_mono, out_def)
    check("default lead preserves waveform (time_corr > 0.80)", td > 0.80,
          f"time_corr={td:+.3f} spectral_corr={sd:+.3f}")
    check("default lead preserves spectrum (spectral_corr > 0.90)", sd > 0.90,
          f"spectral_corr={sd:+.3f}")
    check("default lead outputs stereo (2 ch)", sf.info(out_def).channels == 2,
          f"{sf.info(out_def).channels} ch")

    # 2) Opt-in stages must STILL work (not silently removed). vocal_magic is a heavy
    #    colour that scrambles the waveform (big time_corr drop). reverb is now a
    #    TASTEFUL tail: the plate IR is unit-energy, so reverb_wet sits the wet well
    #    UNDER the dry (measured ~-17 dB on the lead preset). It must therefore ADD a
    #    measurable wet tail WITHOUT scrambling the words — time_corr stays high. That
    #    "high corr WITH a tail" is exactly the conservative reverb Martin asked for
    #    (the old peak-normalized IR made it a wash that buried the verses).
    out_vm = os.path.join(d, "lead_vocal_magic.wav")
    ae.process_stem(src_path, out_vm, 'lead_vocal', params={'vocal_magic': 0.5})
    tdv, _ = _corrs(src_mono, out_vm)
    check("opt-in vocal_magic=0.5 still active (scrambles waveform — time_corr drops)",
          tdv < td - 0.05, f"time_corr={tdv:+.3f} (default {td:+.3f})")

    out_rv = os.path.join(d, "lead_reverb.wav")
    ae.process_stem(src_path, out_rv, 'lead_vocal', params={'reverb_wet': 0.4})
    tdr, _ = _corrs(src_mono, out_rv)
    dd, _ = sf.read(out_def, always_2d=True)
    rv, _ = sf.read(out_rv, always_2d=True)
    nrv = min(dd.shape[0], rv.shape[0])
    add_rms = float(np.sqrt(np.mean((aa._to_mono(rv[:nrv]) - aa._to_mono(dd[:nrv])) ** 2)))
    check("opt-in reverb_wet=0.4 adds an audible wet tail (measurable vs dry default)",
          add_rms > 1e-3, f"added-wet rms={add_rms:.2e}")
    check("opt-in reverb stays conservative — a tail, not a scramble (time_corr > 0.6)",
          tdr > 0.6, f"time_corr={tdr:+.3f}")

    # 3) Sibling processors must still run end-to-end without error.
    for stype in ('harmony_vocal', 'adlib_vocal', 'background_vocal'):
        out_s = os.path.join(d, f"{stype}.wav")
        ok = ae.process_stem(src_path, out_s, stype, params={})
        good = ok and os.path.exists(out_s) and sf.info(out_s).frames > 0
        check(f"{stype} processes without error", good, "")

    print(f"\nLEAD-CONSERVATIVE TEST: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
