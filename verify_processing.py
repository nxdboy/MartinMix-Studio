"""
verify_processing.py — sanity-check the surprising Part-C result (processed vocal
has ~0 waveform correlation to its source). Distinguishes:
  • phase-scrambling resynthesis  -> waveform corr LOW,  spectral corr HIGH
  • genuine destruction / wrong file -> both LOW
  • normal EQ/comp processing      -> both HIGH
"""
import sys
import numpy as np
import soundfile as sf
import librosa
import alignment_audit as aa


def _mono(path):
    d, sr = sf.read(path, always_2d=True)
    return d.mean(axis=1).astype(np.float64), sr


def compare(in_path, out_path, label):
    a, sr = _mono(in_path)
    b, sr2 = _mono(out_path)
    lag, _ = aa.estimate_lag(a, b, sr)
    # align at lag
    if lag >= 0:
        bb = b[lag:]; aa_ = a[:len(bb)]
    else:
        aa_ = a[-lag:]; bb = b[:len(aa_)]
    n = min(len(aa_), len(bb))
    aa_, bb = aa_[:n], bb[:n]

    # time-domain Pearson
    x = aa_ - aa_.mean(); y = bb - bb.mean()
    td = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    # spectral (magnitude STFT) Pearson — perceptual content, phase-blind
    S_a = np.abs(librosa.stft(aa_.astype(np.float32), n_fft=2048, hop_length=512))
    S_b = np.abs(librosa.stft(bb.astype(np.float32), n_fft=2048, hop_length=512))
    m = min(S_a.shape[1], S_b.shape[1])
    fa = np.log1p(S_a[:, :m]).ravel(); fb = np.log1p(S_b[:, :m]).ravel()
    fa -= fa.mean(); fb -= fb.mean()
    sd = float(np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))

    print(f"{label:<28} lag={lag:+5d}  time_corr={td:+.3f}  spectral_corr={sd:+.3f}  "
          f"in_rms={20*np.log10(np.sqrt(np.mean(a**2))+1e-12):+.1f}dB "
          f"out_rms={20*np.log10(np.sqrt(np.mean(b**2))+1e-12):+.1f}dB")


if __name__ == "__main__":
    sid = "645b5049-8cf9-468b-812a-439998717519"
    up = f"uploads/{sid}"
    op = f"outputs/{sid}"
    pairs = [
        (f"{up}/VOCAL_MAIN_1.wav",          f"{op}/stem_4_processed.wav", "lead (idx4)"),
        (f"{up}/background_vocal.wav",       f"{op}/stem_5_processed.wav", "background (idx5)"),
        (f"{up}/background_adlib.wav",       f"{op}/stem_3_processed.wav", "adlib (idx3)"),
        (f"{up}/instrumental_1.wav",         f"{op}/stem_0_processed.wav", "instrumental (idx0)"),
    ]
    for a, b, lbl in pairs:
        try:
            compare(a, b, lbl)
        except Exception as e:
            print(f"{lbl}: ERROR {e}")
