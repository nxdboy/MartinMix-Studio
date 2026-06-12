#!/usr/bin/env python3
"""
ON-HIS-VOICE proof of the fan fix (Martin's actual raw lead).

We take a 30 s excerpt of the real lead (VOCAL_MAIN_1.wav, mono) and produce two
renders for an A/B listen:

  lead_fan_demo.wav    = the OLD behaviour: the ADT widener (vocal_stereo_widen)
                         with the exact micro-detune the poisoned profile / Nova
                         injected. This is the "singing through a fan" sound.

  lead_fixed_demo.wav  = the NEW lead chain (process_lead_vocal) fed the SAME
                         worst-case width/pitch poison params. The _allow_widen
                         gate means the ADT stage is skipped, so it comes out
                         CENTRED and dry — no fan.

Because the source is mono (L==R), the ONLY thing that can create L/R side
energy is the ADT widener. So side/mid RMS ratio is an unambiguous "did it fan"
meter. We print it for both and assert the fixed render stayed centred.
"""
import numpy as np
import soundfile as sf
import audio_engine as ae

SRC = "uploads/645b5049-8cf9-468b-812a-439998717519/VOCAL_MAIN_1.wav"
OUT_FAN   = "rebuilt/lead_fan_demo.wav"
OUT_FIXED = "rebuilt/lead_fixed_demo.wav"
EXC_START = 130.0   # seconds — into the loudest, most vocal-dense section
EXC_LEN   = 30.0

# the exact poison the old Nova / profile injected onto the lead
POISON = {'stereo_width': 0.55, 'ms_width': 1.2,
          'pitch_correction': 0.68, 'haas_pitch_cents': 5.0, 'haas_delay_ms': 20.0}


def width_ratio(stereo):
    L, R = stereo[0].astype(np.float64), stereo[1].astype(np.float64)
    side = (L - R) * 0.5
    mid = (L + R) * 0.5
    return float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + 1e-12))


def corr(stereo):
    L, R = stereo[0].astype(np.float64), stereo[1].astype(np.float64)
    if np.std(L) < 1e-12 or np.std(R) < 1e-12:
        return 1.0
    return float(np.corrcoef(L, R)[0, 1])


def main():
    x, sr = sf.read(SRC, always_2d=True)
    x = x.T  # (ch, N)
    mono = x.mean(0).astype(np.float32)
    a = int(EXC_START * sr); b = a + int(EXC_LEN * sr)
    mono = mono[a:b]
    stereo_in = np.stack([mono, mono])  # (2, N), L == R

    print("=" * 84)
    print("ON-HIS-VOICE FAN PROOF — Martin's raw lead, 30 s excerpt @ %.0fs" % EXC_START)
    print("=" * 84)
    print("input: mono lead, L==R  width_ratio=%.2e  corr=%.6f"
          % (width_ratio(stereo_in), corr(stereo_in)))
    print("poison params injected:", POISON)

    # ── OLD behaviour: the ADT widener itself (the fan) ──────────────────────
    fan = ae.vocal_stereo_widen(mono, sr, delay_ms=POISON['haas_delay_ms'],
                                pitch_cents=POISON['haas_pitch_cents'],
                                dry_wet=POISON['stereo_width'],
                                ms_width=POISON['ms_width'])
    fan_w, fan_c = width_ratio(fan), corr(fan)

    # ── NEW lead chain fed the SAME poison (gate must skip ADT) ──────────────
    fixed = ae.process_lead_vocal(stereo_in, sr, dict(POISON))
    fixed_w, fixed_c = width_ratio(fixed), corr(fixed)

    print("\n[OLD path]  vocal_stereo_widen (what produced the fan)")
    print("    width_ratio=%.3f   corr(L,R)=%.5f   <- audible swirl" % (fan_w, fan_c))
    print("[NEW path]  process_lead_vocal + same poison (the fix)")
    print("    width_ratio=%.2e   corr(L,R)=%.6f   <- centred, no fan" % (fixed_w, fixed_c))

    ok = fixed_w < 1e-3 and fixed_c > 0.999 and fan_w > fixed_w * 50
    print("\n%s  fixed lead stayed centred while the old path fanned (%.0fx wider)"
          % ("PASS" if ok else "FAIL", fan_w / (fixed_w + 1e-12)))

    # write A/B (normalise each to -3 dBFS peak so loudness doesn't bias the ear)
    def norm(st):
        pk = np.max(np.abs(st)) + 1e-9
        return (st * (10 ** (-3 / 20) / pk)).astype(np.float32)

    sf.write(OUT_FAN,   norm(fan).T,   sr)
    sf.write(OUT_FIXED, norm(fixed).T, sr)
    print("\nwrote:", OUT_FAN, "and", OUT_FIXED, "(both peak-normalised to -3 dBFS)")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
