"""
measure_reference.py — STAGE 1 of "match the reference".

Run this the moment you drop the Lila Downs "Cariñito" master into the project
folder. It measures the reference with the SAME meters as everything else
(audit_master.measure_master) and prints a hard A/B against your current pick
(master_delivered_balance.wav), then writes the reference's relative spectral
tilt to reference_tilt.json so the honest scorer can UNCAP the commercial lane.

It does NOT modify any audio. Measurement only. Stage 2 (isolate the reference
vocal with demucs to match the SPACE, then tune tone + a matched vocal reverb)
runs after we read these numbers together.

DROP THE FILE HERE (any one of these names, in the project root):
    reference_carinito.wav   (preferred)
    reference.wav  /  reference.flac  /  reference.aiff
Lossless (WAV/FLAC/AIFF) preferred — an MP3/stream rip works but its >16 kHz
"air" is already rolled off, so the air-band match will be approximate.

Run:  venv/bin/python measure_reference.py
"""
import os
import json
import glob

import audit_master as am

SID = "645b5049-8cf9-468b-812a-439998717519"
MY_MASTER = f"outputs/{SID}/rebuilt/master_delivered_balance.wav"

# Candidate drop locations / names, in priority order.
CANDIDATES = [
    "reference_carinito.wav", "reference_carinito.flac", "reference_carinito.aiff",
    "reference.wav", "reference.flac", "reference.aiff", "reference.mp3",
    f"uploads/{SID}/reference_carinito.wav", f"uploads/{SID}/reference.wav",
]


def _find_reference():
    for c in CANDIDATES:
        if os.path.exists(c):
            return c
    # last resort: any *.wav/flac/aiff in root with 'ref' or 'cari' in the name
    for g in glob.glob("*.wav") + glob.glob("*.flac") + glob.glob("*.aiff") + glob.glob("*.mp3"):
        n = g.lower()
        if "ref" in n or "cari" in n or "lila" in n:
            return g
    return None


def _fmt_bands(b):
    return "  ".join(f"{k}={v:+.1f}" for k, v in b.items())


def main():
    ref = _find_reference()
    if not ref:
        print("=" * 70)
        print("NO REFERENCE FILE FOUND YET.")
        print("Drop the Lila Downs 'Cariñito' master into the project root as:")
        print("    reference_carinito.wav   (preferred; WAV/FLAC/AIFF lossless)")
        print("Then re-run:  venv/bin/python measure_reference.py")
        print("=" * 70)
        return

    print("=" * 70)
    print(f"REFERENCE FOUND: {ref}")
    print("=" * 70)
    rm = am.measure_master(ref)
    rt = am._relative_tilt(rm['bands'])

    print("\nREFERENCE master measured:")
    print(f"  {rm['sr']} Hz / {rm['channels']}ch / {rm['subtype']} / {rm['duration_s']}s")
    print(f"  LUFS={rm['lufs']}  truePeak={rm['true_peak_dbtp']} dBTP  "
          f"crest={rm['crest_db']} dB  PLR={rm['plr_db']} dB")
    print(f"  bands(dB):       {_fmt_bands(rm['bands'])}")
    print(f"  rel-tilt(vs mid):{_fmt_bands(rt)}")

    # Save the tilt for the scorer (uncaps the commercial lane).
    with open("reference_tilt.json", "w") as f:
        json.dump({"source": ref, "reference_tilt": rt,
                   "lufs": rm['lufs'], "true_peak_dbtp": rm['true_peak_dbtp'],
                   "crest_db": rm['crest_db'], "bands": rm['bands']}, f, indent=2)
    print("\n  -> wrote reference_tilt.json (scorer can now uncap commercial readiness)")

    # A/B against the current pick.
    if os.path.exists(MY_MASTER):
        mm = am.measure_master(MY_MASTER)
        mt = am._relative_tilt(mm['bands'])
        print("\n" + "-" * 70)
        print("A/B  —  YOUR master_delivered_balance  vs  REFERENCE")
        print("-" * 70)
        print(f"  LUFS:      mine={mm['lufs']:>7}   ref={rm['lufs']:>7}   "
              f"Δ={ (mm['lufs']-rm['lufs']):+.2f} dB")
        print(f"  truePeak:  mine={mm['true_peak_dbtp']:>7}   ref={rm['true_peak_dbtp']:>7} dBTP")
        print(f"  crest:     mine={mm['crest_db']:>7}   ref={rm['crest_db']:>7} dB")
        print(f"  PLR:       mine={mm['plr_db']:>7}   ref={rm['plr_db']:>7} dB")
        print("\n  relative spectral tilt (vs each track's own mid band):")
        for k in mm['bands']:
            print(f"    {k:<11} mine={mt[k]:+5.1f}   ref={rt[k]:+5.1f}   "
                  f"Δ(ref-mine)={rt[k]-mt[k]:+5.1f} dB")
        print("\n  Δ>0 means the REFERENCE is brighter in that band -> a candidate EQ move.")
    else:
        print(f"\n  (your master not found at {MY_MASTER} — skipped A/B)")

    print("\n" + "=" * 70)
    print("STAGE 2 (after we read this): isolate the reference VOCAL with demucs,")
    print("measure its reverb decay/pre-delay/wet, and match tone + a real vocal")
    print("space target onto your lead — no more guessing.")
    print("=" * 70)


if __name__ == "__main__":
    main()
