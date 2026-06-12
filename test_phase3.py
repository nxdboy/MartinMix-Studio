#!/usr/bin/env python3
"""
PHASE 3 — CLASSIFICATION + ALIGNMENT (route-level regression suite, headless).

Same harness as test_phase1/2: real Flask routes via app.test_client() against
a throwaway session of synthetic stems; the real Cariñito session is guarded by
sha256 in proof [4].

  [1] CONFIRM ALL    /api/confirm_all_tags locks every tagged stem as human
                     ground truth in one click (journaled with prev), and
                     /api/undo reverts exactly the flags it set — a stem that
                     was already confirmed stays confirmed.
  [2] ALIGNMENT      /api/check_alignment (alignment_audit finally routed —
                     audit R8) on four synthetic vocals:
                       • identical copy            -> clean, lag ~0
                       • copy delayed 180 ms       -> flagged LATE ~180 ms
                       • a DIFFERENT part          -> honestly reported as not
                         timing-measurable (no fake LATE/EARLY), notes say why
                     Results persist on the stems + session; verdict CHECK.
  [3] CLASSIFIER     classify_by_filename: bare 'lead'/'harmony' imply vocals
                     ('Lead_Background_2' was shipped mis-tagged 'instrument'),
                     but instrument words keep their names ('Lead Guitar').
  [4] ISOLATION      the real Cariñito session.json + master.wav unchanged.
"""
import io, os, json, shutil, hashlib
import numpy as np
import soundfile as sf

import clap_listener, nova
clap_listener.score_stem = lambda *a, **k: None
nova.update_voice_profile_post_session = lambda **k: None

import app as appmod
import audio_engine as ae
import master_options

TEST_SID = "_test_phase3_session"
REAL_SID = master_options.SID
SR       = 44100


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def burst_signal(pattern, seconds=6.0):
    """Tone bursts at the given onset times — a rich, unambiguous envelope."""
    rng = np.random.default_rng(3)
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros(len(t))
    for onset in pattern:
        i0, i1 = int(onset * SR), min(int((onset + 0.18) * SR), len(t))
        seg = np.arange(i1 - i0) / SR
        x[i0:i1] += 0.30 * np.sin(2 * np.pi * 220 * seg) * np.hanning(i1 - i0)
        x[i0:i1] += 0.05 * rng.standard_normal(i1 - i0)
    return x


def wav_bytes(x):
    bio = io.BytesIO()
    sf.write(bio, np.stack([x, x], 1), SR, format="WAV", subtype="PCM_24")
    bio.seek(0)
    return bio


def disk_session(sid):
    return json.load(open(f"outputs/{sid}/session.json"))


def journal(sid):
    p = f"outputs/{sid}/events.log"
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def cleanup():
    for d in (f"outputs/{TEST_SID}", f"uploads/{TEST_SID}"):
        shutil.rmtree(d, ignore_errors=True)
    appmod.SESSIONS.pop(TEST_SID, None)


def main():
    print("=" * 78)
    print("PHASE 3 — CLASSIFICATION + ALIGNMENT")
    print("=" * 78)
    fails = []
    ok = lambda cond, msg: (print(f"      {'ok' if cond else '!! FAIL'} — {msg}"),
                            None if cond else fails.append(msg))

    real_before = {p: sha(p) for p in (f"outputs/{REAL_SID}/session.json",
                                       f"outputs/{REAL_SID}/master.wav")
                   if os.path.exists(p)}
    print(f"\n[guard] snapshotted {len(real_before)} real Cariñito file(s)")

    cleanup()
    client = appmod.app.test_client()
    post = lambda url, **body: client.post(url, json={"session_id": TEST_SID, **body})

    # ── setup: lead + identical copy + 180ms-late copy + different part ──────
    print("\n[setup] 4 synthetic vocals (lead / clean copy / late copy / different part)")
    lead_pattern = [0.30, 1.10, 1.60, 2.80, 3.50, 4.90]
    diff_pattern = [0.70, 1.90, 2.30, 3.90, 4.40]
    lead = burst_signal(lead_pattern)
    late = np.concatenate([np.zeros(int(0.180 * SR)), lead])[:len(lead)]
    diff = burst_signal(diff_pattern)
    r = client.post("/api/upload", content_type="multipart/form-data",
                    data={"session_id": TEST_SID,
                          "stems": [(wav_bytes(lead), "Main_Vox.wav"),
                                    (wav_bytes(lead), "Clean_Double.wav"),
                                    (wav_bytes(late), "Late_Double.wav"),
                                    (wav_bytes(diff), "Other_Part.wav")]})
    ok(r.status_code == 200 and r.get_json()["total_stems"] == 4, "4 stems uploaded")
    for idx, st in ((0, "lead_vocal"), (1, "background_vocal"),
                    (2, "harmony_vocal"), (3, "background_vocal")):
        post("/api/set_stem_type", stem_index=idx, stem_type=st)

    # ── [1] CONFIRM ALL ──────────────────────────────────────────────────────
    print("\n[1/4] CONFIRM ALL — one click locks tags; undo reverts exactly that")
    # fresh suggestion state: wipe confirmations on 1..3, keep 0 confirmed
    sess = appmod.get_session(TEST_SID)
    for s in sess["stems"][1:]:
        s["type_confirmed"] = False
    appmod._save_session(TEST_SID, sess)

    r = post("/api/confirm_all_tags")
    d = r.get_json()
    ok(r.status_code == 200 and sorted(d.get("confirmed", [])) == [1, 2, 3],
       f"confirms exactly the unconfirmed stems ({d.get('confirmed')})")
    ds = disk_session(TEST_SID)
    ok(all(s.get("type_confirmed") for s in ds["stems"]), "all 4 confirmed on disk")
    ev = [e for e in journal(TEST_SID) if e["action"] == "confirm_all_tags"]
    ok(len(ev) == 1 and set(ev[0]["prev"].keys()) == {"0", "1", "2", "3"},
       "journaled with complete prev state")

    r = post("/api/undo")
    ok(r.status_code == 200 and r.get_json().get("undid_action") == "confirm_all_tags",
       "undo targets confirm_all_tags")
    ds = disk_session(TEST_SID)
    ok(ds["stems"][0].get("type_confirmed") is True
       and not any(s.get("type_confirmed") for s in ds["stems"][1:]),
       "undo reverts 1-3 but stem 0 (already confirmed) stays confirmed")
    post("/api/confirm_all_tags")   # re-confirm for the alignment step

    # ── [2] ALIGNMENT ────────────────────────────────────────────────────────
    print("\n[2/4] ALIGNMENT — late double flagged; different part honestly unmeasurable")
    r = post("/api/check_alignment")
    ok(r.status_code == 200, "check_alignment succeeds")
    rep = r.get_json().get("report", {})
    ok(rep.get("reference", "").startswith("#0"), f"lead chosen as reference ({rep.get('reference')})")
    layers = {l["name"]: l for l in rep.get("layers", []) if not l.get("is_reference")}
    clean = next(v for k, v in layers.items() if "Clean_Double" in k)
    late_l = next(v for k, v in layers.items() if "Late_Double" in k)
    diff_l = next(v for k, v in layers.items() if "Other_Part" in k)

    ok(not clean.get("flags") and abs(clean.get("lag_ms", 99)) < 10,
       f"identical copy: clean (lag {clean.get('lag_ms')} ms)")
    ok(any("LATE" in f for f in late_l.get("flags", []))
       and 155 <= late_l.get("lag_ms", 0) <= 205,
       f"180 ms copy flagged LATE at {late_l.get('lag_ms')} ms")
    ok(late_l.get("reliable_timing") is True, "late copy timing marked reliable")
    ok(diff_l.get("reliable_timing") is False
       and not any(("LATE" in f or "EARLY" in f) for f in (diff_l.get("flags") or [])),
       "different part: NO fake LATE/EARLY claim")
    ok(any("different part" in n for n in (diff_l.get("notes") or [])),
       "different part: note explains timing is not measurable")
    ok(rep.get("verdict") == "CHECK", f"verdict CHECK ({rep.get('n_with_issues')} issue layer)")

    ds = disk_session(TEST_SID)
    ok(ds["stems"][2].get("alignment", {}).get("lag_ms") == late_l.get("lag_ms"),
       "per-stem alignment result persisted to disk")
    ok(ds.get("alignment_report", {}).get("verdict") == "CHECK",
       "session-level report persisted")
    ok(any(e["action"] == "check_alignment" for e in journal(TEST_SID)),
       "'check_alignment' journaled")
    ok(isinstance(late_l.get("lag_ms"), (int, float))
       and isinstance(late_l.get("reliable_timing"), bool)
       and isinstance(ds["stems"][2]["alignment"]["lag_ms"], (int, float)),
       "alignment values are real JSON numbers/bools, in the response AND on disk")
    s_chk = appmod._sanitize({"f": np.float64(1.5), "b": np.bool_(True),
                              "i": np.int64(7), "a": np.array([1.0, 2.0]),
                              "nan": float("nan")})
    ok(s_chk == {"f": 1.5, "b": True, "i": 7, "a": [1.0, 2.0], "nan": None}
       and isinstance(s_chk["b"], bool),
       "_sanitize converts numpy scalars/arrays and NaN (the real-session 500)")

    # ── [3] CLASSIFIER ───────────────────────────────────────────────────────
    print("\n[3/4] CLASSIFIER — bare 'lead' implies a vocal; instruments keep their names")
    cases = [
        ("fc68_*Lead_Background_2.wav",        "background_vocal"),
        ("*Lead_Bridge_Vocals_1.wav",          "lead_vocal"),
        ("*Lead_Vocals_CHORUS_1.wav",          "lead_vocal"),
        ("seconday_lead_verses_vocals_1.wav",  "lead_vocal"),
        ("Background_Vocals_1_1.wav",          "background_vocal"),
        ("Nova Harmony — one octave below.wav","harmony_vocal"),
        ("Lead Guitar.wav",                    "guitar"),
        ("Lead Synth.wav",                     "synth"),
        ("808_Kick.wav",                       "kick"),
        ("Full Instrumental Bounce_bip_1.wav", None),   # → audio classifier decides
    ]
    for fname, want in cases:
        got = ae.classify_by_filename(fname)
        ok(got == want, f"'{fname}' -> {got} (want {want})")

    # ── [4] ISOLATION ────────────────────────────────────────────────────────
    print("\n[4/4] ISOLATION — real Cariñito session untouched")
    ok({p: sha(p) for p in real_before} == real_before,
       f"all {len(real_before)} real file(s) byte-identical")

    cleanup()

    print("\n" + "-" * 78)
    if fails:
        print(f"FAIL ({len(fails)}):")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("PASS — one-click tag confirmation is locked-and-undoable, the alignment")
    print("       audit is finally on a route and tells the truth about what it can")
    print("       and cannot measure, and lead-named vocal layers classify as vocals.")
    raise SystemExit(0)


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
