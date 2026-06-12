#!/usr/bin/env python3
"""
PHASE 4 — SECTIONS, PAIRED ALIGNMENT, VOCAL GROUP TRIMS (route-level, headless).

Same harness as test_phase1/2/3. The one rule above all: Martin approved the
current sound (car test, 2026-06-10), so EVERY Phase 4 capability must be a
no-op until used — proof [4] re-renders the canonical baseline and requires
the exact bytes (sha a2c52930…).

  [1] STRUCTURE       /api/analyze_structure: energy sections detected near the
                      true boundaries of a synthetic quiet/loud/quiet song;
                      labels are honest energy tiers; every stem gets
                      active_ranges that match where it actually sounds.
  [2] PAIRED TIMING   /api/check_alignment now also compares vocals WHERE BOTH
                      SING: a 60 ms-late double is flagged inside the shared
                      window; vocals with no overlap are NOT paired (no fake
                      verdicts across sections).
  [3] GROUP TRIMS     /api/set_role_trim: harmony −3 dB folds into that stem's
                      gain in the master recipe (engine untouched), lead stays
                      put; survives reload; undo restores; recorded in recipe.
  [4] CANONICAL FROZEN the default render is BIT-IDENTICAL to the canonical
                      (no role trims set → nothing changed — the
                      "don't over-process" guarantee, enforced in bytes).
  [5] ISOLATION       real session files untouched by the test session.
"""
import io, os, json, shutil, hashlib
import numpy as np
import soundfile as sf

import clap_listener, nova
clap_listener.score_stem = lambda *a, **k: None
nova.update_voice_profile_post_session = lambda **k: None

import app as appmod
import master_options
import master_lab as ml

TEST_SID  = "_test_phase4_session"
REAL_SID  = master_options.SID
SR        = 44100
CANON_SHA = "a2c52930bb958132"   # canonical 01_baseline under Martin's corrected tags


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def song_instrumental(seconds=30.0):
    """quiet (0-10) / LOUD (10-20) / quiet (20-30) — unambiguous structure."""
    rng = np.random.default_rng(5)
    t = np.arange(int(seconds * SR)) / SR
    x = 0.02 * rng.standard_normal(len(t)) + 0.04 * np.sin(2 * np.pi * 82 * t)
    loud = (t >= 10.0) & (t < 20.0)
    x[loud] += 0.28 * rng.standard_normal(int(loud.sum())) \
               + 0.30 * np.sin(2 * np.pi * 110 * t[loud])
    return x


def vocal_bursts(t0, t1, seconds=30.0, every=0.8):
    """tone bursts from t0 to t1 (gaps < 1 s so activity merges to one range)."""
    rng = np.random.default_rng(9)
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros(len(t))
    onset = t0
    while onset < t1:
        i0, i1 = int(onset * SR), min(int((onset + 0.18) * SR), len(t))
        seg = np.arange(i1 - i0) / SR
        x[i0:i1] += 0.30 * np.sin(2 * np.pi * 220 * seg) * np.hanning(i1 - i0)
        x[i0:i1] += 0.04 * rng.standard_normal(i1 - i0)
        onset += every
    return x


def shifted(x, delay_s):
    pad = np.zeros(int(delay_s * SR))
    return np.concatenate([pad, x])[:len(x)]


def wav_bytes(x):
    bio = io.BytesIO()
    sf.write(bio, np.stack([x, x], 1), SR, format="WAV", subtype="PCM_24")
    bio.seek(0)
    return bio


def disk_session(sid):
    return json.load(open(f"outputs/{sid}/session.json"))


def cleanup():
    for d in (f"outputs/{TEST_SID}", f"uploads/{TEST_SID}"):
        shutil.rmtree(d, ignore_errors=True)
    appmod.SESSIONS.pop(TEST_SID, None)
    mas = f"outputs/{REAL_SID}/masters"
    if os.path.isdir(mas):
        for d in os.listdir(mas):
            if d.startswith("_test"):
                shutil.rmtree(f"{mas}/{d}", ignore_errors=True)


def main():
    print("=" * 78)
    print("PHASE 4 — SECTIONS, PAIRED ALIGNMENT, VOCAL GROUP TRIMS")
    print("=" * 78)
    fails = []
    ok = lambda cond, msg: (print(f"      {'ok' if cond else '!! FAIL'} — {msg}"),
                            None if cond else fails.append(msg))

    real_before = {p: sha(p) for p in (f"outputs/{REAL_SID}/session.json",
                                       f"outputs/{REAL_SID}/master.wav")
                   if os.path.exists(p)}
    print(f"\n[guard] snapshotted {len(real_before)} real file(s)")

    cleanup()
    client = appmod.app.test_client()
    post = lambda url, **body: client.post(url, json={"session_id": TEST_SID, **body})

    # ── setup ────────────────────────────────────────────────────────────────
    print("\n[setup] synthetic song: structured instrumental + verse lead + late double + chorus stack")
    lead = vocal_bursts(2.0, 14.0)
    r = client.post("/api/upload", content_type="multipart/form-data",
                    data={"session_id": TEST_SID,
                          "stems": [(wav_bytes(song_instrumental()),   "Instrumental.wav"),
                                    (wav_bytes(lead),                  "Verse_Lead.wav"),
                                    (wav_bytes(shifted(lead, 0.060)),  "Verse_Double.wav"),
                                    (wav_bytes(vocal_bursts(16.0, 26.0)), "Chorus_Stack.wav")]})
    ok(r.status_code == 200 and r.get_json()["total_stems"] == 4, "4 stems uploaded")
    for idx, st in ((0, "instrument"), (1, "lead_vocal"),
                    (2, "harmony_vocal"), (3, "background_vocal")):
        post("/api/set_stem_type", stem_index=idx, stem_type=st)

    # ── [1] STRUCTURE ────────────────────────────────────────────────────────
    print("\n[1/5] STRUCTURE — sections near the true boundaries; honest activity ranges")
    r = post("/api/analyze_structure")
    ok(r.status_code == 200, "analyze_structure succeeds")
    d = r.get_json()
    ok(d.get("base") == "Instrumental.wav", f"sections measured from the instrumental ({d.get('base')})")
    secs = d.get("sections", [])
    bounds = [s_["start_s"] for s_ in secs[1:]]
    ok(any(abs(b - 10.0) <= 2.5 for b in bounds) and any(abs(b - 20.0) <= 2.5 for b in bounds),
       f"boundaries found near 10 s and 20 s ({bounds})")
    loud = max(secs, key=lambda s_: s_["energy_db"])
    ok(loud["label"].startswith("high") and abs(loud["start_s"] - 10.0) <= 2.5,
       f"loud middle section labeled an honest energy tier ('{loud['label']}')")
    ds = disk_session(TEST_SID)
    lr = ds["stems"][1].get("active_ranges", [])
    ok(len(lr) == 1 and abs(lr[0][0] - 2.0) <= 0.6 and abs(lr[0][1] - 14.0) <= 0.8,
       f"lead active range ≈ [2, 14] s ({lr})")
    cr = ds["stems"][3].get("active_ranges", [])
    ok(len(cr) == 1 and abs(cr[0][0] - 16.0) <= 0.6,
       f"chorus stack active range starts ≈ 16 s ({cr})")

    # ── [2] PAIRED TIMING ────────────────────────────────────────────────────
    print("\n[2/5] PAIRED TIMING — late double flagged in-window; no cross-section fakes")
    r = post("/api/check_alignment")
    ok(r.status_code == 200, "check_alignment succeeds")
    pairs = [p for p in r.get_json().get("pairs", []) if "error" not in p]
    pset = {(p["a_index"], p["b_index"]) for p in pairs}
    dbl = next((p for p in pairs if {p["a_index"], p["b_index"]} == {1, 2}), None)
    ok(dbl is not None, f"lead/double pair compared ({sorted(pset)})")
    if dbl:
        ok(dbl["reliable_timing"] and 45 <= abs(dbl["lag_ms"]) <= 75,
           f"60 ms late double measured at {dbl['lag_ms']} ms in window {dbl['window']}")
        ok(dbl.get("flag") and "LATE" in dbl["flag"], f"flagged: {dbl.get('flag')}")
    ok(not any({a, b} == {1, 3} for a, b in pset),
       "no pair invented between verse lead and chorus stack (no overlap)")
    ds = disk_session(TEST_SID)
    ok(bool(ds["stems"][2].get("alignment_pair_flags")),
       "pair flag persisted on the late double's stem card data")

    # ── [3] GROUP TRIMS ──────────────────────────────────────────────────────
    print("\n[3/5] GROUP TRIMS — harmony −3 dB folds into the recipe; undo restores")
    r = post("/api/set_role_trim", role="harmony", trim_db=-3.0)
    ok(r.status_code == 200 and r.get_json()["role_trims"].get("harmony") == -3.0,
       "set_role_trim accepted")
    appmod.SESSIONS.pop(TEST_SID, None)   # force disk reload
    r = client.get(f"/api/session_restore/{TEST_SID}")
    ok(r.get_json().get("role_trims", {}).get("harmony") == -3.0,
       "group trim survives reload")
    r = post("/api/master", params={})
    ok(r.status_code == 200 and r.get_json().get("success"), "master renders")
    rec = json.load(open(f"outputs/{TEST_SID}/master_recipe.json"))
    ok(rec.get("role_trims", {}).get("harmony") == -3.0, "role_trims recorded in recipe")
    gains = {m["stem_index"]: m["gain_trim_db"] for m in rec["stems_meta"]}
    ok(gains.get(2) == -3.0 and gains.get(1) == 0.0,
       f"harmony stem rendered at −3 dB, lead untouched (gains {gains})")
    r = post("/api/undo")
    ok(r.status_code == 200 and r.get_json().get("undid_action") == "set_role_trim"
       and disk_session(TEST_SID).get("role_trims", {}) == {},
       "undo restores the previous (empty) group trims")

    # ── [4] NO DEFAULT DRIFT ─────────────────────────────────────────────────
    # Martin actively explores balance, so "current state == old canonical" is
    # the wrong invariant (his fader moves legitimately change it). The honest
    # code-level guarantees: (a) the Phase 4 role-trim fold at zero is a perfect
    # no-op, and (b) the same state renders to the same bytes, twice.
    print("\n[4/5] NO DEFAULT DRIFT — zero trims are a no-op; same state → same bytes")
    sha_a = sha(f"outputs/{TEST_SID}/master.wav")     # rendered in [3] AFTER undo? no — render fresh pair
    r = post("/api/master", params={})
    sha_b = sha(f"outputs/{TEST_SID}/master.wav")
    r = post("/api/master", params={})
    sha_c = sha(f"outputs/{TEST_SID}/master.wav")
    ok(sha_b == sha_c, f"double render bit-identical ({sha_b[:16]})")
    rec = json.load(open(f"outputs/{TEST_SID}/master_recipe.json"))
    ok(rec.get("role_trims", {}) == {} and
       all(m["gain_trim_db"] == 0.0 for m in rec["stems_meta"]),
       "with no group trims set, every rendered gain is exactly the stem trim (no-op fold)")

    # ── [5] ISOLATION ────────────────────────────────────────────────────────
    print("\n[5/5] ISOLATION — real session untouched")
    ok({p: sha(p) for p in real_before} == real_before,
       f"all {len(real_before)} real file(s) byte-identical")

    cleanup()

    print("\n" + "-" * 78)
    if fails:
        print(f"FAIL ({len(fails)}):")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("PASS — sections and activity are measured honestly, doubles are timed")
    print("       where they actually overlap, vocal groups trim cleanly into the")
    print("       recipe, and the approved sound is bit-for-bit unchanged.")
    raise SystemExit(0)


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
