#!/usr/bin/env python3
"""
PHASE 1 — STABILIZE & PROVE (route-level regression suite, headless).

Exercises the REAL Flask routes via app.test_client() against a THROWAWAY
session built from synthetic 4-second stems. The real Cariñito session is
never touched — and proof [6] asserts that with hashes.

  [1] ATOMIC SAVE    session.json is written atomically; a forced failure
                     mid-save RAISES loudly, leaves the previous file intact,
                     leaves no .tmp litter, and journals the failure.
                     (This used to be `except: pass` — the Jun 8 root cause.)
  [2] CORRUPT LOAD   a corrupt session.json RAISES instead of silently creating
                     a fresh session that would overwrite the evidence.
  [3] STICKY TAGS    /api/set_stem_type marks type_confirmed; /api/analyze can
                     no longer overwrite a confirmed tag (R3), while still
                     re-suggesting freely on unconfirmed stems.
  [4] JOURNAL        every mutating route appends one parseable JSON line to
                     outputs/<sid>/events.log.
  [5] MASTER RECIPE  /api/master writes master_recipe.json with the PINNED
                     measured lead_role_gain_db, sha256 + git version, persists
                     the session (has_master survives reload) — and re-POSTing
                     the recipe's own params re-renders the master BIT-EXACTLY.
  [6] ISOLATION      the real Cariñito session.json + master.wav are unchanged.

Two heavy externals are stubbed because they are NOT under test and must not
run against a synthetic session: clap_listener.score_stem (model load) and
nova.update_voice_profile_post_session (REAL Anthropic API call that would
pollute Martin's voice profile with test data). Everything else — upload,
analysis, DSP chains, mastering, persistence — is the real code path.
"""
import io, os, json, glob, shutil, hashlib
import numpy as np
import soundfile as sf

import clap_listener, nova
clap_listener.score_stem = lambda *a, **k: None
nova.update_voice_profile_post_session = lambda **k: None

import app as appmod
import master_options

TEST_SID  = "_test_phase1_session"
TEST_SID2 = "_test_phase1_corrupt"
REAL_SID  = master_options.SID
SR        = 44100


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def synth_stem(kind, seconds=4.0):
    rng = np.random.default_rng(7)
    t = np.arange(int(seconds * SR)) / SR
    if kind == "lead":                       # tone bursts with real silent gaps
        x = (0.25 * np.sin(2 * np.pi * 220 * t) + 0.10 * np.sin(2 * np.pi * 440 * t))
        x *= (np.sin(2 * np.pi * 0.5 * t) > 0).astype(float)
    elif kind == "inst":                     # noise bed + low-end content
        x = 0.15 * rng.standard_normal(len(t)) + 0.20 * np.sin(2 * np.pi * 82 * t)
    else:                                    # quiet texture
        x = 0.08 * rng.standard_normal(len(t))
    st = np.stack([x, x], 1)
    bio = io.BytesIO()
    sf.write(bio, st, SR, format="WAV", subtype="PCM_24")
    bio.seek(0)
    return bio


def disk_session(sid):
    return json.load(open(f"outputs/{sid}/session.json"))


def journal(sid):
    p = f"outputs/{sid}/events.log"
    if not os.path.exists(p):
        return []
    return [json.loads(line) for line in open(p) if line.strip()]   # every line must parse


def cleanup():
    for d in (f"outputs/{TEST_SID}", f"outputs/{TEST_SID2}", f"uploads/{TEST_SID}"):
        shutil.rmtree(d, ignore_errors=True)
    appmod.SESSIONS.pop(TEST_SID, None)
    appmod.SESSIONS.pop(TEST_SID2, None)


def main():
    print("=" * 78)
    print("PHASE 1 — STABILIZE & PROVE")
    print("=" * 78)
    fails = []
    ok = lambda cond, msg: (print(f"      {'ok' if cond else '!! FAIL'} — {msg}"),
                            None if cond else fails.append(msg))

    real_before = {p: sha(p) for p in (f"outputs/{REAL_SID}/session.json",
                                       f"outputs/{REAL_SID}/master.wav")
                   if os.path.exists(p)}
    real_journal_existed = os.path.exists(f"outputs/{REAL_SID}/events.log")
    print(f"\n[guard] snapshotted {len(real_before)} real Cariñito file(s)")

    cleanup()
    client = appmod.app.test_client()

    # ── upload three synthetic stems ─────────────────────────────────────────
    print("\n[setup] upload 3 synthetic stems (lead / inst / texture)")
    r = client.post("/api/upload", content_type="multipart/form-data",
                    data={"session_id": TEST_SID,
                          "stems": [(synth_stem("lead"), "Lead_Vocal_Test.wav"),
                                    (synth_stem("inst"), "Instrumental_Test.wav"),
                                    (synth_stem("tex"),  "Extra_Texture_Test.wav")]})
    ok(r.status_code == 200 and r.get_json()["total_stems"] == 3, "upload returns 3 stems")
    ok(os.path.exists(f"outputs/{TEST_SID}/session.json"), "session.json created on disk")

    # ── [1] ATOMIC SAVE ──────────────────────────────────────────────────────
    print("\n[1/6] ATOMIC SAVE — forced failure is loud and lossless")
    sess = appmod.get_session(TEST_SID)
    before_sha = sha(f"outputs/{TEST_SID}/session.json")
    orig_replace = os.replace
    os.replace = lambda *a, **k: (_ for _ in ()).throw(OSError("simulated disk failure"))
    print("      (the traceback below is the SIMULATED failure — expected)")
    raised = False
    try:
        sess["project_name"] = "should-not-land"
        appmod._save_session(TEST_SID, sess)
    except Exception:
        raised = True
    finally:
        os.replace = orig_replace
    ok(raised, "failed save RAISES (no more silent except:pass)")
    ok(sha(f"outputs/{TEST_SID}/session.json") == before_sha,
       "previous session.json intact after failed save")
    ok(not glob.glob(f"outputs/{TEST_SID}/session.json.tmp.*"), "no .tmp litter left behind")
    ok(any(e["action"] == "save_session_FAILED" for e in journal(TEST_SID)),
       "failure journaled to events.log")
    appmod._save_session(TEST_SID, sess)   # prove the path works again afterwards
    ok(sha(f"outputs/{TEST_SID}/session.json") != before_sha, "subsequent good save lands")

    # ── [2] CORRUPT LOAD ─────────────────────────────────────────────────────
    print("\n[2/6] CORRUPT LOAD — corrupt session.json raises, never silently rebuilds")
    os.makedirs(f"outputs/{TEST_SID2}", exist_ok=True)
    open(f"outputs/{TEST_SID2}/session.json", "w").write("{ this is not json")
    raised = False
    try:
        appmod._load_session(TEST_SID2)
    except Exception:
        raised = True
    ok(raised, "corrupt session.json RAISES on load")
    ok(open(f"outputs/{TEST_SID2}/session.json").read() == "{ this is not json",
       "corrupt evidence untouched")

    # ── [3] STICKY TAGS ──────────────────────────────────────────────────────
    print("\n[3/6] STICKY TAGS — confirmed tags survive re-analysis (R3)")
    r = client.post("/api/analyze", json={"session_id": TEST_SID})
    ok(r.status_code == 200, "analyze #1 succeeds")
    sugg2 = disk_session(TEST_SID)["stems"][2].get("stem_type")
    print(f"      suggestions: " +
          ", ".join(f"idx{s['index']}={s.get('stem_type')}"
                    for s in disk_session(TEST_SID)["stems"]))

    # confirm idx0=lead_vocal, idx1=instrument, idx2=CONTRARIAN to its suggestion
    contrarian = next(t for t in ("background_vocal", "harmony_vocal") if t != sugg2)
    for idx, st in ((0, "lead_vocal"), (1, "instrument"), (2, contrarian)):
        r = client.post("/api/set_stem_type",
                        json={"session_id": TEST_SID, "stem_index": idx, "stem_type": st})
        if r.status_code != 200:
            fails.append(f"set_stem_type idx{idx}->{st} failed: {r.get_json()}")
    d = disk_session(TEST_SID)
    ok(all(d["stems"][i].get("type_confirmed") for i in (0, 1, 2)),
       "type_confirmed persisted to disk for all three")
    ok(d["stems"][2]["stem_type"] == contrarian,
       f"idx2 confirmed '{contrarian}' (suggestion was '{sugg2}')")

    r = client.post("/api/analyze", json={"session_id": TEST_SID})
    ok(r.status_code == 200, "analyze #2 succeeds")
    d = disk_session(TEST_SID)
    ok(d["stems"][0]["stem_type"] == "lead_vocal"
       and d["stems"][1]["stem_type"] == "instrument"
       and d["stems"][2]["stem_type"] == contrarian,
       "re-analysis did NOT overwrite any confirmed tag")
    ok(all("suggested_stem_type" in s for s in d["stems"]),
       "analyzer's own opinion still recorded as suggested_stem_type")

    # ── [4] JOURNAL ──────────────────────────────────────────────────────────
    print("\n[4/6] JOURNAL — one parseable JSON line per mutating action")
    acts = [e["action"] for e in journal(TEST_SID)]
    for needed in ("upload", "analyze", "set_stem_type", "save_session_FAILED"):
        ok(needed in acts, f"'{needed}' journaled")
    ok(all("ts" in e for e in journal(TEST_SID)), "every event carries a timestamp")

    # ── [5] MASTER RECIPE — pinned, persisted, replayable ────────────────────
    print("\n[5/6] MASTER RECIPE — /api/master leaves a bit-replayable receipt")
    r = client.post("/api/process", json={"session_id": TEST_SID, "params": {}})
    ok(r.status_code == 200 and r.get_json()["processed_count"] == 3,
       "process bakes all 3 stems through the real chains")
    ok("process" in [e["action"] for e in journal(TEST_SID)], "'process' journaled")

    r = client.post("/api/master", json={"session_id": TEST_SID, "params": {}})
    ok(r.status_code == 200 and r.get_json().get("success"), "master render succeeds")
    rp = f"outputs/{TEST_SID}/master_recipe.json"
    ok(os.path.exists(rp), "master_recipe.json written")
    recipe = json.load(open(rp))
    g = recipe.get("params", {}).get("lead_role_gain_db")
    ok(isinstance(g, (int, float)), f"measured lead_role_gain_db PINNED in recipe (g={g})")
    ok(recipe.get("master_sha256") == sha(f"outputs/{TEST_SID}/master.wav"),
       "recipe sha256 matches the rendered master")
    ok(recipe.get("code_version") == appmod._git_head() != None,
       f"code_version recorded ({recipe.get('code_version')})")
    ok(len(recipe.get("stems_meta", [])) == 3, "stems_meta (types + trims) recorded")
    ok(disk_session(TEST_SID).get("has_master") is True,
       "session saved after master (has_master persisted — never saved before Phase 1)")
    ok("master" in [e["action"] for e in journal(TEST_SID)], "'master' journaled")

    sha1 = recipe["master_sha256"]
    r = client.post("/api/master", json={"session_id": TEST_SID, "params": recipe["params"]})
    ok(r.status_code == 200, "replay render succeeds")
    sha2 = sha(f"outputs/{TEST_SID}/master.wav")
    ok(sha1 == sha2, f"REPLAY FROM RECIPE IS BIT-EXACT (sha {sha1[:16]}…)")

    # ── [6] ISOLATION ────────────────────────────────────────────────────────
    print("\n[6/6] ISOLATION — real Cariñito session untouched")
    real_after = {p: sha(p) for p in real_before}
    ok(real_after == real_before,
       f"all {len(real_before)} real file(s) byte-identical (session.json, master.wav)")
    ok(real_journal_existed or not os.path.exists(f"outputs/{REAL_SID}/events.log"),
       "no journal events written to the real session")

    cleanup()

    print("\n" + "-" * 78)
    if fails:
        print(f"FAIL ({len(fails)}):")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("PASS — saves are atomic and loud, corrupt state raises, confirmed tags")
    print("       are inviolable, every action is journaled, and every UI master")
    print("       now ships with a recipe that re-renders it bit-exactly.")
    raise SystemExit(0)


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
