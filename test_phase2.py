#!/usr/bin/env python3
"""
PHASE 2 — PERSISTENCE, MIX CONTROLS, UNDO (route-level regression suite, headless).

Same harness as test_phase1.py: real Flask routes via app.test_client() against
throwaway sessions built from synthetic stems; the real Cariñito session is
guarded by sha256 in proof [6].

  [1] UPLOAD VALIDATION  sample-rate mismatches are rejected with a clear reason,
                         unreadable files are accepted-with-warning (m4a parity),
                         short stems get length_warning (t=0 export proxy),
                         probe facts (sr/bit/duration) land on the stem record.
  [2] PARAMS PERSIST     /api/set_params stores the working param set server-side;
                         it survives a full SESSIONS clear + disk reload (R2).
  [3] CHAT PERSISTS      /api/chat history survives reload via chat.json; assistant
                         entries carry a clean 'display' text for the pane; the
                         history Nova actually sends to the API is sanitized back
                         to {role, content} only. Anthropic client is FAKED at the
                         SDK boundary — the real nova.chat body runs, no API call.
  [4] UNDO               /api/undo walks events.log backwards restoring journaled
                         prev values: gain → gain → type → params, multi-step.
  [5] MUTE / SOLO        muted stems are excluded from the master sum and recipe;
                         a solo set wins over mutes; all-muted is a loud 400.
  [6] ISOLATION          the real Cariñito session.json + master.wav are unchanged.

Stubbed because they are NOT under test: clap_listener.score_stem,
nova.update_voice_profile_post_session (real Anthropic call + profile writes),
and anthropic.Anthropic inside nova (replaced by a capturing fake).
"""
import io, os, json, glob, shutil, hashlib
import numpy as np
import soundfile as sf

import clap_listener, nova
clap_listener.score_stem = lambda *a, **k: None
nova.update_voice_profile_post_session = lambda **k: None

import app as appmod
import master_options

TEST_SID  = "_test_phase2_session"
TEST_SID2 = "_test_phase2_validation"
REAL_SID  = master_options.SID
SR        = 44100


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def synth_stem(kind, seconds=4.0, sr=SR):
    rng = np.random.default_rng(11)
    t = np.arange(int(seconds * sr)) / sr
    if kind == "lead":
        x = 0.25 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
    elif kind == "inst":
        x = 0.15 * rng.standard_normal(len(t)) + 0.20 * np.sin(2 * np.pi * 82 * t)
    else:
        x = 0.08 * rng.standard_normal(len(t))
    st = np.stack([x, x], 1)
    bio = io.BytesIO()
    sf.write(bio, st, sr, format="WAV", subtype="PCM_24")
    bio.seek(0)
    return bio


def disk_session(sid):
    return json.load(open(f"outputs/{sid}/session.json"))


def journal(sid):
    p = f"outputs/{sid}/events.log"
    if not os.path.exists(p):
        return []
    return [json.loads(line) for line in open(p) if line.strip()]


def reload_from_disk(sid):
    """Force the next route hit to re-load session state from disk (and chat.json)."""
    appmod.SESSIONS.pop(sid, None)


def cleanup():
    for d in (f"outputs/{TEST_SID}", f"outputs/{TEST_SID2}",
              f"uploads/{TEST_SID}", f"uploads/{TEST_SID2}"):
        shutil.rmtree(d, ignore_errors=True)
    appmod.SESSIONS.pop(TEST_SID, None)
    appmod.SESSIONS.pop(TEST_SID2, None)


# ── fake Anthropic SDK boundary (capture what Nova sends, return canned reply) ──
CAPTURED = {}

class _FakeMsg:
    def __init__(self, text):
        self.text = text

class _FakeResp:
    def __init__(self, text):
        self.content = [_FakeMsg(text)]

class _FakeClient:
    def __init__(self, **kw):
        pass
    class messages:
        @staticmethod
        def create(**kw):
            CAPTURED['messages'] = kw.get('messages')
            return _FakeResp('{"message": "Try +1.5 dB of air on the lead.", '
                             '"params": {"lead_vocal": {"eq_air_db": 1.5}}}')

class _FakeAnthropicModule:
    Anthropic = _FakeClient


def main():
    print("=" * 78)
    print("PHASE 2 — PERSISTENCE, MIX CONTROLS, UNDO")
    print("=" * 78)
    fails = []
    ok = lambda cond, msg: (print(f"      {'ok' if cond else '!! FAIL'} — {msg}"),
                            None if cond else fails.append(msg))

    real_before = {p: sha(p) for p in (f"outputs/{REAL_SID}/session.json",
                                       f"outputs/{REAL_SID}/master.wav")
                   if os.path.exists(p)}
    real_events = f"outputs/{REAL_SID}/events.log"
    real_events_sha = sha(real_events) if os.path.exists(real_events) else None
    print(f"\n[guard] snapshotted {len(real_before)} real Cariñito file(s)")

    cleanup()
    client = appmod.app.test_client()

    # ── [1] UPLOAD VALIDATION ────────────────────────────────────────────────
    print("\n[1/6] UPLOAD VALIDATION — SR mismatch rejected, probes recorded")
    corrupt = io.BytesIO(b"definitely not audio data, just text bytes")
    r = client.post("/api/upload", content_type="multipart/form-data",
                    data={"session_id": TEST_SID2,
                          "stems": [(synth_stem("lead"),            "Good_44k.wav"),
                                    (synth_stem("inst", sr=48000),  "Wrong_48k.wav"),
                                    (corrupt,                       "Corrupt.wav"),
                                    (synth_stem("tex", seconds=2.0),"Short_44k.wav")]})
    d = r.get_json()
    ok(r.status_code == 200, "upload route succeeds")
    sk = {s["filename"]: s.get("reason", "") for s in d["skipped"]}
    ok("Wrong_48k.wav" in sk and "sample rate" in sk["Wrong_48k.wav"],
       f"48 kHz stem rejected with reason: '{sk.get('Wrong_48k.wav', 'MISSING')}'")
    up_names = [u["filename"] for u in d["uploaded"]]
    ok("Corrupt.wav" in up_names, "unprobeable file accepted (m4a parity)…")
    cw = next((u.get("warnings") for u in d["uploaded"] if u["filename"] == "Corrupt.wav"), [])
    ok(bool(cw), f"…but with a warning: {cw[:1]}")
    ds = disk_session(TEST_SID2)
    ok(ds.get("sample_rate") == 44100, "session sample_rate locked to first stem (44100)")
    ok(not any(s["original_filename"] == "Wrong_48k.wav" for s in ds["stems"]),
       "rejected stem not in session")
    ok(not os.path.exists(f"uploads/{TEST_SID2}/Wrong_48k.wav"),
       "rejected file removed from uploads/")
    good  = next(s for s in ds["stems"] if s["original_filename"] == "Good_44k.wav")
    short = next(s for s in ds["stems"] if s["original_filename"] == "Short_44k.wav")
    ok(good.get("sample_rate") == 44100 and good.get("subtype") == "PCM_24"
       and abs(good.get("duration_s", 0) - 4.0) < 0.01,
       f"probe facts on stem record (sr={good.get('sample_rate')}, "
       f"bit={good.get('subtype')}, dur={good.get('duration_s')}s)")
    ok(short.get("length_warning") is True and good.get("length_warning") is False,
       "2 s stem flagged length_warning (t=0 export proxy); 4 s stem clean")

    # ── main session: 3 clean stems ──────────────────────────────────────────
    print("\n[setup] main test session: 3 clean stems")
    r = client.post("/api/upload", content_type="multipart/form-data",
                    data={"session_id": TEST_SID,
                          "stems": [(synth_stem("lead"), "Lead.wav"),
                                    (synth_stem("inst"), "Inst.wav"),
                                    (synth_stem("tex"),  "Tex.wav")]})
    ok(r.status_code == 200 and r.get_json()["total_stems"] == 3, "3 stems uploaded")

    # ── [2] PARAMS PERSIST ───────────────────────────────────────────────────
    print("\n[2/6] PARAMS PERSIST — the working param set survives a reload (R2)")
    P1 = {"master": {"target_lufs": -10.5}}
    P2 = {"master": {"target_lufs": -11.0}, "lead_vocal": {"eq_air_db": 1.0}}
    for P in (P1, P2):
        r = client.post("/api/set_params", json={"session_id": TEST_SID, "params": P})
        if r.status_code != 200:
            fails.append(f"set_params failed: {r.get_json()}")
    reload_from_disk(TEST_SID)
    r = client.get(f"/api/session_restore/{TEST_SID}")
    ok(r.get_json().get("current_params") == P2,
       "session_restore returns the exact param set after SESSIONS clear + disk load")

    # ── [3] CHAT PERSISTS ────────────────────────────────────────────────────
    print("\n[3/6] CHAT PERSISTS — history survives reload; API payload sanitized")
    real_anthropic = nova.anthropic
    real_resolver  = nova._resolve_anthropic_api_key
    nova.anthropic = _FakeAnthropicModule
    # Key resolution is environment-dependent (works in Martin's terminal, not in
    # a sandbox) — stub it so the FAKE client is reached in both. No real key is
    # used either way; the fake never leaves the process.
    nova._resolve_anthropic_api_key = lambda: "sk-test-fake-key"
    try:
        r1 = client.post("/api/chat", json={"session_id": TEST_SID,
                                            "message": "How does the lead sit?"})
        r2 = client.post("/api/chat", json={"session_id": TEST_SID,
                                            "message": "Brighten it a little."})
        ok(r1.status_code == 200 and r2.status_code == 200, "two chat turns succeed")
        ok(r2.get_json().get("params", {}).get("lead_vocal", {}).get("eq_air_db") == 1.5,
           "Nova params parsed from (faked) model reply")
        chat_p = f"outputs/{TEST_SID}/chat.json"
        ok(os.path.exists(chat_p), "chat.json written")
        hist = json.load(open(chat_p))
        ok(len(hist) == 4, f"4 history entries persisted ({len(hist)})")
        ok(all(h.get("display") for h in hist if h["role"] == "assistant"),
           "assistant entries carry clean 'display' text for the pane")
        sent = CAPTURED.get("messages") or []
        ok(len(sent) == 3 and all(set(m.keys()) == {"role", "content"} for m in sent),
           "history sent to the API is sanitized to {role, content} only")
        reload_from_disk(TEST_SID)
        r = client.get(f"/api/session_restore/{TEST_SID}")
        ok(len(r.get_json().get("conversation_history", [])) == 4,
           "conversation restored from disk after SESSIONS clear")
    finally:
        nova.anthropic = real_anthropic
        nova._resolve_anthropic_api_key = real_resolver

    # ── [4] UNDO ─────────────────────────────────────────────────────────────
    print("\n[4/6] UNDO — journal prev values restore, multi-step")
    post = lambda url, **body: client.post(url, json={"session_id": TEST_SID, **body})
    post("/api/set_stem_gain", stem_index=0, gain_db=3.0)
    post("/api/set_stem_gain", stem_index=0, gain_db=6.0)
    post("/api/set_stem_type", stem_index=1, stem_type="instrument")
    P3 = {"master": {"target_lufs": -9.5}}
    post("/api/set_params", params=P3)

    r = post("/api/undo")
    ok(r.status_code == 200 and r.get_json()["undid_action"] == "set_params",
       f"undo 1 → set_params ({r.get_json().get('description')})")
    ok(disk_session(TEST_SID).get("current_params") == P2, "params back to previous set")

    r = post("/api/undo")
    d = disk_session(TEST_SID)
    ok(r.get_json().get("undid_action") == "set_stem_type"
       and d["stems"][1].get("stem_type") is None
       and d["stems"][1].get("type_confirmed") is False,
       "undo 2 → stem 1 type back to unset, confirmation cleared")

    r = post("/api/undo")
    ok(disk_session(TEST_SID)["stems"][0].get("gain_trim_db") == 3.0,
       "undo 3 → stem 0 trim 6.0 → 3.0 dB")
    r = post("/api/undo")
    ok(disk_session(TEST_SID)["stems"][0].get("gain_trim_db") == 0.0,
       "undo 4 → stem 0 trim 3.0 → 0.0 dB")
    ok(all(("ts" in e) for e in journal(TEST_SID)), "journal still fully parseable")
    n_undo = sum(1 for e in journal(TEST_SID) if e["action"] == "undo")
    ok(n_undo == 4, f"4 undo events journaled with undid_line ({n_undo})")

    # ── [5] MUTE / SOLO honored by the master render ─────────────────────────
    print("\n[5/6] MUTE / SOLO — excluded from the sum, recorded in the recipe")
    post("/api/set_stem_mute", stem_index=2, muted=True)
    r = post("/api/master", params={})
    ok(r.status_code == 200 and r.get_json().get("success"), "master with stem 2 muted")
    rec = json.load(open(f"outputs/{TEST_SID}/master_recipe.json"))
    idxs = [m.get("stem_index") for m in rec["stems_meta"]]
    ok(idxs == [0, 1] and rec.get("muted_indices") == [2],
       f"recipe sums stems {idxs}, records muted_indices={rec.get('muted_indices')}")

    post("/api/set_stem_solo", solo_indices=[0])
    r = post("/api/master", params={})
    rec = json.load(open(f"outputs/{TEST_SID}/master_recipe.json"))
    idxs = [m.get("stem_index") for m in rec["stems_meta"]]
    ok(r.status_code == 200 and idxs == [0] and rec.get("solo_indices") == [0],
       f"solo [0] wins over mutes — recipe sums only {idxs}")

    post("/api/set_stem_solo", solo_indices=[])
    post("/api/set_stem_mute", stem_index=0, muted=True)
    post("/api/set_stem_mute", stem_index=1, muted=True)
    r = post("/api/master", params={})
    ok(r.status_code == 400 and "muted" in r.get_json().get("error", ""),
       f"all-muted master is a loud 400: '{r.get_json().get('error')}'")
    for i in (0, 1, 2):
        post("/api/set_stem_mute", stem_index=i, muted=False)

    # ── [6] ISOLATION ────────────────────────────────────────────────────────
    print("\n[6/6] ISOLATION — real Cariñito session untouched")
    real_after = {p: sha(p) for p in real_before}
    ok(real_after == real_before,
       f"all {len(real_before)} real file(s) byte-identical")
    now_events_sha = sha(real_events) if os.path.exists(real_events) else None
    ok(now_events_sha == real_events_sha, "real session journal untouched")

    cleanup()

    print("\n" + "-" * 78)
    if fails:
        print(f"FAIL ({len(fails)}):")
        for f in fails:
            print("   -", f)
        raise SystemExit(1)
    print("PASS — uploads are validated, params and chat survive reload, undo")
    print("       rewinds tags/trims/params step by step, and mute/solo shape the")
    print("       master sum with the receipt to prove it.")
    raise SystemExit(0)


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
