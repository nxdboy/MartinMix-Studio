# MartinMix Studio — Project Handoff

Last updated: 2026-06-10 (end of Phase 4, commit `4cd5734`)
Owner: Martin Lopez — singer-songwriter; audio-engineering fluent, software layman.
Maintainer of record: Claude (working sessions in Claude Code), under Martin's direction.

This document is the single entry point for anyone — future Martin, a future
AI session, or a human engineer — picking this project up cold.

---

## 1. What this is

**MartinMix Studio** is a fully **local** Flask web app for AI-assisted stem
mixing and mastering of Martin's own music. It is not a website; it runs on
Martin's Mac and is reached at `http://127.0.0.1:5001` only while running.

- Project root: `/Volumes/Elements/UMBRA High Go Down/martinmix-3`
- Python: `./venv/bin/python` (Python 3.11 virtualenv in the repo)
- Server: `app.py` (Flask, port 5001, `debug=False` → **code changes need a restart**)
- UI: single-file template `templates/index.html` (served fresh per request →
  **template changes only need a browser refresh**)

### Start / restart (the only supported way)

Double-click **`Restart MartinMix.command`** in Finder. It kills whatever
holds port 5001, starts the current code in its own Terminal window (leave it
open — it IS the server), and opens the app in the browser.

Why the Terminal window matters: Nova (the AI assistant) resolves the
Anthropic API key from Martin's environment / `.config/anthropic.json`.
Processes started elsewhere (sandboxes, helpers) may not resolve it.

### Version check (first move when anything looks stale)

Bottom-right corner of the app shows a badge: `ui <date><rev> · server <git hash>`.
- `ui` = the page the browser loaded (bump lives in `UI_BUILD` in index.html).
- `server` = the code the Flask process actually imported (`CODE_VERSION`,
  captured at import — deliberately NOT read per-request, because a running
  process can predate the repo's head).
If the server hash is older than expected: restart. If the ui tag is old:
hard refresh (hold Command+Shift, press R). Page/server skew caused three
separate debugging rounds on 2026-06-10; the badge exists so it never costs
time again.

---

## 2. Why the project was rebuilt (history that explains the design)

Two trust failures drove a forensic audit (2026-06-09, full report delivered
in chat) and an 8-phase corrective rebuild:

1. **The fake 90–100% "Radio Ready" score (May 2026)** — the old scorer
   flattered everything. Replaced by an honest 4-category scorecard
   (`scoring.py`); the browser displays backend numbers and computes nothing.
2. **The irreproducible Jun 8 master** — the shipped `master.wav` could not be
   re-rendered because its parameters lived only in a browser tab and the
   in-memory session had silently diverged from disk (a re-analysis had
   clobbered manually set stem tags; saves swallowed errors with `except: pass`).
   Post-mortem punchline: the render engine was never at fault — it is
   bit-deterministic; the inputs had drifted invisibly.

Audit root causes (R1–R9), all addressed in Phases 1–4: dual source of truth
(memory vs disk), unrecorded render params, analysis clobbering human tags,
no manual control surface, automation without QC gates, one song's curve
promoted to a global target, no VCS/journal, orphaned safety modules
(alignment audit was built but never routed), and metric/label mismatches
(air measured in the wrong band).

**The standing honesty rules (Martin's verbatim, still binding):** do not
self-score high unless the audible result deserves it; do not hide
uncertainty; **do not say something is fixed unless there is a test proving
it**; do not over-process; Martin's ears are ground truth.

---

## 3. Architecture

### Pipeline (two stages, deliberately non-compounding)

1. **Process** (`/api/process`) — each stem's raw upload runs through a
   role-appropriate DSP chain (`audio_engine.process_stem`) and is baked to
   `outputs/<sid>/stem_<idx>_processed.wav`. Re-processing always starts from
   the raw upload, never from a previous bake.
2. **Master** (`/api/master`) — `audio_engine.master_mix` sums the baked stems
   with per-role gains, per-stem trims (+ Phase 4 group trims), measured lead
   balance, low-end development, and a limiter → `outputs/<sid>/master.wav`.

**Lead balance rule (Martin-approved):** the lead lands at the *delivered*
relative balance of his uploads (nudge 0). The gain is measured per render
from the actual stems (`compute_lead_role_gain_db`) over the audible set, and
the measured value is pinned into the recipe. A +1 dB "forward" nudge was
rejected twice — do not reintroduce it.

### Modules that matter

| File | Role |
|---|---|
| `app.py` | All routes, session store, journal, recipes, sanitizer |
| `audio_engine.py` | DSP: chains, master_mix, classification, role gains (deterministic) |
| `master_lab.py` | Offline render library: options → `masters/<name>/` with pinned recipes |
| `alignment_audit.py` | Vocal timing: lag/drift/comb analysis with honest uncertainty |
| `song_structure.py` | Phase 4: energy-tier sections + per-stem activity ranges |
| `nova.py` | "Nova" chat assistant (Anthropic API; history sanitized to role/content) |
| `scoring.py` | Honest 4-category master scorecard |
| `clap_listener.py` | CLAP perceptual scoring (lazy torch import) |
| `templates/index.html` | The whole UI (~4k lines, inline JS) |
| `test_phase1..4.py`, `test_master_lab.py` | The proof suites (see §6) |

### Per-session data layout (`outputs/<session_id>/`)

- `session.json` — canonical session state (atomic writes: tmp + fsync +
  rename, JSON round-trip checked; corrupt file **raises**, never silently
  rebuilds). Chat history is excluded by design.
- `chat.json` — Nova conversation (survives reloads; assistant entries carry a
  clean `display` text for the pane).
- `events.log` — **append-only journal**: one JSON line per state-changing
  action (upload, tag, trim, mute, solo, params, process, master, undo,
  failures). This is the project's black box; read it first when anything is
  mysterious. Undo replays journaled `prev` values.
- `master_recipe.json` — full receipt of the last UI master render: params with
  the pinned measured lead gain, per-stem meta (type, trim as rendered),
  mute/solo, role trims, sha256 of the output, code version. Same params →
  bit-identical render (proven).
- `master.wav`, `stem_<idx>_processed.wav` — current render artifacts
  (overwritten by Master/Process clicks — milestones protect approved bytes).
- `masters/<option>/` — Master Lab renders, each with its own `recipe.json`.
  Milestones live here too (see §5).
- `versions/` — `VersionManager` snapshots saved on every process/master run.
- Uploads live in `uploads/<session_id>/`.

### Session-state rules (hard-won)

- Disk is the only truth; every mutating route saves atomically AND journals.
- A human-confirmed stem tag (`type_confirmed`) can **never** be overwritten
  by re-analysis; the analyzer's opinion is recorded as `suggested_stem_type`.
- Never write a session's files from a second process while the live server
  holds it in memory (last-writer-wins clobbering). Act through the live
  server's HTTP routes instead — identical code path to the UI buttons.

---

## 4. The current song: "Oaxaca Querida" (Cariñito cover)

- Session id: `577ac4c9-c411-44e3-bd7d-6d7d8c332c21`
- 15 stems: 1 full-length instrumental bounce (4:05), 13 vocal layers
  (0:31–3:42), 1 generated harmony. All tags human-confirmed (2026-06-10).
- **Stem length facts:** all stems are bar-0-anchored exports truncated after
  their part's last note. Differing lengths ≠ misalignment; sample-0 summing
  is correct (the approved master proves it). The 0:31 stem sings only in
  verse 1 — that's the song, not a bug.
- The song is a cover of Lila Downs' "Cariñito". A studio reference mp3
  exists for Phase 6 reference-matching — currently misplaced at
  `__pycache__/Lila Downs - Cariñito copy.mp3`; move it to `references/`.
- Alignment audit verdict (2026-06-10): ALIGNED, zero flags; most pairs sing
  different parts (honestly reported as not timing-measurable).

---

## 5. Approved-sound protection: milestones

Ear-approved masters are preserved bit-exact and never overwritten:

| Milestone | sha256 (first 16) | Meaning |
|---|---|---|
| `versions/v_20260608_131747_.../master.wav` | `79fe12d59e0db15c` | The original Jun 8 approved master. Fully recovered: it is byte-identical to a default render of the pre-correction session state. |
| `masters/01_baseline/` | `a2c52930bb958132` | Default render after Martin's tag corrections. **Never ear-approved**; superseded. |
| `masters/02_cartest/` | `6235aa5deaed8317` | **Car-test approved** (2026-06-10, "it sounds good"). Recipe + MILESTONE.json alongside. |

**Policy:** when Martin's ears approve a new master, bless its exact bytes as
the next `masters/NN_<name>/` milestone (copy `master.wav` +
`master_recipe.json`, add a MILESTONE.json note). While Martin explores
balance, current-state renders legitimately drift from milestones — tests
treat that as information, not failure (see §6). Hard guarantees are
determinism (same state → same bytes) and recipe replay.

---

## 6. Tests — what green actually proves

Run everything (from the project root; takes ~10 minutes, mostly renders):

```bash
./venv/bin/python test_phase1.py      # state safety: atomic saves, corrupt-load raises,
                                      # sticky tags, journal, bit-replayable recipes
./venv/bin/python test_phase2.py      # upload validation, params/chat survive reload,
                                      # multi-step undo, mute/solo in the sum + recipe
./venv/bin/python test_phase3.py      # confirm-all (undoable), alignment honesty
                                      # (180ms double caught; "different part" never faked),
                                      # filename classifier, numpy sanitizer
./venv/bin/python test_phase4.py      # sections near true boundaries, activity ranges,
                                      # in-window 60ms double caught, group trims in recipe,
                                      # zero-trim no-op + double-render determinism
./venv/bin/python test_master_lab.py  # lab isolation (never touches shipped files),
                                      # determinism, recipe re-render bit-exact, knob efficacy
```

All five suites pass at `4cd5734`. Conventions: suites stub
`nova.update_voice_profile_post_session` and `clap_listener.score_stem`
(side effects: real API calls / model loads), fake the Anthropic SDK at the
client boundary where chat is tested, build synthetic stems in throwaway
sessions, and **guard the real session with sha256 before/after**.
Every claim of "fixed" requires a printed test. Keep it that way.

---

## 7. The UI, as a musician sees it

- **▶ Play Project** — DAW-style transport: all stems decoded to RAM
  (first press shows "Loading N/15", ~0.8 GB for this session, freed on stem
  changes), then sample-accurate playback. M / S / faders are audible live.
- **Per-stem rows** — type dropdown (green ✓ = human-confirmed), M (mute),
  S (solo; solo wins over mutes), fader (±12 dB trim into the master sum),
  RAW/PROCESSED preview buttons, timing/length warning chips.
- **Vocal group faders** — Lead / Harmonies / Backgrounds / Adlibs (±6 dB),
  on top of stem faders; live + next master; the audibility rule is identical
  in playback and render (solo wins → mutes → trims stack).
- **✓ Confirm all tags** — locks every current tag as ground truth (undoable).
- **⏱ Alignment** — timing audit vs the lead PLUS pairwise where vocals
  actually overlap (takes a minute or two); results chip onto the cards.
- **↩ Undo** — walks the journal backwards (tags, trims, mutes, solos, params,
  confirmations), as many steps as the journal holds.
- **Master / Download / Preview Mix / versions panel** — as before; every
  master leaves `master_recipe.json` and a version snapshot.
- Mute/solo/trims/params/chat/tags all survive reloads.

What you hear from Play Project is a *rough monitor sum* (printed levels +
trims) — it does not include role gains, low-end development, or the limiter.
It exists to audition balance moves; Master renders the real thing.

---

## 8. Phase roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Stabilize state + provenance (atomic saves, journal, sticky tags, recipes) | DONE `703f946` |
| 2 | Persistence/undo/faders/mute-solo, upload validation, chat survival | DONE `00e2930` (+`747cd41` layout, `8127c81`→`ea910ee` transport) |
| 3 | Classification + alignment routed, confirm-all, classifier fix | DONE `ff59b3a` (+`971a014` sanitizer) |
| 4 | Sections, paired alignment, vocal group trims, milestone policy | DONE `4cd5734` |
| 5 | Bus + mastering audit: per-song low-end target, platform loudness variants (`/api/master_for_platform` exists but is unreachable — route it) | QUEUED — needs Martin's go |
| 6 | Reference analysis + matching against the studio Cariñito (move the mp3 to `references/` first) | QUEUED |
| 7 | Nova as advisor (propose → human disposes; QC gates on automation) | QUEUED |
| 8 | UI/export/QC polish (MP3/16-bit exports, platform targets, section strip UI) | QUEUED |

Open questions Martin never answered from the audit (re-ask when relevant):
default export target (hot −9.5..−11 LUFS vs −14 streaming variant), which
platforms matter, MP3/16-bit needs, keep-or-remove the RVC voice-clone suite.

Known watch item: one unexplained client-side red "failed" toast on a
Confirm-all click whose server action succeeded (2026-06-10). Once is a
glitch; twice is a pattern — investigate if it recurs.

---

## 9. Working agreements (how to work with Martin)

- **His ears are ground truth.** Scores and claims stay brutally honest.
  Separate technical compliance from musical quality.
- **One change at a time** when tuning vocals; A/B against the last
  ear-approved milestone; never over-process. Defaults that he approved must
  render bit-identically until HE changes something (tests enforce this).
- **He is an audio peer and a software layman.** Spell out every click and
  keyboard shortcut, every time. No DevTools talk — use the version badge.
  Every code-change report ends with "**restart needed: yes/no**".
- **Autonomy grant (his words):** "be as autonomous as possible… I don't want
  to lift a finger unless absolutely necessary." In practice: restarts via
  `open "Restart MartinMix.command"`, button actions via HTTP to the live
  server, verification via journal/files. Reserved for Martin: account
  sign-ins, anything needing his ears, final approval of sound.
- **Git:** no global identity on this Mac — commit with
  `git -c user.name="Martin Lopez" -c user.email="martin.lopez@hoag.org" commit …`.
  Commit at green steps; messages tell the story (read `git log` for the
  project's full narrative).
- **Secrets:** the Anthropic key lives in `.config/anthropic.json` (gitignored)
  and `~/.config/martinmix/anthropic.json`. Never commit, print, or relocate it.
- **Never delete/overwrite milestone audio.** Renders go to `masters/` or new
  files; the Versions panel and recipes make everything recoverable.

## 10. Quick triage guide

| Symptom | First move |
|---|---|
| Buttons "fail" / features missing | Read the bottom-right badge: server hash old → double-click restart; ui tag old → Cmd+Shift+R |
| "What just happened to my session?" | `tail outputs/<sid>/events.log` — the journal records everything with prev values |
| Master sounds wrong | Read `outputs/<sid>/master_recipe.json` — exact params/trims/mutes of that render; compare to a milestone recipe |
| Stems silent in Play Project | They ended (tail-truncated exports) or M/S state — both visible on the cards |
| Page hangs loading | Close the tab fully (releases pinned connections), open a new one |
| Anything claims "fixed" | Demand the test that proves it |
