#!/usr/bin/env python3
"""
MASTER LAB — a reproducible "master options" library for a song.

WHAT IT IS
  A behind-the-scenes way to render the SAME song several different ways (different
  vocal treatments / effects / reference tone-matches), keep each as a labeled,
  self-documenting master you can A/B, and recreate or tweak any of them later.

  It reuses the REAL, tested engine — process_stem() for the per-stem vocal chain and
  master_mix() for the bus — so a lab render is the same code path the app ships. It
  writes ONLY into outputs/<sid>/masters/<option>/ and NEVER touches the shipped
  master.wav or the outputs/<sid>/stem_*_processed.wav files.

LIBRARY LAYOUT (per song)
  outputs/<sid>/masters/
    01_baseline/        master.wav  recipe.json   [stems/ if any stem was re-processed]
    02_more-space/      master.wav  recipe.json
    _index.json         ← every option + its description and headline knobs

  references/            ← project-root folder: drop external target tracks here
                           (a pro song you want to sound like). A recipe names one
                           in its "reference" field to tone-match toward it.

RECIPE (one option) — every field optional except name:
  {
    "name":        "02_more-space",
    "description": "Lush, upfront lead — plate reverb + a touch of air.",
    "reference":   "reference_carinito.wav",  # file in references/ (or abs path); None = no match
    "lead_role_gain_db": None,    # None = MEASURE the delivered balance (nudge 0); or pin a dB
    "lead_nudge_db":     0.0,     # push the lead +/- dB off the measured balance
    "vocal_params": { ... },      # applied to every LEAD ('lead_vocal') stem
    "bg_params":    { ... },      # applied to harmony/adlib/background stems
    "per_stem":     { "4": {...} },# override ONE stem by index (e.g. the chorus octave)
    "trims":        { "3": -2.0 },# per-stem level trim (dB) in the bus, on top of role gain
    "master":       { "target_lufs": -14 }  # bus params
  }
  Any stem NOT targeted by vocal_params/bg_params/per_stem REUSES its existing
  processed file unchanged — so by default an option keeps everything you already
  approved and only moves what the recipe touches.

THE VOCAL KNOBS (real params on the lead chain; defaults in []):
  SPACE     reverb_wet[0]  reverb_room_size[0.15]  reverb_pre_delay_s[0.012]
            reverb_width[0.6]  reverb_mono[false=stereo tail; true=centered]
  WIDTH     stereo_width[0]  ms_width[1.0]  haas_delay_ms[10]  haas_pitch_cents[5]
            allow_lead_widen[false]  ← WARNING: widening the LEAD is the "fan"
            artifact zone the engine guards against. Off by default. Backgrounds
            (bg_params) widen freely without this flag.
  TONE/AIR  eq_air_db[3.5]  eq_presence_db[2.0]  eq_presence_freq_hz[3000]
            eq_clarity_db[1.0]  eq_mud_db[-2.0]  eq_boxiness_db[-1.5]
  DE-ESS    deess_threshold_db[-14]  (lower = more de-essing)
  PUNCH     compress_threshold_db[-16]  two_stage_compress[false]
  COLOR     saturation_drive[0]  vocal_magic[0]  pitch_correction[0]  (heavy; opt-in)
  LEVEL     target_lufs[-16 lead / -22 bg]
  CLEANUP   highpass_hz[100]  gate_threshold_db[-45]

USAGE
  venv/bin/python master_lab.py list   <sid>
  venv/bin/python master_lab.py render <sid> [option_name]        # all, or one
  venv/bin/python master_lab.py recreate <sid> <option_name>      # re-render from saved recipe.json
  (options are defined in master_options.py; edit that list and re-run)
"""
import json, os, sys, time
import numpy as np
import audio_engine as ae

OUTPUTS = "outputs"
REFS_DIR = "references"

LEAD_TYPES = {"lead_vocal"}                       # the main lead vocals
BG_TYPES   = {"harmony_vocal", "adlib_vocal", "background_vocal"}


# ── helpers ──────────────────────────────────────────────────────────────────
def _session(sid):
    with open(f"{OUTPUTS}/{sid}/session.json") as fh:
        return json.load(fh)


def _resolve_reference(ref):
    """ref: None, a name in references/, or an absolute/relative path. -> path|None."""
    if not ref:
        return None
    for cand in (os.path.join(REFS_DIR, ref), ref):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"reference '{ref}' not found (looked in {REFS_DIR}/ and as a path)")


def _params_for_stem(idx, stype, option):
    """Resolve the process params for one stem (or None to reuse its existing bake)."""
    per_stem = {int(k): v for k, v in (option.get("per_stem") or {}).items()}
    if idx in per_stem:
        params = dict(per_stem[idx] or {})
    elif stype in LEAD_TYPES and option.get("vocal_params"):
        params = dict(option["vocal_params"])
    elif stype in BG_TYPES and option.get("bg_params"):
        params = dict(option["bg_params"])
    else:
        return None
    # Lead width is guarded: only unlock it when the recipe explicitly asks.
    if params.pop("allow_lead_widen", False) and stype in (LEAD_TYPES | {"vocal_auto"}):
        params["_allow_widen"] = True
    return params


# ── core render ──────────────────────────────────────────────────────────────
def render_option(sid, option, quiet=False):
    """Render ONE option into outputs/<sid>/masters/<name>/. Returns (master_path, recipe)."""
    sess  = _session(sid)
    stems = sess["stems"]
    name  = option["name"]
    odir  = f"{OUTPUTS}/{sid}/masters/{name}"
    sdir  = f"{odir}/stems"
    os.makedirs(odir, exist_ok=True)

    trims = {int(k): float(v) for k, v in (option.get("trims") or {}).items()}
    paths, metas, reprocessed = [], [], []
    for st in stems:
        idx, stype = st["index"], st.get("stem_type", "instrument")
        params = _params_for_stem(idx, stype, option)
        if params is not None:
            os.makedirs(sdir, exist_ok=True)
            out = f"{sdir}/stem_{idx}.wav"
            if not ae.process_stem(st["upload_path"], out, stype, params=params, sections=None):
                raise RuntimeError(f"process_stem failed for idx{idx} ({stype})")
            paths.append(out); reprocessed.append(idx)
        else:
            paths.append(st.get("processed_path") or st["upload_path"])
        metas.append({
            "stem_type":         stype,
            "original_filename": st.get("original_filename", ""),
            "gain_trim_db":      float(trims.get(idx, 0.0)),
        })

    # Lead role gain: MEASURE the delivered balance unless the recipe pins it.
    g = option.get("lead_role_gain_db")
    if g is None:
        g, _ = ae.compute_lead_role_gain_db(stems, nudge_db=float(option.get("lead_nudge_db", 0.0)))
        if g is None:
            g = 8.0
    master_params = dict(option.get("master") or {})
    master_params["lead_role_gain_db"] = float(g)

    ref = _resolve_reference(option.get("reference"))
    master_path = f"{odir}/master.wav"
    ae.master_mix(paths, master_path, params=master_params, reference_path=ref, stems_meta=metas)

    recipe = {
        "name":              name,
        "description":       option.get("description", ""),
        "session_id":        sid,
        "rendered_at":       time.strftime("%Y-%m-%d %H:%M:%S"),
        "reference":         option.get("reference"),
        "reference_resolved": ref,
        "lead_role_gain_db": float(g),
        "lead_nudge_db":     float(option.get("lead_nudge_db", 0.0)),
        "vocal_params":      option.get("vocal_params", {}),
        "bg_params":         option.get("bg_params", {}),
        "per_stem":          option.get("per_stem", {}),
        "trims":             option.get("trims", {}),
        "master":            option.get("master", {}),
        "reprocessed_stems": reprocessed,
    }
    with open(f"{odir}/recipe.json", "w") as fh:
        json.dump(recipe, fh, indent=2)
    if not quiet:
        rp = f"re-baked {reprocessed}" if reprocessed else "leads/instruments reused (no re-bake)"
        print(f"  [{name}] g={g:+.2f} dB  ref={option.get('reference') or '-'}  {rp}")
    _update_index(sid)
    return master_path, recipe


def render_from_recipe(sid, recipe_path, out_name=None):
    """Recreate a master from a saved recipe.json (exact reproduction)."""
    with open(recipe_path) as fh:
        r = json.load(fh)
    option = {
        "name":              out_name or r["name"],
        "description":       r.get("description", ""),
        "reference":         r.get("reference"),
        "lead_role_gain_db": r.get("lead_role_gain_db"),   # PINNED -> deterministic
        "lead_nudge_db":     r.get("lead_nudge_db", 0.0),
        "vocal_params":      r.get("vocal_params", {}),
        "bg_params":         r.get("bg_params", {}),
        "per_stem":          r.get("per_stem", {}),
        "trims":             r.get("trims", {}),
        "master":            r.get("master", {}),
    }
    return render_option(sid, option, quiet=True)


# ── index / listing ──────────────────────────────────────────────────────────
def _headline(recipe):
    """One-line knob summary for the index."""
    bits = []
    if recipe.get("reference"):
        bits.append(f"ref={recipe['reference']}")
    vp = recipe.get("vocal_params") or {}
    for k in ("reverb_wet", "eq_air_db", "eq_presence_db", "deess_threshold_db",
              "stereo_width", "compress_threshold_db", "saturation_drive"):
        if k in vp:
            bits.append(f"{k}={vp[k]}")
    if recipe.get("trims"):
        bits.append(f"trims={recipe['trims']}")
    return ", ".join(bits) or "baseline (no vocal changes)"


def _update_index(sid):
    mdir = f"{OUTPUTS}/{sid}/masters"
    if not os.path.isdir(mdir):
        return
    items = []
    for name in sorted(os.listdir(mdir)):
        rp = f"{mdir}/{name}/recipe.json"
        if os.path.exists(rp):
            with open(rp) as fh:
                r = json.load(fh)
            items.append({
                "name": name,
                "description": r.get("description", ""),
                "reference": r.get("reference"),
                "headline": _headline(r),
                "master": f"{mdir}/{name}/master.wav",
            })
    with open(f"{mdir}/_index.json", "w") as fh:
        json.dump({"session_id": sid, "count": len(items), "options": items}, fh, indent=2)


def list_options(sid):
    idx = f"{OUTPUTS}/{sid}/masters/_index.json"
    if not os.path.exists(idx):
        print("(no masters rendered yet)")
        return
    data = json.load(open(idx))
    print(f"MASTERS LIBRARY — {data['count']} option(s) for {sid}")
    for o in data["options"]:
        print(f"  • {o['name']:18}  {o['description']}")
        print(f"    {' '*18}  [{o['headline']}]")


# ── CLI ──────────────────────────────────────────────────────────────────────
def _load_recipes():
    import master_options as mo
    return mo.SID, mo.OPTIONS


def main(argv):
    if not argv:
        print(__doc__); return
    cmd = argv[0]
    if cmd == "list":
        list_options(argv[1]); return
    if cmd == "render":
        sid_default, options = _load_recipes()
        sid = argv[1] if len(argv) > 1 and not argv[1].startswith("0") else sid_default
        only = None
        for a in argv[1:]:
            if a != sid:
                only = a
        print(f"Rendering masters for {sid}" + (f"  (only {only})" if only else "  (all options)"))
        for opt in options:
            if only and opt["name"] != only:
                continue
            render_option(sid, opt)
        list_options(sid); return
    if cmd == "recreate":
        sid, name = argv[1], argv[2]
        rp = f"{OUTPUTS}/{sid}/masters/{name}/recipe.json"
        render_from_recipe(sid, rp)
        print(f"recreated {name} from {rp}"); return
    print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
