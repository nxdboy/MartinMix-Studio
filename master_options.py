#!/usr/bin/env python3
"""
MASTER OPTIONS — the recipe list the Master Lab renders.

Edit OPTIONS below, then:
  venv/bin/python master_lab.py render   577ac4c9-c411-44e3-bd7d-6d7d8c332c21            # all
  venv/bin/python master_lab.py render   577ac4c9-c411-44e3-bd7d-6d7d8c332c21 02_more-space   # one
  venv/bin/python master_lab.py list     577ac4c9-c411-44e3-bd7d-6d7d8c332c21
  venv/bin/python master_lab.py recreate 577ac4c9-c411-44e3-bd7d-6d7d8c332c21 02_more-space   # from recipe.json

Each dict is ONE master. Only "name" is required. Anything you omit REUSES the
already-approved bake for that stem, so by default an option keeps everything you
approved and only moves what you name. Renders land in
  outputs/<sid>/masters/<name>/master.wav  (+ recipe.json, + stems/ if re-baked)
and NEVER touch the shipped master.wav or stem_*_processed.wav.

THE KNOBS YOU ASKED FOR (verified real on the lead chain; defaults in []):
  SPACE / REVERB   reverb_wet[0]  reverb_room_size[0.15]  reverb_pre_delay_s[0.012]
                   reverb_width[0.6]  reverb_smooth  reverb_mono[False]
  BRIGHT / AIR     eq_air_db[3.5]  eq_presence_db[2.0]  eq_presence_freq_hz[3000]
                   eq_clarity_db[1.0]  eq_mud_db[-2.0]  eq_boxiness_db[-1.5]
  DE-ESS / PUNCH   deess_threshold_db[-14] (lower = more)   compress_threshold_db[-16]
                   _two_stage_compress: True   (harder, 2-stage vocal compression)
  WIDTH / DOUBLING allow_lead_widen: True  + stereo_width / ms_width / haas_delay_ms /
                   haas_pitch_cents.  WARNING: widening the LEAD is the "fan" artifact
                   zone — OFF unless you set allow_lead_widen. Backgrounds widen freely
                   via bg_params (no flag needed).
  COLOR (opt-in)   saturation_drive[0]  vocal_magic[0]  pitch_correction[0]   (heavy)
  LEVEL / CLEANUP  target_lufs   highpass_hz[100]  gate_threshold_db[-45]

WHERE EACH BLOCK APPLIES:
  vocal_params -> every LEAD stem (idx 1-7 here)
  bg_params    -> harmony / adlib / background stems (idx 8-12, 14 here)
  per_stem     -> ONE stem by index, overrides the above (keep the approved chorus
                  stack untouched while you move the verses, etc.)
  trims        -> per-stem level nudge (dB) in the bus, on top of role gain
  master       -> bus params (e.g. {"target_lufs": -14} for a streaming-safe master)
  reference    -> a file in references/ to tone-match toward (external target track)
"""

SID = "577ac4c9-c411-44e3-bd7d-6d7d8c332c21"

OPTIONS = [
    # 01 — the approved master, reproduced. No vocal_params/bg_params/per_stem means
    # every stem REUSES its existing approved bake, so this == the master.wav you shipped.
    {
        "name":        "01_baseline",
        "description": "The approved Option-A master, reproduced from the current bakes.",
    },

    # 02 — lush + upfront: a touch of plate reverb and a little air on every lead.
    {
        "name":        "02_more-space",
        "description": "Lush, upfront leads — light plate reverb + a little air.",
        "vocal_params": {
            "reverb_wet":         0.14,
            "reverb_room_size":   0.28,
            "reverb_pre_delay_s": 0.018,
            "reverb_width":       0.7,
            "eq_air_db":          4.5,
        },
    },

    # 03 — bright + dry: more presence/air, tighter de-ess, zero reverb. Modern/intimate.
    {
        "name":        "03_bright-dry",
        "description": "Bright, intimate, dry — more presence/air, tighter de-ess, no reverb.",
        "vocal_params": {
            "reverb_wet":          0.0,
            "eq_air_db":           5.5,
            "eq_presence_db":      3.0,
            "eq_presence_freq_hz": 3000,
            "deess_threshold_db":  -18,
        },
    },

    # ── COMMENTED templates — copy one, rename, uncomment, then `render` ──────────
    #
    # External tone-match toward a pro track you dropped in references/:
    # {
    #     "name":        "04_match-carinito",
    #     "description": "Tone-matched toward the studio Cariñito reference.",
    #     "reference":   "reference_carinito.wav",
    # },
    #
    # Move ONLY the verses; keep the approved chorus stack exactly as-is:
    # {
    #     "name":        "05_verses-forward",
    #     "description": "Brighter, +1 dB verses; approved chorus untouched.",
    #     "per_stem":    {"2": {"eq_presence_db": 3.5, "eq_air_db": 5.0}},  # idx2 = Lead_Verses
    #     "trims":       {"2": 1.0},
    # },
    #
    # Wider, lusher BACKGROUNDS (backgrounds widen without the lead-widen warning):
    # {
    #     "name":        "06_wide-bgs",
    #     "description": "Wider, more enveloping background vocals.",
    #     "bg_params":   {"stereo_width": 0.4, "reverb_wet": 0.18},
    # },
    #
    # Unlock LEAD doubling/width (the 'fan' zone — opt in deliberately, audition hard):
    # {
    #     "name":        "07_doubled-lead",
    #     "description": "Lead with ADT doubling/width unlocked (fan-zone — audition carefully).",
    #     "vocal_params": {"allow_lead_widen": True, "stereo_width": 0.22, "haas_delay_ms": 12},
    # },
    #
    # Streaming-safe loudness (current shipped master is hot at ~-9.7 LUFS):
    # {
    #     "name":        "08_streaming-14",
    #     "description": "Same balance, mastered to -14 LUFS for streaming.",
    #     "master":      {"target_lufs": -14},
    # },
]
