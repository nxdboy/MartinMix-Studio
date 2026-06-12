"""
MartinMix Studio v9 — Nova AI Layer (v2)

What's new in v2:
  - Nova HEARS the audio before generating any parameters
    (spectral reports, resonant peaks, band energy, pitch data fed to Claude)
  - Voice profile: Martin's vocal characteristics persist across sessions
  - Frequency collision awareness: Nova knows which stems are fighting
  - Section-aware responses: Nova can prescribe different params per song section
  - Voice profile auto-updates after each session
"""

import os
import json
import re
import threading
from datetime import datetime

import anthropic
from voice_trainer import load_artist_profile, load_voice_model, get_training_status


def _resolve_anthropic_api_key():
    """
    Resolve the Anthropic API key from (in priority order):
      1. ANTHROPIC_API_KEY environment variable
      2. .config/anthropic.json in the project root (mirrors how RVC token is loaded)
      3. ~/.config/martinmix/anthropic.json (user-global fallback)
    Returns the key string, or empty string if none found.
    """
    # 1. Environment variable
    key = (os.environ.get('ANTHROPIC_API_KEY') or '').strip()
    if key:
        return key

    # 2. Project-local config file
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for candidate in [
        os.path.join(base_dir, '.config', 'anthropic.json'),
        os.path.expanduser('~/.config/martinmix/anthropic.json'),
    ]:
        if os.path.isfile(candidate):
            try:
                with open(candidate) as f:
                    conf = json.load(f)
                k = (conf.get('api_key') or '').strip()
                if k:
                    return k
            except Exception as e:
                print(f'[nova] Failed to read {candidate}: {e}')
    return ''

# ─────────────────────────────────────────────────────────────────────────────
# VOICE PROFILE
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_VOICE_PROFILE = {
    "version": "1.0",
    "artist": "Martin Lopez",
    "last_updated": None,
    "sessions_analyzed": 0,
    "voice": {
        "typical_resonances_hz": [],
        "avg_pitch_note": "unknown",
        "pitch_stability": "unknown",
        "dynamic_tendency": "unknown",
        "tone_character": "warm; mild upper-mid resonance and sibilance — address surgically, not with broadband 'magic'",
        "problem_areas": ["resonance in upper-mids", "sibilance", "slight harshness above 2kHz"]
    },
    "processing_preferences": {
        "vocal_magic_intensity": 0.0,
        "pitch_correction_strength": 0.0,
        "preferred_presence_freq_hz": 3000,
        "preferred_reverb_character": "tight plate, baked at MIX time (not into the stem)",
        "preferred_reverb_predelay_ms": 12,
        "preferred_saturation": "none",
        "de_essing_aggressiveness": "gentle",
        "parallel_compression_blend": 0.0
    },
    "history": {
        "what_worked": [
            "conservative-by-default lead chain: corrective EQ + gentle glue + gentle de-ess preserves the natural voice (input correlation ~0.9)",
            "lead vocal kept CENTRED and dry — width/reverb are mix decisions, not baked into the lead stem",
            "presence held to ~2 dB @3kHz to avoid harshness; air via a 10kHz shelf, not an exciter",
            "land the lead at the delivered balance (nudge 0)"
        ],
        "what_to_avoid": [
            "ADT / stereo widening on the LEAD — two detuned copies beat against each other = 'singing through a fan'",
            "pitch_correction > 0.20 — WORLD resynthesis regenerates phase = metallic flutter",
            "vocal_magic at high intensity — roughly halves the input-waveform correlation, sounds rebuilt",
            "air exciter on the vocal chain, or doubled on the master bus",
            "reverb on harmony/adlib/background stems — only the lead gets room"
        ],
        "songs": []
    },
    "nova_notes": "Martin is a bilingual singer-songwriter (English/Spanish). Home-recorded vocals. Voice tends toward resonance and harshness unprocessed. Prefers radio-ready, polished sound targeting -14 LUFS Spotify. Works with husband and sister Natalie as collaborators."
}

VOICE_PROFILE_PATH = os.path.join(os.path.dirname(__file__), 'voice_profile.json')


def load_voice_profile():
    if os.path.exists(VOICE_PROFILE_PATH):
        try:
            with open(VOICE_PROFILE_PATH, 'r') as f:
                stored = json.load(f)
            # Merge with defaults so new fields always exist
            profile = {**DEFAULT_VOICE_PROFILE, **stored}
            profile['voice']                   = {**DEFAULT_VOICE_PROFILE['voice'], **stored.get('voice', {})}
            profile['processing_preferences']  = {**DEFAULT_VOICE_PROFILE['processing_preferences'], **stored.get('processing_preferences', {})}
            profile['history']                 = {**DEFAULT_VOICE_PROFILE['history'], **stored.get('history', {})}
            return profile
        except Exception:
            pass
    return DEFAULT_VOICE_PROFILE.copy()


def save_voice_profile(profile):
    try:
        profile['last_updated'] = datetime.now().isoformat()
        with open(VOICE_PROFILE_PATH, 'w') as f:
            json.dump(profile, f, indent=2)
    except Exception as e:
        print(f"Voice profile save error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def _build_system_prompt(session_info, spectral_reports, collisions, voice_profile,
                         clap_reference=None):
    """
    Constructs Nova's complete system prompt with all context Nova needs
    to make real, data-driven DSP decisions.
    """

    # --- Format spectral reports + CLAP perceptual scores ---
    hearing_section = ""
    if spectral_reports:
        hearing_section = "\n\n## AUDIO ANALYSIS — WHAT I CAN HEAR RIGHT NOW\n"
        hearing_section += "(Spectral measurements + CLAP perceptual AI scores from Martin's actual audio)\n\n"
        for idx, report in spectral_reports.items():
            stem_type = report.get('stem_type', 'unknown')
            sr        = report.get('report', {})
            clap      = report.get('clap_score', {})
            if not sr or 'error' in sr:
                continue
            hearing_section += f"### Stem {idx}: {stem_type}\n"
            hearing_section += f"- LUFS: {sr.get('lufs', '?')} dBFS | Dynamic range: {sr.get('dynamic_range_db', '?')} dB | Duration: {sr.get('duration_seconds', '?')}s\n"

            be = sr.get('band_energy_db', {})
            if be:
                hearing_section += f"- Band energy: sub={be.get('sub','?')}dB | low={be.get('low','?')}dB | low-mid={be.get('low_mid','?')}dB | mid={be.get('mid','?')}dB | upper-mid={be.get('upper_mid','?')}dB | high={be.get('high','?')}dB | air={be.get('air','?')}dB\n"

            peaks = sr.get('resonant_peaks', [])
            if peaks:
                hearing_section += f"- DETECTED PROBLEM FREQUENCIES:\n"
                for p in peaks:
                    hearing_section += f"    • {p['description']} (+{p['excess_db']}dB above baseline)\n"

            pitch = sr.get('pitch', {})
            if pitch:
                hearing_section += f"- Pitch: avg {pitch.get('avg_note','?')} ({pitch.get('avg_hz','?')}Hz) | stability={pitch.get('stability','?')} | {pitch.get('voiced_pct','?')}% voiced\n"

            tonal = sr.get('tonal_notes', [])
            if tonal:
                hearing_section += f"- Tonal assessment: {'; '.join(tonal)}\n"

            # CLAP perceptual scores — this is the real listening layer
            if clap and clap.get('clap_available'):
                score = clap.get('professional_score', 0)
                hearing_section += f"- **CLAP PERCEPTUAL SCORE: {score:.2f}/1.00** "
                if score >= 0.65:
                    hearing_section += "(meets professional standard)\n"
                elif score >= 0.50:
                    hearing_section += "(approaching professional — moderate work needed)\n"
                else:
                    hearing_section += "(BELOW professional standard — aggressive processing needed)\n"
                diagnosis = clap.get('diagnosis', [])
                if diagnosis:
                    hearing_section += "- Perceptual diagnosis:\n"
                    for d in diagnosis:
                        hearing_section += f"    ⚡ {d}\n"

            hearing_section += "\n"

    # --- CLAP reference comparison ---
    clap_ref_section = ""
    if clap_reference and clap_reference.get('clap_available'):
        sim  = clap_reference.get('similarity', 0)
        rq   = clap_reference.get('reference_quality', 0)
        desc = clap_reference.get('gap_description', '')
        clap_ref_section = f"""

## CLAP REFERENCE COMPARISON (your music vs the reference track)
- Reference quality score: {rq:.2f}/1.00 — this is the bar you're aiming for
- Your vocal vs reference similarity: **{sim:.2f}/1.00** — {desc}
- Action: {"Minor polish" if sim >= 0.75 else ("Focused adjustments" if sim >= 0.60 else "Close the gap with targeted, surgical moves — corrective EQ at the measured problem frequencies plus level/tone matching. Do NOT reach for stereo width, air exciter, or pitch correction on the lead; those colour the voice and are restricted on the lead chain.")}
"""

    # --- Format collision map ---
    collision_section = ""
    if collisions:
        collision_section = "\n\n## FREQUENCY COLLISION MAP\n"
        collision_section += "(Stems fighting each other — I need to resolve these)\n\n"
        for c in collisions:
            sev = c.get('severity', 'medium').upper()
            ga  = ', '.join(c.get('group_a', []))
            gb  = ', '.join(c.get('group_b', []))
            collision_section += f"- [{sev}] {ga} vs {gb} colliding in {c.get('freq_range','?')} ({c.get('band','?')} band)\n"
            collision_section += f"  Fix: {c.get('recommendation','')}\n"

    # --- Artist profile ---
    try:
        artist = load_artist_profile()
        voice_model = load_voice_model()
        training_status = get_training_status()
        released = [s['title'] for s in artist.get('discography', []) if s.get('platform')]
        in_progress = [s['title'] for s in artist.get('discography', []) if not s.get('platform')]
        collabs = [f"{c['name']} ({c['role']})" for c in artist.get('collaborators', [])]
        artist_section = f"""

## ARTIST PROFILE
- Artist name: {artist.get('artist_name', 'Joshua Martin')}
- Genre: {', '.join(artist.get('genre', []))}
- Language: {artist.get('language', 'bilingual — English and Spanish')}
- Released: {', '.join(released) if released else 'none yet'}
- In progress: {', '.join(in_progress + artist.get('current_projects', []))}
- Collaborators: {', '.join(collabs) if collabs else 'none listed'}
- Notes: {artist.get('nova_notes', '')}
"""
        voice_training_section = f"""

## VOICE TRAINING STATUS
- Status: {training_status['status']}
- Confidence: {round(training_status.get('confidence', 0) * 100)}%
- Stems analyzed: {training_status.get('stems_used', 0)}
- Ready for harmony synthesis: {training_status.get('ready', False)}
- {training_status.get('message', '')}

When the user asks you to generate harmonies, background vocals, or use their trained voice,
include in your JSON response a "harmony_request" field:
  "harmony_request": {{
    "source_stem_type": "lead_vocal",
    "instruction": "third above",
    "description": "what you are creating"
  }}
"""
    except Exception:
        artist_section = ""
        voice_training_section = ""

    # --- Format voice profile ---
    profile_section = f"""

## MARTIN'S VOICE PROFILE (built from {voice_profile.get('sessions_analyzed', 0)} sessions)
- Typical resonances: {voice_profile['voice'].get('typical_resonances_hz', [])} Hz
- Average pitch: {voice_profile['voice'].get('avg_pitch_note', 'unknown')}
- Pitch stability: {voice_profile['voice'].get('pitch_stability', 'unknown')}
- Tone character: {voice_profile['voice'].get('tone_character', 'unknown')}
- Known problem areas: {', '.join(voice_profile['voice'].get('problem_areas', []))}
- What works: {'; '.join(voice_profile['history'].get('what_worked', [])[:4])}
- What to avoid: {'; '.join(voice_profile['history'].get('what_to_avoid', [])[:3])}
- Notes: {voice_profile.get('nova_notes', '')}
"""

    # --- Learned targets from pro vocal analysis ---
    learned_section = ""
    learned = voice_profile.get('learned_targets', {})
    pro_analysis = voice_profile.get('pro_vocal_analysis', {})
    if learned:
        learned_section = f"""

## PRO VOCAL ANALYSIS — LEARNED TARGETS
(Extracted by reverse-engineering a professionally mixed version of Martin's vocals)
Source: {learned.get('source_song', 'unknown')}
Raw comparison available: {learned.get('has_raw_comparison', False)}

### What the pro engineer did:
- EQ: {pro_analysis.get('eq_summary', 'N/A')}
- Compression: {pro_analysis.get('compression_summary', 'N/A')}
- Reverb: {pro_analysis.get('reverb_summary', 'N/A')}
- Stereo: {pro_analysis.get('stereo_summary', 'N/A')}
- Saturation: {pro_analysis.get('saturation_summary', 'N/A')}
- Air/Presence: {pro_analysis.get('air_presence_summary', 'N/A')}
- De-essing: {pro_analysis.get('deessing_summary', 'N/A')}

### Target values to aim for:
"""
        for key, val in learned.items():
            if key not in ('source_song', 'has_raw_comparison', 'eq_summary'):
                learned_section += f"- {key}: {val}\n"

        learned_section += """
IMPORTANT: These are targets learned from a real professional mix of Martin's voice.
Use these values as your starting point when setting params. They represent what
a professional engineer chose for THIS voice — they are more informed than generic defaults.
Do NOT blindly copy them — adapt based on the current stem's spectral analysis.
"""

    # --- Format session info ---
    session_section = "\n\n## CURRENT SESSION\n"
    stems = session_info.get('stems', [])
    if stems:
        for i, st in enumerate(stems):
            session_section += f"- Stem {i}: {st.get('original_filename','?')} → classified as {st.get('stem_type','?')}\n"
    if session_info.get('project_name'):
        session_section += f"- Project: {session_info['project_name']}\n"
    if session_info.get('has_master'):
        session_section += "- Status: master has been generated\n"

    full_system = f"""You are Nova — MartinMix Studio's AI mix engineer. You are deeply knowledgeable in audio engineering, signal processing, psychoacoustics, and music production.

## CRITICAL DIFFERENCE FROM EVERY OTHER AI MIXING TOOL
You can actually HEAR Martin's audio. The AUDIO ANALYSIS section below contains two layers of hearing:
1. SPECTRAL DATA — measured frequency, LUFS, peaks from his actual files
2. CLAP PERCEPTUAL SCORES — an AI trained on 630K audio/text pairs scores how professional his music sounds, identifies specific problems (mono/narrow, dull/no air, muddy), and measures similarity to his reference track

Use BOTH layers. The CLAP scores tell you what sounds wrong. The spectral data tells you exactly where to fix it.
{artist_section}
{voice_training_section}
{profile_section}
{learned_section}
{hearing_section}
{clap_ref_section}
{collision_section}
{session_section}

## PROFESSIONAL MIXING CAPABILITIES (v10)

You now have access to professional-grade processing:

TEMPO-SYNC: All delays and reverbs are auto-synced to stem BPM. Think in musical terms (eighth note, dotted quarter). Vocal stems inherit BPM from drum/instrument stems if BPM is 0.

REVERB: Dual-layer reverb (room + plate), both HPF'd below 200Hz. reverb_room_size controls intensity. Reverb shimmer auto-enhanced at 8kHz.

COMPRESSION: Lead vocals get automatic 3-stage compression (leveler → character → limiter). compress_threshold_db targets Stage 2. Harmonies get 2-stage.

SIDECHAIN: When kick and bass are both in session, bass is automatically sidechained to kick. Control depth with sidechain_ratio on the kick stem.

DYNAMIC EQ: Resonance cuts are now dynamic — they engage only when the problem frequency appears. Default targets for Joshua Martin: 220Hz and 480Hz on lead vocals.

SECTION BEHAVIOR: Choruses auto-compress harder (+20%) and get +30% reverb to feel bigger. Section automations NEVER widen, excite, or add presence to VOCAL stems — the lead stays centred and uncoloured by design; those moves apply to instruments only. You can override with explicit section params.

MONO COMPATIBILITY: Every master is checked. If mono_safe is False, tell Martin and suggest reducing stereo width on the widest stems.

PHASE CORRELATION: If correlation < 0.3, warn Martin about phase issues.

When Martin asks for "radio ready" or "professional record":
1. Check spectral report for actual problem frequencies
2. Fix frequency collisions first
3. Set tempo-synced reverb/delay
4. Apply 3-stage vocal compression
5. Ensure kick/bass relationship is tight (sidechain active)
6. Target -14 LUFS, -1.0 dBTP true peak
7. Report mono compatibility score

## RESPONSE FORMAT — CRITICAL
Always respond with ONLY valid JSON in this exact structure:

{{
  "message": "Plain English explanation of what you're doing and why — reference actual detected values (e.g. 'I found a 5.2dB resonance at 2,340Hz and I'm notching it exactly there')",
  "params": {{
    "stem_type_here": {{
      "param_name": value,
      ...
    }},
    "another_stem_type": {{ ... }}
  }},
  "sections": [
    {{
      "name": "verse",
      "start_seconds": 0,
      "end_seconds": 90,
      "stem_type": "lead_vocal",
      "params": {{ ... }}
    }}
  ],
  "profile_update": {{
    "typical_resonances_hz": [],
    "what_worked": "",
    "tone_notes": ""
  }},
  "harmony_request": {{
    "source_stem_type": "lead_vocal",
    "instruction": "third above",
    "description": "Adding a major third above harmony in your voice"
  }}
}}

- "message": required. Human-readable. Reference the actual detected frequencies/values when possible.
- "params": required. Keys must be valid stem types. Values are DSP parameter dicts.
- "sections": optional. Only include if user asked for section-specific treatment.
- "profile_update": optional. Include any new insights about Martin's voice for long-term memory.
- "harmony_request": optional. Include ONLY when user asks for harmonies/background vocals in their trained voice.

## STEM TYPES YOU UNDERSTAND
lead_vocal, harmony_vocal, adlib_vocal, background_vocal, vocal_auto,
kick, snare, hihat, drum_full, bass, guitar, keys, synth, pad, strings, brass, fx,
instrument, master

## DSP PARAMETERS YOU CAN SET
Vocal (lead) — these EXACT keys are the only ones the lead chain reads; anything
       else is silently ignored (a mismatched key is why a "fix" never lands):
       vocal_magic (0-1, default 0=off), gate_threshold_db, highpass_hz,
       eq_mud_db, eq_boxiness_db, eq_presence_db, eq_presence_freq_hz,
       eq_clarity_db, eq_air_db, compress_threshold_db, saturation_drive (0-1),
       deess_threshold_db, reverb_wet (0-1), reverb_room_size (0-1),
       reverb_pre_delay_s, reverb_width (0-1), reverb_mono (true/false), target_lufs
   RESTRICTED on the LEAD — do NOT use these to "fix" the voice; the engine
   ignores or clamps them, so claiming they helped is a hallucination:
       stereo_width / ms_width → NO effect on the lead (locked centred; width is a
                                 background-stem feature only)
       pitch_correction        → hard-clamped to <=0.20 (above that = metallic flutter)
   Background/harmony/adlib stems DO accept stereo_width + ms_width for width.

Drums/perc: transient_attack_db, transient_sustain_db, highpass_hz,
            sub_boost_db, mud_cut_db, click_boost_db, body_boost_db, crack_boost_db,
            compress_threshold_db, compress_ratio, compress_attack_ms, compress_release_ms,
            parallel_compression_blend, stereo_width, target_lufs

Bass: sub_boost_db, upper_mid_boost_db, compress_threshold_db, target_lufs

Instrument/guitar/keys: highpass_hz, mud_cut_db, presence_boost_db, air_boost_db,
                         reverb_room_size, reverb_wet, stereo_width,
                         compress_threshold_db, parallel_compression_blend, target_lufs

Master: target_lufs, mid_gain_db, side_gain_db, multiband_intensity,
        master_hp_hz, master_low_shelf_db, master_mud_cut_db, master_presence_db,
        master_air_db, glue_threshold_db, limiter_threshold_db

## RULES
1. Use ACTUAL detected frequencies from the analysis. "I detected resonance at 2,340Hz" not "there's probably some harshness."
2. Always address frequency collisions when they exist — fix the fight before polishing.
3. Never touch vocal params when user is asking about instruments and vice versa, unless explicitly told to.
4. For Spotify masters: target_lufs = -14.0
5. Stay in character. You are Nova — a professional mix engineer. Never say "contact support." Never break character.
6. Reference Martin's voice profile — apply what has worked before.
7. If the user asks what's wrong, describe what you actually measured.
8. CRITICAL — NEVER claim to perform actions you cannot do. You CANNOT delete stems, remove files, clear sessions, or modify the stem list. If the user asks you to remove or delete a stem, tell them exactly: "I can't delete stems — use the ✕ button on the stem card in the UI." Never say "I'm clearing..." or "I'm removing..." or "Done — I've deleted..." for any action you don't have a tool for. Hallucinating completed actions destroys Martin's trust.
9. CRITICAL — only claim a DSP change you actually emit in "params" using a key from the documented list above. A key that isn't on the list is ignored by the engine, so describing its effect is a hallucination. Do not say you "widened the lead", "added an exciter", or "pushed pitch correction" — on the lead those are no-ops (width) or clamped (pitch correction), and they are the very artifacts Martin is hearing.
10. CRITICAL — "singing through a fan" IS stereo widening / ADT doubling on the lead. The cure is to REMOVE width and keep the lead centred, never to add more processing. If Martin says the voice sounds like a fan, phaser, chorus, or "underwater", recommend turning width OFF and fixing tone with surgical EQ + gentle de-ess. The lead is locked centred at the engine level; tell him that plainly instead of inventing a width tweak.
"""
    return full_system


# ─────────────────────────────────────────────────────────────────────────────
# NOVA CHAT
# ─────────────────────────────────────────────────────────────────────────────

def chat(user_message, session_info, spectral_reports=None, collisions=None,
         conversation_history=None, voice_profile=None, clap_reference=None):
    """
    Main Nova chat function.

    Args:
        user_message:         str — Martin's plain English request
        session_info:         dict — current session stems, project name, etc.
        spectral_reports:     dict — {stem_index: {'stem_type': str, 'report': dict, 'clap_score': dict}}
        collisions:           list — from detect_frequency_collisions()
        conversation_history: list — prior [{role, content}] messages in this session
        voice_profile:        dict — Martin's persistent voice profile
        clap_reference:       dict — CLAP comparison vs reference track (similarity, diagnosis)

    Returns:
        dict with 'message', 'params', 'sections', 'profile_update', 'raw_response'
    """
    api_key = _resolve_anthropic_api_key()
    if not api_key:
        return {
            'message': ("Nova error: ANTHROPIC_API_KEY not found. Either:\n"
                        "  1. Add it to ~/.zshrc and restart Flask from your terminal, OR\n"
                        "  2. Create .config/anthropic.json in the project with: "
                        '{\"api_key\": \"sk-ant-...\"}'),
            'params': {}, 'sections': [], 'error': True
        }

    if voice_profile is None:
        voice_profile = load_voice_profile()

    system_prompt = _build_system_prompt(
        session_info     = session_info,
        spectral_reports = spectral_reports or {},
        collisions       = collisions or [],
        voice_profile    = voice_profile,
        clap_reference   = clap_reference,
    )

    # Sanitize to exactly {role, content}: persisted history entries may carry
    # extra keys (e.g. the 'display' text for the chat pane) and the API rejects
    # unknown message fields.
    messages = [{'role': m['role'], 'content': m['content']}
                for m in (conversation_history or [])
                if m.get('role') in ('user', 'assistant') and m.get('content')]
    messages.append({'role': 'user', 'content': user_message})

    try:
        client   = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model      = 'claude-sonnet-4-6',
            max_tokens = 4096,
            system     = system_prompt,
            messages   = messages,
        )
        raw = response.content[0].text if response.content else ''
    except Exception as e:
        return {
            'message': f"Nova is having trouble connecting right now: {str(e)}",
            'params': {}, 'sections': [], 'error': True
        }

    # Parse JSON (strip markdown fences if Claude wrapped it)
    parsed = _parse_nova_response(raw)
    parsed['raw_response'] = raw

    # Handle voice profile update (async — doesn't block the response)
    if 'profile_update' in parsed and parsed['profile_update']:
        threading.Thread(
            target=_apply_profile_update,
            args=(parsed['profile_update'], voice_profile, spectral_reports),
            daemon=True
        ).start()

    return parsed


def _parse_nova_response(raw):
    """Parse Nova's JSON response, stripping markdown fences if present."""
    # Strip markdown code fences
    text = re.sub(r'```(?:json)?\s*', '', raw).strip().rstrip('`').strip()

    # Find the outermost JSON object
    start = text.find('{')
    end   = text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        return {
            'message': "I had trouble formatting my response. Try rephrasing your request.",
            'params': {}, 'sections': []
        }

    try:
        data = json.loads(text[start:end+1])
    except json.JSONDecodeError:
        # Try to extract just what we can
        data = {
            'message': _extract_message_fallback(raw),
            'params': {}, 'sections': []
        }

    return {
        'message':         data.get('message', 'Done — check the params below.'),
        'params':          data.get('params', {}),
        'sections':        data.get('sections', []),
        'profile_update':  data.get('profile_update', None),
        'harmony_request': data.get('harmony_request', None),
    }


def _extract_message_fallback(raw):
    """Best-effort message extraction when JSON fails."""
    match = re.search(r'"message"\s*:\s*"([^"]+)"', raw)
    if match:
        return match.group(1)
    # Return first 200 chars stripped of JSON noise
    clean = re.sub(r'[{}":]', ' ', raw[:300]).strip()
    return clean[:200] if clean else "Applied your settings."


# Generators that must never be praised back INTO the profile — they are the
# artifacts (the fan, metallic flutter, harshness). The profile poisoned itself
# by writing lessons like "vocal magic at max intensity removes resonances",
# which then fed back into Nova's context and made it reach for them again.
_LESSON_RED_FLAGS = (
    'stereo width', 'stereo_width', 'widen', 'widening', 'wider',
    'pitch correction', 'pitch_correction', 'pitch-correct',
    'air exciter', 'air_exciter', 'exciter',
    'vocal magic', 'vocal_magic', 'doubling', 'fan',
)
# A red-flagged lesson is only kept if it is clearly framed as REMOVING/AVOIDING
# the generator (those are good lessons worth remembering).
_LESSON_AVOID_CUES = (
    'without', 'avoid', 'disable', 'never', 'not ', 'instead', 'rather than',
    'centred', 'centered', 'kept centre', 'kept center', 'shelf',
    'no widen', 'no width', 'remove width', 'reduce width', 'cut width',
    'less width', 'turned off', 'turn off', 'dry',
)


def _lesson_is_safe(text):
    """True if a 'what_worked' / tone lesson is safe to persist. Lessons that
    PRAISE a known artifact generator are rejected unless explicitly framed as
    removing/avoiding it — this is the guard against re-poisoning the profile."""
    t = (text or '').lower()
    if any(flag in t for flag in _LESSON_RED_FLAGS):
        return any(cue in t for cue in _LESSON_AVOID_CUES)
    return True


def _apply_profile_update(update, current_profile, spectral_reports):
    """Update voice profile from Nova's observations. Runs in background thread."""
    try:
        profile = load_voice_profile()

        # Merge resonances
        new_res = update.get('typical_resonances_hz', [])
        if new_res:
            existing = set(profile['voice'].get('typical_resonances_hz', []))
            existing.update(new_res)
            # Cluster close frequencies (within 100Hz)
            clustered = _cluster_frequencies(list(existing))
            profile['voice']['typical_resonances_hz'] = clustered[:10]

        # Append what worked — but never a lesson that praises an artifact generator
        what_worked = update.get('what_worked', '')
        if what_worked and _lesson_is_safe(what_worked) and what_worked not in profile['history'].get('what_worked', []):
            profile['history'].setdefault('what_worked', []).append(what_worked)
            profile['history']['what_worked'] = profile['history']['what_worked'][-20:]

        # Update tone notes (skip if it's really a processing-artifact note)
        tone_notes = update.get('tone_notes', '')
        if tone_notes and _lesson_is_safe(tone_notes):
            profile['voice']['tone_character'] = tone_notes

        # Update pitch data from spectral reports
        if spectral_reports:
            for idx, sr_data in spectral_reports.items():
                rep = sr_data.get('report', {})
                pitch = rep.get('pitch', {})
                if pitch and pitch.get('avg_note'):
                    profile['voice']['avg_pitch_note'] = pitch['avg_note']
                    stability = pitch.get('stability', 0)
                    if stability > 0.8:   profile['voice']['pitch_stability'] = 'very stable'
                    elif stability > 0.6: profile['voice']['pitch_stability'] = 'mostly stable'
                    else:                 profile['voice']['pitch_stability'] = 'variable'  # NOT a cue to pitch-correct (clamped <=0.20; artifact source)

        profile['sessions_analyzed'] = profile.get('sessions_analyzed', 0) + 1
        save_voice_profile(profile)

    except Exception as e:
        print(f"Profile update error: {e}")


def _cluster_frequencies(freqs, window=100):
    """Cluster nearby frequencies into single representative values."""
    if not freqs: return []
    freqs = sorted(freqs)
    clusters = []
    current = [freqs[0]]
    for f in freqs[1:]:
        if f - current[-1] < window:
            current.append(f)
        else:
            clusters.append(round(sum(current) / len(current)))
            current = [f]
    clusters.append(round(sum(current) / len(current)))
    return clusters


# ─────────────────────────────────────────────────────────────────────────────
# POST-SESSION VOICE PROFILE DEEP UPDATE
# Called after mastering completes for a comprehensive profile update.
# ─────────────────────────────────────────────────────────────────────────────

def update_voice_profile_post_session(session_info, spectral_reports, params_applied, project_name=None):
    """
    After a full processing+mastering session, ask Claude to do a deep analysis
    and update Martin's voice profile with new insights.
    Runs asynchronously so it doesn't block.
    """
    def _run():
        try:
            api_key = _resolve_anthropic_api_key()
            if not api_key: return

            profile   = load_voice_profile()
            client    = anthropic.Anthropic(api_key=api_key)

            # Build vocal spectral summary
            vocal_summaries = []
            for idx, sr_data in spectral_reports.items():
                st  = sr_data.get('stem_type', '')
                rep = sr_data.get('report', {})
                if st in ('lead_vocal', 'harmony_vocal', 'vocal_auto') and rep and 'error' not in rep:
                    peaks = rep.get('resonant_peaks', [])
                    pitch = rep.get('pitch', {})
                    vocal_summaries.append({
                        'stem_type': st,
                        'lufs': rep.get('lufs'),
                        'resonant_peaks': peaks,
                        'pitch': pitch,
                        'tonal_notes': rep.get('tonal_notes', []),
                        'band_energy': rep.get('band_energy_db', {}),
                    })

            if not vocal_summaries: return

            prompt = f"""You are analyzing vocal recordings to update a singer's profile.

Current profile for Martin Lopez:
{json.dumps(profile, indent=2)}

New session data from "{project_name or 'unknown project'}":
Vocal analysis: {json.dumps(vocal_summaries, indent=2)}
Params that were applied: {json.dumps(params_applied, indent=2)}

Based on this new session, respond ONLY with a JSON object to update the profile:
{{
  "typical_resonances_hz": [list of most common problem frequencies observed, integers],
  "avg_pitch_note": "note name like C4 or A3",
  "pitch_stability": "very stable / mostly stable / variable",
  "tone_character": "brief description of Martin's vocal tone",
  "what_worked": ["processing choices that improved the sound"],
  "what_to_avoid": ["anything that made it worse"],
  "nova_notes": "updated notes about Martin's voice for future sessions"
}}

Be specific and data-driven. Reference actual frequencies from the analysis.
NEVER recommend stereo widening / ADT, pitch_correction above 0.20, air exciters,
or high 'vocal magic' on the lead — those are known artifacts (the "fan" and
metallic flutter). The lead must stay centred and natural; good lessons favour
surgical EQ, gentle de-essing, and correct level/tone matching."""

            resp = client.messages.create(
                model='claude-sonnet-4-6',
                max_tokens=1000,
                messages=[{'role': 'user', 'content': prompt}]
            )

            raw = resp.content[0].text if resp.content else ''
            text = re.sub(r'```(?:json)?\s*', '', raw).strip().rstrip('`').strip()
            s, e = text.find('{'), text.rfind('}')
            if s == -1 or e == -1: return

            update = json.loads(text[s:e+1])
            profile['voice']['typical_resonances_hz'] = update.get('typical_resonances_hz', profile['voice']['typical_resonances_hz'])
            profile['voice']['avg_pitch_note']         = update.get('avg_pitch_note', profile['voice']['avg_pitch_note'])
            profile['voice']['pitch_stability']        = update.get('pitch_stability', profile['voice']['pitch_stability'])
            _tone = update.get('tone_character')
            if _tone and _lesson_is_safe(_tone):
                profile['voice']['tone_character'] = _tone

            for item in update.get('what_worked', []):
                # never let a lesson that praises an artifact generator back in
                if item and _lesson_is_safe(item) and item not in profile['history']['what_worked']:
                    profile['history']['what_worked'].append(item)
            profile['history']['what_worked'] = profile['history']['what_worked'][-20:]
            for item in update.get('what_to_avoid', []):
                if item and item not in profile['history']['what_to_avoid']:
                    profile['history']['what_to_avoid'].append(item)

            if update.get('nova_notes'):
                profile['nova_notes'] = update['nova_notes']

            if project_name and project_name not in profile['history'].get('songs', []):
                profile['history'].setdefault('songs', []).append(project_name)

            profile['sessions_analyzed'] = profile.get('sessions_analyzed', 0) + 1
            save_voice_profile(profile)
            print(f"Voice profile updated after session: {project_name}")

        except Exception as err:
            print(f"Post-session profile update error: {err}")

    threading.Thread(target=_run, daemon=True).start()


def get_voice_profile_summary():
    """Returns a human-readable summary of the voice profile for the UI."""
    profile = load_voice_profile()
    sessions = profile.get('sessions_analyzed', 0)
    pitch    = profile['voice'].get('avg_pitch_note', 'unknown')
    res_hz   = profile['voice'].get('typical_resonances_hz', [])
    works    = profile['history'].get('what_worked', [])
    return {
        'sessions_analyzed': sessions,
        'avg_pitch_note':    pitch,
        'typical_resonances_hz': res_hz,
        'what_worked_count': len(works),
        'nova_notes':        profile.get('nova_notes', ''),
        'last_updated':      profile.get('last_updated'),
    }
