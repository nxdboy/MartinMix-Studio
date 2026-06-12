"""
MartinMix Studio v9 — Flask Backend
All API routes: existing + new v9 endpoints.

New in v9:
  /api/analyze          → now runs get_spectral_report() per stem + collision detection
  /api/chat             → now passes spectral reports + collision map to Nova
  /api/process          → now saves a version after each run
  /api/master           → now triggers async voice profile update
  /api/versions/<sid>   → list A/B versions
  /api/restore_version  → restore a saved version
  /api/stream_version_master → stream a version's master
  /api/separate_stems   → Demucs stem separation
  /api/voice_profile    → GET / POST voice profile
  /api/voice_profile/reset → reset to defaults
"""

import os
import json
import math
import uuid
import time
import hashlib
import threading
import traceback
import subprocess
from datetime import datetime
from flask import (
    Flask, request, jsonify, send_file,
    send_from_directory, Response, stream_with_context
)

# ─────────────────────────────────────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR   = os.path.join(BASE_DIR, 'uploads')
OUTPUT_DIR   = os.path.join(BASE_DIR, 'outputs')
PROJECT_DIR  = os.path.join(BASE_DIR, 'projects')
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')

for d in [UPLOAD_DIR, OUTPUT_DIR, PROJECT_DIR]:
    os.makedirs(d, exist_ok=True)

app = Flask(__name__, template_folder=TEMPLATE_DIR)
app.secret_key = 'martinmix-v9-secret'
app.config['MAX_CONTENT_LENGTH'] = 4 * 1024 * 1024 * 1024  # 4GB — modern stem sessions can be huge

def _sanitize(obj):
    """Recursively make obj JSON-clean: numpy scalars/arrays become natives, and
    NaN / ±Infinity become None. The alignment report leaked np.float64 into a
    plain jsonify (500) AND into session.json as quoted strings ('-20.23') via
    _save_session's default=str — sanitize BEFORE storing or returning."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj

def safe_jsonify(data, **kwargs):
    return jsonify(_sanitize(data), **kwargs)

# In-memory session store: {session_id: session_dict}
# Each session_dict has: stems, project_name, spectral_reports, collision_map, version_history
SESSIONS = {}

def _journal(sid, action, **details):
    """Append one JSON line per state-changing action to outputs/<sid>/events.log.
    Best-effort: journaling must never break a route — but failures print loudly."""
    try:
        p = os.path.join(OUTPUT_DIR, sid)
        os.makedirs(p, exist_ok=True)
        evt = {'ts': datetime.now().astimezone().isoformat(timespec='seconds'),
               'action': action}
        evt.update(details)
        with open(os.path.join(p, 'events.log'), 'a') as fh:
            fh.write(json.dumps(evt, default=str) + '\n')
    except Exception as e:
        print(f"[journal] WRITE FAILED sid={sid} action={action}: {e}")


def _git_head():
    """Short commit hash of the repo. Captured ONCE at import as CODE_VERSION:
    calling it per-request reports the repo's CURRENT head, which lies whenever
    the running process predates a commit (a recipe claimed ff59b3a while the
    8:03 server was still executing pre-Phase-3 code)."""
    try:
        return subprocess.run(
            ['git', '-C', BASE_DIR, 'rev-parse', '--short', 'HEAD'],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
    except Exception:
        return None


CODE_VERSION = _git_head()   # the code this PROCESS is actually running


def _save_session(sid, s):
    # Atomic + validated + LOUD. This used to be `except: pass`, which is how the
    # Jun 8 shipped master's true state diverged from disk without anyone knowing.
    p = os.path.join(OUTPUT_DIR, sid)
    final = os.path.join(p, 'session.json')
    tmp = f'{final}.tmp.{os.getpid()}.{threading.get_ident()}'
    try:
        os.makedirs(p, exist_ok=True)
        payload = json.dumps(
            {k: v for k, v in s.items() if k != 'conversation_history'},
            default=str)
        json.loads(payload)          # round-trip check: never write unparseable state
        with open(tmp, 'w') as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)       # atomic: readers never see a half-written file
    except Exception as e:
        traceback.print_exc()
        print(f"[session] SAVE FAILED sid={sid}: {e}")
        _journal(sid, 'save_session_FAILED', error=str(e))
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _load_session(sid):
    # Missing file -> None (fresh session is legitimate). Corrupt file -> RAISE:
    # returning None here would create a fresh session that silently overwrites
    # the evidence on its next save.
    p = os.path.join(OUTPUT_DIR, sid, 'session.json')
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception as e:
        print(f"[session] LOAD FAILED sid={sid} ({p}): {e}")
        _journal(sid, 'load_session_FAILED', error=str(e))
        raise


def _save_chat(sid, history):
    """Persist conversation history separately from session.json (it is bulky and
    deliberately excluded from _save_session). Loud best-effort: chat keeps working
    if the disk write fails, but the failure is journaled."""
    try:
        p = os.path.join(OUTPUT_DIR, sid)
        os.makedirs(p, exist_ok=True)
        tmp = os.path.join(p, 'chat.json.tmp')
        with open(tmp, 'w') as fh:
            json.dump(history, fh, default=str)
        os.replace(tmp, os.path.join(p, 'chat.json'))
    except Exception as e:
        print(f"[chat] SAVE FAILED sid={sid}: {e}")
        _journal(sid, 'save_chat_FAILED', error=str(e))


def _load_chat(sid):
    """Chat history from disk; missing or corrupt -> [] (history is conversational
    context, not session state — losing it must never block a session load)."""
    p = os.path.join(OUTPUT_DIR, sid, 'chat.json')
    if not os.path.exists(p):
        return []
    try:
        return json.load(open(p))
    except Exception as e:
        print(f"[chat] LOAD FAILED sid={sid}: {e}")
        return []


from audio_engine import (
    analyze_stem, process_stem, master_mix,
    get_spectral_report, detect_frequency_collisions,
    VersionManager, check_demucs_available, separate_stems_demucs,
    STEM_TYPES, compute_lead_role_gain_db,
)
import numpy as np
import soundfile as sf
import pro_vocal_analyzer
import ace_step_client
import bpm_key_detector
import streaming_master
import reference_master
import cryo_chain
import ai_mastering
import ai_takes_manager
import rvc_integration
import voice_clone_trainer
import rvc_local
import voice_match
import alignment_audit          # Phase 3: vocal timing audit, finally routed (audit R8)
import song_structure           # Phase 4: sections + stem activity (analysis only)

# Singleton takes manager for AI-generated songs
_TAKES_MANAGER = ai_takes_manager.TakesManager(os.path.join(UPLOAD_DIR, '_ai_generated'))

try:
    import pyloudnorm as pyln
    _PYLN = True
except ImportError:
    _PYLN = False
import nova as Nova
import clap_listener
import scoring                # honest 4-category mix scorecard (replaces fake Radio-Ready number)
from voice_trainer import (
    load_artist_profile, save_artist_profile,
    train_voice_model, get_training_status,
    synthesize_harmony, generate_harmony_from_nova_instruction,
    load_voice_model,
)

VERSION_MGR = VersionManager(OUTPUT_DIR)

ALLOWED_AUDIO = {'wav', 'mp3', 'flac', 'aiff', 'aif', 'm4a', 'ogg'}


def allowed_audio(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_AUDIO


def _probe_audio(path):
    """Container facts (sr / channels / frames / bit subtype) without decoding.
    Returns (info_dict, None) or (None, reason). libsndfile can't open every
    allowed container (e.g. m4a), so a failed probe is a WARNING for the caller,
    not automatically a rejection — librosa still decodes those downstream."""
    try:
        info = sf.info(path)
        if info.frames <= 0:
            return None, 'file contains no audio frames'
        return {
            'sample_rate': int(info.samplerate),
            'channels':    int(info.channels),
            'frames':      int(info.frames),
            'duration_s':  round(info.frames / float(info.samplerate), 3),
            'subtype':     str(info.subtype),
        }, None
    except Exception as e:
        return None, f'unreadable by libsndfile ({e})'


def _flag_length_outliers(sess):
    """Stems in a stem-mix should all be the same printed length; a short one was
    almost certainly not exported from bar 0 (t=0). Marks length_warning on each
    stem vs the longest probed stem. Real content alignment lands in Phase 3."""
    durs = [s.get('duration_s') for s in sess['stems'] if s.get('duration_s')]
    if not durs:
        return
    dmax = max(durs)
    for s in sess['stems']:
        d = s.get('duration_s')
        if d:
            s['length_warning'] = bool((dmax - d) > 0.05)


def get_session(session_id):
    if session_id not in SESSIONS:
        saved=_load_session(session_id)
        if saved:
            saved['conversation_history'] = _load_chat(session_id)
            SESSIONS[session_id]=saved
        else:
            SESSIONS[session_id] = {
            'stems': [],                 # list of stem dicts
            'project_name': '',
            'spectral_reports': {},      # {str(stem_idx): {'stem_type', 'report'}}
            'collision_map': [],
            'conversation_history': [],
            'version_history': [],
            'has_master': False,
            'reference_path': None,
        }
    return SESSIONS[session_id]


# ─────────────────────────────────────────────────────────────────────────────
# STATIC / INDEX
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    # Force browser to never cache index.html so JS fixes propagate immediately
    response = send_from_directory(TEMPLATE_DIR, 'index.html')
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response


# ─────────────────────────────────────────────────────────────────────────────
# SESSION MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/new_session', methods=['POST'])
def new_session():
    sid = str(uuid.uuid4())
    get_session(sid)
    return jsonify({'session_id': sid})


@app.route('/api/session_restore/<session_id>', methods=['GET'])
def session_restore(session_id):
    """Fast restore — returns saved stem metadata without re-running analysis."""
    sess = get_session(session_id)
    return safe_jsonify({
        'stems':        sess.get('stems', []),
        'project_name': sess.get('project_name', ''),
        'collision_map': sess.get('collision_map', []),
        'has_master':   sess.get('has_master', False),
        # Phase 2: full working state survives a reload — params, mix controls,
        # and the conversation are no longer browser-tab-only (audit R2).
        'current_params':       sess.get('current_params', {}),
        'solo_indices':         sess.get('solo_indices', []),
        'sample_rate':          sess.get('sample_rate'),
        'conversation_history': sess.get('conversation_history', []),
        # Phase 4: vocal group trims + detected song sections
        'role_trims':           sess.get('role_trims', {}),
        'sections':             sess.get('sections', []),
        # which code the SERVER is running — page and server can skew because
        # templates reload per-request but routes only load at process start
        'server_version':       CODE_VERSION,
    })


@app.route('/api/session/<session_id>', methods=['GET'])
def get_session_info(session_id):
    sess = get_session(session_id)
    return jsonify({
        'session_id':    session_id,
        'project_name':  sess.get('project_name', ''),
        'stem_count':    len(sess.get('stems', [])),
        'has_master':    sess.get('has_master', False),
        'version_count': len(VERSION_MGR.list_versions(session_id)),
        'collision_count': len(sess.get('collision_map', [])),
    })


# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/upload', methods=['POST'])
def upload():
    session_id = request.form.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    files = request.files.getlist('stems')
    if not files:
        return jsonify({'error': 'No files uploaded'}), 400

    sess      = get_session(session_id)
    uploaded  = []
    skipped   = []
    sess_dir  = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(sess_dir, exist_ok=True)

    # Existing filenames in this session — de-dupe by name so accidental
    # re-drops don't pile duplicate stem entries onto the session.
    existing_names = {(s.get('original_filename') or '') for s in sess['stems']}

    for f in files:
        if not f.filename or not allowed_audio(f.filename):
            continue
        if f.filename in existing_names:
            skipped.append({'filename': f.filename, 'reason': 'duplicate'})
            continue
        safe_name = f.filename.replace(' ', '_')
        save_path = os.path.join(sess_dir, safe_name)
        f.save(save_path)

        # Phase 2 validation: probe container facts before accepting the stem.
        probe, perr = _probe_audio(save_path)
        file_warnings = []
        if probe is None:
            file_warnings.append(f'could not probe: {perr}')
        else:
            sess_sr = sess.get('sample_rate')
            if sess_sr is None:
                sess['sample_rate'] = probe['sample_rate']
            elif probe['sample_rate'] != sess_sr:
                # Hard reject: summing mixed sample rates shifts time/pitch.
                try:
                    os.remove(save_path)
                except OSError:
                    pass
                skipped.append({'filename': f.filename,
                                'reason': f"sample rate {probe['sample_rate']} Hz ≠ "
                                          f"session {sess_sr} Hz — re-export at {sess_sr} Hz"})
                continue

        stem_idx  = len(sess['stems'])
        stem_rec = {
            'index':             stem_idx,
            'original_filename': f.filename,
            'upload_path':       save_path,
            'stem_type':         None,
            'processed_path':    None,
            'analyzed':          False,
        }
        if probe:
            stem_rec.update({'sample_rate': probe['sample_rate'],
                             'subtype':     probe['subtype'],
                             'duration_s':  probe['duration_s'],
                             'channels':    probe['channels']})
        sess['stems'].append(stem_rec)
        uploaded.append({'index': stem_idx, 'filename': f.filename,
                         'probe': probe, 'warnings': file_warnings})
        existing_names.add(f.filename)

    _flag_length_outliers(sess)
    _save_session(session_id, sess)
    _journal(session_id, 'upload',
             uploaded=[u['filename'] for u in uploaded],
             skipped=[{'filename': k['filename'], 'reason': k.get('reason')} for k in skipped],
             sample_rate=sess.get('sample_rate'),
             length_warnings=[s['index'] for s in sess['stems'] if s.get('length_warning')],
             total_stems=len(sess['stems']))
    # Return the FULL stems list so the frontend can render every stem
    # immediately — without waiting for /api/analyze to finish.
    return jsonify({
        'uploaded':    uploaded,
        'skipped':     skipped,
        'total_stems': len(sess['stems']),
        'stems':       sess['stems'],
    })


# ─────────────────────────────────────────────────────────────────────────────
@app.route('/api/remove_stem', methods=['POST'])
def remove_stem():
    """Remove a single stem from the session by index."""
    data = request.get_json() or {}
    session_id = data.get('session_id')
    stem_index = data.get('stem_index')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400
    if stem_index is None:
        return jsonify({'error': 'stem_index required'}), 400
    sess = get_session(session_id)
    before = len(sess['stems'])
    sess['stems'] = [s for s in sess['stems'] if s.get('index') != stem_index]
    # Re-index so indices stay contiguous
    for i, s in enumerate(sess['stems']):
        s['index'] = i
    _save_session(session_id, sess)
    _journal(session_id, 'remove_stem', stem_index=stem_index,
             removed=before - len(sess['stems']))
    return safe_jsonify({'ok': True, 'removed': before - len(sess['stems']), 'stems': sess['stems']})


# ─────────────────────────────────────────────────────────────────────────────
# ANALYZE — runs classification + spectral report + collision detection
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data       = request.get_json()
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess = get_session(session_id)
    results = []
    stems_for_collision = []

    for stem in sess['stems']:
        idx  = stem['index']
        path = stem.get('upload_path', '')
        if not path or not os.path.exists(path):
            continue

        # Standard analysis (stem type, BPM, key, LUFS, duration)
        analysis = analyze_stem(path, stem['original_filename'])
        suggested_type = analysis['stem_type']
        if stem.get('type_confirmed') and stem.get('stem_type'):
            # R3 fix: a human-confirmed tag outranks re-analysis. Analyze may
            # SUGGEST a type but never overwrite a confirmed one (the Jun 8
            # master shipped under silently clobbered tags).
            effective_type = stem['stem_type']
        else:
            effective_type = suggested_type
            stem['stem_type'] = suggested_type
        stem.update({
            'suggested_stem_type': suggested_type,
            'bpm':       analysis['bpm'],
            'key':       analysis['key'],
            'lufs':      analysis['lufs'],
            'duration':  analysis['duration'],
            'analyzed':  True,
        })

        # v9: Spectral report (Nova's spectral hearing)
        report = get_spectral_report(path)

        # v11: CLAP perceptual score — Nova now hears what the music actually sounds like
        clap_score = clap_listener.score_stem(path, effective_type)

        sess['spectral_reports'][str(idx)] = {
            'stem_type':  effective_type,
            'report':     report,
            'clap_score': clap_score,
        }

        stems_for_collision.append({
            'type':            effective_type,
            'spectral_report': report,
        })

        results.append({
            'index':     idx,
            'filename':  stem['original_filename'],
            **analysis,
            'stem_type':           effective_type,
            'suggested_stem_type': suggested_type,
            'type_confirmed':      bool(stem.get('type_confirmed')),
            'spectral_report': report,
            'clap_score':      clap_score,
        })

    # v9: Frequency collision detection
    collisions = detect_frequency_collisions(stems_for_collision)
    sess['collision_map'] = collisions

    # v11: CLAP reference comparison — if user uploaded a reference, measure perceptual gap
    clap_reference = None
    ref_path = sess.get('reference_path', '')
    if ref_path and os.path.exists(ref_path):
        vocal_stems = [s for s in sess['stems']
                       if s.get('stem_type') in ('lead_vocal', 'vocal_auto')
                       and os.path.exists(s.get('upload_path', ''))]
        if vocal_stems:
            clap_reference = clap_listener.compare_to_reference(
                vocal_stems[0]['upload_path'], ref_path
            )
            sess['clap_reference'] = clap_reference

    _save_session(session_id, sess)  # persist analyzed stem metadata
    _journal(session_id, 'analyze',
             types={str(s['index']): s.get('stem_type') for s in sess['stems']},
             confirmed=[s['index'] for s in sess['stems'] if s.get('type_confirmed')])

    return jsonify({
        'stems':          results,
        'collisions':     collisions,
        'clap_reference': clap_reference,
    })


@app.route('/api/set_stem_type', methods=['POST'])
def set_stem_type():
    data       = request.get_json()
    session_id = data.get('session_id')
    idx        = data.get('stem_index')
    stem_type  = data.get('stem_type')
    if not all([session_id, idx is not None, stem_type]):
        return jsonify({'error': 'session_id, stem_index, stem_type required'}), 400
    if stem_type not in STEM_TYPES:
        return jsonify({'error': f'Unknown stem type: {stem_type}'}), 400

    sess = get_session(session_id)
    for stem in sess['stems']:
        if stem['index'] == int(idx):
            prev = {'stem_type':      stem.get('stem_type'),
                    'type_confirmed': bool(stem.get('type_confirmed'))}
            stem['stem_type'] = stem_type
            stem['type_confirmed'] = True   # sticky: /api/analyze may never overwrite this
            sess['spectral_reports'].get(str(idx), {})['stem_type'] = stem_type
            _save_session(session_id, sess)  # persist manual type correction
            _journal(session_id, 'set_stem_type', stem_index=int(idx),
                     stem_type=stem_type, prev=prev)
            return jsonify({'ok': True, 'stem_index': idx, 'stem_type': stem_type,
                            'type_confirmed': True})

    return jsonify({'error': 'stem not found'}), 404


@app.route('/api/set_stem_gain', methods=['POST'])
def set_stem_gain():
    """Per-stem level trim (dB) applied in the master sum, ON TOP of the role gain.
    Fine, reversible balance control the coarse role table can't express (e.g. lifting
    a chorus octave while backing off the deep lead). Decoupled from the lead-balance
    measurement, so trims never shift the measured lead_role_gain_db. trim 0 = no-op."""
    data       = request.get_json()
    session_id = data.get('session_id')
    idx        = data.get('stem_index')
    try:
        gain_db = float(data.get('gain_db'))
    except (TypeError, ValueError):
        return jsonify({'error': 'gain_db (number) required'}), 400
    if not all([session_id, idx is not None]):
        return jsonify({'error': 'session_id, stem_index, gain_db required'}), 400
    # Safety clamp — keep a single stem trim in a sane window.
    gain_db = max(-24.0, min(24.0, gain_db))

    sess = get_session(session_id)
    for stem in sess['stems']:
        if stem['index'] == int(idx):
            prev = float(stem.get('gain_trim_db', 0.0))
            stem['gain_trim_db'] = gain_db
            _save_session(session_id, sess)
            _journal(session_id, 'set_stem_gain', stem_index=int(idx),
                     gain_trim_db=gain_db, prev=prev)
            return jsonify({'ok': True, 'stem_index': idx, 'gain_trim_db': gain_db})

    return jsonify({'error': 'stem not found'}), 404


@app.route('/api/set_stem_mute', methods=['POST'])
def set_stem_mute():
    """Mute = the stem stays in the session but is excluded from the next master sum."""
    data       = request.get_json()
    session_id = data.get('session_id')
    idx        = data.get('stem_index')
    muted      = bool(data.get('muted'))
    if not session_id or idx is None:
        return jsonify({'error': 'session_id, stem_index, muted required'}), 400

    sess = get_session(session_id)
    for stem in sess['stems']:
        if stem['index'] == int(idx):
            prev = bool(stem.get('muted'))
            stem['muted'] = muted
            _save_session(session_id, sess)
            _journal(session_id, 'set_stem_mute', stem_index=int(idx),
                     muted=muted, prev=prev)
            return jsonify({'ok': True, 'stem_index': int(idx), 'muted': muted})

    return jsonify({'error': 'stem not found'}), 404


@app.route('/api/set_stem_solo', methods=['POST'])
def set_stem_solo():
    """Solo set for the next master render — [] clears. Session state (survives
    reload, undoable); muted flags are untouched underneath, solo simply wins."""
    data       = request.get_json()
    session_id = data.get('session_id')
    solo       = data.get('solo_indices')
    if not session_id or not isinstance(solo, list):
        return jsonify({'error': 'session_id and solo_indices (list) required'}), 400

    sess  = get_session(session_id)
    valid = {s['index'] for s in sess['stems']}
    try:
        solo = sorted({int(i) for i in solo if int(i) in valid})
    except (TypeError, ValueError):
        return jsonify({'error': 'solo_indices must be stem indices'}), 400
    prev = sess.get('solo_indices', [])
    sess['solo_indices'] = solo
    _save_session(session_id, sess)
    _journal(session_id, 'set_stem_solo', solo_indices=solo, prev=prev)
    return jsonify({'ok': True, 'solo_indices': solo})


@app.route('/api/set_params', methods=['POST'])
def set_params():
    """Persist the working param set (Nova-accepted or hand-edited) server-side.
    Before Phase 2 this lived ONLY in the browser tab (audit R2): a reload lost
    the exact params the next render would use."""
    data       = request.get_json()
    session_id = data.get('session_id')
    params     = data.get('params')
    if not session_id or not isinstance(params, dict):
        return jsonify({'error': 'session_id and params (object) required'}), 400

    sess = get_session(session_id)
    prev = sess.get('current_params', {})
    sess['current_params'] = params
    _save_session(session_id, sess)
    _journal(session_id, 'set_params', params=params, prev=prev)
    return jsonify({'ok': True, 'params': params})


@app.route('/api/undo', methods=['POST'])
def undo():
    """Undo the most recent undoable action by restoring the 'prev' value its
    journal line recorded (Phase 2). Walks events.log backwards; lines already
    reversed are skipped (every undo journals which line it undid), so repeated
    undo keeps stepping further back. Depth = the whole journal."""
    data       = request.get_json()
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    log_path = os.path.join(OUTPUT_DIR, session_id, 'events.log')
    if not os.path.exists(log_path):
        return jsonify({'error': 'nothing to undo'}), 404
    with open(log_path) as fh:
        events = [json.loads(line) for line in fh if line.strip()]
    undone = {e.get('undid_line') for e in events if e.get('action') == 'undo'}

    sess = get_session(session_id)
    for i in range(len(events) - 1, -1, -1):
        if i in undone:
            continue
        e = events[i]
        a = e.get('action')
        if a not in ('set_stem_type', 'set_stem_gain', 'set_stem_mute',
                     'set_stem_solo', 'set_params', 'confirm_all_tags',
                     'set_role_trim') or 'prev' not in e:
            continue

        if a == 'set_stem_solo':
            sess['solo_indices'] = e['prev']
            desc = f"solo → {e['prev'] if e['prev'] else 'none'}"
        elif a == 'set_params':
            sess['current_params'] = e['prev']
            desc = "params restored to previous set"
        elif a == 'confirm_all_tags':
            for s2 in sess['stems']:
                p2 = e['prev'].get(str(s2['index']))
                if p2 is not None:
                    s2['stem_type']      = p2['stem_type']
                    s2['type_confirmed'] = p2['type_confirmed']
            desc = "tag confirmations reverted"
        elif a == 'set_role_trim':
            sess['role_trims'] = e['prev']
            desc = f"vocal group trims restored ({e['prev'] or 'all 0'})"
        else:
            stem = next((s for s in sess['stems']
                         if s['index'] == int(e['stem_index'])), None)
            if stem is None:
                continue   # stem since removed — step past to older events
            if a == 'set_stem_type':
                stem['stem_type']      = e['prev']['stem_type']
                stem['type_confirmed'] = e['prev']['type_confirmed']
                rep = sess.get('spectral_reports', {}).get(str(stem['index']))
                if rep:
                    rep['stem_type'] = e['prev']['stem_type']
                desc = f"stem {stem['index']} type → {e['prev']['stem_type'] or 'unset'}"
            elif a == 'set_stem_gain':
                stem['gain_trim_db'] = e['prev']
                desc = f"stem {stem['index']} trim → {e['prev']:+.1f} dB"
            else:   # set_stem_mute
                stem['muted'] = e['prev']
                desc = f"stem {stem['index']} {'muted' if e['prev'] else 'unmuted'}"

        _save_session(session_id, sess)
        _journal(session_id, 'undo', undid_line=i, undid_action=a,
                 restored=e.get('prev'), description=desc)
        return jsonify({'ok': True, 'undid_action': a, 'description': desc,
                        'stems':          sess['stems'],
                        'solo_indices':   sess.get('solo_indices', []),
                        'current_params': sess.get('current_params', {}),
                        'role_trims':     sess.get('role_trims', {})})

    return jsonify({'error': 'nothing to undo'}), 404


VOCAL_ROLE_OF = {'lead_vocal': 'lead', 'vocal_auto': 'lead',
                 'harmony_vocal': 'harmony', 'background_vocal': 'background',
                 'adlib_vocal': 'adlib'}


@app.route('/api/set_role_trim', methods=['POST'])
def set_role_trim():
    """Phase 4: one fader per VOCAL GROUP (lead / harmony / background / adlib),
    applied in the master sum on top of each stem's own trim. Serves Martin's
    'harmonies vs background vs lead' balance exploration without touching any
    engine default — all roles at 0 dB renders bit-identically."""
    data       = request.get_json()
    session_id = data.get('session_id')
    role       = data.get('role')
    if not session_id or role not in ('lead', 'harmony', 'background', 'adlib'):
        return jsonify({'error': 'session_id and role (lead/harmony/background/adlib) required'}), 400
    try:
        trim_db = max(-12.0, min(12.0, float(data.get('trim_db'))))
    except (TypeError, ValueError):
        return jsonify({'error': 'trim_db (number) required'}), 400

    sess = get_session(session_id)
    trims = dict(sess.get('role_trims', {}))
    prev = dict(trims)
    trims[role] = trim_db
    sess['role_trims'] = trims
    _save_session(session_id, sess)
    _journal(session_id, 'set_role_trim', role=role, trim_db=trim_db, prev=prev)
    return jsonify({'ok': True, 'role_trims': trims})


@app.route('/api/analyze_structure', methods=['POST'])
def analyze_structure():
    """Phase 4 analysis (no render change): energy-tier sections from the
    longest instrumental-ish stem + active time ranges for every stem."""
    data       = request.get_json()
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400
    sess = get_session(session_id)
    if not sess['stems']:
        return jsonify({'error': 'no stems in session'}), 400

    candidates = [s for s in sess['stems']
                  if s.get('stem_type') not in VOCAL_ROLE_OF
                  and s.get('upload_path') and os.path.exists(s['upload_path'])]
    if not candidates:
        candidates = [s for s in sess['stems']
                      if s.get('upload_path') and os.path.exists(s['upload_path'])]
    if not candidates:
        return jsonify({'error': 'no readable stems'}), 400

    try:
        base = max(candidates,
                   key=lambda s: sf.info(s['upload_path']).frames / sf.info(s['upload_path']).samplerate)
        structure = song_structure.detect_sections(base['upload_path'])
        for s in sess['stems']:
            p = s.get('upload_path')
            if p and os.path.exists(p):
                s['active_ranges'] = song_structure.stem_activity(p)['ranges']
    except Exception as e:
        traceback.print_exc()
        _journal(session_id, 'analyze_structure_FAILED', error=str(e))
        return jsonify({'error': f'structure analysis failed: {e}'}), 500

    sess['sections'] = _sanitize(structure['sections'])
    sess['structure_base'] = base['original_filename']
    _save_session(session_id, sess)
    _journal(session_id, 'analyze_structure',
             base=base['original_filename'],
             sections=[s_['label'] for s_ in sess['sections']],
             n_sections=len(sess['sections']))
    return safe_jsonify({'sections': sess['sections'],
                         'base': base['original_filename'],
                         'stems': sess['stems']})


@app.route('/api/confirm_all_tags', methods=['POST'])
def confirm_all_tags():
    """Phase 3: lock in every current tag as human ground truth in one click.
    Martin verifies tags by EAR; only the ones he changes get type_confirmed via
    set_stem_type — agreeing with a suggestion left no trace before this."""
    data       = request.get_json()
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess = get_session(session_id)
    prev = {str(s['index']): {'stem_type':      s.get('stem_type'),
                              'type_confirmed': bool(s.get('type_confirmed'))}
            for s in sess['stems']}
    changed = []
    for s in sess['stems']:
        if s.get('stem_type') and not s.get('type_confirmed'):
            s['type_confirmed'] = True
            changed.append(s['index'])
    if not changed:
        return jsonify({'ok': True, 'confirmed': [],
                        'message': 'every tagged stem was already confirmed'})
    _save_session(session_id, sess)
    _journal(session_id, 'confirm_all_tags', confirmed=changed, prev=prev)
    return jsonify({'ok': True, 'confirmed': changed, 'stems': sess['stems']})


@app.route('/api/check_alignment', methods=['POST'])
def check_alignment():
    """Phase 3: routes the alignment audit (orphaned since it was built — audit
    R8). Compares every vocal layer to the lead on the RAW uploads: late/early
    doubles, drift (stretch), comb/phasey stacks, sample-rate mismatches.
    Layers singing a DIFFERENT part are reported as such — their timing is NOT
    measurable by correlation and the module refuses to guess."""
    data       = request.get_json()
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess = get_session(session_id)
    role_of = {'lead_vocal': 'lead', 'harmony_vocal': 'harmony',
               'background_vocal': 'background', 'adlib_vocal': 'adlib',
               'vocal_auto': 'vocal'}
    vocal_stems = []
    for st in sess['stems']:
        t = st.get('stem_type')
        p = st.get('upload_path')   # raw uploads: alignment is a property of the source
        if t in role_of and p and os.path.exists(p):
            vocal_stems.append({'name':   f"#{st['index']} {st.get('original_filename', '')}",
                                'role':   role_of[t],
                                'path':   p,
                                '_index': st['index']})
    if len(vocal_stems) < 2:
        return jsonify({'error': 'need at least two vocal stems to compare'}), 400

    try:
        report = alignment_audit.vocal_alignment_report(
            [{k: v for k, v in s.items() if k != '_index'} for s in vocal_stems])
    except Exception as e:
        traceback.print_exc()
        _journal(session_id, 'check_alignment_FAILED', error=str(e))
        return jsonify({'error': f'alignment audit failed: {e}'}), 500
    # numpy → native BEFORE storing or returning: real-session reports carry
    # np.float64/np.bool_ that 500 plain jsonify and pollute session.json
    report = _sanitize(report)

    # Attach each layer's result to its stem so the UI can chip the cards.
    by_name = {l.get('name'): l for l in report.get('layers', [])}
    for v in vocal_stems:
        stem = next(s for s in sess['stems'] if s['index'] == v['_index'])
        stem['alignment'] = by_name.get(v['name'])

    # Phase 4: section-aware pairing — compare vocals WHERE BOTH ARE ACTIVE.
    # The global pass is honest but blind for sectioned exports (a verse lead
    # and a chorus stack share no material); overlap windows fix that.
    pairs = []
    try:
        acts, path_of = {}, {}
        for v in vocal_stems:
            stem = next(s for s in sess['stems'] if s['index'] == v['_index'])
            if not stem.get('active_ranges'):
                stem['active_ranges'] = song_structure.stem_activity(v['path'])['ranges']
            acts[v['_index']] = stem['active_ranges']
            path_of[v['_index']] = v['path']
        idxs = sorted(acts.keys())
        cand = []
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                i, j = idxs[ii], idxs[jj]
                _, ov = song_structure.overlap_ranges(acts[i], acts[j])
                if ov >= 8.0:
                    cand.append((ov, i, j))
        cand.sort(reverse=True)
        per, chosen = {}, []
        for ov, i, j in cand:                      # cap: 4 partners per stem
            if per.get(i, 0) >= 4 or per.get(j, 0) >= 4:
                continue
            per[i] = per.get(i, 0) + 1
            per[j] = per.get(j, 0) + 1
            chosen.append((ov, i, j))

        cache = {}
        def _mono(idx):
            if idx not in cache:
                x, srr = sf.read(path_of[idx], always_2d=True)
                cache[idx] = (x.mean(axis=1), srr)
            return cache[idx]

        for ov, i, j in chosen:
            ranges, _ = song_structure.overlap_ranges(acts[i], acts[j])
            lo, hi = max(ranges, key=lambda r: r[1] - r[0])   # longest co-active window
            ai, sri = _mono(i)
            aj, srj = _mono(j)
            if sri != srj:
                continue
            s0, s1 = int(lo * sri), int(hi * sri)
            lag, corr = alignment_audit.estimate_lag(ai[s0:s1], aj[s0:s1], sri)
            lag_ms = lag * 1000.0 / sri
            reliable = abs(corr) >= alignment_audit._TIMING_CORR_MIN
            flag = None
            if reliable and abs(lag_ms) > 10.0:
                flag = (f"{'LATE' if lag > 0 else 'EARLY'} {abs(lag_ms):.1f}ms "
                        f"vs #{i} in {lo:.0f}–{hi:.0f}s")
            pairs.append({'a_index': i, 'b_index': j,
                          'window': [round(lo, 2), round(hi, 2)],
                          'overlap_s': ov, 'lag_ms': round(lag_ms, 2),
                          'correlation': round(float(corr), 3),
                          'reliable_timing': bool(reliable), 'flag': flag})
        cache.clear()
    except Exception as e:
        traceback.print_exc()
        pairs = [{'error': f'paired pass failed: {e}'}]

    pairs = _sanitize(pairs)
    flags_by_stem = {}
    for p_ in pairs:
        if p_.get('flag'):
            flags_by_stem.setdefault(p_['b_index'], []).append(p_['flag'])
    for stem in sess['stems']:
        stem['alignment_pair_flags'] = flags_by_stem.get(stem['index'], [])
    sess['alignment_pairs'] = pairs

    sess['alignment_report'] = report
    _save_session(session_id, sess)
    _journal(session_id, 'check_alignment',
             reference=report.get('reference'), verdict=report.get('verdict'),
             n_layers=report.get('n_layers'), n_with_issues=report.get('n_with_issues'),
             n_pairs=len([p_ for p_ in pairs if 'error' not in p_]),
             pair_flags=[p_['flag'] for p_ in pairs if p_.get('flag')],
             flags=[f for l in report.get('layers', []) for f in (l.get('flags') or [])])
    return jsonify({'report': report, 'pairs': pairs, 'stems': sess['stems']})


# ─────────────────────────────────────────────────────────────────────────────
# NOVA CHAT — passes spectral data + collision map to Claude
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/chat', methods=['POST'])
def chat():
    data       = request.get_json()
    session_id = data.get('session_id')
    message    = data.get('message', '').strip()
    if not session_id or not message:
        return jsonify({'error': 'session_id and message required'}), 400

    sess = get_session(session_id)

    # Build session info for Nova
    session_info = {
        'stems':        sess['stems'],
        'project_name': sess.get('project_name', ''),
        'has_master':   sess.get('has_master', False),
    }

    # Load voice profile
    voice_profile = Nova.load_voice_profile()

    # Call Nova with full hearing context including CLAP perceptual scores
    response = Nova.chat(
        user_message         = message,
        session_info         = session_info,
        spectral_reports     = sess.get('spectral_reports', {}),
        collisions           = sess.get('collision_map', []),
        conversation_history = sess.get('conversation_history', []),
        voice_profile        = voice_profile,
        clap_reference       = sess.get('clap_reference'),
    )

    # Append to conversation history. 'display' is what the chat pane shows on
    # restore (raw_response can contain Nova's machine-readable JSON block);
    # Nova.chat sanitizes entries down to role/content before the API call.
    sess.setdefault('conversation_history', []).append({'role': 'user', 'content': message})
    sess.setdefault('conversation_history', []).append({
        'role':    'assistant',
        'content': response.get('raw_response', response.get('message', '')),
        'display': response.get('message', ''),
    })

    # Keep history manageable (last 20 turns)
    if len(sess['conversation_history']) > 40:
        sess['conversation_history'] = sess['conversation_history'][-40:]
    _save_chat(session_id, sess['conversation_history'])   # Phase 2: survives reload

    # v10: Auto-generate harmony if Nova requested one
    harmony_req = response.get('harmony_request')
    if harmony_req and harmony_req.get('instruction'):
        target_type = harmony_req.get('source_stem_type', 'lead_vocal')
        target_stem = next(
            (s for s in sess['stems'] if s.get('stem_type') == target_type and not s.get('ai_generated')),
            None
        )
        if target_stem:
            source = target_stem.get('processed_path') or target_stem.get('upload_path')
            if source and os.path.exists(source):
                out_dir = os.path.join(OUTPUT_DIR, session_id)
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f"nova_harmony_{target_stem['index']}.wav")
                try:
                    path, desc = generate_harmony_from_nova_instruction(
                        source_stem_path=source,
                        output_path=out_path,
                        instruction=harmony_req['instruction'],
                    )
                    new_idx = len(sess['stems'])
                    sess['stems'].append({
                        'index':             new_idx,
                        'original_filename': f"Nova Harmony — {desc}",
                        'upload_path':       out_path,
                        'processed_path':    out_path,
                        'stem_type':         'harmony_vocal',
                        'analyzed':          False,
                        'ai_generated':      True,
                    })
                    response['harmony_created'] = {'stem_index': new_idx, 'description': desc}
                except Exception as e:
                    print(f"Harmony generation error: {e}")

    return jsonify({
        'message':          response.get('message', ''),
        'params':           response.get('params', {}),
        'sections':         response.get('sections', []),
        'error':            response.get('error', False),
        'harmony_created':  response.get('harmony_created'),
    })


# ─────────────────────────────────────────────────────────────────────────────
# PROCESS — applies DSP params to stems + saves a version
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/process', methods=['POST'])
def process():
    data       = request.get_json()
    session_id = data.get('session_id')
    params_map = data.get('params', {})     # {stem_type: {param: value}}
    sections   = data.get('sections', [])   # section-specific params from Nova
    version_label = data.get('version_label', '')

    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess     = get_session(session_id)
    out_dir  = os.path.join(OUTPUT_DIR, session_id)
    os.makedirs(out_dir, exist_ok=True)

    results = []
    processed_paths = []

    for stem in sess['stems']:
        idx       = stem['index']
        stem_type = stem.get('stem_type', 'instrument')
        src       = stem.get('upload_path')
        if not src or not os.path.exists(src):
            results.append({'index': idx, 'success': False, 'error': 'source not found'})
            continue

        out_path = os.path.join(out_dir, f'stem_{idx}_processed.wav')

        # Find sections that apply to this stem type
        stem_sections = [s for s in sections if s.get('stem_type') == stem_type] or None

        success = process_stem(
            audio_path  = src,
            output_path = out_path,
            stem_type   = stem_type,
            params      = params_map.get(stem_type, {}),
            sections    = stem_sections,
        )

        stem['processed_path'] = out_path if success else None
        processed_paths.append(out_path if success else None)
        results.append({'index': idx, 'success': success, 'stem_type': stem_type})

    # v9: Save this run as a named version
    version_meta = VERSION_MGR.save_version(
        session_id  = session_id,
        stem_files  = [p for p in processed_paths if p],
        label       = version_label or f"Process run {len(sess.get('version_history', [])) + 1}",
    )
    sess.setdefault('version_history', []).append(version_meta)

    # Re-run spectral analysis + collision detection on processed stems.
    # The processed stems now have _separation_eq_for_stem() baked in, so
    # detect_frequency_collisions() will see the corrected energy levels
    # and report a lower (ideally zero) collision count.
    stems_for_collision_updated = []
    for stem in sess['stems']:
        idx = stem['index']
        proc_path = stem.get('processed_path')
        if proc_path and os.path.exists(proc_path):
            try:
                updated_report = get_spectral_report(proc_path)
                sess['spectral_reports'][str(idx)] = {
                    'stem_type':  stem.get('stem_type', 'instrument'),
                    'report':     updated_report,
                    'clap_score': sess['spectral_reports'].get(str(idx), {}).get('clap_score'),
                }
                stems_for_collision_updated.append({
                    'type':            stem.get('stem_type', 'instrument'),
                    'spectral_report': updated_report,
                })
            except Exception as e:
                print(f"post-process spectral re-analysis error stem {idx}: {e}")

    if stems_for_collision_updated:
        updated_collisions = detect_frequency_collisions(stems_for_collision_updated)
        sess['collision_map'] = updated_collisions
    else:
        updated_collisions = sess.get('collision_map', [])

    _save_session(session_id, sess)  # persist processed_path + updated collision map
    _journal(session_id, 'process',
             params_map=params_map, sections=len(sections),
             processed=[r['index'] for r in results if r['success']],
             version=version_meta)

    return jsonify({
        'results':           results,
        'version':           version_meta,
        'processed_count':   sum(1 for r in results if r['success']),
        'collision_count':   len(updated_collisions),
        'collisions':        updated_collisions,
    })


# ─────────────────────────────────────────────────────────────────────────────
# MASTER — full mastering chain + async voice profile update
# ─────────────────────────────────────────────────────────────────────────────

def _build_scorecard(sess, master_path, final_lufs, ref_path):
    """Honest 4-category scorecard for a finished master. NEVER raises — a scoring
    hiccup must not fail the master render. Uses scoring.build_context (the single
    source of truth shared with offline tooling)."""
    try:
        ctx = scoring.build_context(
            sess.get('stems', []),
            collisions=len(sess.get('collision_map', []) or []),
            ref_path=ref_path,
            mix_lufs=final_lufs,
        )
        return scoring.score_master(master_path, ctx)
    except Exception as e:
        print(f"[scorecard] failed: {e}")
        return None


@app.route('/api/master', methods=['POST'])
def master():
    data       = request.get_json()
    session_id = data.get('session_id')
    params     = data.get('params', {})

    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess     = get_session(session_id)
    out_dir  = os.path.join(OUTPUT_DIR, session_id)
    os.makedirs(out_dir, exist_ok=True)

    # Phase 2 mix controls: solo set wins; otherwise muted stems are excluded.
    solo = set(sess.get('solo_indices') or [])
    audible = [s for s in sess['stems']
               if ((s['index'] in solo) if solo else not s.get('muted'))]

    # Collect processed stems (fall back to raw if unprocessed)
    # Pass original_filename so master_mix can infer vocal role
    # (primary vs double vs chorus_support) for lead_vocal stems.
    # Phase 4: vocal group trims fold into each stem's trim HERE, so the engine
    # stays untouched and all-zero role trims render bit-identically.
    role_trims = sess.get('role_trims', {}) or {}
    stem_paths = []
    stems_meta = []
    for stem in audible:
        p = stem.get('processed_path') or stem.get('upload_path')
        if p and os.path.exists(p):
            role = VOCAL_ROLE_OF.get(stem.get('stem_type'))
            stem_paths.append(p)
            stems_meta.append({
                'stem_index':        stem['index'],
                'stem_type':         stem.get('stem_type', 'instrument'),
                'original_filename': stem.get('original_filename', ''),
                'gain_trim_db':      float(stem.get('gain_trim_db', 0.0) or 0.0)
                                     + float(role_trims.get(role, 0.0) or 0.0),
            })

    if not stem_paths:
        if sess['stems'] and (solo or any(s.get('muted') for s in sess['stems'])):
            return jsonify({'error': 'Every stem is muted (or the solo selection is '
                                     'empty) — unmute something before mastering'}), 400
        return jsonify({'error': 'No stems available for mastering'}), 400

    master_path = os.path.join(out_dir, 'master.wav')
    ref_path    = sess.get('reference_path')

    # Data-driven lead balance: if the caller didn't pin lead_role_gain_db, MEASURE
    # it from the stems so the lead lands at the DELIVERED balance Martin approved
    # (nudge 0). The engine's static +8 dB default sits the lead too far forward and
    # buries the low end after normalisation; the measured gain reproduces the
    # vocal-vs-instrumental relationship of the original upload regardless of how
    # many instrument/vocal stems the project has. Best-effort: never fail the master.
    if 'lead_role_gain_db' not in params:
        try:
            # Measure over the AUDIBLE set: a muted/solo'd-away stem must not
            # steer the lead balance of a render it isn't even part of.
            g, ginfo = compute_lead_role_gain_db(audible, nudge_db=0.0)
            if g is not None:
                params = dict(params)              # don't mutate caller's dict
                params['lead_role_gain_db'] = g
                print(f"[/api/master] measured lead_role_gain_db={g:+.2f} dB  {ginfo}")
            else:
                print(f"[/api/master] lead balance not measurable ({ginfo.get('reason')}); "
                      f"engine default stands")
        except Exception as e:
            print(f"[/api/master] lead-balance measurement skipped: {e}")

    result = master_mix(
        stem_paths     = stem_paths,
        output_path    = master_path,
        params         = params,
        reference_path = ref_path,
        stems_meta     = stems_meta,
    )

    if result is None:
        _journal(session_id, 'master_FAILED', params=params)
        return jsonify({'error': 'Mastering failed — check audio files'}), 500

    # Handle both old float return and new dict return for backwards compatibility
    if isinstance(result, dict):
        final_lufs        = result.get('final_lufs', -14.0)
        sidechain_applied = result.get('sidechain_applied', False)
        phase_correlation = result.get('phase_correlation', {})
        mono_compatibility = result.get('mono_compatibility', {})
    else:
        final_lufs        = result
        sidechain_applied = False
        phase_correlation = {}
        mono_compatibility = {}

    sess['has_master'] = True

    # Phase 1 provenance: every master render leaves a complete, replayable recipe.
    # `params` already carries the pinned (measured) lead_role_gain_db, so this
    # recipe re-renders bit-exactly. The Jun 8 master was unrecoverable because
    # its params lived only in the browser tab — never again.
    try:
        master_sha = hashlib.sha256(open(master_path, 'rb').read()).hexdigest()
    except Exception:
        master_sha = None
    recipe = {
        'rendered_at':    datetime.now().astimezone().isoformat(timespec='seconds'),
        'session_id':     session_id,
        'params':         params,
        'stems_meta':     stems_meta,
        'stem_paths':     stem_paths,
        'muted_indices':  [s['index'] for s in sess['stems'] if s.get('muted')],
        'solo_indices':   sorted(solo),
        'role_trims':     role_trims,
        'reference_path': ref_path,
        'final_lufs':     final_lufs,
        'master_sha256':  master_sha,
        'code_version':   CODE_VERSION,
    }
    with open(os.path.join(out_dir, 'master_recipe.json'), 'w') as fh:
        json.dump(recipe, fh, indent=2, default=str)
    _journal(session_id, 'master', **recipe)
    _save_session(session_id, sess)   # /api/master never saved the session before Phase 1

    # Honest 4-category scorecard (replaces the old fake "Radio Ready" number).
    # Best-effort + defensive: a scoring hiccup must never fail the master render.
    scorecard = _build_scorecard(sess, master_path, final_lufs, ref_path)

    # Save master as a version too
    VERSION_MGR.save_version(
        session_id  = session_id,
        stem_files  = [s.get('processed_path') for s in sess['stems'] if s.get('processed_path')],
        master_file = master_path,
        label       = f"Master — {params.get('target_lufs', -14)}LUFS",
    )

    # v9: Async voice profile deep update
    Nova.update_voice_profile_post_session(
        session_info     = {'stems': sess['stems']},
        spectral_reports = sess.get('spectral_reports', {}),
        params_applied   = params,
        project_name     = sess.get('project_name', ''),
    )

    return jsonify({
        'success':           True,
        'final_lufs':        final_lufs,
        'master_path':       master_path,
        'sidechain_applied': sidechain_applied,
        'phase_correlation': phase_correlation,
        'mono_compatibility': mono_compatibility,
        'scorecard':         scorecard,
    })


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO STREAMING
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/stream/<session_id>/stem/<int:stem_index>/<string:version>')
def stream_stem(session_id, stem_index, version):
    sess = get_session(session_id)
    for stem in sess['stems']:
        if stem['index'] == stem_index:
            path = stem.get('processed_path') if version == 'processed' else stem.get('upload_path')
            if path and os.path.exists(path):
                return send_file(path, mimetype='audio/wav', conditional=True)
    return jsonify({'error': 'not found'}), 404


@app.route('/api/stream/<session_id>/master')
def stream_master(session_id):
    path = os.path.join(OUTPUT_DIR, session_id, 'master.wav')
    if os.path.exists(path):
        return send_file(path, mimetype='audio/wav', conditional=True)
    return jsonify({'error': 'master not found'}), 404


@app.route('/api/stream_version_master/<session_id>/<version_id>')
def stream_version_master(session_id, version_id):
    path = VERSION_MGR.get_version_master_path(session_id, version_id)
    if os.path.exists(path):
        return send_file(path, mimetype='audio/wav', conditional=True)
    return jsonify({'error': 'version master not found'}), 404


@app.route('/api/download_master/<session_id>')
def download_master(session_id):
    sess        = get_session(session_id)
    path        = os.path.join(OUTPUT_DIR, session_id, 'master.wav')
    project     = sess.get('project_name', 'master')
    safe_name   = project.replace(' ', '_').lower() + '_master.wav'
    if os.path.exists(path):
        return send_file(path, mimetype='audio/wav', as_attachment=True,
                         download_name=safe_name)
    return jsonify({'error': 'master not found'}), 404


# ─────────────────────────────────────────────────────────────────────────────
# v9: VERSION MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/versions/<session_id>', methods=['GET'])
def list_versions(session_id):
    versions = VERSION_MGR.list_versions(session_id)
    return jsonify({'versions': versions, 'count': len(versions)})


@app.route('/api/restore_version', methods=['POST'])
def restore_version():
    data       = request.get_json()
    session_id = data.get('session_id')
    version_id = data.get('version_id')
    if not session_id or not version_id:
        return jsonify({'error': 'session_id and version_id required'}), 400

    sess = get_session(session_id)
    stem_paths = [s.get('processed_path') for s in sess['stems']]
    master_path = os.path.join(OUTPUT_DIR, session_id, 'master.wav')

    success = VERSION_MGR.restore_version(
        session_id  = session_id,
        version_id  = version_id,
        stem_paths  = stem_paths,
        master_path = master_path if os.path.exists(master_path) else None,
    )
    _journal(session_id, 'restore_version', version_id=version_id, success=bool(success))
    return jsonify({'success': success, 'version_id': version_id})


# ─────────────────────────────────────────────────────────────────────────────
# v9: STEM SEPARATION (Demucs)
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/separate_stems', methods=['POST'])
def separate_stems():
    if not check_demucs_available():
        return jsonify({
            'error': 'Demucs not installed',
            'install_cmd': 'pip install demucs --break-system-packages',
        }), 400

    session_id = request.form.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    file = request.files.get('mix_file')
    if not file or not allowed_audio(file.filename):
        return jsonify({'error': 'Valid audio file required'}), 400

    sess    = get_session(session_id)
    tmp_dir = os.path.join(UPLOAD_DIR, session_id, 'demucs_tmp')
    os.makedirs(tmp_dir, exist_ok=True)

    mix_path = os.path.join(tmp_dir, file.filename.replace(' ', '_'))
    file.save(mix_path)

    try:
        stem_files = separate_stems_demucs(
            audio_path  = mix_path,
            output_dir  = tmp_dir,
            four_stem   = True,
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    # Add separated stems to session
    sess_dir = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(sess_dir, exist_ok=True)

    added = []
    DEMUCS_TYPE_MAP = {
        'vocals': 'lead_vocal',
        'drums':  'drum_full',
        'bass':   'bass',
        'other':  'instrument',
        'no_vocals': 'instrument',
    }

    for stem_name, stem_path in stem_files.items():
        dest = os.path.join(sess_dir, f'demucs_{stem_name}.wav')
        import shutil
        shutil.copy2(stem_path, dest)
        stem_idx  = len(sess['stems'])
        stem_type = DEMUCS_TYPE_MAP.get(stem_name, 'instrument')
        sess['stems'].append({
            'index':             stem_idx,
            'original_filename': f'{stem_name}.wav',
            'upload_path':       dest,
            'stem_type':         stem_type,
            'processed_path':    None,
            'analyzed':          False,
            'from_demucs':       True,
        })
        added.append({'index': stem_idx, 'stem_name': stem_name, 'stem_type': stem_type})

    _save_session(session_id, sess)   # separate_stems forgot to persist before Phase 1
    _journal(session_id, 'separate_stems',
             added=[a['stem_name'] for a in added], total_stems=len(sess['stems']))
    return jsonify({'added': added, 'total_stems': len(sess['stems'])})


# ─────────────────────────────────────────────────────────────────────────────
# v9: VOICE PROFILE
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/voice_profile', methods=['GET'])
def get_voice_profile():
    profile  = Nova.load_voice_profile()
    summary  = Nova.get_voice_profile_summary()
    return jsonify({'profile': profile, 'summary': summary})


@app.route('/api/voice_profile', methods=['POST'])
def update_voice_profile():
    data    = request.get_json()
    profile = Nova.load_voice_profile()
    # Allow manual overrides
    if 'nova_notes' in data:
        profile['nova_notes'] = data['nova_notes']
    if 'processing_preferences' in data:
        profile['processing_preferences'].update(data['processing_preferences'])
    Nova.save_voice_profile(profile)
    return jsonify({'ok': True, 'profile': profile})


@app.route('/api/voice_profile/reset', methods=['POST'])
def reset_voice_profile():
    Nova.save_voice_profile(Nova.DEFAULT_VOICE_PROFILE.copy())
    return jsonify({'ok': True, 'message': 'Voice profile reset to defaults'})


# ─────────────────────────────────────────────────────────────────────────────
# v10: ARTIST PROFILE + VOICE TRAINING
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/artist_profile', methods=['GET'])
def get_artist_profile():
    return jsonify(load_artist_profile())


@app.route('/api/artist_profile', methods=['POST'])
def update_artist_profile():
    data = request.get_json()
    profile = load_artist_profile()
    for key in ['artist_name', 'genre', 'collaborators', 'current_projects', 'nova_notes']:
        if key in data:
            profile[key] = data[key]
    save_artist_profile(profile)
    return jsonify({'ok': True, 'profile': profile})


@app.route('/api/voice_training/status', methods=['GET'])
def voice_training_status():
    status = get_training_status()
    # Overlay live training state (error messages, stems_found count)
    if _training_state.get('status') == 'training':
        status['status'] = 'training'
        status['message'] = _training_state.get('message', 'Training in progress...')
    elif _training_state.get('status') == 'error':
        status['status'] = 'error'
        status['message'] = _training_state.get('message', 'Training failed.')
        status['stems_found'] = _training_state.get('stems_found', 0)
    elif _training_state.get('status') == 'done':
        status['stems_found'] = _training_state.get('stems_found', status.get('stems_used', 0))
    return jsonify(status)


_training_state = {}  # tracks last training result for status endpoint

@app.route('/api/voice_training/train', methods=['POST'])
def start_voice_training():
    _training_state['status'] = 'training'
    _training_state['message'] = 'Scanning for vocal stems...'
    def run_training():
        def progress(msg):
            _training_state['message'] = msg
        result = train_voice_model(PROJECT_DIR, OUTPUT_DIR, progress_callback=progress)
        if result and 'error' in result:
            _training_state['status'] = 'error'
            _training_state['message'] = result.get('detail', result['error'])
            _training_state['stems_found'] = result.get('stems_found', 0)
        else:
            _training_state['status'] = 'done'
            _training_state['stems_found'] = result.get('stems_found', 0) if result else 0
    threading.Thread(target=run_training, daemon=True).start()
    return jsonify({'ok': True, 'message': 'Training started — check /api/voice_training/status'})


@app.route('/api/voice_training/synthesize_harmony', methods=['POST'])
def synthesize_harmony_route():
    data        = request.get_json()
    session_id  = data.get('session_id')
    stem_idx    = data.get('stem_index', 0)
    instruction = data.get('instruction', 'third above')

    sess = get_session(session_id)
    stem = next((s for s in sess['stems'] if s['index'] == stem_idx), None)
    if not stem:
        return jsonify({'error': 'stem not found'}), 404

    source = stem.get('processed_path') or stem.get('upload_path')
    if not source or not os.path.exists(source):
        return jsonify({'error': 'stem audio not found'}), 404

    out_dir = os.path.join(OUTPUT_DIR, session_id)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'harmony_{stem_idx}_{instruction.replace(" ","_")}.wav')

    try:
        path, desc = generate_harmony_from_nova_instruction(
            source_stem_path=source,
            output_path=out_path,
            instruction=instruction,
        )
        new_idx = len(sess['stems'])
        sess['stems'].append({
            'index':              new_idx,
            'original_filename':  f'AI Harmony — {desc}',
            'upload_path':        out_path,
            'processed_path':     out_path,
            'stem_type':          'harmony_vocal',
            'analyzed':           False,
            'ai_generated':       True,
            'source_stem':        stem_idx,
            'harmony_description': desc,
        })
        return jsonify({'ok': True, 'new_stem_index': new_idx, 'description': desc})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/preview_mix/<session_id>', methods=['GET'])
def preview_mix(session_id):
    """
    Quick rough mix — sums all processed stems (or raw if unprocessed),
    normalises to -14 LUFS, returns WAV. No mastering chain.
    """
    sess = get_session(session_id)
    out_dir = os.path.join(OUTPUT_DIR, session_id)
    os.makedirs(out_dir, exist_ok=True)
    preview_path = os.path.join(out_dir, 'preview_mix.wav')

    paths = []
    for stem in sess.get('stems', []):
        p = stem.get('processed_path') or stem.get('upload_path')
        if p and os.path.exists(p):
            paths.append(p)

    if not paths:
        return jsonify({'error': 'No stems to preview'}), 400

    target_sr = 44100
    mix = None
    for p in paths:
        try:
            audio, sr = sf.read(p)
            if audio.ndim == 1:
                audio = np.stack([audio, audio], axis=1)
            if sr != target_sr:
                import librosa
                audio = librosa.resample(audio.T, orig_sr=sr, target_sr=target_sr).T
            if mix is None:
                mix = audio[:, :2].astype(np.float64)
            else:
                n = min(len(mix), len(audio))
                mix[:n] += audio[:n, :2].astype(np.float64)
        except Exception:
            pass

    if mix is None:
        return jsonify({'error': 'Could not read stems'}), 500

    # Normalise to -14 LUFS
    if _PYLN and len(mix) > target_sr * 0.4:
        try:
            meter = pyln.Meter(target_sr)
            lufs = meter.integrated_loudness(mix)
            if lufs < -70:
                lufs = -23.0
            mix = pyln.normalize.loudness(mix, lufs, -14.0)
        except Exception:
            peak = np.max(np.abs(mix)) or 1.0
            mix = mix / peak * 0.85
    else:
        peak = np.max(np.abs(mix)) or 1.0
        mix = mix / peak * 0.85

    mix = np.clip(mix, -1.0, 1.0)
    sf.write(preview_path, mix, target_sr)
    return send_file(preview_path, mimetype='audio/wav', conditional=True)


@app.route('/api/stream_harmony/<session_id>/<int:stem_index>')
def stream_harmony(session_id, stem_index):
    sess = get_session(session_id)
    for stem in sess['stems']:
        if stem['index'] == stem_index and stem.get('ai_generated'):
            path = stem.get('processed_path') or stem.get('upload_path')
            if path and os.path.exists(path):
                return send_file(path, mimetype='audio/wav', conditional=True)
    return jsonify({'error': 'not found'}), 404


# ─────────────────────────────────────────────────────────────────────────────
# PROJECT SAVE / LOAD
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/save_project', methods=['POST'])
def save_project():
    data       = request.get_json()
    session_id = data.get('session_id')
    name       = data.get('project_name', 'untitled').strip().replace(' ', '_')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess = get_session(session_id)
    sess['project_name'] = data.get('project_name', name)

    save_path = os.path.join(PROJECT_DIR, f'{name}_{session_id[:8]}.json')
    project_data = {
        'session_id':   session_id,
        'project_name': sess.get('project_name', ''),
        'stems':        [{k: v for k, v in s.items() if k != 'processed_path'}
                         for s in sess['stems']],
        'collision_map': sess.get('collision_map', []),
    }

    with open(save_path, 'w') as f:
        json.dump(project_data, f, indent=2)

    return jsonify({'ok': True, 'project_file': save_path})


@app.route('/api/load_project', methods=['POST'])
def load_project():
    if 'project_file' not in request.files:
        return jsonify({'error': 'project_file required'}), 400

    file = request.files['project_file']
    try:
        project_data = json.load(file.stream)
    except Exception:
        return jsonify({'error': 'Invalid project file'}), 400

    session_id = project_data.get('session_id', str(uuid.uuid4()))
    sess = get_session(session_id)
    sess['project_name'] = project_data.get('project_name', '')
    sess['stems']        = project_data.get('stems', [])
    sess['collision_map'] = project_data.get('collision_map', [])

    return jsonify({
        'session_id':   session_id,
        'project_name': sess['project_name'],
        'stem_count':   len(sess['stems']),
    })


# ─────────────────────────────────────────────────────────────────────────────
# REFERENCE TRACK
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/set_reference', methods=['POST'])
def set_reference():
    session_id = request.form.get('session_id')
    file       = request.files.get('reference')
    if not session_id or not file:
        return jsonify({'error': 'session_id and reference file required'}), 400

    sess    = get_session(session_id)
    ref_dir = os.path.join(UPLOAD_DIR, session_id, 'reference')
    os.makedirs(ref_dir, exist_ok=True)
    ref_path = os.path.join(ref_dir, file.filename.replace(' ', '_'))
    file.save(ref_path)
    sess['reference_path'] = ref_path
    _save_session(session_id, sess)   # persist so it survives server restarts
    _journal(session_id, 'set_reference', reference=file.filename, path=ref_path)

    return jsonify({'ok': True, 'reference': file.filename})


# ─────────────────────────────────────────────────────────────────────────────
# LEARN FROM PRO MIX — reverse-engineer what the engineer did to your vocals
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/learn_from_pro', methods=['POST'])
def learn_from_pro():
    """
    Accept a professionally mixed song, separate vocals with Demucs,
    analyze what the engineer did, and save learned targets to voice profile.

    Optionally accepts a raw vocal file for comparison (much more detailed results).
    """
    session_id = request.form.get('session_id')
    pro_mix    = request.files.get('pro_mix')
    raw_vocal  = request.files.get('raw_vocal')  # optional

    if not session_id or not pro_mix:
        return jsonify({'error': 'session_id and pro_mix file required'}), 400

    if not check_demucs_available():
        return jsonify({
            'error': 'Demucs not installed — required for vocal separation',
            'install_cmd': 'pip install demucs',
        }), 400

    sess = get_session(session_id)

    # Save the pro mix
    learn_dir = os.path.join(UPLOAD_DIR, session_id, 'pro_learn')
    os.makedirs(learn_dir, exist_ok=True)
    pro_path = os.path.join(learn_dir, pro_mix.filename.replace(' ', '_'))
    pro_mix.save(pro_path)

    # Save raw vocal if provided
    raw_path = None
    if raw_vocal:
        raw_path = os.path.join(learn_dir, 'raw_' + raw_vocal.filename.replace(' ', '_'))
        raw_vocal.save(raw_path)

    try:
        # Step 1: Separate the pro mix into stems with Demucs
        demucs_dir = os.path.join(learn_dir, 'demucs_output')
        os.makedirs(demucs_dir, exist_ok=True)
        stem_files = separate_stems_demucs(
            audio_path=pro_path,
            output_dir=demucs_dir,
            four_stem=True,
        )

        pro_vocal_path = stem_files.get('vocals')
        if not pro_vocal_path or not os.path.exists(pro_vocal_path):
            return jsonify({'error': 'Demucs vocal separation failed — no vocal stem produced'}), 500

        # Step 2: Run the pro vocal analyzer
        analysis = pro_vocal_analyzer.analyze_pro_vocal(
            pro_vocal_path=pro_vocal_path,
            raw_vocal_path=raw_path,
            sr=44100,
        )

        # Sanitize numpy types for JSON
        def _sanitize(obj):
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.bool_):
                return bool(obj)
            return obj

        analysis = _sanitize(analysis)

        # Step 3: Save learned targets to voice profile
        profile = Nova.load_voice_profile()
        profile['learned_targets'] = analysis.get('suggested_targets', {})
        profile['learned_targets']['source_song'] = os.path.basename(pro_path)
        profile['learned_targets']['has_raw_comparison'] = analysis.get('has_raw_comparison', False)

        # Save full analysis for reference (Nova can read this)
        profile['pro_vocal_analysis'] = {
            'eq_summary': analysis.get('eq_curve', {}).get('summary', ''),
            'compression_summary': analysis.get('compression', {}).get('summary', ''),
            'reverb_summary': analysis.get('reverb', {}).get('summary', ''),
            'stereo_summary': analysis.get('stereo', {}).get('summary', ''),
            'saturation_summary': analysis.get('saturation', {}).get('summary', ''),
            'air_presence_summary': analysis.get('air_presence', {}).get('summary', ''),
            'deessing_summary': analysis.get('deessing', {}).get('summary', ''),
        }

        Nova.save_voice_profile(profile)

        # Also store in session for immediate use
        sess['pro_vocal_analysis'] = analysis
        _save_session(session_id, sess)

        return jsonify({
            'ok': True,
            'analysis': analysis,
            'message': 'Pro vocal analyzed — learned targets saved to your voice profile. Nova will use these as targets in future sessions.',
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/stem_types', methods=['GET'])
def stem_types():
    return jsonify({'stem_types': STEM_TYPES})


@app.route('/api/demucs_available', methods=['GET'])
def demucs_available():
    return jsonify({'available': check_demucs_available()})


@app.route('/api/clear_session', methods=['POST'])
def clear_session():
    data       = request.get_json()
    session_id = data.get('session_id')
    if session_id and session_id in SESSIONS:
        del SESSIONS[session_id]
    return jsonify({'ok': True})


@app.route('/api/add_stems', methods=['POST'])
def add_stems():
    """Upload additional stems to an existing session."""
    session_id = request.form.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    files    = request.files.getlist('stems')
    sess     = get_session(session_id)
    sess_dir = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(sess_dir, exist_ok=True)
    added    = []

    skipped = []
    for f in files:
        if not f.filename or not allowed_audio(f.filename):
            continue
        safe      = f.filename.replace(' ', '_')
        save_path = os.path.join(sess_dir, safe)
        f.save(save_path)

        # Phase 2 validation — same contract as /api/upload.
        probe, perr = _probe_audio(save_path)
        if probe is not None:
            sess_sr = sess.get('sample_rate')
            if sess_sr is None:
                sess['sample_rate'] = probe['sample_rate']
            elif probe['sample_rate'] != sess_sr:
                try:
                    os.remove(save_path)
                except OSError:
                    pass
                skipped.append({'filename': f.filename,
                                'reason': f"sample rate {probe['sample_rate']} Hz ≠ "
                                          f"session {sess_sr} Hz — re-export at {sess_sr} Hz"})
                continue

        idx = len(sess['stems'])
        stem_rec = {
            'index':             idx,
            'original_filename': f.filename,
            'upload_path':       save_path,
            'stem_type':         None,
            'processed_path':    None,
            'analyzed':          False,
        }
        if probe:
            stem_rec.update({'sample_rate': probe['sample_rate'],
                             'subtype':     probe['subtype'],
                             'duration_s':  probe['duration_s'],
                             'channels':    probe['channels']})
        sess['stems'].append(stem_rec)
        added.append({'index': idx, 'filename': f.filename})

    _flag_length_outliers(sess)
    _save_session(session_id, sess)   # add_stems forgot to persist before Phase 1
    _journal(session_id, 'add_stems',
             added=[a['filename'] for a in added],
             skipped=[{'filename': k['filename'], 'reason': k.get('reason')} for k in skipped],
             total_stems=len(sess['stems']))
    return jsonify({'added': added, 'skipped': skipped, 'total_stems': len(sess['stems'])})


# ─────────────────────────────────────────────────────────────────────────────
# ACE-STEP AI MUSIC GENERATION
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/acestep/status', methods=['GET'])
def acestep_status():
    """Check if ACE-Step server is available."""
    available = ace_step_client.is_available()
    models = ace_step_client.get_models() if available else []
    return jsonify({'available': available, 'models': models})


@app.route('/api/acestep/generate', methods=['POST'])
def acestep_generate():
    """Submit an AI music generation job."""
    data = request.get_json()
    if not data:
        return jsonify({'error': 'JSON body required'}), 400

    prompt = data.get('prompt', '')
    if not prompt:
        return jsonify({'error': 'prompt is required'}), 400

    result = ace_step_client.generate_music(
        prompt=prompt,
        lyrics=data.get('lyrics', ''),
        duration=float(data.get('duration', 60)),
        bpm=int(data['bpm']) if data.get('bpm') else None,
        key_scale=data.get('key_scale', ''),
        time_signature=data.get('time_signature', '4/4'),
        instrumental=data.get('instrumental', True),
        inference_steps=int(data.get('inference_steps', 8)),
        guidance_scale=float(data.get('guidance_scale', 7.0)),
        seed=int(data.get('seed', -1)),
        audio_format=data.get('audio_format', 'wav'),
        model=data.get('model'),
        thinking=data.get('thinking', False),
        batch_size=int(data.get('batch_size', 1)),
    )
    if 'error' in result:
        return jsonify(result), 503
    return jsonify(result)


@app.route('/api/acestep/random', methods=['POST'])
def acestep_random():
    """Generate a random AI music sample (LLM chooses parameters)."""
    data = request.get_json() or {}
    result = ace_step_client.generate_random_sample(
        query=data.get('query', ''),
        duration=float(data.get('duration', 60)),
        audio_format=data.get('audio_format', 'wav'),
    )
    if 'error' in result:
        return jsonify(result), 503
    return jsonify(result)


@app.route('/api/acestep/result', methods=['POST'])
def acestep_result():
    """
    Poll for generation result by task_id.
    AUTO-RECOVERY: When task is complete (status=1), automatically downloads
    the file to uploads/_ai_generated/ and injects local_path + stream_url
    into the response so old/cached clients still get a working result.
    """
    data = request.get_json()
    if not data or 'task_id' not in data:
        return jsonify({'error': 'task_id required'}), 400

    task_id = data['task_id']
    session_id = data.get('session_id', '')
    result = ace_step_client.query_result([task_id])

    # Auto-download the file on completion (so cached clients still work)
    try:
        items = result.get('data', []) if isinstance(result, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            parsed = item.get('result_parsed') or {}
            status = parsed.get('status', item.get('status'))
            audio_url = parsed.get('file') or parsed.get('wave') or ''
            if status == 1 and audio_url and not item.get('local_path'):
                # Determine save location (always uploads/_ai_generated for cataloging)
                save_dir = os.path.join(UPLOAD_DIR, '_ai_generated')
                os.makedirs(save_dir, exist_ok=True)
                ext = 'mp3' if '.mp3' in audio_url else 'wav'
                filename = f'ai_song_{task_id[:8]}.{ext}'
                save_path = os.path.join(save_dir, filename)
                if not os.path.isfile(save_path):
                    ok = ace_step_client.download_audio(audio_url, save_path)
                    if ok:
                        item['local_path'] = save_path
                        item['stream_url'] = '/api/acestep/stream?path=' + save_path
                        item['filename'] = filename
                        item['auto_downloaded'] = True
                        # Register with takes manager
                        try:
                            _TAKES_MANAGER.register_take(
                                filename=filename,
                                prompt=parsed.get('prompt', ''),
                                lyrics=parsed.get('lyrics', ''),
                                bpm=parsed.get('metas', {}).get('bpm') if isinstance(parsed.get('metas'), dict) else None,
                                key_scale=parsed.get('metas', {}).get('keyscale', '') if isinstance(parsed.get('metas'), dict) else '',
                                duration=parsed.get('metas', {}).get('duration', 0) if isinstance(parsed.get('metas'), dict) else 0,
                            )
                        except Exception as te:
                            print(f"[acestep/result] takes_manager register error: {te}")
                        # Auto-master the file (raw -> _mastered.wav)
                        try:
                            mastered_path = save_path.replace('.wav', '_mastered.wav').replace('.mp3', '_mastered.wav')
                            ai_mastering.master_ai_song(save_path, mastered_path, platform='spotify', intensity=1.0)
                            item['mastered_path'] = mastered_path
                            item['mastered_stream_url'] = '/api/acestep/stream?path=' + mastered_path
                        except Exception as me:
                            print(f"[acestep/result] auto-mastering error: {me}")
                else:
                    item['local_path'] = save_path
                    item['stream_url'] = '/api/acestep/stream?path=' + save_path
                    item['filename'] = filename
                    item['already_existed'] = True
                    # Check for mastered version
                    mastered_path = save_path.replace('.wav', '_mastered.wav').replace('.mp3', '_mastered.wav')
                    if os.path.isfile(mastered_path):
                        item['mastered_path'] = mastered_path
                        item['mastered_stream_url'] = '/api/acestep/stream?path=' + mastered_path
    except Exception as e:
        print(f"[acestep/result] auto-download error: {e}")

    return jsonify(result)


@app.route('/api/acestep/generated_files', methods=['GET'])
def acestep_generated_files():
    """List all AI-generated files with their ratings and metadata."""
    folder = os.path.join(UPLOAD_DIR, '_ai_generated')
    if not os.path.isdir(folder):
        return jsonify({'files': []})
    files = []
    for fname in sorted(os.listdir(folder), reverse=True):
        if not (fname.endswith('.wav') or fname.endswith('.mp3')):
            continue
        full = os.path.join(folder, fname)
        try:
            stat = os.stat(full)
            meta = _TAKES_MANAGER.get_take(fname) or {}
            files.append({
                'filename': fname,
                'path': full,
                'size_mb': round(stat.st_size / 1024 / 1024, 1),
                'modified': stat.st_mtime,
                'stream_url': '/api/acestep/stream?path=' + full,
                'rating_raw': meta.get('rating_raw') or meta.get('rating'),
                'rating_mastered': meta.get('rating_mastered'),
                'rating_production': meta.get('rating_production'),
                'rating_lyrics': meta.get('rating_lyrics'),
                'rating_vocals': meta.get('rating_vocals'),
                'rating_overall': meta.get('rating_overall'),
                'notes_raw': meta.get('notes_raw') or meta.get('notes', ''),
                'notes_mastered': meta.get('notes_mastered', ''),
                'prompt': meta.get('prompt', ''),
                'take_set_id': meta.get('take_set_id'),
                'has_mastered': os.path.isfile(full.replace('.wav', '_mastered.wav').replace('.mp3', '_mastered.wav')),
                'has_voice_dna': os.path.isfile(full.replace('.wav', '_voice_dna.wav').replace('.mp3', '_voice_dna.wav')),
                'archived': bool(meta.get('archived', False)),
            })
        except Exception:
            continue
    return jsonify({'files': files})


@app.route('/api/acestep/master_ai', methods=['POST'])
def acestep_master_ai():
    """Run an AI-generated file through MartinMix mastering pipeline."""
    data = request.get_json() or {}
    file_path = data.get('path', '')
    platform = data.get('platform', 'spotify')
    intensity = float(data.get('intensity', 1.0))

    if not file_path or not os.path.isfile(file_path):
        return jsonify({'error': 'File not found'}), 404

    # Security: only master files in uploads/
    real = os.path.realpath(file_path)
    allowed = os.path.realpath(UPLOAD_DIR)
    if not real.startswith(allowed):
        return jsonify({'error': 'Access denied'}), 403

    base, ext = os.path.splitext(file_path)
    output_path = f"{base}_mastered.wav"
    try:
        result = ai_mastering.master_ai_song(
            file_path, output_path,
            platform=platform, intensity=intensity
        )
        return jsonify({
            'ok': True,
            'output_path': output_path,
            'stream_url': '/api/acestep/stream?path=' + output_path,
            'metrics': result,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/acestep/multitake', methods=['POST'])
def acestep_multitake():
    """
    Generate N takes from the same prompt for A/B picking.
    Each take uses a different random seed.
    """
    data = request.get_json() or {}
    prompt = data.get('prompt', '')
    if not prompt:
        return jsonify({'error': 'prompt required'}), 400

    n_takes = int(data.get('n_takes', 3))
    n_takes = max(1, min(n_takes, 5))  # cap at 5

    take_set_id = 'set_' + str(int(time.time() * 1000) if False else os.urandom(4).hex())

    task_ids = []
    for i in range(n_takes):
        result = ace_step_client.generate_music(
            prompt=prompt,
            lyrics=data.get('lyrics', ''),
            duration=float(data.get('duration', 60)),
            bpm=int(data['bpm']) if data.get('bpm') else None,
            key_scale=data.get('key_scale', ''),
            time_signature=data.get('time_signature', '4/4'),
            instrumental=data.get('instrumental', True),
            inference_steps=int(data.get('inference_steps', 16)),
            guidance_scale=float(data.get('guidance_scale', 7.0)),
            seed=-1,  # random for each take
            audio_format='wav',
        )
        if 'task_id' in result:
            task_ids.append(result['task_id'])

    return jsonify({
        'take_set_id': take_set_id,
        'task_ids': task_ids,
        'n_takes': len(task_ids),
        'prompt': prompt,
    })


@app.route('/api/acestep/rate', methods=['POST'])
def acestep_rate():
    """
    Rate an AI-generated take 1-5 stars with optional notes.
    rating_type: 'raw' (default) or 'mastered' — keeps them separately.
    """
    data = request.get_json() or {}
    filename = data.get('filename', '')
    rating = int(data.get('rating', 0))
    notes = data.get('notes', '')
    rating_type = data.get('rating_type', 'raw')
    if rating_type not in ai_takes_manager.TakesManager.RATING_DIMENSIONS:
        return jsonify({'error': f'rating_type must be one of {ai_takes_manager.TakesManager.RATING_DIMENSIONS}'}), 400
    if not filename or rating < 1 or rating > 5:
        return jsonify({'error': 'filename + rating(1-5) required'}), 400
    ok = _TAKES_MANAGER.rate_take(filename, rating, notes, rating_type=rating_type)
    return jsonify({'ok': ok})


@app.route('/api/acestep/archive', methods=['POST'])
def acestep_archive():
    """
    Archive (or unarchive) a rated take.
    Body: { filename, archived: true|false }
    Archived takes are hidden from the main list but stay on disk and in ratings.
    """
    data     = request.get_json() or {}
    filename = data.get('filename', '')
    archived = bool(data.get('archived', True))
    if not filename:
        return jsonify({'error': 'filename required'}), 400
    _TAKES_MANAGER._load()
    if filename not in _TAKES_MANAGER._cache['takes']:
        _TAKES_MANAGER._cache['takes'][filename] = {'filename': filename}
    _TAKES_MANAGER._cache['takes'][filename]['archived'] = archived
    _TAKES_MANAGER._save()
    return jsonify({'ok': True, 'filename': filename, 'archived': archived})


@app.route('/api/acestep/dimension_stats', methods=['GET'])
def acestep_dimension_stats():
    """Average rating per dimension across all rated takes."""
    return jsonify({'averages': _TAKES_MANAGER.get_dimension_averages()})


@app.route('/api/acestep/best_rated', methods=['GET'])
def acestep_best_rated():
    """Get user's best-rated takes (foundation for future fine-tuning)."""
    limit = int(request.args.get('limit', 10))
    rated = _TAKES_MANAGER.get_best_rated(limit=limit)
    return jsonify({'best_rated': rated})


@app.route('/api/acestep/prompt_stats', methods=['GET'])
def acestep_prompt_stats():
    """Get prompt-rating correlation. Shows which prompt patterns score highest."""
    stats = _TAKES_MANAGER.get_prompt_stats()
    return jsonify({'prompt_stats': stats})


# ─────────────────────────────────────────────────────────────────────────────
# RVC VOICE CONVERSION (via Replicate)
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/rvc/status', methods=['GET'])
def rvc_status():
    """Check if RVC voice conversion is configured."""
    return jsonify({
        'available': rvc_integration.is_available(),
        'has_token': rvc_integration.get_api_token() is not None,
    })


@app.route('/api/rvc/set_token', methods=['POST'])
def rvc_set_token():
    """Set the Replicate API token."""
    data = request.get_json() or {}
    token = data.get('token', '').strip()
    if not token:
        return jsonify({'error': 'token required'}), 400
    rvc_integration.set_api_token(token)
    # Persist to a local config file (not in version control)
    config_dir = os.path.join(BASE_DIR, '.config')
    os.makedirs(config_dir, exist_ok=True)
    config_path = os.path.join(config_dir, 'rvc.json')
    try:
        with open(config_path, 'w') as f:
            json.dump({'replicate_token': token}, f)
        os.chmod(config_path, 0o600)  # owner-only read/write
    except Exception:
        pass
    available = rvc_integration.is_available()
    return jsonify({'ok': True, 'available': available})


@app.route('/api/rvc/voices', methods=['GET'])
def rvc_voices():
    """List built-in voice presets."""
    return jsonify({'voices': rvc_integration.list_voices()})


@app.route('/api/rvc/convert', methods=['POST'])
def rvc_convert():
    """Convert vocals in an audio file using a voice model."""
    data = request.get_json() or {}
    source_path = data.get('source_path', '')
    voice_model = data.get('voice_model', 'pro_male_pop')
    custom_url = data.get('custom_model_url', '').strip() or None
    pitch_change = int(data.get('pitch_change', 0))
    f0_method = data.get('f0_method', 'rmvpe')
    index_rate = float(data.get('index_rate', 0.5))

    if not source_path or not os.path.isfile(source_path):
        return jsonify({'error': 'source_path not found'}), 404

    # Security: only convert files in uploads/
    real = os.path.realpath(source_path)
    allowed = os.path.realpath(UPLOAD_DIR)
    if not real.startswith(allowed):
        return jsonify({'error': 'Access denied'}), 403

    # Determine output path
    base, ext = os.path.splitext(source_path)
    voice_label = voice_model if not custom_url else 'custom'
    output_path = f"{base}_voice_{voice_label}.wav"

    try:
        result = rvc_integration.convert_and_save(
            audio_path=source_path,
            save_path=output_path,
            voice_model=voice_model,
            custom_model_url=custom_url,
            pitch_change=pitch_change,
            f0_method=f0_method,
            index_rate=index_rate,
            output_format='wav',
        )
        if 'error' in result:
            return jsonify(result), 500
        result['stream_url'] = '/api/acestep/stream?path=' + output_path
        return jsonify(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500



# ─────────────────────────────────────────────────────────────────────────────
# LOCAL RVC (Python 3.10 sidecar — $0/song, runs on your Mac)
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# VOICE DNA MATCH ($0, uses your existing trained voice samples)
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/voice_dna/status', methods=['GET'])
def voice_dna_status_route():
    return jsonify(voice_match.voice_dna_status())


@app.route('/api/voice_dna/build', methods=['POST'])
def voice_dna_build_route():
    """Build/rebuild voice DNA from your vocal stems."""
    dna = voice_match.build_voice_dna(BASE_DIR)
    if 'error' in dna:
        return jsonify(dna), 500
    return jsonify({
        'ok': True,
        'samples_analyzed': dna['samples_analyzed'],
        'f0_median': dna['f0_stats']['median'],
        'formant_centroid': dna['formant_centroid_hz'],
    })


@app.route('/api/voice_dna/apply', methods=['POST'])
def voice_dna_apply_route():
    """Apply voice DNA to an AI-generated song. Free, local."""
    data = request.get_json() or {}
    source_path = data.get('source_path', '')
    eq_strength = float(data.get('eq_strength', 0.6))
    add_harmonies = bool(data.get('add_harmonies', True))
    harmony_mix = float(data.get('harmony_mix', 0.18))

    if not source_path or not os.path.isfile(source_path):
        return jsonify({'error': 'source_path not found'}), 404
    real = os.path.realpath(source_path)
    allowed = os.path.realpath(UPLOAD_DIR)
    if not real.startswith(allowed):
        return jsonify({'error': 'Access denied'}), 403

    base, _ = os.path.splitext(source_path)
    output_path = f"{base}_voice_dna.wav"

    result = voice_match.match_voice_to_dna(
        ai_song_path=source_path,
        output_path=output_path,
        eq_strength=eq_strength,
        add_harmonies=add_harmonies,
        harmony_mix=harmony_mix,
    )
    if 'error' in result:
        return jsonify(result), 500
    result['stream_url'] = '/api/acestep/stream?path=' + output_path
    return jsonify(result)


@app.route('/api/rvc_local/status', methods=['GET'])
def rvc_local_status():
    """Check if local RVC env is ready."""
    return jsonify({
        'available': rvc_local.is_local_available(),
        'voices': rvc_local.list_local_voices(),
        'models_dir': rvc_local.LOCAL_MODELS_DIR,
    })


@app.route('/api/rvc_local/download_voice', methods=['POST'])
def rvc_local_download_voice():
    """Download a .pth voice model URL into the local voice library."""
    data = request.get_json() or {}
    url = data.get('url', '').strip()
    voice_id = data.get('voice_id', '').strip()
    if not url or not voice_id:
        return jsonify({'error': 'url + voice_id required'}), 400
    result = rvc_local.download_voice_model(url, voice_id)
    if 'error' in result:
        return jsonify(result), 500
    return jsonify(result)


@app.route('/api/rvc_local/convert', methods=['POST'])
def rvc_local_convert():
    """Convert audio using a local voice model (no cloud, $0)."""
    data = request.get_json() or {}
    source_path = data.get('source_path', '')
    voice_id = data.get('voice_id', '').strip()
    pitch_change = int(data.get('pitch_change', 0))
    f0_method = data.get('f0_method', 'rmvpe')
    index_rate = float(data.get('index_rate', 0.5))
    device = data.get('device', 'mps')

    if not source_path or not os.path.isfile(source_path):
        return jsonify({'error': 'source_path not found'}), 404

    real = os.path.realpath(source_path)
    allowed = os.path.realpath(UPLOAD_DIR)
    if not real.startswith(allowed):
        return jsonify({'error': 'Access denied'}), 403

    # Find the voice model
    voices = rvc_local.list_local_voices()
    voice = next((v for v in voices if v['id'] == voice_id), None)
    if not voice:
        return jsonify({'error': f'Voice "{voice_id}" not in local library. Download it first.'}), 404

    base, _ = os.path.splitext(source_path)
    output_path = f"{base}_voice_local_{voice_id}.wav"

    result = rvc_local.convert_and_save_local(
        input_audio=source_path,
        output_audio=output_path,
        model_path=voice['path'],
        index_path=voice.get('index_path'),
        pitch_change=pitch_change,
        f0_method=f0_method,
        index_rate=index_rate,
        device=device,
    )
    if 'error' in result:
        return jsonify(result), 500
    result['stream_url'] = '/api/acestep/stream?path=' + output_path
    return jsonify(result)


# ─────────────────────────────────────────────────────────────────────────────
# VOICE CLONE TRAINING (Replicate)
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/voice_clone/samples', methods=['GET'])
def voice_clone_samples():
    """List the vocal samples available for training a voice clone."""
    result = voice_clone_trainer.collect_samples(BASE_DIR)
    return jsonify(result)


@app.route('/api/voice_clone/train', methods=['POST'])
def voice_clone_train_route():
    """Start training a voice clone model on the user's vocal samples."""
    data = request.get_json() or {}
    epochs = int(data.get('epochs', 50))
    batch_size = int(data.get('batch_size', 7))
    voice_name = data.get('voice_name', 'my_voice').strip() or 'my_voice'

    token = rvc_integration.get_api_token()
    if not token:
        return jsonify({'error': 'Replicate API token required (set it in the AI Generate panel first)'}), 400

    # Collect samples
    samples = voice_clone_trainer.collect_samples(BASE_DIR)
    if not samples.get('ready_to_train'):
        return jsonify({
            'error': f'Not enough vocal data. Need at least 5 min, have {samples["total_duration_min"]} min.',
            'samples': samples,
        }), 400

    sample_paths = [s['path'] for s in samples['samples']]

    # Start training (this uploads + submits)
    result = voice_clone_trainer.start_training(
        base_dir=BASE_DIR,
        token=token,
        sample_paths=sample_paths,
        epochs=epochs,
        batch_size=batch_size,
        voice_name=voice_name,
    )
    return jsonify(result)


@app.route('/api/voice_clone/status', methods=['GET'])
def voice_clone_status_route():
    """Get current training status from Replicate."""
    token = rvc_integration.get_api_token()
    state = voice_clone_trainer.load_state(BASE_DIR)
    if state.get('status') == 'training' and token:
        # Poll Replicate
        live = voice_clone_trainer.get_training_status(BASE_DIR, token)
        return jsonify(live)
    return jsonify(state)


@app.route('/api/voice_clone/use_my_voice', methods=['POST'])
def voice_clone_use_my_voice():
    """Apply the user's trained voice to an AI-generated song."""
    data = request.get_json() or {}
    source_path = data.get('source_path', '')
    pitch_change = int(data.get('pitch_change', 0))

    if not source_path or not os.path.isfile(source_path):
        return jsonify({'error': 'source_path not found'}), 404

    # Security
    real = os.path.realpath(source_path)
    allowed = os.path.realpath(UPLOAD_DIR)
    if not real.startswith(allowed):
        return jsonify({'error': 'Access denied'}), 403

    # Get the trained model URL
    model_url = voice_clone_trainer.get_my_voice_model_url(BASE_DIR)
    if not model_url:
        return jsonify({'error': 'No trained voice model yet. Train one first via /api/voice_clone/train'}), 400

    # Use the existing RVC convert with the custom URL
    base, _ = os.path.splitext(source_path)
    output_path = f"{base}_my_voice.wav"

    try:
        result = rvc_integration.convert_and_save(
            audio_path=source_path,
            save_path=output_path,
            voice_model='custom',
            custom_model_url=model_url,
            pitch_change=pitch_change,
            output_format='wav',
        )
        if 'error' in result:
            return jsonify(result), 500
        result['stream_url'] = '/api/acestep/stream?path=' + output_path
        return jsonify(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# Auto-load RVC token from config on startup
def _load_rvc_token():
    config_path = os.path.join(BASE_DIR, '.config', 'rvc.json')
    if os.path.isfile(config_path):
        try:
            with open(config_path) as f:
                conf = json.load(f)
            token = conf.get('replicate_token', '').strip()
            if token:
                rvc_integration.set_api_token(token)
                print('[rvc] Token loaded from config')
        except Exception as e:
            print(f'[rvc] Failed to load token: {e}')

_load_rvc_token()


@app.route('/api/acestep/download', methods=['POST'])
def acestep_download():
    """Download generated audio from ACE-Step and save to session."""
    data = request.get_json()
    if not data:
        return jsonify({'error': 'JSON body required'}), 400

    audio_url = data.get('audio_url', '')
    session_id = data.get('session_id', '')
    filename = data.get('filename', 'ai_generated.wav')

    if not audio_url:
        return jsonify({'error': 'audio_url required'}), 400

    # Save to uploads directory (or session dir if provided)
    if session_id:
        save_dir = os.path.join(UPLOAD_DIR, session_id)
    else:
        save_dir = os.path.join(UPLOAD_DIR, '_ai_generated')
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, filename)
    ok = ace_step_client.download_audio(audio_url, save_path)
    if ok:
        return jsonify({'ok': True, 'path': save_path, 'filename': filename})
    return jsonify({'error': 'Failed to download audio'}), 500


@app.route('/api/acestep/stream', methods=['GET'])
def acestep_stream():
    """Stream an AI-generated audio file from the local filesystem."""
    path = request.args.get('path', '')
    if not path or not os.path.isfile(path):
        return jsonify({'error': 'File not found'}), 404
    # Security: only serve files from our uploads directory
    real = os.path.realpath(path)
    allowed = os.path.realpath(UPLOAD_DIR)
    if not real.startswith(allowed):
        return jsonify({'error': 'Access denied'}), 403
    return send_file(real, mimetype='audio/wav')


@app.route('/api/acestep/format', methods=['POST'])
def acestep_format():
    """Use LLM to enhance a prompt / lyrics."""
    data = request.get_json() or {}
    result = ace_step_client.format_input(
        prompt=data.get('prompt', ''),
        lyrics=data.get('lyrics', ''),
    )
    return jsonify(result)


# ─────────────────────────────────────────────────────────────────────────────
# BPM + KEY DETECTION
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/detect_bpm_key', methods=['POST'])
def api_detect_bpm_key():
    """Auto-detect BPM and key from a stem or file path."""
    data = request.get_json() or {}
    session_id = data.get('session_id')
    stem_index = data.get('stem_index')
    audio_path = data.get('audio_path')

    if session_id and stem_index is not None:
        sess = get_session(session_id)
        if not sess or stem_index >= len(sess['stems']):
            return jsonify({'error': 'Invalid session or stem index'}), 400
        audio_path = sess['stems'][stem_index]['upload_path']

    if not audio_path or not os.path.isfile(audio_path):
        return jsonify({'error': 'Audio file not found'}), 404

    result = bpm_key_detector.detect_both(audio_path)
    return jsonify(result)


@app.route('/api/detect_bpm_key_session', methods=['POST'])
def api_detect_bpm_key_session():
    """Auto-detect BPM and key from all stems in a session (avg/vote)."""
    data = request.get_json() or {}
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess = get_session(session_id)
    if not sess:
        return jsonify({'error': 'Session not found'}), 404

    results = []
    for stem in sess['stems']:
        path = stem.get('upload_path')
        if path and os.path.isfile(path):
            r = bpm_key_detector.detect_both(path)
            if r['bpm'] or r['key']:
                results.append(r)

    if not results:
        return jsonify({'error': 'No detectable stems'}), 400

    # Aggregate: median BPM, modal key
    bpms = [r['bpm'] for r in results if r['bpm']]
    keys = [r['key'] for r in results if r['key']]
    avg_bpm = float(np.median(bpms)) if bpms else None
    from collections import Counter
    modal_key = Counter(keys).most_common(1)[0][0] if keys else None

    return jsonify({
        'bpm': round(avg_bpm, 1) if avg_bpm else None,
        'key': modal_key,
        'time_signature': '4/4',
        'samples': len(results),
    })


# ─────────────────────────────────────────────────────────────────────────────
# STREAMING PLATFORM MASTERING
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/platforms', methods=['GET'])
def api_platforms():
    """List available streaming platform presets."""
    return jsonify({'platforms': streaming_master.get_platform_list()})


@app.route('/api/master_for_platform', methods=['POST'])
def api_master_for_platform():
    """Re-master an existing session master for a specific streaming platform."""
    data = request.get_json() or {}
    session_id = data.get('session_id')
    platform = data.get('platform', 'spotify')

    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess = get_session(session_id)
    if not sess or not sess.get('master_path'):
        return jsonify({'error': 'No master found - run /api/master first'}), 400

    try:
        audio, sr = sf.read(sess['master_path'], always_2d=False)
        result = streaming_master.master_for_platform(audio, sr, platform=platform)

        # Save platform-specific master
        out_dir = os.path.join(OUTPUT_DIR, session_id)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'master_{platform}.wav')
        sf.write(out_path, result['audio'], sr)

        sess[f'master_{platform}_path'] = out_path
        return jsonify({
            'ok': True,
            'platform': platform,
            'target_lufs': result['target_lufs'],
            'achieved_lufs': result['achieved_lufs'],
            'true_peak_db': result['achieved_true_peak_db'],
            'description': result['description'],
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/stream_platform_master/<session_id>/<platform>')
def stream_platform_master(session_id, platform):
    """Stream a platform-specific master."""
    sess = get_session(session_id)
    if not sess:
        return jsonify({'error': 'Session not found'}), 404
    path = sess.get(f'master_{platform}_path')
    if not path or not os.path.isfile(path):
        return jsonify({'error': 'Platform master not found'}), 404
    return send_file(path, mimetype='audio/wav')


# ─────────────────────────────────────────────────────────────────────────────
# REFERENCE MASTERING
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/master_to_reference', methods=['POST'])
def api_master_to_reference():
    """Master the existing mix to match a reference track."""
    if 'reference' not in request.files:
        return jsonify({'error': 'reference file required'}), 400

    session_id = request.form.get('session_id')
    eq_strength = float(request.form.get('eq_strength', 0.7))

    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess = get_session(session_id)
    if not sess or not sess.get('master_path'):
        return jsonify({'error': 'No master found - run /api/master first'}), 400

    # Save reference temporarily
    ref_file = request.files['reference']
    ref_dir = os.path.join(UPLOAD_DIR, session_id, 'reference')
    os.makedirs(ref_dir, exist_ok=True)
    ref_path = os.path.join(ref_dir, ref_file.filename.replace(' ', '_'))
    ref_file.save(ref_path)

    try:
        # Load current master
        mix_audio, mix_sr = sf.read(sess['master_path'], always_2d=False)

        # Apply reference mastering
        result = reference_master.master_to_reference(
            mix_audio, mix_sr, ref_path, eq_strength=eq_strength
        )

        # Save result
        out_dir = os.path.join(OUTPUT_DIR, session_id)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, 'master_reference.wav')
        sf.write(out_path, result['audio'], mix_sr)
        sess['master_reference_path'] = out_path

        return jsonify({
            'ok': True,
            'reference_lufs': result['reference_metrics']['lufs'],
            'original_lufs': result['original_mix_metrics']['lufs'],
            'final_lufs': result['final_metrics']['lufs'],
            'eq_gains_applied': result['eq_gains_applied'],
            'lufs_gain_db': result['lufs_gain_db'],
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/stream_reference_master/<session_id>')
def stream_reference_master(session_id):
    """Stream the reference-matched master."""
    sess = get_session(session_id)
    if not sess:
        return jsonify({'error': 'Session not found'}), 404
    path = sess.get('master_reference_path')
    if not path or not os.path.isfile(path):
        return jsonify({'error': 'Reference master not found'}), 404
    return send_file(path, mimetype='audio/wav')


# ─────────────────────────────────────────────────────────────────────────────
# CRYO-STYLE CHAIN + A/B COMPARISON ("TRIVAGO MODE")
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/api/process_compare', methods=['POST'])
def api_process_compare():
    """
    "Trivago mode" — process all stems through BOTH chains:
      1. MartinMix's existing chain (using stems that may already be processed)
      2. Cryo-Mix-style chain (new pipeline with all 6 features)

    Returns paths to both final masters for A/B comparison.
    """
    data = request.get_json() or {}
    session_id = data.get('session_id')
    platform = data.get('platform', 'spotify')

    # Cryo chain options
    cryo_opts = {
        'noise_reduce_strength': float(data.get('noise_reduce_strength', 0.6)),
        'eq_correction_strength': float(data.get('eq_correction_strength', 0.5)),
        'pitch_correct_strength': float(data.get('pitch_correct_strength', 0.4)),
        'harmony_mix': float(data.get('harmony_mix', 0.0)),
        'magic_touch_strength': float(data.get('magic_touch_strength', 0.35)),
        'key_scale': data.get('key_scale'),
    }

    if not session_id:
        return jsonify({'error': 'session_id required'}), 400

    sess = get_session(session_id)
    if not sess or not sess.get('stems'):
        return jsonify({'error': 'No stems in session'}), 400

    # ───── PART 1: MartinMix chain ─────
    # Use already-processed stems if they exist; otherwise process them now
    martin_master_path = sess.get('master_path')
    if not martin_master_path:
        # Process and master with existing MartinMix chain
        try:
            out_dir = os.path.join(OUTPUT_DIR, session_id)
            os.makedirs(out_dir, exist_ok=True)
            processed_paths = []
            for stem in sess['stems']:
                if stem.get('processed_path') and os.path.isfile(stem['processed_path']):
                    processed_paths.append(stem['processed_path'])
                elif stem.get('upload_path'):
                    # Process it with the existing chain
                    proc_out = os.path.join(out_dir, f"stem_{stem.get('index', 0)}_processed.wav")
                    try:
                        process_stem(stem['upload_path'], proc_out, stem.get('stem_type') or 'instrument')
                        if os.path.isfile(proc_out):
                            processed_paths.append(proc_out)
                            stem['processed_path'] = proc_out
                    except Exception as pe:
                        print(f"[compare] process_stem failed for {stem.get('upload_path')}: {pe}")

            if processed_paths:
                martin_master_path = os.path.join(out_dir, 'master_martin.wav')
                master_mix(processed_paths, martin_master_path)
                sess['master_path'] = martin_master_path
        except Exception as e:
            print(f"[compare] MartinMix chain failed: {e}")

    # Apply platform-specific finishing to MartinMix master
    martin_metrics = {}
    if martin_master_path and os.path.isfile(martin_master_path):
        try:
            ma_audio, ma_sr = sf.read(martin_master_path, always_2d=False)
            ma_result = streaming_master.master_for_platform(ma_audio, ma_sr, platform=platform)
            out_dir = os.path.join(OUTPUT_DIR, session_id)
            os.makedirs(out_dir, exist_ok=True)
            martin_platform_path = os.path.join(out_dir, f'master_martin_{platform}.wav')
            sf.write(martin_platform_path, ma_result['audio'], ma_sr)
            sess[f'master_martin_{platform}_path'] = martin_platform_path
            martin_metrics = {
                'lufs': ma_result['achieved_lufs'],
                'true_peak_db': ma_result['achieved_true_peak_db'],
                'platform': platform,
            }
        except Exception as e:
            print(f"[compare] MartinMix platform finishing failed: {e}")

    # ───── PART 2: Cryo-style chain ─────
    cryo_master_path = None
    cryo_metrics = {}
    try:
        stem_paths = []
        for stem in sess['stems']:
            path = stem.get('upload_path')
            stype = stem.get('stem_type', 'instrument')
            if path and os.path.isfile(path):
                stem_paths.append((path, stype))

        result = cryo_chain.process_full_cryo_chain(
            stem_paths, sr_target=44100, platform=platform, options=cryo_opts
        )

        if 'error' not in result:
            out_dir = os.path.join(OUTPUT_DIR, session_id)
            os.makedirs(out_dir, exist_ok=True)
            cryo_master_path = os.path.join(out_dir, f'master_cryo_{platform}.wav')
            sf.write(cryo_master_path, result['master_audio'], result['sample_rate'])
            sess[f'master_cryo_{platform}_path'] = cryo_master_path
            cryo_metrics = {
                'lufs': result['achieved_lufs'],
                'true_peak_db': result['true_peak_db'],
                'platform': platform,
                'description': result['description'],
            }
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[compare] Cryo chain failed: {e}")

    return jsonify({
        'martin': {
            'available': martin_master_path is not None,
            'stream_url': f'/api/stream_martin_master_compare/{session_id}/{platform}' if martin_master_path else None,
            'metrics': martin_metrics,
        },
        'cryo': {
            'available': cryo_master_path is not None,
            'stream_url': f'/api/stream_cryo_master_compare/{session_id}/{platform}' if cryo_master_path else None,
            'metrics': cryo_metrics,
        },
        'platform': platform,
    })


@app.route('/api/stream_martin_master_compare/<session_id>/<platform>')
def stream_martin_master_compare(session_id, platform):
    sess = get_session(session_id)
    if not sess:
        return jsonify({'error': 'Session not found'}), 404
    path = sess.get(f'master_martin_{platform}_path')
    if not path or not os.path.isfile(path):
        return jsonify({'error': 'MartinMix master not found'}), 404
    return send_file(path, mimetype='audio/wav')


@app.route('/api/stream_cryo_master_compare/<session_id>/<platform>')
def stream_cryo_master_compare(session_id, platform):
    sess = get_session(session_id)
    if not sess:
        return jsonify({'error': 'Session not found'}), 404
    path = sess.get(f'master_cryo_{platform}_path')
    if not path or not os.path.isfile(path):
        return jsonify({'error': 'Cryo master not found'}), 404
    return send_file(path, mimetype='audio/wav')


@app.route('/api/cryo_features', methods=['GET'])
def api_cryo_features():
    """List available Cryo-Mix-style features and their defaults."""
    return jsonify({
        'features': [
            {'id': 'audio_cleaner', 'name': 'Audio Cleaner', 'description': 'AI noise reduction (spectral gating)'},
            {'id': 'auto_eq_correction', 'name': 'Auto EQ Correction', 'description': 'Subtractive EQ vs target curves'},
            {'id': 'pitch_correction', 'name': 'Auto Pitch Correction', 'description': 'Auto-tune style snap to scale'},
            {'id': 'harmony_engine', 'name': 'Harmony Engine', 'description': 'Generate pitch-shifted harmonies'},
            {'id': 'magic_touch', 'name': 'Magic Touch', 'description': 'Auto-detect pauses, add reverse reverb swells'},
            {'id': 'platform_master', 'name': 'Platform Master', 'description': 'Streaming-optimized loudness'},
        ],
    })


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("╔═══════════════════════════════════════════╗")
    print("║   MartinMix Studio v10  •  localhost:5001 ║")
    print("╚═══════════════════════════════════════════╝")
    app.run(debug=False, port=5001, threaded=True)
