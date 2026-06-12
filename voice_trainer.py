"""
MartinMix Studio v10 — Voice Training Module
voice_trainer.py

Trains a voice model from Martin's vocal stems, then uses it to:
  - Generate background harmonies in his voice
  - Synthesize new vocal lines at specified octaves/keys
  - Add Billie Eilish-style close harmonies

Tech stack:
  Phase 1 (v10.0) — Spectral voice profiling + pitch-shifted synthesis
    No ML required. Uses librosa + pyworld for formant analysis.
    Lower quality but works immediately.

  Phase 2 (v10.1) — RVC (Retrieval-based Voice Conversion)
    ML-based. Requires: pip install rvc-python torch
    Produces genuinely voice-cloned results.
    Runs on Apple Silicon via MPS backend.

Nova integration:
  "Use my trained voice to add background harmonies to the chorus at a third above"
  → extract stem pitch contour → shift to target interval → voice convert → return new stem
"""

import os
import json
import glob
import hashlib
import numpy as np
import soundfile as sf
import librosa
import librosa.effects
from datetime import datetime

# Optional ML dependencies
try:
    import pyworld as pw
    PYWORLD_AVAILABLE = True
except ImportError:
    PYWORLD_AVAILABLE = False
    print("pyworld not installed — run: pip install pyworld --break-system-packages")

try:
    from rvc_python.infer import RVCInference
    RVC_AVAILABLE = True
except ImportError:
    RVC_AVAILABLE = False

VOICE_MODELS_DIR = os.path.join(os.path.dirname(__file__), 'voice_models')
ARTIST_PROFILE_PATH = os.path.join(os.path.dirname(__file__), 'artist_profile.json')


# ─────────────────────────────────────────────────────────────────────────────
# ARTIST PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def load_artist_profile():
    if os.path.exists(ARTIST_PROFILE_PATH):
        with open(ARTIST_PROFILE_PATH) as f:
            return json.load(f)
    return {}

def save_artist_profile(profile):
    with open(ARTIST_PROFILE_PATH, 'w') as f:
        json.dump(profile, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# VOICE ANALYSIS — build a fingerprint from vocal stems
# ─────────────────────────────────────────────────────────────────────────────

VOCAL_STEM_TYPES = {'lead_vocal', 'harmony_vocal', 'adlib_vocal', 'background_vocal', 'vocal_auto'}

def analyze_vocal_stem(audio_path, sr=22050):
    """
    Extract voice characteristics from a single stem.
    Returns a fingerprint dict.
    """
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)

        # Pitch (f0) analysis — yin is ~10x faster than pyin with comparable accuracy
        fmin_hz = librosa.note_to_hz('C2')
        fmax_hz = librosa.note_to_hz('C7')
        f0 = librosa.yin(audio, fmin=fmin_hz, fmax=fmax_hz, sr=sr)
        voiced_flag = (f0 > fmin_hz * 0.9) & (f0 < fmax_hz * 1.1)
        voiced_f0 = f0[voiced_flag]

        pitch_data = {}
        if len(voiced_f0) > 20:
            pitch_data = {
                'median_hz':     float(np.nanmedian(voiced_f0)),
                'min_hz':        float(np.nanmin(voiced_f0)),
                'max_hz':        float(np.nanmax(voiced_f0)),
                'range_semitones': float(12 * np.log2(np.nanmax(voiced_f0) / (np.nanmin(voiced_f0) + 1e-10))),
                'stability':     float(1.0 - min(np.nanstd(voiced_f0) / (np.nanmedian(voiced_f0) + 1e-10), 1.0)),
                'voiced_pct':    float(np.mean(voiced_flag) * 100) if voiced_flag is not None else 0,
                'median_note':   librosa.hz_to_note(float(np.nanmedian(voiced_f0))),
            }

        # Vibrato detection (f0 oscillation rate and depth)
        vibrato = {}
        if len(voiced_f0) > 50:
            f0_smooth = np.convolve(voiced_f0, np.ones(10)/10, mode='same')
            f0_residual = voiced_f0 - f0_smooth
            vibrato = {
                'depth_cents': float(np.std(f0_residual) * 100 / (np.mean(voiced_f0) + 1e-10)),
                'detected':    bool(np.std(f0_residual) > 2),
            }

        # Spectral features (timbre fingerprint)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))
        spectral_rolloff  = float(np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr)))

        # Head vs chest voice detection (rough: head voice = higher centroid)
        head_voice_threshold = 800  # Hz centroid
        voice_register = 'head' if spectral_centroid > head_voice_threshold else 'chest'

        return {
            'path':              audio_path,
            'pitch':             pitch_data,
            'vibrato':           vibrato,
            'mfcc_mean':         mfcc.mean(axis=1).tolist(),
            'spectral_centroid': spectral_centroid,
            'spectral_rolloff':  spectral_rolloff,
            'voice_register':    voice_register,
            'duration_s':        len(audio) / sr,
        }
    except Exception as e:
        return {'path': audio_path, 'error': str(e)}


VOCAL_KEYWORDS = ['vocal', 'vox', 'voice', 'lead', 'verse', 'chorus', 'bridge']

# Filename patterns that suggest a non-primary-lead vocal (collaborator / backing)
COLLAB_KEYWORDS = ['background', 'backing', 'bg_', 'back_', 'seconday', 'secondary',
                   'second_', 'tertiar', 'tritieary', 'third_', 'harmony', 'natalie',
                   'choir', 'adlib', 'ad_lib', 'ad lib']

# Only use lead/solo vocal stem types for training — not harmonies or backgrounds
LEAD_VOCAL_TYPES = {'lead_vocal', 'vocal_auto'}


def _is_collab_file(filename):
    """Return True if the filename suggests this is a background/collaborator vocal."""
    fn = filename.lower()
    return any(k in fn for k in COLLAB_KEYWORDS)


def collect_vocal_stems(projects_dir, outputs_dir):
    """
    Find all LEAD vocal stems across all sessions.
    Excludes background, harmony, secondary, and backing vocals
    to keep the voice model specific to the primary artist.

    Searches in priority order:
      1. session.json files — authoritative stem_type classification
      2. uploads/ directory — catches unprocessed/unanalyzed stems by filename
      3. outputs/ directory — processed stems by name pattern (legacy)
      4. projects/ directory — any copied WAVs
    """
    stems = []
    base_dir = os.path.dirname(outputs_dir)
    uploads_dir = os.path.join(base_dir, 'uploads')

    # 1. Read all session.json files — best source (has stem_type + paths)
    for session_json in glob.glob(os.path.join(outputs_dir, '**', 'session.json'), recursive=True):
        try:
            with open(session_json) as f:
                sess = json.load(f)
            for stem in sess.get('stems', []):
                if stem.get('ai_generated'):
                    continue
                stype = stem.get('stem_type') or ''
                fname = (stem.get('original_filename') or '')
                # Only collect lead vocal types from session.json
                if stype not in LEAD_VOCAL_TYPES:
                    continue
                if _is_collab_file(fname):
                    continue
                path = stem.get('processed_path') or stem.get('upload_path')
                if path and os.path.exists(path):
                    stems.append(path)
        except Exception:
            pass

    # 2. Search uploads/ for vocal-named files (catches unprocessed/unanalyzed uploads)
    if os.path.exists(uploads_dir):
        for wav in glob.glob(os.path.join(uploads_dir, '**', '*.wav'), recursive=True):
            bn = os.path.basename(wav)
            if any(k in bn.lower() for k in VOCAL_KEYWORDS) and not _is_collab_file(bn):
                stems.append(wav)

    # 3. Legacy: processed lead vocal stems in outputs
    for pattern in ['*[Vv]ocal*processed*.wav', '*[Ll]ead*processed*.wav']:
        for wav in glob.glob(os.path.join(outputs_dir, '**', pattern), recursive=True):
            if not _is_collab_file(os.path.basename(wav)):
                stems.append(wav)

    # 4. Projects directory — lead vocal named files only
    for wav in glob.glob(os.path.join(projects_dir, '**', '*.wav'), recursive=True):
        bn = os.path.basename(wav)
        if any(k in bn.lower() for k in VOCAL_KEYWORDS) and not _is_collab_file(bn):
            stems.append(wav)

    # Deduplicate by content hash (first 64KB) — prevents copies in different folders from inflating count
    seen = set()
    unique = []
    for p in stems:
        try:
            h = hashlib.md5(open(p, 'rb').read(65536)).hexdigest()
        except Exception:
            h = p
        if h not in seen:
            seen.add(h)
            unique.append(p)
    return unique


# ─────────────────────────────────────────────────────────────────────────────
# VOICE PROFILE BUILDER
# ─────────────────────────────────────────────────────────────────────────────

VOICE_PROFILE_MODEL_PATH = os.path.join(VOICE_MODELS_DIR, 'joshua_martin', 'voice_model.json')


def build_voice_model(stems_analyzed):
    """
    Aggregate stem fingerprints into a unified voice model.
    This is the Phase 1 model — no ML, pure spectral analysis.
    """
    valid = [s for s in stems_analyzed if 'error' not in s and s.get('pitch')]

    if not valid:
        return None

    all_medians  = [s['pitch']['median_hz']    for s in valid if s['pitch'].get('median_hz')]
    all_mins     = [s['pitch']['min_hz']       for s in valid if s['pitch'].get('min_hz')]
    all_maxes    = [s['pitch']['max_hz']       for s in valid if s['pitch'].get('max_hz')]
    all_mfcc     = np.array([s['mfcc_mean']   for s in valid])
    vibrato_data = [s['vibrato']              for s in valid if s.get('vibrato', {}).get('detected')]
    registers    = [s['voice_register']       for s in valid]

    confidence = min(len(valid) / 20.0, 1.0)  # 100% after 20 stems

    model = {
        'version':           '1.0',
        'artist':            'Joshua Martin',
        'built_at':          datetime.now().isoformat(),
        'stems_used':        len(valid),
        'confidence':        round(confidence, 2),
        'ready_for_synthesis': confidence >= 0.5,
        'pitch': {
            'median_hz':       float(np.median(all_medians)) if all_medians else None,
            'median_note':     librosa.hz_to_note(float(np.median(all_medians))) if all_medians else None,
            'range_low_hz':    float(np.min(all_mins))  if all_mins  else None,
            'range_low_note':  librosa.hz_to_note(float(np.min(all_mins)))  if all_mins  else None,
            'range_high_hz':   float(np.max(all_maxes)) if all_maxes else None,
            'range_high_note': librosa.hz_to_note(float(np.max(all_maxes))) if all_maxes else None,
        },
        'timbre': {
            'mfcc_mean':       all_mfcc.mean(axis=0).tolist() if len(all_mfcc) > 0 else [],
            'mfcc_std':        all_mfcc.std(axis=0).tolist()  if len(all_mfcc) > 0 else [],
        },
        'vibrato': {
            'present':         len(vibrato_data) > 0,
            'avg_depth_cents': float(np.mean([v['depth_cents'] for v in vibrato_data])) if vibrato_data else 0,
        },
        'register': {
            'primary':        max(set(registers), key=registers.count) if registers else 'mixed',
            'head_pct':       round(registers.count('head') / len(registers) * 100) if registers else 0,
            'chest_pct':      round(registers.count('chest') / len(registers) * 100) if registers else 0,
        },
    }
    return model


def train_voice_model(projects_dir, outputs_dir, progress_callback=None):
    """
    Main training entry point.
    1. Collect all vocal stems
    2. Analyze each
    3. Build unified model
    4. Save to disk
    Returns: model dict
    """
    os.makedirs(os.path.dirname(VOICE_PROFILE_MODEL_PATH), exist_ok=True)

    if progress_callback: progress_callback('Collecting vocal stems...')
    stems = collect_vocal_stems(projects_dir, outputs_dir)

    if not stems:
        return {
            'error': 'No vocal stems found.',
            'detail': 'Upload stems with "vocal", "lead", "vox", "voice", "verse", "chorus", or "bridge" in the filename, then click Train.',
            'stems_found': 0,
        }

    if progress_callback: progress_callback(f'Found {len(stems)} vocal stems — analyzing...')
    analyzed = []
    for i, path in enumerate(stems):
        if progress_callback:
            progress_callback(f'Analyzing stem {i+1}/{len(stems)}...')
        result = analyze_vocal_stem(path)
        analyzed.append(result)

    if progress_callback: progress_callback('Building voice model...')
    model = build_voice_model(analyzed)

    if model:
        model['stems_found'] = len(stems)
        with open(VOICE_PROFILE_MODEL_PATH, 'w') as f:
            json.dump(model, f, indent=2)

        # Update artist profile
        profile = load_artist_profile()
        profile['voice_training'] = {
            'status':         'trained',
            'confidence':     model['confidence'],
            'stems_analyzed': model['stems_used'],
            'last_trained':   model['built_at'],
            'model_path':     VOICE_PROFILE_MODEL_PATH,
            'ready':          model['ready_for_synthesis'],
        }
        save_artist_profile(profile)
        return model
    else:
        return {
            'error': 'Could not extract pitch from any stem.',
            'detail': f'Found {len(stems)} file(s) but none had detectable vocal pitch. Make sure files contain sung vocals, not instrumental.',
            'stems_found': len(stems),
        }


def load_voice_model():
    if os.path.exists(VOICE_PROFILE_MODEL_PATH):
        with open(VOICE_PROFILE_MODEL_PATH) as f:
            return json.load(f)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# VOICE SYNTHESIS — generate new vocal lines in Martin's voice
# ─────────────────────────────────────────────────────────────────────────────

def synthesize_harmony(
    source_vocal_path,
    output_path,
    interval_semitones=7,      # 7 = fifth above, -12 = octave below, 4 = third above
    blend=0.45,                # lowered from 0.8 — master_mix handles final level balance
    voice_model=None,
    sr=44100
):
    """
    Phase 1 synthesis: pitch-shift a vocal stem to create a harmony,
    then apply voice timbre matching from the trained model.

    interval_semitones:
      +3  = minor third above
      +4  = major third above
      +7  = fifth above
      -12 = octave below
      +12 = octave above
    """
    if voice_model is None:
        voice_model = load_voice_model()
    if voice_model is None:
        raise RuntimeError("No voice model trained yet. Run train_voice_model() first.")

    audio, file_sr = sf.read(source_vocal_path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)

    # Pitch shift to target interval
    harmony = librosa.effects.pitch_shift(audio, sr=sr, n_steps=float(interval_semitones))

    # Lock to exact original length — pitch_shift can drift by a few samples
    original_len = len(audio)
    if len(harmony) > original_len:
        harmony = harmony[:original_len]
    elif len(harmony) < original_len:
        harmony = np.pad(harmony, (0, original_len - len(harmony)), mode='constant')

    # Apply light timbre coloring from voice model (MFCC-based spectral envelope)
    # This keeps it sounding like Martin even when shifted
    if voice_model.get('timbre', {}).get('mfcc_mean'):
        target_mfcc = np.array(voice_model['timbre']['mfcc_mean'])
        current_mfcc = librosa.feature.mfcc(y=harmony, sr=sr, n_mfcc=20).mean(axis=1)
        diff = target_mfcc - current_mfcc
        # Apply subtle spectral tilt (simplified timbre transfer)
        D = librosa.stft(harmony)
        mag, phase = np.abs(D), np.angle(D)
        freqs = librosa.fft_frequencies(sr=sr)
        tilt = np.interp(freqs, np.linspace(0, sr/2, 20), np.clip(1 + diff[:20]*0.01, 0.8, 1.2))
        mag_adjusted = mag * tilt[:, np.newaxis]
        harmony = librosa.istft(mag_adjusted * np.exp(1j * phase), length=len(audio))

    # Gentle blend with original for naturalness
    harmony = harmony * blend

    # Stereo output
    sf.write(output_path, np.stack([harmony, harmony]).T, sr)
    return output_path


def generate_harmony_from_nova_instruction(
    source_stem_path,
    output_path,
    instruction,          # e.g. "octave below", "third above", "fifth above in minor key"
    voice_model=None,
):
    """
    Parse Nova's natural language harmony instruction and synthesize.
    Returns: (output_path, description)
    """
    instruction = instruction.lower()

    # Parse interval
    semitones = 7  # default: fifth above
    if 'octave below' in instruction or 'octave down' in instruction:
        semitones = -12
    elif 'octave above' in instruction or 'octave up' in instruction:
        semitones = 12
    elif 'two octaves below' in instruction:
        semitones = -24
    elif 'minor third above' in instruction:
        semitones = 3
    elif 'major third above' in instruction or 'third above' in instruction:
        semitones = 4
    elif 'minor third below' in instruction or 'third below' in instruction:
        semitones = -3
    elif 'fourth above' in instruction or 'fourth' in instruction:
        semitones = 5
    elif 'fifth above' in instruction or 'fifth' in instruction:
        semitones = 7
    elif 'sixth above' in instruction:
        semitones = 9
    elif 'unison' in instruction:
        semitones = 0
    elif 'billie' in instruction or 'close' in instruction:
        semitones = -2  # very close harmony, slightly below

    # Generate
    synthesize_harmony(
        source_vocal_path=source_stem_path,
        output_path=output_path,
        interval_semitones=semitones,
        voice_model=voice_model,
    )

    notes = {
        -24: 'two octaves below',
        -12: 'one octave below',
        -3:  'minor third below',
        0:   'unison (doubled)',
        3:   'minor third above',
        4:   'major third above',
        5:   'perfect fourth above',
        7:   'perfect fifth above',
        9:   'major sixth above',
        12:  'one octave above',
    }
    desc = notes.get(semitones, f'{semitones} semitones from original')
    return output_path, desc


# ─────────────────────────────────────────────────────────────────────────────
# STATUS
# ─────────────────────────────────────────────────────────────────────────────

def get_training_status():
    """Returns current training status for the UI."""
    model = load_voice_model()
    profile = load_artist_profile()
    training = profile.get('voice_training', {})

    if not model:
        return {
            'status': 'untrained',
            'message': 'No voice model yet. Feed me vocal stems to start learning your voice.',
            'confidence': 0.0,
            'ready': False,
        }

    confidence = model.get('confidence', 0.0)
    stems = model.get('stems_used', 0)

    if confidence < 0.3:
        msg = f"Early learning — analyzed {stems} stems. Need more sessions to build confidence."
    elif confidence < 0.6:
        msg = f"Learning your voice — {stems} stems analyzed. Getting better."
    elif confidence < 0.9:
        msg = f"Voice model ready — {stems} stems, {round(confidence*100)}% confident. Can generate harmonies."
    else:
        msg = f"Fully trained — {stems} stems, {round(confidence*100)}% confident. I know your voice well."

    return {
        'status':      'trained',
        'message':     msg,
        'confidence':  confidence,
        'stems_used':  stems,
        'ready':       model.get('ready_for_synthesis', False),
        'pitch_range': f"{model['pitch'].get('range_low_note','?')} – {model['pitch'].get('range_high_note','?')}",
        'vibrato':     model.get('vibrato', {}).get('present', False),
        'built_at':    model.get('built_at', ''),
        'rvc_available': RVC_AVAILABLE,
    }
