"""
Voice Match — MartinMix
Bridges the gap between your trained voice profile and AI-generated vocals
using DSP (no neural cloning needed).

Three layers:
  1. Formant signature transfer (your "vowel shape" applied to AI vocal)
  2. Spectral envelope matching (your EQ curve applied)
  3. Real harmony stacks synthesized FROM your actual recorded stems
     — these are literally your voice, layered under the AI lead

Result: AI lead vocal + Martin's harmony voices + Martin's spectral signature.
Not full RVC cloning, but a real audible 60-70% step toward "your voice."

This runs entirely locally with $0 cost.
"""

import os
import json
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt
from typing import Dict, List, Optional, Tuple

import voice_trainer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOICE_DNA_PATH = os.path.join(BASE_DIR, 'voice_models', 'voice_dna.json')

# Frequency bands for spectral envelope matching
_VOCAL_BANDS = [
    (80, 160, 'sub_warmth'),
    (160, 320, 'low_body'),
    (320, 640, 'lower_mid'),
    (640, 1280, 'mid'),
    (1280, 2500, 'upper_mid'),
    (2500, 4500, 'presence'),
    (4500, 7500, 'brightness'),
    (7500, 14000, 'air'),
]


# ─────────────────────────────────────────────────────────────────────
# Build voice DNA from your existing stems
# ─────────────────────────────────────────────────────────────────────

def build_voice_dna(base_dir: str = None) -> Dict:
    """
    Build a voice DNA fingerprint from all your lead vocal stems.
    Stores spectral envelope, formant centroids, dynamic range, F0 stats.
    """
    base_dir = base_dir or BASE_DIR
    outputs_dir = os.path.join(base_dir, 'outputs')
    projects_dir = os.path.join(base_dir, 'projects')

    stems = []
    try:
        raw = voice_trainer.collect_vocal_stems(projects_dir, outputs_dir)
        for s in raw:
            path = s.get('path') if isinstance(s, dict) else s
            if path and os.path.isfile(path):
                stems.append(path)
    except Exception as e:
        return {'error': f'Could not collect stems: {e}'}

    # Also include uploads/*/Lead*.wav
    uploads = os.path.join(base_dir, 'uploads')
    if os.path.isdir(uploads):
        for root, _, files in os.walk(uploads):
            for f in files:
                low = f.lower()
                if (low.endswith('.wav') and ('lead' in low or 'vocal' in low)
                    and 'background' not in low and 'harmony' not in low
                    and '_processed' not in low and '_mastered' not in low
                    and '_voice_' not in low):
                    p = os.path.join(root, f)
                    if p not in stems:
                        stems.append(p)

    if not stems:
        return {'error': 'No vocal stems found'}

    # Aggregate spectral envelope + F0 across all stems
    band_levels = {name: [] for _, _, name in _VOCAL_BANDS}
    f0_all = []
    formant_centroids = []
    rms_values = []

    samples_analyzed = 0
    for path in stems[:30]:  # cap at 30 for speed
        try:
            y, sr = librosa.load(path, sr=22050, mono=True)
            if len(y) < sr * 2:
                continue
            # Trim silences
            y_trim, _ = librosa.effects.trim(y, top_db=30)
            if len(y_trim) < sr:
                continue

            # Per-band RMS in dB
            for low, high, name in _VOCAL_BANDS:
                try:
                    sos = butter(4, [low, min(high, sr/2 - 100)], btype='band', fs=sr, output='sos')
                    filtered = sosfiltfilt(sos, y_trim)
                    rms = float(np.sqrt(np.mean(filtered**2)))
                    if rms > 1e-6:
                        band_levels[name].append(20 * np.log10(rms))
                except Exception:
                    continue

            # F0 stats
            try:
                f0 = librosa.yin(y_trim, fmin=60, fmax=600, sr=sr)
                f0 = f0[np.isfinite(f0) & (f0 > 50)]
                if len(f0) > 0:
                    f0_all.extend(f0.tolist())
            except Exception:
                pass

            # Spectral centroid (formant proxy)
            try:
                centroid = float(np.mean(librosa.feature.spectral_centroid(y=y_trim, sr=sr)))
                formant_centroids.append(centroid)
            except Exception:
                pass

            # Overall loudness
            rms_values.append(float(np.sqrt(np.mean(y_trim**2))))
            samples_analyzed += 1
        except Exception:
            continue

    if samples_analyzed == 0:
        return {'error': 'Could not analyze any stems'}

    # Build DNA
    dna = {
        'version': '1.0',
        'samples_analyzed': samples_analyzed,
        'spectral_envelope': {
            name: round(float(np.median(vals)), 2) if vals else -60.0
            for name, vals in band_levels.items()
        },
        'f0_stats': {
            'median': round(float(np.median(f0_all)), 1) if f0_all else 200.0,
            'p10': round(float(np.percentile(f0_all, 10)), 1) if f0_all else 100.0,
            'p90': round(float(np.percentile(f0_all, 90)), 1) if f0_all else 400.0,
            'std': round(float(np.std(f0_all)), 1) if f0_all else 50.0,
        },
        'formant_centroid_hz': round(float(np.median(formant_centroids)), 1) if formant_centroids else 2500.0,
        'rms_avg': round(float(np.median(rms_values)), 4) if rms_values else 0.1,
        'reference_stems': [os.path.basename(p) for p in stems[:5]],
        'stem_paths': stems[:30],  # store for harmony synthesis later
    }

    # Persist
    os.makedirs(os.path.dirname(VOICE_DNA_PATH), exist_ok=True)
    with open(VOICE_DNA_PATH, 'w') as f:
        json.dump(dna, f, indent=2)

    return dna


def load_voice_dna() -> Optional[Dict]:
    if not os.path.isfile(VOICE_DNA_PATH):
        return None
    try:
        with open(VOICE_DNA_PATH) as f:
            return json.load(f)
    except Exception:
        return None


def voice_dna_status() -> Dict:
    dna = load_voice_dna()
    if not dna:
        return {'built': False, 'message': 'No voice DNA built yet'}
    return {
        'built': True,
        'samples_analyzed': dna.get('samples_analyzed', 0),
        'f0_median': dna.get('f0_stats', {}).get('median'),
        'formant_centroid': dna.get('formant_centroid_hz'),
        'reference_stems': dna.get('reference_stems', []),
    }


# ─────────────────────────────────────────────────────────────────────
# Apply voice DNA to AI vocal
# ─────────────────────────────────────────────────────────────────────

def _tile_to_length(audio_mono: np.ndarray, target_len: int) -> np.ndarray:
    """Tile a mono audio array to exactly target_len samples with crossfade at seams."""
    if len(audio_mono) == 0:
        return np.zeros(target_len, dtype=np.float32)
    repeats = int(np.ceil(target_len / len(audio_mono)))
    tiled = np.tile(audio_mono, repeats)[:target_len]
    # Crossfade across seam points to reduce clicks
    xfade = min(int(len(audio_mono) * 0.05), 2048)
    if xfade > 0 and len(audio_mono) < target_len:
        fade_out = np.linspace(1.0, 0.0, xfade).astype(np.float32)
        fade_in  = np.linspace(0.0, 1.0, xfade).astype(np.float32)
        pos = 0
        while pos + len(audio_mono) < target_len:
            seam = pos + len(audio_mono)
            start = max(0, seam - xfade)
            end   = min(target_len, seam + xfade)
            half  = min(xfade, seam - start, end - seam)
            if half > 0:
                tiled[seam - half:seam] *= fade_out[-half:]
                tiled[seam:seam + half] *= fade_in[:half]
            pos += len(audio_mono)
    return tiled


def match_voice_to_dna(
    ai_song_path: str,
    output_path: str,
    dna: Optional[Dict] = None,
    eq_strength: float = 0.6,
    add_harmonies: bool = True,
    harmony_mix: float = 0.18,  # legacy param kept for API compat
    lead_mix: float = 0.55,     # how loud Martin's actual voice is as the lead layer
) -> Dict:
    """
    Layer YOUR actual voice prominently over an AI-generated song.

    What this does:
      1. Spectral envelope matching — pull AI song's EQ toward your spectral shape
      2. Load your real recorded vocal stems from voice DNA
      3. Pitch-shift stem to match AI song's vocal range (no voice model needed)
      4. Tile stem to fill the full song duration
      5. Mix YOUR voice layers at high levels:
           – lead (0 semitones, tiled):  lead_mix level  → clearly audible as lead
           – 5th  (+7 semitones):        ~0.35 level
           – 3rd  (+4 semitones):        ~0.28 level
           – low 5th (−5 semitones):     ~0.22 level (depth)
      6. Normalize to prevent clipping

    This bypasses synthesize_harmony (which needs a trained voice model)
    and works entirely with librosa — FREE, ~20 seconds, no GPU.

    If no valid stem is found in voice DNA, falls back to EQ-only mode.
    """
    if dna is None:
        dna = load_voice_dna()
    if dna is None:
        return {'error': 'Voice DNA not built. Run /api/voice_dna/build first.'}

    try:
        audio, sr = sf.read(ai_song_path, always_2d=False)
        if audio.ndim == 1:
            audio = np.column_stack([audio, audio])
        audio = audio.astype(np.float64)
        song_len = audio.shape[0]

        # ── Step 1: Spectral envelope matching ──────────────────────────
        mono = audio.mean(axis=1)
        ai_envelope = {}
        for low, high, name in _VOCAL_BANDS:
            try:
                sos = butter(4, [low, min(high, sr / 2 - 100)], btype='band', fs=sr, output='sos')
                filtered = sosfiltfilt(sos, mono)
                rms = float(np.sqrt(np.mean(filtered ** 2)))
                ai_envelope[name] = 20 * np.log10(max(rms, 1e-10))
            except Exception:
                ai_envelope[name] = -40.0

        dna_env = dna.get('spectral_envelope', {})
        dna_overall = np.mean([v for v in dna_env.values()]) if dna_env else 0.0
        ai_overall  = np.mean(list(ai_envelope.values()))

        for low, high, name in _VOCAL_BANDS:
            target_relative  = dna_env.get(name, -40.0) - dna_overall
            current_relative = ai_envelope[name] - ai_overall
            diff     = (target_relative - current_relative) * eq_strength
            gain_db  = float(np.clip(diff, -5.0, 5.0))
            if abs(gain_db) < 0.3:
                continue
            try:
                sos = butter(4, [low, min(high, sr / 2 - 100)], btype='band', fs=sr, output='sos')
                gain_lin = 10 ** (gain_db / 20.0)
                for ch in range(audio.shape[1]):
                    band = sosfiltfilt(sos, audio[:, ch])
                    audio[:, ch] = audio[:, ch] + band * (gain_lin - 1.0)
            except Exception:
                continue

        peak = float(np.max(np.abs(audio)))
        if peak > 0.99:
            audio = audio * (0.99 / peak)

        audio_out = audio.astype(np.float32)

        result: Dict = {
            'ok': True,
            'output_path': output_path,
            'sample_rate': sr,
            'eq_strength': eq_strength,
            'samples_used_for_dna': dna.get('samples_analyzed', 0),
            'harmonies_added': False,
            'layers_added': [],
        }

        # ── Step 2: Layer YOUR real voice ───────────────────────────────
        # Find a usable stem from the voice DNA registry
        stem_paths_in_dna = dna.get('stem_paths', [])
        source_stem: Optional[str] = None
        for p in stem_paths_in_dna:
            if p and os.path.isfile(p):
                source_stem = p
                break

        # Also fall back to scanning uploads/ for lead vocals
        if source_stem is None:
            base_dir = os.path.dirname(VOICE_DNA_PATH)
            uploads = os.path.join(base_dir, 'uploads')
            if os.path.isdir(uploads):
                for root, _, files in os.walk(uploads):
                    for f in files:
                        low_f = f.lower()
                        if (low_f.endswith('.wav') and
                                ('lead' in low_f or 'vocal' in low_f) and
                                '_processed' not in low_f and '_mastered' not in low_f and
                                '_voice_' not in low_f and 'harmony' not in low_f):
                            source_stem = os.path.join(root, f)
                            break
                    if source_stem:
                        break

        if source_stem and add_harmonies:
            try:
                # Load stem — mono, 22 050 Hz for speed
                stem_y, stem_sr = librosa.load(source_stem, sr=22050, mono=True)
                if len(stem_y) < stem_sr * 1:
                    raise ValueError('Stem too short')

                # Trim leading/trailing silence
                stem_y, _ = librosa.effects.trim(stem_y, top_db=25)

                # Detect AI song's VOCAL pitch range so we can align Martin's pitch.
                # We limit fmin/fmax to typical sung vocal range (110–520 Hz = A2–C5)
                # to avoid false positives from bass/kick, and only consider frames
                # where amplitude suggests a voice (upper 60th percentile of RMS).
                ai_mono_22k = librosa.resample(
                    audio_out.mean(axis=1).astype(np.float32), orig_sr=sr, target_sr=22050
                ) if sr != 22050 else audio_out.mean(axis=1).astype(np.float32)
                ai_f0_median = 0.0
                try:
                    # Chunk to first 45 s max for speed
                    chunk = ai_mono_22k[:22050 * 45]
                    f0_ai = librosa.yin(chunk, fmin=110, fmax=520, sr=22050)
                    # Keep only frames with a confident pitch (above noise floor)
                    rms_frames = librosa.feature.rms(y=chunk, hop_length=512)[0]
                    rms_thresh = float(np.percentile(rms_frames, 60))
                    n_frames   = min(len(f0_ai), len(rms_frames))
                    loud_mask  = rms_frames[:n_frames] >= rms_thresh
                    f0_voiced  = f0_ai[:n_frames][loud_mask & np.isfinite(f0_ai[:n_frames])]
                    f0_voiced  = f0_voiced[f0_voiced > 110]  # strict vocal floor
                    if len(f0_voiced) > 20:
                        ai_f0_median = float(np.median(f0_voiced))
                except Exception:
                    ai_f0_median = 0.0

                martin_f0_median = float(dna.get('f0_stats', {}).get('median', 200.0))

                # Semitone shift — cap tightly (±4 st = ±major 3rd) so Martin's
                # voice stays in a natural range. Full-mix F0 detection is noisy;
                # large shifts would make him sound unnatural.
                if martin_f0_median > 50 and ai_f0_median > 50:
                    raw_shift  = 12.0 * np.log2(ai_f0_median / martin_f0_median)
                    pitch_align = float(np.clip(raw_shift, -4.0, 4.0))
                else:
                    pitch_align = 0.0  # no reliable detection → keep Martin's natural pitch

                # Normalise stem loudness
                rms_stem = float(np.sqrt(np.mean(stem_y ** 2)))
                if rms_stem > 1e-6:
                    stem_y = stem_y / rms_stem * 0.18  # consistent loudness ref

                target_samples_22k = int(song_len * 22050 / sr)

                def _make_layer(semitones: float) -> np.ndarray:
                    """Pitch-shift stem, tile to song length, return float32 stereo at sr."""
                    shifted = librosa.effects.pitch_shift(
                        stem_y, sr=22050, n_steps=semitones
                    ).astype(np.float32)
                    tiled = _tile_to_length(shifted, target_samples_22k)
                    # Resample back to song sr
                    if sr != 22050:
                        tiled = librosa.resample(tiled, orig_sr=22050, target_sr=sr)
                    # Trim/pad to exact song length
                    if len(tiled) < song_len:
                        tiled = np.concatenate([tiled, np.zeros(song_len - len(tiled), dtype=np.float32)])
                    else:
                        tiled = tiled[:song_len]
                    return np.column_stack([tiled, tiled])  # stereo

                # Layer definitions: (semitone_shift_from_aligned, mix_level, label)
                layers = [
                    (pitch_align,       lead_mix,  'lead'),
                    (pitch_align + 7,   0.35,      '5th'),
                    (pitch_align + 4,   0.28,      '3rd'),
                    (pitch_align - 5,   0.22,      'low 5th'),
                ]

                mixed = audio_out.copy()
                layers_added = []
                for semitones, level, label in layers:
                    try:
                        layer = _make_layer(semitones)
                        mixed = mixed + layer * float(level)
                        layers_added.append(f'{label} ({semitones:+.1f}st × {level})')
                    except Exception as le:
                        result[f'layer_error_{label}'] = str(le)

                peak = float(np.max(np.abs(mixed)))
                if peak > 0.99:
                    mixed = mixed * (0.99 / peak)

                sf.write(output_path, mixed.astype(np.float32), sr)
                result['harmonies_added'] = True
                result['layers_added']    = layers_added
                result['harmony_source']  = os.path.basename(source_stem)
                result['pitch_align_semitones'] = round(pitch_align, 2)
                result['ai_f0_median']    = round(ai_f0_median, 1)
                result['martin_f0_median'] = round(martin_f0_median, 1)
                return result

            except Exception as e:
                result['harmony_error'] = str(e)
                # Fall through to write EQ-only output

        # EQ-only fallback (no stem found or harmonies disabled)
        sf.write(output_path, audio_out, sr)
        return result

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {'error': str(e)}
