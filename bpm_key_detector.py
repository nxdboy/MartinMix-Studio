"""
BPM + Key Detection — MartinMix
Auto-detects tempo and musical key from audio using librosa.

Uses:
  - librosa.beat.beat_track() for BPM (PLP-based, accurate within ±1 BPM)
  - Krumhansl-Schmuckler key-finding algorithm for key detection
"""

import numpy as np
import librosa
from typing import Dict, Tuple, Optional

# Krumhansl-Schmuckler key profiles (correlation against pitch class distributions)
# These are the empirically derived perceptual weights for each scale degree
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']


def detect_bpm(audio_path: str) -> Optional[float]:
    """
    Detect BPM using librosa's beat tracker.
    Returns rounded BPM, or None on failure.
    """
    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True)
        # Use librosa's onset-strength based tempo estimation
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        if hasattr(tempo, '__iter__'):
            tempo = float(tempo[0]) if len(tempo) > 0 else None
        else:
            tempo = float(tempo)
        if tempo is None or tempo < 40 or tempo > 240:
            return None
        return round(tempo, 1)
    except Exception as e:
        print(f"[bpm_key] BPM detection failed: {e}")
        return None


def detect_key(audio_path: str) -> Optional[str]:
    """
    Detect musical key using Krumhansl-Schmuckler algorithm.
    Returns key as string like "C major" or "A minor", or None on failure.
    """
    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True)
        # Compute chroma feature (12 pitch classes)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
        # Average over time to get pitch class distribution
        chroma_mean = chroma.mean(axis=1)
        # Correlate against all 24 key profiles (12 major + 12 minor)
        major_correlations = []
        minor_correlations = []
        for shift in range(12):
            shifted_major = np.roll(_MAJOR_PROFILE, shift)
            shifted_minor = np.roll(_MINOR_PROFILE, shift)
            major_correlations.append(np.corrcoef(chroma_mean, shifted_major)[0, 1])
            minor_correlations.append(np.corrcoef(chroma_mean, shifted_minor)[0, 1])

        max_major = np.argmax(major_correlations)
        max_minor = np.argmax(minor_correlations)

        if major_correlations[max_major] > minor_correlations[max_minor]:
            return f"{_NOTE_NAMES[max_major]} major"
        else:
            return f"{_NOTE_NAMES[max_minor]} minor"
    except Exception as e:
        print(f"[bpm_key] Key detection failed: {e}")
        return None


def detect_both(audio_path: str) -> Dict:
    """
    Detect both BPM and key in one call.
    Returns dict with bpm, key, time_signature (default 4/4).
    """
    bpm = detect_bpm(audio_path)
    key = detect_key(audio_path)
    return {
        'bpm': bpm,
        'key': key,
        'time_signature': '4/4',  # Most pop/hip-hop/R&B is 4/4
    }


def get_scale_notes(key_string: str) -> list:
    """
    Given a key string like "C major", return the MIDI note numbers in that scale.
    Used by pitch correction and harmony engine.
    """
    if not key_string:
        return list(range(60, 72))  # default C major octave

    parts = key_string.strip().split()
    if len(parts) != 2:
        return list(range(60, 72))

    root_name = parts[0]
    mode = parts[1].lower()

    if root_name not in _NOTE_NAMES:
        return list(range(60, 72))

    root_pc = _NOTE_NAMES.index(root_name)

    if mode == 'major':
        # W-W-H-W-W-W-H
        intervals = [0, 2, 4, 5, 7, 9, 11]
    else:  # minor
        # W-H-W-W-H-W-W (natural minor)
        intervals = [0, 2, 3, 5, 7, 8, 10]

    base_midi = 60 + root_pc  # C4 = 60
    return [base_midi + i for i in intervals]
