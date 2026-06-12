"""
AI Song Mastering — MartinMix
Takes a raw AI-generated stereo song and applies a full mastering chain
to bring it from "demo" to "released" sounding.

Pipeline:
  1. Gentle high-pass (remove sub-rumble from AI noise)
  2. Multi-band corrective EQ (target curve toward commercial mixes)
  3. Bus compression (glue)
  4. Subtle saturation (harmonic warmth, "tube" sound)
  5. Stereo width enhancement (mid-side processing)
  6. Air boost (>10kHz shelf)
  7. Streaming platform loudness target
  8. True peak limiter

The goal: take ACE-Step's thin/digital output and make it sound polished.
"""

import os
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfilt, sosfiltfilt
from typing import Dict, Optional

import streaming_master


def master_ai_song(
    input_path: str,
    output_path: str,
    platform: str = 'spotify',
    intensity: float = 1.0,
) -> Dict:
    """
    Master an AI-generated song to commercial-release standards.

    Args:
        input_path: path to raw AI-generated stereo WAV
        output_path: where to save mastered version
        platform: streaming target (spotify/apple/youtube/tiktok/etc)
        intensity: 0.0 = no processing, 1.0 = full chain, 1.5 = aggressive

    Returns dict with metrics.
    """
    audio, sr = sf.read(input_path, always_2d=False)
    if audio.ndim == 1:
        audio = np.column_stack([audio, audio])

    # Original peak for reference
    orig_peak_db = 20 * np.log10(max(np.max(np.abs(audio)), 1e-10))
    audio = audio.astype(np.float64)

    # ── STEP 1: High-pass to remove sub-bass mud (~25 Hz) ─────────────────
    sos_hp = butter(2, 25, btype='high', fs=sr, output='sos')
    for ch in range(audio.shape[1]):
        audio[:, ch] = sosfiltfilt(sos_hp, audio[:, ch])

    # ── STEP 2: Multi-band corrective EQ ──────────────────────────────────
    # Target curve to enhance commercial polish:
    # +1.5 dB @ 80 Hz (bass weight)
    # -2 dB @ 250 Hz (clean up boxiness)
    # +1 dB @ 3 kHz (presence)
    # +2.5 dB @ 12 kHz (air)
    eq_bands = [
        (60, 100, +1.5),    # bass weight
        (200, 350, -2.0),   # box/mud cut
        (2500, 3500, +1.0), # presence
        (10000, 14000, +2.5),  # air
    ]
    for low, high, gain_db in eq_bands:
        gain_db_scaled = gain_db * intensity
        if abs(gain_db_scaled) < 0.1:
            continue
        try:
            sos = butter(2, [low, min(high, sr/2 - 100)], btype='band', fs=sr, output='sos')
            gain_lin = 10 ** (gain_db_scaled / 20.0)
            for ch in range(audio.shape[1]):
                band = sosfilt(sos, audio[:, ch])
                audio[:, ch] = audio[:, ch] + band * (gain_lin - 1.0)
        except Exception:
            continue

    # ── STEP 3: Bus compression (glue) ────────────────────────────────────
    # Soft compressor: 2:1 ratio above -18 dBFS, slow attack/release
    audio = _bus_compress(audio, sr, threshold_db=-18.0, ratio=2.0,
                          attack_ms=10, release_ms=100, makeup_db=2.0 * intensity)

    # ── STEP 4: Saturation (warmth) ───────────────────────────────────────
    # Tape-style soft clipping for harmonic richness
    if intensity > 0.5:
        sat_amount = 0.15 * intensity
        # Add subtle even-order harmonics (tape sound)
        audio = audio + sat_amount * np.tanh(audio * 1.5) - sat_amount * audio
        # Soft limit to prevent overshooting
        audio = np.tanh(audio * 0.9) / 0.9

    # ── STEP 5: Stereo width enhancement (mid-side) ───────────────────────
    if intensity > 0.3:
        width_boost = 1.0 + (0.25 * intensity)
        mid = (audio[:, 0] + audio[:, 1]) * 0.5
        side = (audio[:, 0] - audio[:, 1]) * 0.5
        side = side * width_boost
        audio = np.column_stack([mid + side, mid - side])

    # ── STEP 6: Air shelf (>12 kHz +2 dB) ─────────────────────────────────
    # Already handled by EQ band above, but add a final lift
    try:
        sos = butter(2, 12000, btype='high', fs=sr, output='sos')
        gain_lin = 10 ** ((1.5 * intensity) / 20.0)
        for ch in range(audio.shape[1]):
            band = sosfilt(sos, audio[:, ch])
            audio[:, ch] = audio[:, ch] + band * (gain_lin - 1.0)
    except Exception:
        pass

    # ── STEP 7+8: Streaming platform mastering (LUFS + true peak limit) ──
    audio_f32 = audio.astype(np.float32)
    platform_result = streaming_master.master_for_platform(audio_f32, sr, platform=platform)
    final_audio = platform_result['audio']

    # Save
    sf.write(output_path, final_audio, sr)

    # Metrics
    new_peak_db = 20 * np.log10(max(np.max(np.abs(final_audio)), 1e-10))
    new_rms = float(np.sqrt(np.mean(final_audio**2)))
    new_rms_db = 20 * np.log10(max(new_rms, 1e-10))

    return {
        'output_path': output_path,
        'sample_rate': sr,
        'original_peak_db': float(orig_peak_db),
        'mastered_peak_db': float(new_peak_db),
        'mastered_rms_db': float(new_rms_db),
        'target_lufs': platform_result['target_lufs'],
        'achieved_lufs': platform_result['achieved_lufs'],
        'true_peak_db': platform_result['achieved_true_peak_db'],
        'platform': platform,
        'intensity': intensity,
    }


def _bus_compress(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -18.0,
    ratio: float = 2.0,
    attack_ms: float = 10,
    release_ms: float = 100,
    makeup_db: float = 2.0,
) -> np.ndarray:
    """Simple feed-forward bus compressor with envelope follower."""
    threshold_lin = 10 ** (threshold_db / 20.0)
    attack_coef = np.exp(-1.0 / (attack_ms * sr / 1000.0))
    release_coef = np.exp(-1.0 / (release_ms * sr / 1000.0))
    makeup_lin = 10 ** (makeup_db / 20.0)

    # Compute sidechain (mono sum)
    sidechain = np.abs(audio.mean(axis=1) if audio.ndim == 2 else audio)

    # Envelope follower
    env = np.zeros_like(sidechain)
    e = 0.0
    for i in range(len(sidechain)):
        x = sidechain[i]
        if x > e:
            e = attack_coef * e + (1 - attack_coef) * x
        else:
            e = release_coef * e + (1 - release_coef) * x
        env[i] = e

    # Compute gain reduction
    above = np.maximum(env / threshold_lin, 1.0)
    gain = above ** (1.0 / ratio - 1.0)  # negative exponent = gain reduction

    # Apply gain
    if audio.ndim == 2:
        audio[:, 0] *= gain
        audio[:, 1] *= gain
    else:
        audio *= gain

    # Makeup gain
    audio *= makeup_lin
    return audio


def quick_master(input_path: str, output_path: str = None, platform: str = 'spotify') -> str:
    """
    One-call mastering for an AI-generated song.
    Returns path to mastered file.
    """
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_mastered{ext}"
    master_ai_song(input_path, output_path, platform=platform, intensity=1.0)
    return output_path
