"""
Reference Mastering — MartinMix
Master a track to match the tone, loudness, and dynamics of a reference song.

Approach:
  1. Analyze reference: extract LUFS, frequency spectrum (bands), dynamics, stereo width
  2. Analyze user mix: same metrics
  3. Apply matching EQ (multi-band gains to bring user mix toward reference spectrum)
  4. Apply matching loudness normalization (LUFS gain)
  5. Apply matching stereo width adjustment
  6. Final true-peak limiting
"""

import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfilt
from typing import Dict, Optional

try:
    import pyloudnorm as pyln
    _PYLN_AVAILABLE = True
except ImportError:
    _PYLN_AVAILABLE = False


# Frequency bands for spectrum matching (Hz)
_EQ_BANDS = [
    (20, 60, 'sub'),
    (60, 120, 'bass'),
    (120, 250, 'low_mids'),
    (250, 500, 'low_mids_high'),
    (500, 1000, 'mids'),
    (1000, 2000, 'high_mids_low'),
    (2000, 4000, 'high_mids'),
    (4000, 8000, 'presence'),
    (8000, 14000, 'brilliance'),
    (14000, 20000, 'air'),
]


def analyze_track(audio: np.ndarray, sr: int) -> Dict:
    """
    Extract reference metrics: LUFS, per-band energy, stereo width, crest factor.
    """
    # Ensure stereo
    if audio.ndim == 1:
        audio_st = np.column_stack([audio, audio])
        mono = audio
    else:
        audio_st = audio
        mono = audio.mean(axis=1)

    # LUFS
    if _PYLN_AVAILABLE:
        try:
            lufs = float(pyln.Meter(sr).integrated_loudness(audio_st))
        except Exception:
            rms = np.sqrt(np.mean(audio_st**2))
            lufs = 20 * np.log10(max(rms, 1e-10)) - 0.691
    else:
        rms = np.sqrt(np.mean(audio_st**2))
        lufs = 20 * np.log10(max(rms, 1e-10)) - 0.691

    # Per-band energy (dB)
    band_energies = {}
    for low, high, name in _EQ_BANDS:
        # Bandpass filter
        try:
            sos = butter(4, [low, min(high, sr/2 - 100)], btype='band', fs=sr, output='sos')
            filtered = sosfilt(sos, mono)
            band_rms = np.sqrt(np.mean(filtered**2))
            band_energies[name] = float(20 * np.log10(max(band_rms, 1e-10)))
        except Exception:
            band_energies[name] = -60.0

    # Stereo width (correlation between L and R)
    if audio_st.shape[1] == 2:
        # Side-to-mid ratio
        mid = (audio_st[:, 0] + audio_st[:, 1]) / 2.0
        side = (audio_st[:, 0] - audio_st[:, 1]) / 2.0
        mid_rms = np.sqrt(np.mean(mid**2))
        side_rms = np.sqrt(np.mean(side**2))
        stereo_width = float(side_rms / max(mid_rms, 1e-10))
    else:
        stereo_width = 0.0

    # Crest factor (peak / RMS, indicates dynamics)
    peak = float(np.max(np.abs(audio_st)))
    rms = float(np.sqrt(np.mean(audio_st**2)))
    crest_db = 20 * np.log10(max(peak, 1e-10) / max(rms, 1e-10))

    return {
        'lufs': lufs,
        'band_energies': band_energies,
        'stereo_width': stereo_width,
        'crest_factor_db': crest_db,
        'peak': peak,
        'rms': rms,
    }


def master_to_reference(
    mix_audio: np.ndarray,
    mix_sr: int,
    reference_path: str,
    eq_strength: float = 0.7,
) -> Dict:
    """
    Master mix_audio to match the reference track.

    Args:
        mix_audio: user's mix (samples, 2) or (samples,)
        mix_sr: sample rate of mix
        reference_path: path to reference audio file
        eq_strength: how strongly to match reference EQ (0.0=none, 1.0=full match).
                     0.5-0.8 is musical; 1.0 can over-correct.

    Returns dict with mastered audio + analysis metrics.
    """
    # Load and analyze reference
    ref_audio, ref_sr = sf.read(reference_path, always_2d=False)
    if ref_sr != mix_sr:
        # Resample if needed
        if ref_audio.ndim == 1:
            ref_audio = librosa.resample(ref_audio, orig_sr=ref_sr, target_sr=mix_sr)
        else:
            ref_l = librosa.resample(ref_audio[:, 0], orig_sr=ref_sr, target_sr=mix_sr)
            ref_r = librosa.resample(ref_audio[:, 1], orig_sr=ref_sr, target_sr=mix_sr)
            ref_audio = np.column_stack([ref_l, ref_r])
        ref_sr = mix_sr

    ref_metrics = analyze_track(ref_audio, ref_sr)
    mix_metrics = analyze_track(mix_audio, mix_sr)

    # Compute per-band EQ gains to bring mix toward reference
    eq_gains = {}
    for _, _, name in _EQ_BANDS:
        ref_e = ref_metrics['band_energies'].get(name, -30.0)
        mix_e = mix_metrics['band_energies'].get(name, -30.0)
        # Difference in dB; positive means boost (ref is louder), negative means cut
        diff = ref_e - mix_e
        # Apply strength factor and limit to ±6 dB for musical results
        gain = float(np.clip(diff * eq_strength, -6.0, 6.0))
        eq_gains[name] = gain

    # Apply multi-band EQ
    output = _apply_band_eq(mix_audio, mix_sr, eq_gains)

    # Match stereo width (only adjust if ref has clear stereo and we have stereo)
    if output.ndim == 2 and mix_metrics['stereo_width'] > 0.01 and ref_metrics['stereo_width'] > 0.01:
        target_width = ref_metrics['stereo_width']
        current_width = mix_metrics['stereo_width']
        width_ratio = float(np.clip(target_width / max(current_width, 0.01), 0.5, 1.6))
        output = _adjust_stereo_width(output, width_ratio)

    # Match loudness (LUFS gain to bring mix to reference level)
    target_lufs = ref_metrics['lufs']
    current_lufs = mix_metrics['lufs']
    gain_db = float(np.clip(target_lufs - current_lufs, -24.0, 24.0))
    output = output * (10 ** (gain_db / 20.0))

    # True peak ceiling (use reference's, or -1 dBTP if it's too hot)
    ref_peak_db = 20 * np.log10(max(ref_metrics['peak'], 1e-10))
    ceiling_db = max(ref_peak_db, -1.0)  # never exceed -1 dBTP
    output = _true_peak_limit(output, ceiling_db, mix_sr)

    # Final metrics
    final_metrics = analyze_track(output, mix_sr)

    return {
        'audio': output,
        'sample_rate': mix_sr,
        'reference_metrics': ref_metrics,
        'original_mix_metrics': mix_metrics,
        'final_metrics': final_metrics,
        'eq_gains_applied': eq_gains,
        'lufs_gain_db': gain_db,
        'target_lufs': target_lufs,
        'achieved_lufs': final_metrics['lufs'],
    }


def _apply_band_eq(audio: np.ndarray, sr: int, gains_db: Dict[str, float]) -> np.ndarray:
    """Apply multi-band EQ gains."""
    output = audio.copy().astype(np.float64)

    for low, high, name in _EQ_BANDS:
        gain_db = gains_db.get(name, 0.0)
        if abs(gain_db) < 0.1:
            continue

        try:
            sos = butter(4, [low, min(high, sr/2 - 100)], btype='band', fs=sr, output='sos')
            gain_lin = 10 ** (gain_db / 20.0)

            if output.ndim == 2:
                for ch in range(output.shape[1]):
                    band = sosfilt(sos, output[:, ch])
                    output[:, ch] = output[:, ch] + band * (gain_lin - 1.0)
            else:
                band = sosfilt(sos, output)
                output = output + band * (gain_lin - 1.0)
        except Exception:
            continue

    return output.astype(np.float32)


def _adjust_stereo_width(audio: np.ndarray, ratio: float) -> np.ndarray:
    """Mid-side stereo width adjustment."""
    if audio.ndim != 2 or audio.shape[1] != 2:
        return audio
    mid = (audio[:, 0] + audio[:, 1]) / 2.0
    side = (audio[:, 0] - audio[:, 1]) / 2.0
    side = side * ratio
    out = np.column_stack([mid + side, mid - side])
    return out.astype(np.float32)


def _true_peak_limit(audio: np.ndarray, ceiling_db: float, sr: int) -> np.ndarray:
    """4x oversampled true peak limiter."""
    from scipy.signal import resample_poly
    ceiling_lin = 10 ** (ceiling_db / 20.0)

    if audio.ndim == 2:
        os_l = resample_poly(audio[:, 0], 4, 1)
        os_r = resample_poly(audio[:, 1], 4, 1)
        os = np.column_stack([os_l, os_r])
    else:
        os = resample_poly(audio, 4, 1)

    peak = np.max(np.abs(os))
    if peak <= ceiling_lin:
        return audio.astype(np.float32)

    gr = ceiling_lin / peak
    audio_out = audio * gr * 0.999
    return np.clip(audio_out, -ceiling_lin, ceiling_lin).astype(np.float32)
