"""
MartinMix Studio — Pro Vocal Analyzer
======================================
Reverse-engineers what a professional mix engineer did to your vocals
by comparing the isolated pro vocal (via Demucs) to your raw vocal.

Extracts:
  • EQ curve (32-band spectral difference)
  • Compression profile (dynamic range, crest factor, ratio estimate)
  • Reverb characteristics (RT60, pre-delay, wet level estimate)
  • Stereo width (mid/side ratio, correlation)
  • Saturation type (tape vs tube vs clean, harmonic analysis)
  • Air & presence (HF energy difference)
  • De-essing (sibilance energy reduction)

All results are stored in voice_profile.json under "learned_targets"
so Nova can use them as intelligent starting points.

IMPORTANT: This module is purely additive — it does NOT modify any
existing defaults in audio_engine.py or any processing chains.
"""

import os
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import find_peaks


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def analyze_pro_vocal(pro_vocal_path, raw_vocal_path=None, sr=44100):
    """
    Full analysis of a professionally processed vocal.

    Args:
        pro_vocal_path: path to the pro vocal (Demucs-separated or clean)
        raw_vocal_path: optional path to the raw/unprocessed vocal for comparison
        sr: sample rate to use for analysis

    Returns:
        dict with all learned parameters, ready to save to voice profile
    """
    # Load pro vocal
    pro, pro_sr = librosa.load(pro_vocal_path, sr=sr, mono=False)
    if pro.ndim == 1:
        pro_stereo = np.stack([pro, pro])
    else:
        pro_stereo = pro
    pro_mono = np.mean(pro_stereo, axis=0)

    # Load raw vocal if available
    raw_mono = None
    if raw_vocal_path and os.path.exists(raw_vocal_path):
        raw, _ = librosa.load(raw_vocal_path, sr=sr, mono=True)
        # Align lengths (use shorter)
        min_len = min(len(raw), len(pro_mono))
        raw_mono = raw[:min_len]
        pro_mono_aligned = pro_mono[:min_len]
    else:
        pro_mono_aligned = pro_mono

    results = {
        'source_file': os.path.basename(pro_vocal_path),
        'has_raw_comparison': raw_mono is not None,
    }

    # ── Always available (pro vocal only) ──
    results['stereo'] = extract_stereo_profile(pro_stereo, sr)
    results['reverb'] = extract_reverb_profile(pro_mono, sr)
    results['absolute_spectrum'] = extract_absolute_spectrum(pro_mono, sr)

    # ── Available when raw vocal is provided for comparison ──
    if raw_mono is not None:
        results['eq_curve'] = extract_eq_curve(raw_mono, pro_mono_aligned, sr)
        results['compression'] = extract_compression_profile(raw_mono, pro_mono_aligned, sr)
        results['saturation'] = extract_saturation_profile(raw_mono, pro_mono_aligned, sr)
        results['air_presence'] = extract_air_presence(raw_mono, pro_mono_aligned, sr)
        results['deessing'] = extract_deessing_profile(raw_mono, pro_mono_aligned, sr)
    else:
        # Without raw, we can still extract some absolute characteristics
        results['compression'] = extract_compression_absolute(pro_mono, sr)
        results['air_presence'] = extract_air_presence_absolute(pro_mono, sr)

    # ── Convert to actionable DSP targets ──
    results['suggested_targets'] = _build_suggested_targets(results)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# EQ CURVE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_eq_curve(raw_mono, pro_mono, sr, n_bands=32):
    """
    Compare spectral envelopes to extract the EQ curve applied by the engineer.

    Returns:
        bands: list of {freq_hz, gain_db, label} — the parametric EQ approximation
        spectral_tilt_db: overall brightness change
        summary: human-readable description
    """
    n_fft = 4096

    # Average magnitude spectra
    raw_D = np.abs(librosa.stft(raw_mono, n_fft=n_fft, hop_length=512))
    pro_D = np.abs(librosa.stft(pro_mono, n_fft=n_fft, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    raw_spec = np.mean(raw_D, axis=1)
    pro_spec = np.mean(pro_D, axis=1)

    # dB difference per frequency bin
    raw_db = 20 * np.log10(raw_spec + 1e-10)
    pro_db = 20 * np.log10(pro_spec + 1e-10)
    diff_db = pro_db - raw_db

    # Group into n_bands log-spaced bands
    band_edges = np.logspace(np.log10(60), np.log10(min(sr / 2 * 0.95, 20000)), n_bands + 1)
    bands = []

    for i in range(n_bands):
        f_lo, f_hi = band_edges[i], band_edges[i + 1]
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not mask.any():
            continue
        center_freq = float(np.sqrt(f_lo * f_hi))
        gain = float(np.median(diff_db[mask]))  # median is robust to outliers
        gain = round(np.clip(gain, -20, 20), 1)

        label = _freq_label(center_freq)
        bands.append({
            'freq_hz': round(center_freq),
            'gain_db': gain,
            'label': label,
        })

    # Spectral tilt (overall brightness shift)
    valid = freqs > 60
    log_f = np.log10(freqs[valid] + 1e-10)
    try:
        raw_slope = float(np.polyfit(log_f, raw_db[valid], 1)[0])
        pro_slope = float(np.polyfit(log_f, pro_db[valid], 1)[0])
        tilt_db = round((pro_slope - raw_slope) * 3.0, 1)
    except Exception:
        tilt_db = 0.0

    # Build human-readable summary
    boosts = [b for b in bands if b['gain_db'] > 1.5]
    cuts = [b for b in bands if b['gain_db'] < -1.5]
    summary_parts = []
    if boosts:
        top_boosts = sorted(boosts, key=lambda x: x['gain_db'], reverse=True)[:3]
        summary_parts.append("Boosted: " + ", ".join(
            f"+{b['gain_db']}dB at {b['freq_hz']}Hz ({b['label']})" for b in top_boosts
        ))
    if cuts:
        top_cuts = sorted(cuts, key=lambda x: x['gain_db'])[:3]
        summary_parts.append("Cut: " + ", ".join(
            f"{b['gain_db']}dB at {b['freq_hz']}Hz ({b['label']})" for b in top_cuts
        ))
    if abs(tilt_db) > 0.5:
        summary_parts.append(f"Overall tilt: {'brighter' if tilt_db > 0 else 'darker'} by {abs(tilt_db)}dB")

    return {
        'bands': bands,
        'spectral_tilt_db': tilt_db,
        'summary': "; ".join(summary_parts) if summary_parts else "Minimal EQ change detected",
    }


# ─────────────────────────────────────────────────────────────────────────────
# COMPRESSION PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def extract_compression_profile(raw_mono, pro_mono, sr):
    """
    Compare dynamic characteristics to estimate compression applied.

    Returns compression metrics that reveal the engineer's approach.
    """
    import pyloudnorm as pyln

    # RMS levels
    raw_rms = float(np.sqrt(np.mean(raw_mono ** 2)))
    pro_rms = float(np.sqrt(np.mean(pro_mono ** 2)))

    # Peak levels
    raw_peak = float(np.max(np.abs(raw_mono)))
    pro_peak = float(np.max(np.abs(pro_mono)))

    # Crest factor (peak/RMS ratio in dB — lower = more compressed)
    raw_crest = round(20 * np.log10(raw_peak / (raw_rms + 1e-10)), 1)
    pro_crest = round(20 * np.log10(pro_peak / (pro_rms + 1e-10)), 1)
    crest_reduction = round(raw_crest - pro_crest, 1)

    # Dynamic range via windowed RMS
    hop = sr // 4  # quarter-second windows
    raw_rms_frames = _windowed_rms(raw_mono, hop)
    pro_rms_frames = _windowed_rms(pro_mono, hop)

    raw_dynamic_range = round(_dynamic_range_db(raw_rms_frames), 1)
    pro_dynamic_range = round(_dynamic_range_db(pro_rms_frames), 1)
    dynamic_reduction = round(raw_dynamic_range - pro_dynamic_range, 1)

    # Estimate compression ratio from dynamic range change
    # If raw has 18dB range and pro has 9dB, rough ratio ≈ 18/9 = 2:1
    estimated_ratio = round(raw_dynamic_range / max(pro_dynamic_range, 1.0), 1)
    estimated_ratio = min(estimated_ratio, 20.0)  # cap at reasonable value

    # LUFS comparison
    meter = pyln.Meter(sr)
    try:
        raw_lufs = round(float(meter.integrated_loudness(np.stack([raw_mono, raw_mono]).T)), 1)
    except Exception:
        raw_lufs = -99.0
    try:
        pro_lufs = round(float(meter.integrated_loudness(np.stack([pro_mono, pro_mono]).T)), 1)
    except Exception:
        pro_lufs = -99.0

    # Amplitude envelope smoothness (more compressed = smoother)
    raw_env = np.abs(librosa.util.frame(raw_mono, frame_length=2048, hop_length=512)).max(axis=0)
    pro_env = np.abs(librosa.util.frame(pro_mono, frame_length=2048, hop_length=512)).max(axis=0)
    raw_smoothness = round(float(np.std(np.diff(raw_env))), 4)
    pro_smoothness = round(float(np.std(np.diff(pro_env))), 4)

    # Classify compression intensity
    if dynamic_reduction > 8:
        intensity = "heavy"
    elif dynamic_reduction > 4:
        intensity = "moderate"
    elif dynamic_reduction > 1.5:
        intensity = "light"
    else:
        intensity = "minimal"

    summary = (
        f"{intensity.title()} compression: {dynamic_reduction}dB dynamic range reduction, "
        f"crest factor reduced by {crest_reduction}dB, "
        f"estimated ratio ~{estimated_ratio}:1"
    )

    return {
        'raw_dynamic_range_db': raw_dynamic_range,
        'pro_dynamic_range_db': pro_dynamic_range,
        'dynamic_reduction_db': dynamic_reduction,
        'raw_crest_factor_db': raw_crest,
        'pro_crest_factor_db': pro_crest,
        'crest_reduction_db': crest_reduction,
        'estimated_ratio': estimated_ratio,
        'raw_lufs': raw_lufs,
        'pro_lufs': pro_lufs,
        'lufs_change': round(pro_lufs - raw_lufs, 1),
        'intensity': intensity,
        'envelope_smoothness_change': round(raw_smoothness - pro_smoothness, 4),
        'summary': summary,
    }


def extract_compression_absolute(pro_mono, sr):
    """Compression analysis without raw vocal — absolute measurements only."""
    raw_peak = float(np.max(np.abs(pro_mono)))
    raw_rms = float(np.sqrt(np.mean(pro_mono ** 2)))
    crest = round(20 * np.log10(raw_peak / (raw_rms + 1e-10)), 1)

    hop = sr // 4
    rms_frames = _windowed_rms(pro_mono, hop)
    dynamic_range = round(_dynamic_range_db(rms_frames), 1)

    # Professional vocal crest factor is typically 8-12 dB
    if crest < 8:
        intensity = "heavy"
    elif crest < 12:
        intensity = "moderate"
    else:
        intensity = "light"

    return {
        'pro_dynamic_range_db': dynamic_range,
        'pro_crest_factor_db': crest,
        'intensity': intensity,
        'summary': f"Pro vocal dynamic range: {dynamic_range}dB, crest factor: {crest}dB ({intensity} compression)",
    }


# ─────────────────────────────────────────────────────────────────────────────
# REVERB PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def extract_reverb_profile(pro_mono, sr):
    """
    Analyze reverb characteristics of the pro vocal.

    Uses energy decay curve analysis after detected transients
    to estimate RT60, pre-delay, and reverb level.
    """
    # Find vocal transients (onset detection)
    onset_env = librosa.onset.onset_strength(y=pro_mono, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units='samples')

    if len(onsets) < 3:
        return {
            'estimated_rt60_s': None,
            'estimated_predelay_ms': None,
            'reverb_level': 'unknown',
            'summary': 'Not enough transients to analyze reverb',
        }

    # Analyze energy decay after each onset
    decay_rates = []
    predelays = []
    frame_len = int(0.01 * sr)  # 10ms frames

    for onset_sample in onsets[:20]:  # analyze up to 20 onsets
        # Look at 500ms after each onset
        window = int(0.5 * sr)
        start = onset_sample
        end = min(start + window, len(pro_mono))
        if end - start < sr // 4:
            continue

        segment = pro_mono[start:end]
        env = np.array([
            np.sqrt(np.mean(segment[i:i + frame_len] ** 2))
            for i in range(0, len(segment) - frame_len, frame_len)
        ])

        if len(env) < 10 or env[0] < 1e-6:
            continue

        # Find peak and measure decay
        peak_idx = np.argmax(env)
        if peak_idx >= len(env) - 5:
            continue

        decay_env = env[peak_idx:]
        if len(decay_env) < 5:
            continue

        # RT60 estimate: time for energy to drop 20dB (then multiply by 3)
        peak_db = 20 * np.log10(decay_env[0] + 1e-10)
        target_db = peak_db - 20
        dropped_idx = np.where(20 * np.log10(decay_env + 1e-10) < target_db)[0]

        if len(dropped_idx) > 0:
            t20 = dropped_idx[0] * frame_len / sr
            rt60_est = t20 * 3.0  # extrapolate T20 to T60
            if 0.1 < rt60_est < 5.0:  # reasonable range
                decay_rates.append(rt60_est)

        # Pre-delay: gap between onset and peak energy
        predelay_ms = peak_idx * frame_len / sr * 1000
        if 0 < predelay_ms < 100:
            predelays.append(predelay_ms)

    # Aggregate
    if decay_rates:
        rt60 = round(float(np.median(decay_rates)), 2)
    else:
        rt60 = None

    if predelays:
        predelay = round(float(np.median(predelays)), 1)
    else:
        predelay = None

    # Reverb level estimate from tail energy
    # Compare last 100ms energy to peak energy
    tail_len = int(0.1 * sr)
    if len(pro_mono) > tail_len * 2:
        # Find quiet sections (between phrases) and measure residual energy
        hop = sr // 4
        rms_frames = _windowed_rms(pro_mono, hop)
        if len(rms_frames) > 0:
            quiet_threshold = np.percentile(rms_frames, 20)
            loud_median = np.median(rms_frames[rms_frames > np.percentile(rms_frames, 60)])
            reverb_ratio = quiet_threshold / (loud_median + 1e-10)
            reverb_db = round(20 * np.log10(reverb_ratio + 1e-10), 1)
        else:
            reverb_db = -60
    else:
        reverb_db = -60

    # Classify
    if rt60 is not None:
        if rt60 < 0.5:
            character = "tight room"
        elif rt60 < 1.2:
            character = "medium plate/room"
        elif rt60 < 2.5:
            character = "large hall/plate"
        else:
            character = "very long hall/cathedral"
    else:
        character = "unknown"

    if reverb_db > -15:
        reverb_level = "wet"
    elif reverb_db > -25:
        reverb_level = "moderate"
    elif reverb_db > -40:
        reverb_level = "dry"
    else:
        reverb_level = "very dry"

    summary_parts = []
    if rt60:
        summary_parts.append(f"RT60 ≈ {rt60}s ({character})")
    if predelay:
        summary_parts.append(f"pre-delay ≈ {predelay}ms")
    summary_parts.append(f"level: {reverb_level} ({reverb_db}dB tail)")

    return {
        'estimated_rt60_s': rt60,
        'estimated_predelay_ms': predelay,
        'character': character,
        'reverb_level': reverb_level,
        'tail_energy_db': reverb_db,
        'summary': "; ".join(summary_parts),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEREO PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def extract_stereo_profile(pro_stereo, sr):
    """
    Analyze stereo width and imaging of the pro vocal.
    """
    if pro_stereo.ndim == 1 or pro_stereo.shape[0] < 2:
        return {
            'width': 0.0,
            'correlation': 1.0,
            'is_mono': True,
            'summary': 'Mono vocal — no stereo processing detected',
        }

    L = pro_stereo[0]
    R = pro_stereo[1]
    mid = (L + R) / 2.0
    side = (L - R) / 2.0

    mid_energy = np.mean(mid ** 2)
    side_energy = np.mean(side ** 2)
    width = round(float(side_energy / (mid_energy + side_energy + 1e-20)), 3)

    # Pearson correlation between L and R
    correlation = round(float(np.corrcoef(L, R)[0, 1]), 3)

    # Detect if ADT/Haas was used (look for small delay between L and R)
    has_adt = False
    adt_delay_ms = 0
    try:
        # Cross-correlate L and R in a 50ms window
        max_lag = int(0.05 * sr)  # 50ms
        xcorr = np.correlate(L[:sr * 5], R[:sr * 5], mode='full')
        center = len(xcorr) // 2
        region = xcorr[center:center + max_lag]
        peak_lag = np.argmax(region)
        if peak_lag > int(0.005 * sr):  # more than 5ms offset
            has_adt = True
            adt_delay_ms = round(peak_lag / sr * 1000, 1)
    except Exception:
        pass

    is_mono = width < 0.01 and correlation > 0.99

    if is_mono:
        desc = "Mono vocal"
    elif width < 0.05:
        desc = "Near-mono, very subtle widening"
    elif width < 0.15:
        desc = "Moderate stereo width"
    elif width < 0.30:
        desc = "Wide stereo image"
    else:
        desc = "Very wide stereo spread"

    if has_adt:
        desc += f" (ADT/Haas detected, ~{adt_delay_ms}ms delay)"

    return {
        'width': width,
        'correlation': correlation,
        'is_mono': is_mono,
        'has_adt': has_adt,
        'adt_delay_ms': adt_delay_ms,
        'summary': desc,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SATURATION PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def extract_saturation_profile(raw_mono, pro_mono, sr):
    """
    Compare harmonic content to detect what type of saturation was applied.

    Even harmonics dominant = tape saturation
    Odd harmonics dominant = tube saturation
    No harmonic change = clean processing
    """
    n_fft = 4096

    # Find fundamental frequency for harmonic analysis
    f0 = librosa.yin(raw_mono, fmin=80, fmax=800, sr=sr)
    voiced = f0[(f0 > 80) & (f0 < 800)]
    if len(voiced) < 10:
        return {
            'type': 'unknown',
            'summary': 'Could not determine saturation — insufficient pitched content',
        }

    fundamental = float(np.median(voiced))

    # Measure harmonic energy ratios
    raw_harmonics = _measure_harmonics(raw_mono, sr, fundamental, n_fft, n_harmonics=6)
    pro_harmonics = _measure_harmonics(pro_mono, sr, fundamental, n_fft, n_harmonics=6)

    if not raw_harmonics or not pro_harmonics:
        return {'type': 'unknown', 'summary': 'Harmonic analysis failed'}

    # Compare even vs odd harmonic changes
    even_change = []  # 2nd, 4th, 6th
    odd_change = []   # 3rd, 5th

    for h in range(2, 7):
        raw_h = raw_harmonics.get(h, -80)
        pro_h = pro_harmonics.get(h, -80)
        change = pro_h - raw_h
        if h % 2 == 0:
            even_change.append(change)
        else:
            odd_change.append(change)

    avg_even = float(np.mean(even_change)) if even_change else 0
    avg_odd = float(np.mean(odd_change)) if odd_change else 0

    # Total harmonic distortion change
    thd_raw = sum(10 ** (v / 20) for k, v in raw_harmonics.items() if k > 1)
    thd_pro = sum(10 ** (v / 20) for k, v in pro_harmonics.items() if k > 1)
    thd_change_db = round(20 * np.log10((thd_pro + 1e-10) / (thd_raw + 1e-10)), 1)

    # Classify
    if thd_change_db < 1.0:
        sat_type = "clean"
        estimated_drive = 0.0
    elif avg_even > avg_odd + 1.5:
        sat_type = "tape"
        estimated_drive = round(min(thd_change_db / 10.0, 1.0), 2)
    elif avg_odd > avg_even + 1.5:
        sat_type = "tube"
        estimated_drive = round(min(thd_change_db / 10.0, 1.0), 2)
    else:
        sat_type = "mixed/subtle"
        estimated_drive = round(min(thd_change_db / 10.0, 1.0), 2)

    return {
        'type': sat_type,
        'thd_change_db': thd_change_db,
        'even_harmonic_change_db': round(avg_even, 1),
        'odd_harmonic_change_db': round(avg_odd, 1),
        'estimated_drive': estimated_drive,
        'fundamental_hz': round(fundamental, 1),
        'summary': f"{sat_type.title()} saturation detected (THD +{thd_change_db}dB, drive ≈ {estimated_drive})",
    }


# ─────────────────────────────────────────────────────────────────────────────
# AIR & PRESENCE
# ─────────────────────────────────────────────────────────────────────────────

def extract_air_presence(raw_mono, pro_mono, sr):
    """Compare HF energy to measure air/presence added by the engineer."""
    n_fft = 4096

    raw_D = np.abs(librosa.stft(raw_mono, n_fft=n_fft, hop_length=512))
    pro_D = np.abs(librosa.stft(pro_mono, n_fft=n_fft, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    raw_spec = np.mean(raw_D, axis=1)
    pro_spec = np.mean(pro_D, axis=1)

    def band_energy_db(spec, f_lo, f_hi):
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not mask.any():
            return -80
        return float(20 * np.log10(np.mean(spec[mask]) + 1e-10))

    # Presence band: 2-6 kHz
    raw_pres = band_energy_db(raw_spec, 2000, 6000)
    pro_pres = band_energy_db(pro_spec, 2000, 6000)
    presence_change = round(pro_pres - raw_pres, 1)

    # Air band: 8-20 kHz
    raw_air = band_energy_db(raw_spec, 8000, 20000)
    pro_air = band_energy_db(pro_spec, 8000, 20000)
    air_change = round(pro_air - raw_air, 1)

    # Clarity band: 5-8 kHz
    raw_clarity = band_energy_db(raw_spec, 5000, 8000)
    pro_clarity = band_energy_db(pro_spec, 5000, 8000)
    clarity_change = round(pro_clarity - raw_clarity, 1)

    # Body: 200-500 Hz
    raw_body = band_energy_db(raw_spec, 200, 500)
    pro_body = band_energy_db(pro_spec, 200, 500)
    body_change = round(pro_body - raw_body, 1)

    summary_parts = []
    if abs(presence_change) > 1:
        summary_parts.append(f"Presence (2-6kHz): {'+' if presence_change > 0 else ''}{presence_change}dB")
    if abs(air_change) > 1:
        summary_parts.append(f"Air (8-20kHz): {'+' if air_change > 0 else ''}{air_change}dB")
    if abs(clarity_change) > 1:
        summary_parts.append(f"Clarity (5-8kHz): {'+' if clarity_change > 0 else ''}{clarity_change}dB")
    if abs(body_change) > 1:
        summary_parts.append(f"Body (200-500Hz): {'+' if body_change > 0 else ''}{body_change}dB")

    return {
        'presence_change_db': presence_change,
        'air_change_db': air_change,
        'clarity_change_db': clarity_change,
        'body_change_db': body_change,
        'summary': "; ".join(summary_parts) if summary_parts else "Minimal tonal changes",
    }


def extract_air_presence_absolute(pro_mono, sr):
    """Air/presence analysis without raw comparison — absolute values."""
    n_fft = 4096
    D = np.abs(librosa.stft(pro_mono, n_fft=n_fft, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    spec = np.mean(D, axis=1)
    full_energy = np.mean(spec) + 1e-10

    def relative_db(f_lo, f_hi):
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not mask.any():
            return -80
        return round(float(20 * np.log10(np.mean(spec[mask]) / full_energy + 1e-10)), 1)

    return {
        'presence_relative_db': relative_db(2000, 6000),
        'air_relative_db': relative_db(8000, 20000),
        'clarity_relative_db': relative_db(5000, 8000),
        'body_relative_db': relative_db(200, 500),
        'summary': 'Absolute spectral balance (no raw comparison available)',
    }


# ─────────────────────────────────────────────────────────────────────────────
# DE-ESSING PROFILE
# ─────────────────────────────────────────────────────────────────────────────

def extract_deessing_profile(raw_mono, pro_mono, sr):
    """
    Compare sibilance energy in high-energy HF frames to estimate de-essing.
    """
    n_fft = 4096
    hop = 512

    raw_D = np.abs(librosa.stft(raw_mono, n_fft=n_fft, hop_length=hop))
    pro_D = np.abs(librosa.stft(pro_mono, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Sibilance band: 5-10 kHz
    sib_mask = (freqs >= 5000) & (freqs <= 10000)
    full_mask = (freqs >= 200) & (freqs <= 5000)

    if not sib_mask.any() or not full_mask.any():
        return {'summary': 'Cannot analyze sibilance at this sample rate'}

    # Find frames where sibilance is prominent in the raw (fricatives, S sounds)
    raw_sib_energy = np.mean(raw_D[sib_mask], axis=0)
    raw_full_energy = np.mean(raw_D[full_mask], axis=0)
    sib_ratio = raw_sib_energy / (raw_full_energy + 1e-10)

    # Sibilant frames: where sibilance ratio is in the top 20%
    sib_threshold = np.percentile(sib_ratio, 80)
    sibilant_frames = sib_ratio > sib_threshold

    if sibilant_frames.sum() < 5:
        return {
            'sibilance_reduction_db': 0,
            'summary': 'Not enough sibilant content to analyze de-essing',
        }

    # Compare sibilance energy in those frames between raw and pro
    raw_sib_in_frames = np.mean(raw_D[sib_mask][:, sibilant_frames])
    pro_sib_in_frames = np.mean(pro_D[sib_mask][:, sibilant_frames])

    reduction_db = round(float(20 * np.log10(
        (pro_sib_in_frames + 1e-10) / (raw_sib_in_frames + 1e-10)
    )), 1)

    if reduction_db < -6:
        intensity = "heavy de-essing"
    elif reduction_db < -3:
        intensity = "moderate de-essing"
    elif reduction_db < -1:
        intensity = "light de-essing"
    else:
        intensity = "no de-essing detected"

    return {
        'sibilance_reduction_db': reduction_db,
        'sibilant_frames_analyzed': int(sibilant_frames.sum()),
        'intensity': intensity,
        'summary': f"{intensity} ({reduction_db}dB in sibilant frames)",
    }


# ─────────────────────────────────────────────────────────────────────────────
# ABSOLUTE SPECTRUM (always available)
# ─────────────────────────────────────────────────────────────────────────────

def extract_absolute_spectrum(pro_mono, sr):
    """The pro vocal's spectral fingerprint — what 'polished' looks like for this voice."""
    n_fft = 4096
    D = np.abs(librosa.stft(pro_mono, n_fft=n_fft, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    spec = np.mean(D, axis=1)
    spec_db = 20 * np.log10(spec + 1e-10)

    # 16-band summary
    band_edges = np.logspace(np.log10(80), np.log10(min(sr / 2 * 0.95, 18000)), 17)
    bands = []
    for i in range(16):
        mask = (freqs >= band_edges[i]) & (freqs < band_edges[i + 1])
        if mask.any():
            bands.append({
                'freq_hz': round(float(np.sqrt(band_edges[i] * band_edges[i + 1]))),
                'energy_db': round(float(np.mean(spec_db[mask])), 1),
            })

    # Spectral centroid and rolloff
    centroid = round(float(np.mean(librosa.feature.spectral_centroid(y=pro_mono, sr=sr))))
    rolloff = round(float(np.mean(librosa.feature.spectral_rolloff(y=pro_mono, sr=sr))))

    return {
        'bands': bands,
        'centroid_hz': centroid,
        'rolloff_hz': rolloff,
        'summary': f"Pro vocal centroid: {centroid}Hz, rolloff: {rolloff}Hz",
    }


# ─────────────────────────────────────────────────────────────────────────────
# SUGGESTED TARGETS → goes into voice profile
# ─────────────────────────────────────────────────────────────────────────────

def _build_suggested_targets(results):
    """
    Convert analysis results into actionable DSP parameter targets
    that Nova can use as intelligent defaults.

    These do NOT override hardcoded defaults — they're informational
    targets stored in the voice profile for Nova to reference.
    """
    targets = {}

    # From EQ curve
    eq = results.get('eq_curve', {})
    if eq and eq.get('bands'):
        # Find the most significant EQ moves
        bands = eq['bands']
        air_bands = [b for b in bands if b['freq_hz'] >= 8000]
        pres_bands = [b for b in bands if 2000 <= b['freq_hz'] <= 6000]
        body_bands = [b for b in bands if 150 <= b['freq_hz'] <= 500]

        if air_bands:
            targets['target_air_db'] = round(float(np.mean([b['gain_db'] for b in air_bands])), 1)
        if pres_bands:
            targets['target_presence_db'] = round(float(np.mean([b['gain_db'] for b in pres_bands])), 1)
        if body_bands:
            targets['target_body_db'] = round(float(np.mean([b['gain_db'] for b in body_bands])), 1)

        targets['eq_summary'] = eq.get('summary', '')

    # From compression
    comp = results.get('compression', {})
    if comp:
        if comp.get('pro_dynamic_range_db'):
            targets['target_dynamic_range_db'] = comp['pro_dynamic_range_db']
        if comp.get('pro_crest_factor_db'):
            targets['target_crest_factor_db'] = comp['pro_crest_factor_db']
        if comp.get('estimated_ratio'):
            targets['target_compression_ratio'] = comp['estimated_ratio']
        targets['compression_intensity'] = comp.get('intensity', 'moderate')

    # From reverb
    reverb = results.get('reverb', {})
    if reverb:
        if reverb.get('estimated_rt60_s'):
            targets['target_reverb_rt60_s'] = reverb['estimated_rt60_s']
        if reverb.get('estimated_predelay_ms'):
            targets['target_reverb_predelay_ms'] = reverb['estimated_predelay_ms']
        targets['reverb_character'] = reverb.get('character', 'unknown')
        targets['reverb_level'] = reverb.get('reverb_level', 'moderate')

    # From stereo
    stereo = results.get('stereo', {})
    if stereo:
        targets['target_stereo_width'] = stereo.get('width', 0)
        targets['target_correlation'] = stereo.get('correlation', 1.0)
        if stereo.get('has_adt'):
            targets['pro_uses_adt'] = True
            targets['target_adt_delay_ms'] = stereo.get('adt_delay_ms', 20)

    # From saturation
    sat = results.get('saturation', {})
    if sat and sat.get('type', 'unknown') != 'unknown':
        targets['target_saturation_type'] = sat.get('type', 'clean')
        targets['target_saturation_drive'] = sat.get('estimated_drive', 0)

    # From air/presence
    ap = results.get('air_presence', {})
    if ap:
        if 'air_change_db' in ap:
            targets['pro_air_boost_db'] = ap['air_change_db']
        if 'presence_change_db' in ap:
            targets['pro_presence_boost_db'] = ap['presence_change_db']

    # From de-essing
    ds = results.get('deessing', {})
    if ds:
        targets['pro_deessing_intensity'] = ds.get('intensity', 'unknown')
        if ds.get('sibilance_reduction_db'):
            targets['pro_sibilance_reduction_db'] = ds['sibilance_reduction_db']

    return targets


# ─────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _freq_label(freq):
    """Human-readable frequency band label."""
    if freq < 100:
        return "sub"
    elif freq < 250:
        return "low/warmth"
    elif freq < 500:
        return "low-mid/body"
    elif freq < 1000:
        return "mid/boxiness"
    elif freq < 2000:
        return "upper-mid"
    elif freq < 4000:
        return "presence"
    elif freq < 6000:
        return "clarity"
    elif freq < 10000:
        return "brilliance"
    else:
        return "air"


def _windowed_rms(audio, hop):
    """Compute RMS in non-overlapping windows."""
    frames = []
    for i in range(0, len(audio) - hop, hop):
        rms = np.sqrt(np.mean(audio[i:i + hop] ** 2))
        if rms > 1e-8:  # skip silence
            frames.append(rms)
    return np.array(frames) if frames else np.array([1e-8])


def _dynamic_range_db(rms_frames):
    """Dynamic range from RMS frames (95th percentile - 5th percentile in dB)."""
    if len(rms_frames) < 2:
        return 0.0
    rms_db = 20 * np.log10(rms_frames + 1e-10)
    return float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))


def _measure_harmonics(mono, sr, fundamental, n_fft, n_harmonics=6):
    """Measure energy at harmonic frequencies."""
    D = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    spec = np.mean(D, axis=1)
    spec_db = 20 * np.log10(spec + 1e-10)

    harmonics = {}
    for h in range(1, n_harmonics + 1):
        target_freq = fundamental * h
        if target_freq >= sr / 2:
            break
        # Find closest frequency bin
        idx = np.argmin(np.abs(freqs - target_freq))
        # Average over a small window around the harmonic
        window = max(1, int(50 / (freqs[1] - freqs[0])))  # 50Hz window
        start = max(0, idx - window)
        end = min(len(spec_db), idx + window)
        harmonics[h] = round(float(np.max(spec_db[start:end])), 1)

    return harmonics
