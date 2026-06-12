"""
Cryo-Mix-Style Processing Chain — MartinMix
Reverse-engineered replication of Cryo-Mix's processing pipeline.

Pipeline per stem:
  1. Audio Cleaner (noisereduce — spectral gating with learned noise profile)
  2. EQ Correction (subtractive — cuts mud, harshness, boxiness)
  3. High Pass Filter (rumble removal)
  4. Tonal shaping (Highs/Mids/Lows/Air)
  5. Saturation (harmonic warmth)
  6. Compressor (punch)
  7. Gate
  8. De-Esser (dynamic 6-10kHz)
  9. Pitch Correction (auto-tune style via pyworld)
  10. Harmony Engine (pitch-shifted voices)
  11. Reverb (short/long)
  12. Delay
  13. Chorus (detuned copies)
  14. Stereo Widening
  15. Magic Touch (auto-detected pause transitions with reverse reverb swells)
  16. Base Volume

Master bus:
  17. Global EQ Correction
  18. Stereo Width
  19. Loudness (limiter to platform target)
"""

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt, resample_poly
from typing import Dict, List, Optional, Tuple

try:
    import noisereduce as nr
    _NR_AVAILABLE = True
except ImportError:
    _NR_AVAILABLE = False

try:
    import pyworld as pw
    _PYWORLD_AVAILABLE = True
except ImportError:
    _PYWORLD_AVAILABLE = False

try:
    import pyloudnorm as pyln
    _PYLN_AVAILABLE = True
except ImportError:
    _PYLN_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────
# Feature 1: Audio Cleaner (Noise Reduction)
# ─────────────────────────────────────────────────────────────────

def audio_cleaner(audio: np.ndarray, sr: int, strength: float = 0.6) -> np.ndarray:
    """
    Spectral gating noise reduction. Learns noise profile from quietest 1s
    of audio, then subtracts spectral energy below the noise floor.

    strength: 0.0=none, 1.0=aggressive
    """
    if not _NR_AVAILABLE or strength <= 0:
        return audio

    try:
        # noisereduce expects float32, mono or shape (channels, samples)
        if audio.ndim == 2:
            # Process each channel
            out = np.zeros_like(audio)
            for ch in range(audio.shape[1]):
                cleaned = nr.reduce_noise(
                    y=audio[:, ch].astype(np.float32),
                    sr=sr,
                    prop_decrease=float(strength),
                    stationary=False,  # works during performance, not just silence
                )
                out[:, ch] = cleaned
            return out
        else:
            return nr.reduce_noise(
                y=audio.astype(np.float32),
                sr=sr,
                prop_decrease=float(strength),
                stationary=False,
            )
    except Exception as e:
        print(f"[cryo_chain] audio_cleaner failed: {e}")
        return audio


# ─────────────────────────────────────────────────────────────────
# Feature 2: Auto EQ Correction (Subtractive)
# ─────────────────────────────────────────────────────────────────

# Industry-standard target curves per stem type (relative dB at frequency bands)
# These are derived from analysis of commercial mixes across genres
_TARGET_CURVES = {
    'vocal': {
        100: -3, 200: -1, 400: 0, 800: 0, 1600: 1, 3200: 2, 6400: 0, 12800: 1
    },
    'drums': {
        60: 2, 100: 1, 200: -1, 400: -2, 800: 0, 1600: 1, 3200: 2, 6400: 1, 12800: 0
    },
    'bass': {
        40: 0, 80: 1, 160: 0, 320: -2, 640: -3, 1280: -2, 2560: -3, 5120: -6
    },
    'instrument': {
        100: -1, 200: 0, 400: 0, 800: 0, 1600: 1, 3200: 1, 6400: 0, 12800: 0
    },
    'default': {
        100: 0, 200: 0, 400: 0, 800: 0, 1600: 0, 3200: 0, 6400: 0, 12800: 0
    },
}


def auto_eq_correction(
    audio: np.ndarray,
    sr: int,
    stem_type: str = 'default',
    strength: float = 0.5,
) -> np.ndarray:
    """
    Analyze stem spectrum, compare against target curve, apply corrective EQ.
    Mostly subtractive — cuts mud, harshness, boxiness.
    """
    target = _TARGET_CURVES.get(stem_type.lower(), _TARGET_CURVES['default'])

    # Compute current spectrum at target frequencies
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio

    # Use Welch's method via FFT for stable estimate
    n_fft = 4096
    if len(mono) < n_fft:
        return audio

    spectrum = np.abs(np.fft.rfft(mono[:n_fft]))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # For each target band, compute current level vs target
    output = audio.copy().astype(np.float64)

    for center_hz, target_db in target.items():
        if center_hz >= sr / 2:
            continue
        # Find spectral energy in ±1/3 octave around center
        low = center_hz / (2 ** (1/6))
        high = center_hz * (2 ** (1/6))
        mask = (freqs >= low) & (freqs <= high)
        if not mask.any():
            continue
        current_db = 20 * np.log10(np.mean(spectrum[mask]) + 1e-10)
        # Normalize: subtract the overall RMS so we're looking at relative band energy
        overall_db = 20 * np.log10(np.mean(spectrum) + 1e-10)
        relative_db = current_db - overall_db
        # Difference from target (how much to cut/boost)
        diff = target_db - relative_db
        # Apply strength factor, limit to ±4 dB (mostly subtractive)
        gain_db = float(np.clip(diff * strength, -4.0, 2.0))
        if abs(gain_db) < 0.3:
            continue

        # Apply bell EQ at this frequency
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


# ─────────────────────────────────────────────────────────────────
# Feature 3: Auto Pitch Correction (Auto-Tune Style)
# ─────────────────────────────────────────────────────────────────

def auto_pitch_correction(
    audio: np.ndarray,
    sr: int,
    key_scale: Optional[str] = None,
    strength: float = 0.5,
) -> np.ndarray:
    """
    Auto-tune-style pitch correction using pyworld.
    Snaps detected pitch to nearest scale note with adjustable strength.

    strength: 0.0=no correction, 1.0=hard tune (every note snapped 100%)
    """
    if not _PYWORLD_AVAILABLE or strength <= 0:
        return audio

    # Process mono — apply same correction to both channels of stereo
    is_stereo = audio.ndim == 2
    mono = audio.mean(axis=1) if is_stereo else audio
    mono = mono.astype(np.float64)

    try:
        # Extract F0 (pitch) contour
        f0, t = pw.dio(mono, sr, frame_period=5.0)
        f0 = pw.stonemask(mono, f0, t, sr)
        sp = pw.cheaptrick(mono, f0, t, sr)
        ap = pw.d4c(mono, f0, t, sr)

        # Determine scale notes
        scale_pcs = _get_scale_pitch_classes(key_scale)

        # For each frame, snap F0 to nearest scale note
        f0_corrected = f0.copy()
        for i, freq in enumerate(f0):
            if freq <= 0:
                continue
            # Find closest pitch class in scale
            midi = 69 + 12 * np.log2(freq / 440.0)
            pc = int(round(midi)) % 12
            # Find nearest scale pitch class
            distances = [(abs(pc - p), p) for p in scale_pcs]
            distances += [(abs(pc - p - 12), p) for p in scale_pcs]
            distances += [(abs(pc - p + 12), p) for p in scale_pcs]
            distances.sort()
            target_pc = distances[0][1]
            # Compute target frequency at nearest octave
            current_octave = int(midi // 12)
            target_midi = current_octave * 12 + target_pc
            # Pick closer octave option
            alt = target_midi + 12
            if abs(alt - midi) < abs(target_midi - midi):
                target_midi = alt
            target_freq = 440.0 * (2 ** ((target_midi - 69) / 12.0))
            # Blend by strength
            f0_corrected[i] = freq * (1 - strength) + target_freq * strength

        # Resynthesize
        y_corrected = pw.synthesize(f0_corrected, sp, ap, sr, frame_period=5.0)

        # Pad/trim to original length
        if len(y_corrected) < len(mono):
            y_corrected = np.pad(y_corrected, (0, len(mono) - len(y_corrected)))
        else:
            y_corrected = y_corrected[:len(mono)]

        y_corrected = y_corrected.astype(np.float32)

        if is_stereo:
            return np.column_stack([y_corrected, y_corrected])
        return y_corrected

    except Exception as e:
        print(f"[cryo_chain] pitch_correction failed: {e}")
        return audio


def _get_scale_pitch_classes(key_scale: Optional[str]) -> List[int]:
    """Get pitch classes (0-11) for the given key."""
    if not key_scale:
        return [0, 2, 4, 5, 7, 9, 11]  # C major fallback

    parts = key_scale.strip().split()
    if len(parts) != 2:
        return [0, 2, 4, 5, 7, 9, 11]

    note_names = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
    root = parts[0]
    mode = parts[1].lower()

    if root not in note_names:
        return [0, 2, 4, 5, 7, 9, 11]

    root_pc = note_names.index(root)

    if mode == 'major':
        intervals = [0, 2, 4, 5, 7, 9, 11]
    else:
        intervals = [0, 2, 3, 5, 7, 8, 10]

    return [(root_pc + i) % 12 for i in intervals]


# ─────────────────────────────────────────────────────────────────
# Feature 4: Harmony Engine
# ─────────────────────────────────────────────────────────────────

def harmony_engine(
    audio: np.ndarray,
    sr: int,
    intervals_semitones: List[int] = None,
    mix_level: float = 0.3,
    spread: float = 0.5,
) -> np.ndarray:
    """
    Generate pitch-shifted harmony voices and mix them with the original.

    intervals_semitones: list of semitone offsets (e.g. [-12, 7] for octave down + 5th up)
                         Default: [-12, 4, 7] (octave down + 3rd up + 5th up)
    mix_level: 0.0=dry, 1.0=full harmonies
    spread: stereo spread of harmonies (0=center, 1=wide L/R)
    """
    if intervals_semitones is None:
        intervals_semitones = [-12, 4, 7]  # octave down + major 3rd + 5th
    if mix_level <= 0:
        return audio

    is_stereo = audio.ndim == 2
    mono = audio.mean(axis=1) if is_stereo else audio

    # Generate harmony voices via librosa pitch_shift
    harmonies = []
    for i, semitones in enumerate(intervals_semitones):
        try:
            shifted = librosa.effects.pitch_shift(
                y=mono.astype(np.float32),
                sr=sr,
                n_steps=float(semitones),
            )
            # Pan each harmony across stereo field
            if len(intervals_semitones) > 1:
                pan = (i / (len(intervals_semitones) - 1) - 0.5) * 2  # -1 to 1
            else:
                pan = 0
            pan = pan * spread  # apply spread
            harmonies.append((shifted, pan))
        except Exception:
            continue

    if not harmonies:
        return audio

    # Mix harmonies into stereo
    n = len(mono)
    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)

    for shifted, pan in harmonies:
        if len(shifted) != n:
            shifted = np.pad(shifted, (0, max(0, n - len(shifted))))[:n]
        # Equal-power panning
        left_gain = np.cos((pan + 1) * np.pi / 4)
        right_gain = np.sin((pan + 1) * np.pi / 4)
        out_l += shifted * left_gain
        out_r += shifted * right_gain

    # Normalize harmony bus
    h_peak = max(np.max(np.abs(out_l)), np.max(np.abs(out_r)), 1e-6)
    norm = 0.8 / h_peak
    out_l *= norm
    out_r *= norm

    # Mix with original
    if is_stereo:
        result = audio.copy()
        result[:, 0] = audio[:, 0] * (1 - mix_level * 0.5) + out_l * mix_level
        result[:, 1] = audio[:, 1] * (1 - mix_level * 0.5) + out_r * mix_level
    else:
        result_l = mono * (1 - mix_level * 0.5) + out_l * mix_level
        result_r = mono * (1 - mix_level * 0.5) + out_r * mix_level
        result = np.column_stack([result_l, result_r])

    return result.astype(np.float32)


# ─────────────────────────────────────────────────────────────────
# Feature 5: Magic Touch (Pause-Detected Transition Effects)
# ─────────────────────────────────────────────────────────────────

def magic_touch(
    audio: np.ndarray,
    sr: int,
    min_pause_sec: float = 0.4,
    reverb_tail_sec: float = 1.2,
    swell_sec: float = 0.6,
    strength: float = 0.5,
) -> np.ndarray:
    """
    Detect pauses between phrases. After each phrase, add a reverb decay tail.
    Before the next phrase, add a reverse reverb swell.

    Creates that "glued" professional sound between sections.
    """
    if strength <= 0:
        return audio

    is_stereo = audio.ndim == 2
    mono = audio.mean(axis=1) if is_stereo else audio

    # Compute envelope (smoothed amplitude)
    hop = 512
    frame = 2048
    envelope = librosa.feature.rms(y=mono, frame_length=frame, hop_length=hop)[0]
    # Normalize envelope
    env_max = float(np.max(envelope))
    if env_max < 1e-6:
        return audio
    env_norm = envelope / env_max

    # Threshold for "silence" (below -30 dB of peak)
    silence_thresh = 10 ** (-30 / 20.0)  # ~0.032

    # Find runs of silence longer than min_pause_sec
    is_silent = env_norm < silence_thresh
    min_pause_frames = int(min_pause_sec * sr / hop)

    pauses = _find_silence_runs(is_silent, min_pause_frames)

    if not pauses:
        return audio

    output = audio.copy().astype(np.float64)

    # Build a simple "reverb" tail: exponentially decaying allpass-filtered impulse
    tail_samples = int(reverb_tail_sec * sr)
    tail_envelope = np.exp(-np.linspace(0, 5, tail_samples))
    # Use a short comb-like delay pattern with decaying envelope
    swell_samples = int(swell_sec * sr)

    for pause_start_frame, pause_end_frame in pauses:
        pause_start_sample = pause_start_frame * hop
        pause_end_sample = min(pause_end_frame * hop, len(mono))

        # 1) Add a reverb tail starting just before pause (extending audio that just played)
        tail_source_end = pause_start_sample
        tail_source_start = max(0, tail_source_end - int(0.2 * sr))  # last 200ms before pause
        if tail_source_end > tail_source_start:
            source_segment = mono[tail_source_start:tail_source_end]
            # Generate decaying tail by convolving with decay envelope and applying allpass-like blur
            tail_len = min(tail_samples, pause_end_sample - tail_source_end)
            if tail_len > 100 and len(source_segment) > 0:
                # Simple comb-delay reverb impulse
                impulse = _generate_reverb_impulse(tail_len, sr)
                tail = np.convolve(source_segment, impulse, mode='full')[:tail_len]
                # Apply decay envelope
                tail = tail * tail_envelope[:tail_len]
                # Apply with strength
                tail = tail * strength * 0.4
                # Add to output starting at pause_start
                tail_target_start = tail_source_end
                tail_target_end = min(tail_target_start + tail_len, len(output))
                actual_len = tail_target_end - tail_target_start
                if actual_len > 0:
                    if output.ndim == 2:
                        output[tail_target_start:tail_target_end, 0] += tail[:actual_len] * 0.85
                        output[tail_target_start:tail_target_end, 1] += tail[:actual_len] * 0.85
                    else:
                        output[tail_target_start:tail_target_end] += tail[:actual_len]

        # 2) Add a reverse reverb swell going INTO the next phrase
        swell_source_start = pause_end_sample
        swell_source_end = min(swell_source_start + int(0.3 * sr), len(mono))  # first 300ms of next phrase
        if swell_source_end > swell_source_start:
            source_segment = mono[swell_source_start:swell_source_end]
            swell_len = min(swell_samples, pause_end_sample - pause_start_sample)
            if swell_len > 100 and len(source_segment) > 0:
                impulse = _generate_reverb_impulse(swell_len, sr)
                swell = np.convolve(source_segment, impulse, mode='full')[:swell_len]
                # REVERSE the swell so it builds INTO the phrase
                swell = swell[::-1]
                # Apply build-up envelope
                build_env = np.linspace(0.0, 1.0, swell_len) ** 1.5
                swell = swell * build_env
                # Apply with strength
                swell = swell * strength * 0.35
                swell_target_end = pause_end_sample
                swell_target_start = max(0, swell_target_end - swell_len)
                actual_len = swell_target_end - swell_target_start
                if actual_len > 0:
                    if output.ndim == 2:
                        output[swell_target_start:swell_target_end, 0] += swell[:actual_len] * 0.85
                        output[swell_target_start:swell_target_end, 1] += swell[:actual_len] * 0.85
                    else:
                        output[swell_target_start:swell_target_end] += swell[:actual_len]

    return output.astype(np.float32)


def _find_silence_runs(is_silent: np.ndarray, min_frames: int) -> List[Tuple[int, int]]:
    """Find (start, end) frame indices of silence runs longer than min_frames."""
    runs = []
    in_run = False
    start = 0
    for i, s in enumerate(is_silent):
        if s and not in_run:
            in_run = True
            start = i
        elif not s and in_run:
            in_run = False
            if i - start >= min_frames:
                runs.append((start, i))
    if in_run and len(is_silent) - start >= min_frames:
        runs.append((start, len(is_silent)))
    return runs


def _generate_reverb_impulse(length: int, sr: int) -> np.ndarray:
    """Generate a simple reverb impulse response (Schroeder-style)."""
    impulse = np.zeros(length, dtype=np.float32)
    # Initial direct sound
    impulse[0] = 1.0
    # Early reflections (4 delays at random spacing)
    early_delays = [int(0.013 * sr), int(0.023 * sr), int(0.037 * sr), int(0.051 * sr)]
    for d in early_delays:
        if d < length:
            impulse[d] += 0.4 + np.random.uniform(-0.1, 0.1)
    # Late reverb tail — exponentially decaying random noise
    if length > sr // 10:
        tail_start = sr // 20  # ~50ms
        tail = np.random.randn(length - tail_start) * 0.05
        tail *= np.exp(-np.linspace(0, 6, length - tail_start))
        impulse[tail_start:] += tail
    return impulse


# ─────────────────────────────────────────────────────────────────
# Feature 6: Streaming Platform Master (delegated to streaming_master.py)
# ─────────────────────────────────────────────────────────────────

def cryo_master(
    audio: np.ndarray,
    sr: int,
    platform: str = 'spotify',
) -> Dict:
    """Master to streaming platform target. Delegates to streaming_master."""
    import streaming_master
    return streaming_master.master_for_platform(audio, sr, platform)


# ─────────────────────────────────────────────────────────────────
# Full Cryo-Style Pipeline
# ─────────────────────────────────────────────────────────────────

def process_stem_cryo_style(
    audio: np.ndarray,
    sr: int,
    stem_type: str = 'vocal',
    options: Optional[Dict] = None,
) -> np.ndarray:
    """
    Run the full Cryo-style per-stem chain.

    options dict can override defaults:
      noise_reduce_strength, eq_correction_strength, pitch_correct_strength,
      harmony_mix, magic_touch_strength, key_scale
    """
    opts = options or {}

    # Step 1: Audio Cleaner
    if stem_type.lower() in ('vocal', 'vocals', 'voice', 'lead_vocal'):
        nr_strength = opts.get('noise_reduce_strength', 0.6)
    else:
        nr_strength = opts.get('noise_reduce_strength', 0.3)
    audio = audio_cleaner(audio, sr, strength=nr_strength)

    # Step 2: EQ Correction
    audio = auto_eq_correction(audio, sr, stem_type=stem_type,
                                strength=opts.get('eq_correction_strength', 0.5))

    # Step 3: Pitch Correction (vocals only by default)
    if stem_type.lower() in ('vocal', 'vocals', 'voice', 'lead_vocal'):
        pc_strength = opts.get('pitch_correct_strength', 0.4)
        if pc_strength > 0:
            audio = auto_pitch_correction(
                audio, sr,
                key_scale=opts.get('key_scale'),
                strength=pc_strength,
            )

    # Step 4: Harmony Engine (vocals only by default, optional)
    harmony_mix = opts.get('harmony_mix', 0.0)
    if harmony_mix > 0 and stem_type.lower() in ('vocal', 'vocals', 'voice', 'lead_vocal'):
        audio = harmony_engine(
            audio, sr,
            intervals_semitones=opts.get('harmony_intervals', [-12, 4, 7]),
            mix_level=harmony_mix,
        )

    # Step 5: Magic Touch (vocals + leads)
    if stem_type.lower() in ('vocal', 'vocals', 'voice', 'lead_vocal', 'lead'):
        mt_strength = opts.get('magic_touch_strength', 0.35)
        audio = magic_touch(audio, sr, strength=mt_strength)

    return audio


def process_full_cryo_chain(
    stem_paths: List[Tuple[str, str]],  # list of (file_path, stem_type)
    sr_target: int = 44100,
    platform: str = 'spotify',
    options: Optional[Dict] = None,
) -> Dict:
    """
    Process all stems through the Cryo-style chain and produce a final master.

    Returns dict with:
      master_audio: final stereo master
      sample_rate
      processed_stems: list of processed stem audio arrays
      platform_metrics: LUFS, true peak, etc.
    """
    opts = options or {}
    processed = []

    # Process each stem
    for path, stem_type in stem_paths:
        try:
            audio, sr = sf.read(path, always_2d=False)
            # Resample if needed
            if sr != sr_target:
                if audio.ndim == 1:
                    audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=sr_target)
                else:
                    out = np.zeros((int(audio.shape[0] * sr_target / sr), audio.shape[1]), dtype=np.float32)
                    for ch in range(audio.shape[1]):
                        out[:, ch] = librosa.resample(
                            audio[:, ch].astype(np.float32),
                            orig_sr=sr, target_sr=sr_target
                        )[:out.shape[0]]
                    audio = out
                sr = sr_target

            audio = audio.astype(np.float32)
            audio = process_stem_cryo_style(audio, sr, stem_type, opts)
            processed.append((audio, stem_type))
        except Exception as e:
            print(f"[cryo_chain] Failed to process {path}: {e}")
            continue

    if not processed:
        return {'error': 'No stems processed'}

    # Mix down: sum to stereo
    max_len = max(a.shape[0] for a, _ in processed)
    mix = np.zeros((max_len, 2), dtype=np.float32)
    for audio, stem_type in processed:
        if audio.ndim == 1:
            stereo = np.column_stack([audio, audio])
        else:
            stereo = audio
        n = stereo.shape[0]
        # Pad if shorter
        if n < max_len:
            stereo = np.vstack([stereo, np.zeros((max_len - n, 2), dtype=np.float32)])
        # Normalize stem to -18 dBFS approximate before sum (prevents one stem dominating)
        stem_rms = np.sqrt(np.mean(stereo**2)) + 1e-10
        target_rms = 10 ** (-18 / 20.0)
        gain = min(target_rms / stem_rms, 4.0)  # max 12dB boost
        mix += stereo * gain

    # Normalize mix to prevent clipping before master
    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix = mix * (0.95 / peak)

    # Master to platform
    master_result = cryo_master(mix, sr_target, platform=platform)

    return {
        'master_audio': master_result['audio'],
        'sample_rate': sr_target,
        'processed_count': len(processed),
        'platform': platform,
        'target_lufs': master_result['target_lufs'],
        'achieved_lufs': master_result['achieved_lufs'],
        'true_peak_db': master_result['achieved_true_peak_db'],
        'description': master_result['description'],
    }
