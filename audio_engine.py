"""
MartinMix Studio v9 — Audio Engine
Complete DSP engine + v9 spectral intelligence layer.

New in v9:
  - get_spectral_report()       → Nova's hearing (real audio analysis before any param generation)
  - detect_frequency_collisions() → cross-stem masking detection
  - process_stem_with_sections() → dynamic section-aware processing
  - VersionManager              → A/B versioning
  - separate_stems_demucs()     → optional Demucs stem separation
"""

import os
import json
import shutil
import numpy as np

def _to_python(obj):
    import numpy as np
    if isinstance(obj, dict):   return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_to_python(v) for v in obj]
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    return obj

import soundfile as sf
import librosa
import librosa.effects
import librosa.feature
import pyloudnorm as pyln
from datetime import datetime
from scipy.signal import butter, sosfilt, savgol_filter, find_peaks, resample_poly

try:
    from pedalboard import (
        Pedalboard, Compressor, Gain, Reverb, Delay,
        NoiseGate, HighpassFilter, LowpassFilter,
        LowShelfFilter, HighShelfFilter, PeakFilter,
    )
    PEDALBOARD_AVAILABLE = True
except ImportError:
    PEDALBOARD_AVAILABLE = False
    print("WARNING: pedalboard not available — DSP will be limited")

try:
    import demucs.separate
    DEMUCS_AVAILABLE = True
except ImportError:
    DEMUCS_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

STEM_TYPES = [
    'lead_vocal', 'harmony_vocal', 'adlib_vocal', 'background_vocal', 'vocal_auto',
    'kick', 'snare', 'hihat', 'drum_full',
    'bass', 'guitar', 'keys', 'synth', 'pad', 'strings', 'brass', 'fx',
    'instrument', 'backing_track',
]

VOCAL_TYPES = {'lead_vocal', 'harmony_vocal', 'adlib_vocal', 'background_vocal', 'vocal_auto'}
DRUM_TYPES  = {'kick', 'snare', 'hihat', 'drum_full'}

# Hard guardrail: max pitch-correction strength allowed on the lead chain.
# pyworld/WORLD resynthesis regenerates phase; above this it produces the
# metallic flutter Martin flagged. Poisoned profiles/Nova have requested 0.70 —
# this clamp makes that physically impossible to reach.
PITCH_CORRECT_MAX = 0.20

# Legacy / Nova-documented param keys → the keys the engine actually reads.
# Without this map, Nova's documented keys silently no-op (the chain reads a
# DIFFERENT name), which is exactly why its "fixes" never landed in the audio.
_PARAM_ALIASES = {
    'de_essing_threshold_db': 'deess_threshold_db',
    'reverb_predelay_s':      'reverb_pre_delay_s',
}


def _normalize_param_aliases(params):
    """Map legacy/Nova param keys onto the keys the engine reads.

    Returns a NEW dict. If both the legacy and canonical key are present, the
    canonical (engine) key wins. Idempotent — a second call is a no-op.
    """
    if not params:
        return dict(params or {})
    out = dict(params)
    for legacy, canon in _PARAM_ALIASES.items():
        if legacy in out:
            out.setdefault(canon, out[legacy])   # don't clobber an explicit canon key
            out.pop(legacy, None)
    return out

LUFS_TARGETS = {
    'lead_vocal':       -16.0,
    'harmony_vocal':    -18.0,
    'adlib_vocal':      -20.0,
    'background_vocal': -22.0,
    'vocal_auto':       -16.0,
    'kick':             -18.0,
    'snare':            -20.0,
    'hihat':            -24.0,
    'drum_full':        -18.0,
    'bass':             -18.0,
    'guitar':           -22.0,
    'keys':             -22.0,
    'synth':            -22.0,
    'pad':              -24.0,
    'strings':          -24.0,
    'brass':            -22.0,
    'fx':               -26.0,
    'instrument':       -20.0,
    'backing_track':    -14.0,   # professionally mastered — match master LUFS directly
}


# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────

FILENAME_KEYWORDS = {
    'lead_vocal':       ['lead_vox', 'lead_vocal', 'leadv', 'main vox', 'main vocal', 'ld vox', 'vox_lead', 'rap', 'verse_vox'],
    'harmony_vocal':    ['harmony', 'harm_', 'harm v', 'harv', 'stack', 'double', 'dbl vox'],
    'adlib_vocal':      ['adlib', 'ad lib', 'ad_lib', 'adl', 'freestyle', 'runs', 'riff', 'throw'],
    'background_vocal': ['bgv', 'bg_vox', 'background_voc', 'bg voc', 'choir', 'group vox', 'bkg'],
    'kick':             ['kick', 'bd ', 'bass_drum', 'kd ', 'kick_', '808_kick'],
    'snare':            ['snare', 'sd ', 'snr', 'snr_', 'clap'],
    'hihat':            ['hihat', 'hi_hat', 'hi-hat', 'hh ', 'hat ', 'cymbal', 'ride'],
    'drum_full':        ['drum', 'drums', 'full_kit', 'drum_bus', 'drum_buss', 'perc_full'],
    'bass':             ['bass', '808', 'sub_bass', 'bassline', 'bass_line'],
    'guitar':           ['guitar', 'gtr', 'git ', 'rhythm gtr', 'lead gtr', 'riff_'],
    'keys':             ['keys', 'piano', 'pno', 'keyboard', 'ep ', 'rhodes', 'clav', 'organ'],
    'synth':            ['synth', 'syn ', 'lead_syn', 'arp', 'pluck', 'lead synth'],
    'pad':              ['pad', 'ambient', 'texture', 'atmo', 'atmosphere', 'drone'],
    'strings':          ['strings', 'string ', 'violin', 'cello', 'viola', 'orchestra', 'vln'],
    'brass':            ['brass', 'horn', 'trumpet', 'sax', 'trombone', 'trpt'],
    'fx':               ['fx', 'sfx', 'effect', 'foley', 'riser', 'sweep', 'transition', 'stab'],
}


def classify_by_filename(filename):
    name = os.path.splitext(filename)[0].lower().replace('_', ' ').replace('-', ' ')
    explicit_vocal = any(k in name for k in ['vox', 'vocal', 'voice', 'sng', 'singer', 'bgv'])
    # Any non-vocal keyword anywhere in the name means an instrument family
    # claims it ('lead guitar', 'lead synth', 'choir pad' are not vocals).
    instrumentish = any(kw in name
                        for t, kws in FILENAME_KEYWORDS.items()
                        if t not in VOCAL_TYPES
                        for kw in kws)
    # Phase 3 fix: bare 'lead'/'harmony'/'choir'/'adlib' name a vocal LAYER in
    # studio exports ('Lead_Background_2', 'Lead_Bridge_1'). The old gate
    # required the literal word vox/vocal, so those fell through to the audio
    # classifier, which read a dense vocal stack as 'instrument' (the Cariñito
    # session shipped with exactly that mis-tag).
    implied_vocal = (not instrumentish) and any(
        k in name for k in ['lead', 'harmony', 'choir', 'adlib', 'ad lib'])
    if explicit_vocal or implied_vocal:
        if any(k in name for k in ['adlib', 'ad lib']):
            return 'adlib_vocal'
        if any(k in name for k in ['harmony', 'harm', 'stack', 'double']):
            return 'harmony_vocal'
        if any(k in name for k in ['bgv', 'bg', 'background', 'choir', 'group']):
            return 'background_vocal'
        return 'lead_vocal'
    for stem_type, keywords in FILENAME_KEYWORDS.items():
        for kw in keywords:
            if kw in name:
                return stem_type
    return None


def classify_by_audio(audio_path):
    try:
        audio, sr = librosa.load(audio_path, sr=22050, mono=True, duration=60)
        D   = np.abs(librosa.stft(audio, n_fft=2048))
        frq = librosa.fft_frequencies(sr=sr, n_fft=2048)

        def be(f_lo, f_hi):
            m = (frq >= f_lo) & (frq <= f_hi)
            return float(np.mean(D[m])) if m.any() else 0.0

        sub, low, lmid = be(20, 80), be(80, 300), be(300, 1000)
        mid, high, air = be(1000, 4000), be(4000, 8000), be(8000, 18000)
        total = sub + low + lmid + mid + high + air + 1e-10

        all_bands_present = all([
            sub/total  > 0.03,
            low/total  > 0.05,
            lmid/total > 0.05,
            mid/total  > 0.05,
            high/total > 0.03,
        ])
        if all_bands_present:
            return 'instrument'

        harmonic, percussive = librosa.effects.hpss(audio)
        h_rms = float(np.sqrt(np.mean(harmonic**2)))
        p_rms = float(np.sqrt(np.mean(percussive**2)))
        tot   = h_rms + p_rms + 1e-10
        hr    = h_rms / tot
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))
        mfcc_var = float(np.mean(np.var(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13), axis=1)))

        if hr > 0.7 and 200 < centroid < 4000 and mfcc_var > 80:
            return 'lead_vocal'
        if p_rms / tot > 0.6:
            if sub/total > 0.15 and centroid < 300:  return 'kick'
            if centroid > 3000 and air > low:          return 'hihat'
            if 300 < centroid < 2500:                  return 'snare'
            return 'drum_full'
        if sub/total > 0.3 and hr > 0.5 and centroid < 400:
            return 'bass'
        if hr > 0.6 and centroid > 1500:
            return 'guitar'
        if hr > 0.7 and centroid < 1500:
            return 'keys'
        return 'instrument'
    except Exception:
        return 'instrument'


def classify_stem(filename, audio_path):
    result = classify_by_filename(filename)
    return result if result else classify_by_audio(audio_path)


def analyze_stem(audio_path, filename):
    """Full analysis for the UI: stem type, BPM, key, LUFS, duration."""
    stem_type = classify_stem(filename, audio_path)
    try:
        audio, sr = librosa.load(audio_path, sr=22050, mono=True, duration=120)

        bpm = 0
        if stem_type not in VOCAL_TYPES:
            try:
                tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
                bpm = round(float(tempo))
            except Exception:
                bpm = 0

        chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
        keys_list = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        key = keys_list[int(np.argmax(np.mean(chroma, axis=1)))]

        meter = pyln.Meter(sr)
        try:
            lufs = round(meter.integrated_loudness(np.stack([audio, audio]).T), 1)
        except Exception:
            lufs = -99.0

        dur = len(audio) / sr
        duration = f"{int(dur // 60)}:{int(dur % 60):02d}"

        return {'stem_type': stem_type, 'bpm': bpm, 'key': key, 'lufs': lufs, 'duration': duration}
    except Exception:
        return {'stem_type': stem_type, 'bpm': 0, 'key': 'Unknown', 'lufs': -99.0, 'duration': '0:00'}


# ─────────────────────────────────────────────────────────────────────────────
# DSP UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def ensure_stereo(audio):
    if audio.ndim == 1:
        return np.stack([audio, audio])
    # Orient channels-first: (N, ch) -> (ch, N)
    if audio.shape[1] < audio.shape[0]:
        audio = audio.T
    # Mono-as-2D (1, N) must expand to real stereo, else downstream stages that
    # index channel [1] (reverb, widening) crash or process only one channel.
    if audio.shape[0] == 1:
        return np.vstack([audio[0], audio[0]])
    return audio[:2] if audio.shape[0] > 2 else audio

def ensure_mono(audio):
    if audio.ndim == 2:
        return np.mean(audio[:2], axis=0) if audio.shape[0] >= 2 else audio.flatten()
    return audio.flatten()

def db_to_lin(db):     return 10 ** (db / 20.0)
def lin_to_db(lin):   return 20 * np.log10(np.maximum(np.abs(lin), 1e-10))

# ─────────────────────────────────────────────────────────────────────────────
# TASK 1 — TEMPO-SYNC UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def get_tempo_sync_values(bpm):
    """Return common rhythmic time values in milliseconds for a given BPM."""
    if not bpm or bpm <= 0:
        bpm = 120
    bpm = float(bpm)
    return {
        'bpm':               bpm,
        'quarter_note_ms':   60000.0 / bpm,
        'eighth_note_ms':    30000.0 / bpm,
        'sixteenth_note_ms': 15000.0 / bpm,
        'dotted_eighth_ms':  45000.0 / bpm,
    }


def soft_clip(audio, threshold=0.95):
    sign = np.sign(audio)
    a    = np.abs(audio)
    return sign * np.where(
        a < threshold,
        a,
        threshold + (1 - threshold) * np.tanh((a - threshold) / (1 - threshold + 1e-10))
    )


def true_peak_limit(audio, sr, ceiling_db=-1.0, oversample=4):
    """
    TRUE-PEAK (inter-sample) limiter, ITU-R BS.1770 style (4x oversampling).

    A sample-peak limiter leaves inter-sample peaks uncontrolled — they reconstruct
    above 0 dBFS in the DAC / lossy encoder and clip (the shipped master measured
    +0.94 dBTP). This detects inter-sample peaks in an oversampled domain and
    applies the gain-reduction ENVELOPE back to the ORIGINAL-rate signal.

    NB: decimating a *limited oversampled signal* does NOT control true peaks — the
    decimation reintroduces inter-sample overs (a real bug an earlier version hit).
    Scaling the original samples by the envelope is what actually bounds the peak.

    audio: channels-first (ch, N) float. Returns same shape, float64, with true
    peak <= ceiling_db (aimed 0.3 dB under for reconstruction headroom).
    """
    from scipy.ndimage import minimum_filter1d
    audio = ensure_stereo(np.asarray(audio, dtype=np.float64))
    n = audio.shape[1]
    ceiling_lin = db_to_lin(ceiling_db)
    target = db_to_lin(ceiling_db - 0.3)               # aim under the ceiling
    if oversample > 1:
        up = resample_poly(audio, oversample, 1, axis=1)
    else:
        up = audio
    peak = np.max(np.abs(up), axis=0)                  # inter-sample peak envelope
    g_req = np.minimum(1.0, target / (peak + 1e-12))   # gain to hold each ISP under target
    # Lookahead + hold: gain dips just before and stays through each peak.
    hold = max(1, int(sr * oversample * 0.0015))       # ~1.5 ms
    g_req = minimum_filter1d(g_req, size=2 * hold + 1, mode='nearest')
    # Collapse the oversampled gain back to original rate (worst gain per sample).
    if oversample > 1:
        g = g_req[:n * oversample].reshape(n, oversample).min(axis=1)
    else:
        g = g_req[:n]
    y = audio * g[None, :]
    # Final hard safety at the ceiling — should not engage if limiting worked.
    return np.clip(y, -ceiling_lin, ceiling_lin)


def dc_block(audio):
    """Remove the 0 Hz (DC) component per channel by mean subtraction.

    The master chain (asymmetric tape/warmth saturation) introduces a small DC
    offset even though the delivered stems are DC-clean (audit measured ~-43 dBFS
    DC on the master vs <=-66 dBFS on every input stem). DC wastes headroom, can
    click on edit points, and stresses woofers. Mean subtraction removes ONLY the
    0 Hz bin — every audible frequency is untouched, so this is tone-neutral
    (verified in test_master_dcblock.py).

    audio: channels-first (ch, N) or (N,) float. Returns same shape, float64.
    """
    a = np.asarray(audio, dtype=np.float64)
    return a - np.mean(a, axis=-1, keepdims=True)


def bpf(audio, sr, f_lo=None, f_hi=None, order=4):
    nyq = sr / 2.0
    if f_lo and f_hi:
        Wn, bt = [np.clip(f_lo/nyq, 1e-6, .9999), np.clip(f_hi/nyq, 1e-6, .9999)], 'bandpass'
    elif f_lo:
        Wn, bt = np.clip(f_lo/nyq, 1e-6, .9999), 'high'
    else:
        Wn, bt = np.clip(f_hi/nyq, 1e-6, .9999), 'low'
    sos = butter(order, Wn, btype=bt, output='sos')
    if audio.ndim == 2:
        return np.array([sosfilt(sos, audio[i]) for i in range(audio.shape[0])])
    return sosfilt(sos, audio)

def lr_crossover(audio, sr, xo_hz, order=4):
    lo = bpf(audio, sr, f_hi=xo_hz, order=order)
    hi = bpf(audio, sr, f_lo=xo_hz, order=order)
    return lo, hi


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM DSP ALGORITHMS
# ─────────────────────────────────────────────────────────────────────────────

def multiband_compress(audio, sr, params=None):
    """5-band multiband compressor using Linkwitz-Riley crossovers."""
    if params is None: params = {}
    xovers = [80, 250, 2000, 8000]
    s1, r1 = lr_crossover(audio, sr, xovers[0])
    s2, r2 = lr_crossover(r1, sr, xovers[1])
    s3, r3 = lr_crossover(r2, sr, xovers[2])
    s4, r4 = lr_crossover(r3, sr, xovers[3])
    bands  = [s1, s2, s3, s4, r4]
    names  = ['sub', 'low', 'mid', 'high', 'air']
    defaults = {
        'sub':  {'threshold': -18, 'ratio': 3.0, 'attack': 30, 'release': 200, 'makeup': 2.0},
        'low':  {'threshold': -20, 'ratio': 2.5, 'attack': 20, 'release': 150, 'makeup': 1.5},
        'mid':  {'threshold': -22, 'ratio': 2.0, 'attack': 10, 'release': 100, 'makeup': 1.0},
        'high': {'threshold': -24, 'ratio': 1.8, 'attack':  5, 'release':  80, 'makeup': 0.5},
        'air':  {'threshold': -28, 'ratio': 1.5, 'attack':  3, 'release':  50, 'makeup': 0.0},
    }
    processed = []
    for band, nm in zip(bands, names):
        s = {**defaults[nm], **params.get(nm, {})}
        if not PEDALBOARD_AVAILABLE:
            processed.append(band); continue
        pb = Pedalboard([
            Compressor(threshold_db=s['threshold'], ratio=s['ratio'],
                       attack_ms=s['attack'], release_ms=s['release']),
            Gain(gain_db=s['makeup'])
        ])
        processed.append(pb(ensure_stereo(band).astype(np.float32), sr))
    return np.sum(processed, axis=0)


def ms_process(audio, mid_gain_db=0.0, side_gain_db=0.0, side_width=1.2, mono_bass_hz=120, sr=44100):
    """Mid-Side encode/process/decode with bass mono protection."""
    s = ensure_stereo(audio).astype(np.float64)
    M = (s[0] + s[1]) / 2.0
    S = (s[0] - s[1]) / 2.0
    M *= db_to_lin(mid_gain_db)
    S *= db_to_lin(side_gain_db) * side_width
    if mono_bass_hz > 0:
        S_hi = bpf(S, sr, f_lo=mono_bass_hz, order=4)
        S = S_hi
    return np.array([M + S, M - S])


def harmonic_saturate(audio, character='tape', drive=0.3, mix=0.5):
    """Chebyshev polynomial waveshaping saturation."""
    audio = ensure_stereo(audio).astype(np.float64)
    d = float(np.clip(drive, 0.0, 1.0))

    def tape(x): return x + d*(2*x**2-1)*0.3 + d**2*(8*x**4-8*x**2+1)*0.05
    def tube(x): return x + d*(4*x**3-3*x)*0.3 + d**2*(16*x**5-20*x**3+5*x)*0.05
    def air(x):  return np.tanh(x*(1+d*0.5)) / (np.tanh(1+d*0.5) + 1e-10)

    fn = {'tape': tape, 'tube': tube, 'air': air}.get(character, tape)
    mx = np.max(np.abs(audio)) + 1e-10
    sat = fn(audio / mx) * mx
    return audio*(1-mix) + sat*mix


def transient_shape(audio, sr, attack_gain_db=2.0, sustain_gain_db=-1.0):
    """Dual-envelope transient shaper."""
    audio = ensure_stereo(audio).astype(np.float64)
    mono  = ensure_mono(audio)

    def envelope(x, atk_s, rel_s):
        env = np.zeros_like(x)
        ac  = np.exp(-1.0 / (atk_s * sr))
        rc  = np.exp(-1.0 / (rel_s * sr))
        prev = 0.0
        for i, s in enumerate(np.abs(x)):
            prev = (ac*prev + (1-ac)*s) if s > prev else (rc*prev + (1-rc)*s)
            env[i] = prev
        return env

    fast = envelope(mono, 0.001, 0.010)
    slow = envelope(mono, 0.010, 0.100)
    trans_det = np.maximum(fast - slow, 0)
    mx = np.max(trans_det) + 1e-10
    td = trans_det / mx
    gain = 1.0 + (db_to_lin(attack_gain_db)-1)*td + (db_to_lin(sustain_gain_db)-1)*(1-td)
    return audio * gain[np.newaxis, :]


def parallel_compress(audio, sr, ratio=8.0, threshold_db=-25.0, blend=0.4, makeup_db=6.0):
    """New York style parallel compression."""
    if not PEDALBOARD_AVAILABLE: return audio
    audio = ensure_stereo(audio).astype(np.float32)
    pb = Pedalboard([
        Compressor(threshold_db=threshold_db, ratio=ratio, attack_ms=1.0, release_ms=50.0),
        Gain(gain_db=makeup_db)
    ])
    crushed = pb(audio, sr)
    return audio*(1-blend) + crushed*blend


def stereo_image(audio, sr, width=1.2, mono_below_hz=120):
    """Frequency-dependent stereo widening with bass mono protection."""
    return ms_process(audio, side_width=width, mono_bass_hz=mono_below_hz, sr=sr)


def vocal_stereo_widen(audio, sr, delay_ms=20.0, pitch_cents=10.0, dry_wet=0.45, ms_width=1.15):
    """
    Create real stereo width for lead vocals using ADT (Automatic Double Tracking).

    MS widening alone is useless on mono sources (side=0 → multiply by anything → still 0).
    This function CREATES actual L/R difference by:
      • Left  channel: original + micro pitch-down double (-pitch_cents)
      • Right channel: original + micro pitch-up double   (+pitch_cents) with Haas delay
    Then applies gentle MS widening on the resulting true-stereo signal.

    Target: stereo width ≈ 0.30–0.40 (reference = 0.341).
    """
    mono = ensure_mono(audio).astype(np.float32)
    dry_wet = float(np.clip(dry_wet, 0.0, 1.0))  # prevent phase artifacts from values >1.0
    delay_samples = int(delay_ms * sr / 1000.0)

    # Create two doubles with opposite micro pitch shifts
    try:
        left_dbl = librosa.effects.pitch_shift(mono, sr=sr, n_steps=-pitch_cents / 100.0)
    except Exception:
        left_dbl = mono.copy()

    try:
        right_dbl = librosa.effects.pitch_shift(mono, sr=sr, n_steps=+pitch_cents / 100.0)
    except Exception:
        right_dbl = mono.copy()

    # Apply Haas delay to right double (temporal decorrelation)
    if delay_samples > 0:
        right_dbl = np.concatenate([
            np.zeros(delay_samples, dtype=np.float32), right_dbl
        ])[:len(mono)]

    # Blend: dry vocal centred, doubles add width
    L = mono * (1.0 - dry_wet) + left_dbl.astype(np.float32)  * dry_wet
    R = mono * (1.0 - dry_wet) + right_dbl.astype(np.float32) * dry_wet

    stereo = np.array([L, R], dtype=np.float32)

    # Now the signal is truly stereo — MS widening will actually work
    if ms_width > 1.0:
        stereo = ms_process(stereo, side_width=ms_width,
                            mono_bass_hz=200, sr=sr).astype(np.float32)

    return stereo


def deess(audio, sr, threshold_db=-18.0, frequency_hz=6000.0, bandwidth_hz=4000.0, ratio=4.0):
    """STFT-based spectral de-esser."""
    audio = ensure_stereo(audio).astype(np.float64)
    mono  = ensure_mono(audio)
    n_fft = 2048; hop = 512
    D    = librosa.stft(mono, n_fft=n_fft, hop_length=hop)
    frqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    f_lo = frequency_hz - bandwidth_hz/2
    f_hi = frequency_hz + bandwidth_hz/2
    mask = (frqs >= f_lo) & (frqs <= f_hi)
    mag  = np.abs(D)
    tot_e = np.mean(mag, axis=0) + 1e-10
    ess_e = np.mean(mag[mask], axis=0) if mask.any() else np.zeros(D.shape[1])
    ess_r = ess_e / tot_e
    thr   = db_to_lin(threshold_db)
    gr    = np.ones(D.shape[1])
    exc   = np.maximum(ess_r - thr, 0)
    gr   -= exc * ratio * 0.5
    gr    = np.maximum(gr, 1.0/ratio)
    gm    = np.ones_like(mag)
    gm[mask, :] = gr[np.newaxis, :]
    proc  = librosa.istft(D * gm, hop_length=hop, length=len(mono))
    gs    = np.clip(proc / (mono + 1e-10), 0.1, 2.0)
    return audio * gs[np.newaxis, :]


def plosive_filter(audio, sr, threshold_ratio=8.0, reduction_db=-12.0):
    """
    Transient-aware plosive pop removal.

    Detects sudden energy spikes in the 30-300Hz band using a dual-envelope
    detector (fast vs slow). When the fast envelope exceeds the slow by
    threshold_ratio, applies frequency-selective attenuation only in the
    plosive band for the duration of the transient — preserving the consonant's
    high-frequency click (needed for intelligibility) while killing the thump.

    Physics: Plosive "P"/"B"/"T" sounds create 20-300Hz pressure bursts lasting
    10-50ms with much higher peak-to-RMS ratio than voiced content in that band.
    """
    audio = ensure_stereo(audio).astype(np.float64)
    mono = ensure_mono(audio)

    # Isolate plosive band (30-300Hz)
    try:
        plosive_band = bpf(mono, sr, f_lo=30, f_hi=300, order=4)
    except Exception:
        return audio

    # Dual-envelope detector
    frame_len = int(0.005 * sr)  # 5ms frames
    hop = frame_len // 2
    n_frames = max(1, (len(plosive_band) - frame_len) // hop)

    fast_env = np.zeros(n_frames)
    slow_env = np.zeros(n_frames)

    for i in range(n_frames):
        start = i * hop
        chunk = plosive_band[start:start + frame_len]
        fast_env[i] = np.sqrt(np.mean(chunk ** 2))

    # Slow envelope: smoothed version (50ms window)
    slow_window = max(1, int(0.050 * sr / hop))
    for i in range(n_frames):
        lo = max(0, i - slow_window)
        hi = min(n_frames, i + slow_window)
        slow_env[i] = np.mean(fast_env[lo:hi])

    # Detect plosives: fast >> slow
    plosive_mask = np.zeros(len(mono), dtype=np.float64)
    reduction_lin = db_to_lin(reduction_db)

    for i in range(n_frames):
        if slow_env[i] > 1e-10 and fast_env[i] / slow_env[i] > threshold_ratio:
            start = i * hop
            end = min(start + frame_len + int(0.020 * sr), len(mono))  # extend 20ms
            plosive_mask[start:end] = 1.0

    if np.sum(plosive_mask) == 0:
        return audio  # no plosives detected

    # Smooth the mask edges to avoid clicks (2ms fade)
    fade_samples = max(1, int(0.002 * sr))
    from scipy.ndimage import uniform_filter1d
    plosive_mask = uniform_filter1d(plosive_mask, fade_samples)
    plosive_mask = np.clip(plosive_mask, 0.0, 1.0)

    # Apply frequency-selective attenuation: only reduce 30-300Hz during plosives
    # Full signal gain = 1.0 everywhere
    # During plosive: low band gets attenuated, everything above 300Hz untouched
    try:
        low_band = bpf(audio, sr, f_hi=300, order=4)
        high_band = audio - low_band
    except Exception:
        return audio

    # Attenuate low band during plosive events
    gain = 1.0 - plosive_mask * (1.0 - reduction_lin)
    low_band = low_band * gain[np.newaxis, :low_band.shape[1]]

    return (low_band + high_band).astype(np.float64)


def reduce_breaths(audio, sr, reduction_db=-10.0):
    """
    Detect and attenuate vocal breaths between phrases.

    Uses spectral flatness (breaths = broadband noise, singing = harmonic)
    combined with energy level and duration to identify breath segments.
    Attenuates by reduction_db (not removes — silent gaps sound unnatural).

    Physics: Breaths are turbulent airflow noise (high spectral flatness >0.25)
    at moderate energy (-35 to -20 dBFS) lasting 200ms-2000ms, with no harmonic
    structure — fundamentally different from voiced singing.
    """
    audio = ensure_stereo(audio).astype(np.float64)
    mono = ensure_mono(audio)

    # Frame-by-frame analysis
    frame_len = int(0.030 * sr)  # 30ms frames
    hop = frame_len // 2
    n_frames = max(1, (len(mono) - frame_len) // hop)

    # Compute per-frame features
    rms_arr = np.zeros(n_frames)
    flatness_arr = np.zeros(n_frames)

    for i in range(n_frames):
        start = i * hop
        chunk = mono[start:start + frame_len]
        rms_arr[i] = np.sqrt(np.mean(chunk ** 2))
        # Spectral flatness
        spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
        spec = spec[1:]  # drop DC
        if np.mean(spec) > 1e-10:
            geo_mean = np.exp(np.mean(np.log(spec + 1e-10)))
            arith_mean = np.mean(spec)
            flatness_arr[i] = geo_mean / (arith_mean + 1e-10)
        else:
            flatness_arr[i] = 0.0

    # Classify frames as breath candidates
    rms_db = 20 * np.log10(rms_arr + 1e-10)
    avg_rms_db = np.median(rms_db[rms_db > -60])  # median of non-silent frames

    breath_frames = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        is_noisy = flatness_arr[i] > 0.20              # broadband noise
        is_quiet_enough = rms_db[i] < avg_rms_db - 8   # quieter than singing
        is_loud_enough = rms_db[i] > -50                # not silence
        breath_frames[i] = is_noisy and is_quiet_enough and is_loud_enough

    # Require minimum duration (200ms = ~13 frames at 30ms/frame with 50% hop)
    min_breath_frames = max(1, int(0.150 / (hop / sr)))
    # Run-length filter: only keep runs of breath_frames >= min_breath_frames
    breath_mask = np.zeros(len(mono), dtype=np.float64)
    run_start = None
    for i in range(n_frames):
        if breath_frames[i]:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                run_len = i - run_start
                if run_len >= min_breath_frames:
                    s = run_start * hop
                    e = min(i * hop + frame_len, len(mono))
                    breath_mask[s:e] = 1.0
                run_start = None
    # Handle trailing run
    if run_start is not None:
        run_len = n_frames - run_start
        if run_len >= min_breath_frames:
            s = run_start * hop
            e = min(n_frames * hop + frame_len, len(mono))
            breath_mask[s:e] = 1.0

    if np.sum(breath_mask) == 0:
        return audio  # no breaths detected

    # Smooth edges (5ms crossfade to avoid clicks)
    fade_samples = max(1, int(0.005 * sr))
    from scipy.ndimage import uniform_filter1d
    breath_mask = uniform_filter1d(breath_mask, fade_samples)
    breath_mask = np.clip(breath_mask, 0.0, 1.0)

    # Apply reduction: gain = 1.0 during singing, reduction_lin during breaths
    reduction_lin = db_to_lin(reduction_db)
    gain = 1.0 - breath_mask * (1.0 - reduction_lin)
    return (audio * gain[np.newaxis, :audio.shape[1]]).astype(np.float64)


def remove_clicks(audio, sr, threshold=8.0, max_click_ms=5.0):
    """
    Detect and repair short transient clicks (mouth clicks, digital glitches).

    Clicks are identified by extreme first-derivative spikes (<5ms duration)
    during low-energy passages. Detected clicks are replaced with linear
    interpolation from adjacent clean samples.

    Physics: Mouth clicks are impulse-like waveforms (<5ms) from saliva bridges
    breaking. They have flat spectral distribution (unlike harmonic content)
    and occur during quiet moments between words.
    """
    audio = ensure_stereo(audio).astype(np.float64)
    mono = ensure_mono(audio)

    max_click_samples = int(max_click_ms * sr / 1000.0)

    # First derivative (sample-to-sample difference)
    diff = np.abs(np.diff(mono))

    # Local RMS for context (10ms window)
    window = int(0.010 * sr)
    local_rms = np.zeros(len(mono))
    for i in range(0, len(mono) - window, window):
        rms = np.sqrt(np.mean(mono[i:i + window] ** 2))
        local_rms[i:i + window] = rms

    # Median of diff for adaptive threshold
    median_diff = np.median(diff[diff > 1e-10]) if np.any(diff > 1e-10) else 1e-10

    # Detect click candidates: diff >> median AND low local energy
    avg_rms = np.mean(local_rms[local_rms > 1e-10]) if np.any(local_rms > 1e-10) else 1e-10
    click_mask = np.zeros(len(mono), dtype=bool)

    for i in range(len(diff)):
        is_spike = diff[i] > median_diff * threshold
        is_quiet_context = local_rms[i] < avg_rms * 0.5
        if is_spike and is_quiet_context:
            click_mask[i] = True

    # Expand click regions to max_click_samples and repair
    repaired = audio.copy()
    i = 0
    repairs = 0
    while i < len(click_mask):
        if click_mask[i]:
            # Find extent of click
            start = i
            end = min(i + max_click_samples, len(click_mask))
            while end < len(click_mask) and click_mask[end]:
                end = min(end + max_click_samples, len(click_mask))
            # Interpolate across the click for each channel
            for ch in range(repaired.shape[0]):
                pre = max(0, start - 1)
                post = min(end + 1, repaired.shape[1] - 1)
                if post > pre + 1:
                    interp = np.linspace(repaired[ch, pre], repaired[ch, post], post - pre + 1)
                    repaired[ch, pre:post + 1] = interp
            repairs += 1
            i = end + 1
        else:
            i += 1

    if repairs > 0:
        print(f"[DSP] Repaired {repairs} click(s)")
    return repaired


def air_excite(audio, sr, amount=0.3, frequency_hz=8000.0):
    """Air band exciter — harmonic enhancement above 8kHz."""
    audio  = ensure_stereo(audio).astype(np.float64)
    hi     = bpf(audio, sr, f_lo=frequency_hz, order=4)
    exc    = harmonic_saturate(hi, character='air', drive=amount*0.5, mix=0.8)
    return  audio + exc * amount * 0.3


def pitch_correct(audio, sr, strength=0.7):
    """
    Formant-preserving per-note pitch correction.
    Uses pyworld vocoder to snap each voiced frame to the nearest semitone
    while keeping your natural timbre and vibrato.
    Falls back to global librosa correction if pyworld unavailable.
    """
    mono = ensure_mono(audio).astype(np.float64)
    try:
        import pyworld as pw
        f0, sp, ap = pw.wav2world(mono, float(sr))
        voiced = f0[f0 > 0]
        if len(voiced) < 10:
            return audio
        # Snap each voiced frame to nearest semitone with strength blend
        f0_corrected = f0.copy()
        for i in range(len(f0)):
            if f0[i] > 0:
                midi = 12.0 * np.log2(f0[i] / 440.0) + 69.0
                nearest = round(midi)
                f0_corrected[i] = 440.0 * (2.0 ** (
                    (midi + (nearest - midi) * strength - 69.0) / 12.0
                ))
        corrected = pw.synthesize(f0_corrected, sp, ap, float(sr))
        corrected = corrected[:len(mono)].astype(np.float32)
        mono32 = mono[:len(corrected)].astype(np.float32)
        # Blend: keep 20% original even at full strength to preserve naturalness
        blend = strength * 0.8
        result = (1.0 - blend) * mono32 + blend * corrected

        # HF preservation: pyworld vocoder is lossy above ~6kHz.
        # Replace the corrected signal's HF content with the original's HF.
        try:
            orig_hf = bpf(mono32, sr, f_lo=6000, order=4)
            corr_hf = bpf(result, sr, f_lo=6000, order=4)
            result = result - corr_hf + orig_hf  # swap HF back from original
        except Exception:
            pass

        # Restore original RMS to avoid volume change from vocoder
        orig_rms = np.sqrt(np.mean(mono32**2)) + 1e-10
        new_rms  = np.sqrt(np.mean(result**2)) + 1e-10
        result   = result * (orig_rms / new_rms)
        return ensure_stereo(result)
    except Exception:
        pass
    # Fallback: global median correction with yin (fast)
    try:
        fmin = librosa.note_to_hz('C2')
        fmax = librosa.note_to_hz('C7')
        f0 = librosa.yin(mono.astype(np.float32), fmin=fmin, fmax=fmax, sr=sr)
        voiced = f0[(f0 > fmin * 0.9) & (f0 < fmax * 1.1)]
        if len(voiced) < 10:
            return audio
        avg_f0 = float(np.nanmedian(voiced))
        st = 12.0 * np.log2(avg_f0 / 440.0)
        correction = (round(st) - st) * strength
        if abs(correction) < 0.02:
            return audio
        corrected = librosa.effects.pitch_shift(mono.astype(np.float32), sr=sr, n_steps=float(correction))
        result = mono.astype(np.float32) * (1 - strength) + corrected * strength
        return ensure_stereo(result)
    except Exception:
        return audio


def vocal_magic(audio, sr, intensity=1.0):
    """
    Vocal dynamics + resonance processor.

    Handles: resonance notching, multiband compression, harmonic warmth, noise gating.
    Does NOT do tonal EQ — that's handled once in process_lead_vocal's main EQ stage.
    De-essing is also handled post-EQ in process_lead_vocal to prevent boost-after-deess.
    """
    audio = ensure_stereo(audio).astype(np.float64)
    mono  = ensure_mono(audio)

    # Step 1: resonance detection + dynamic EQ notching
    D      = np.abs(librosa.stft(mono, n_fft=4096))
    frqs   = librosa.fft_frequencies(sr=sr, n_fft=4096)
    spec   = np.mean(D, axis=1)
    smooth = savgol_filter(spec, window_length=51, polyorder=3)
    res    = spec - smooth
    peaks, _ = find_peaks(res, height=np.std(res)*1.5, distance=15)

    # Apply dynamic EQ at detected resonance peaks (300-8000Hz range)
    if len(peaks) > 0:
        for idx in peaks[:4]:
            freq = float(frqs[idx])
            if 300 < freq < 8000:
                depth = -min(float(lin_to_db(abs(res[idx])+1e-10)) * intensity, 8.0)
                audio = dynamic_eq(audio, sr, freq_hz=freq,
                                   threshold_db=-28, reduction_db=depth,
                                   bandwidth_hz=200, attack_ms=5, release_ms=50)

    # Joshua Martin default resonance zones: 220Hz and 480Hz (dynamic, not static)
    audio = dynamic_eq(audio, sr, freq_hz=220.0,
                       threshold_db=-28, reduction_db=-5.0 * intensity,
                       bandwidth_hz=150, attack_ms=5, release_ms=50)
    audio = dynamic_eq(audio, sr, freq_hz=480.0,
                       threshold_db=-28, reduction_db=-5.0 * intensity,
                       bandwidth_hz=150, attack_ms=5, release_ms=50)

    # Step 2: 3-band vocal compression (dynamics control, not tonal shaping)
    lo, rest = lr_crossover(audio, sr, 250)
    mi, hi   = lr_crossover(rest, sr, 4000)
    if PEDALBOARD_AVAILABLE:
        lo = Pedalboard([Compressor(threshold_db=-20, ratio=3.0, attack_ms=10, release_ms=100)])(ensure_stereo(lo).astype(np.float32), sr)
        mi = Pedalboard([Compressor(threshold_db=-18, ratio=4.0, attack_ms=5,  release_ms=60 )])(ensure_stereo(mi).astype(np.float32), sr)
        hi = Pedalboard([Compressor(threshold_db=-24, ratio=2.0, attack_ms=2,  release_ms=40 )])(ensure_stereo(hi).astype(np.float32), sr)
        audio = (lo + mi + hi).astype(np.float64)

    # Step 3: harmonic enhancement (analog warmth stack)
    audio = analog_warmth_stack(audio, sr, character='tape', intensity=0.3*intensity)

    # Step 4: noise gating / spectral cleanup
    if PEDALBOARD_AVAILABLE:
        audio = Pedalboard([
            NoiseGate(threshold_db=-50+(1-intensity)*15, ratio=4, attack_ms=10, release_ms=200)
        ])(ensure_stereo(audio).astype(np.float32), sr).astype(np.float64)

    return ensure_stereo(audio)


def reference_spectral_match(audio, sr, reference_path):
    """32-band spectral matching to a reference track with spectral tilt and HP balance matching."""
    if not PEDALBOARD_AVAILABLE: return audio
    try:
        ref, _  = librosa.load(reference_path, sr=sr, mono=True)
        mono    = ensure_mono(audio)

        # 32 log-spaced bands from 20Hz to 20kHz
        n_bands = 32
        freqs   = np.logspace(np.log10(20), np.log10(20000), n_bands + 1)
        band_edges = [(freqs[i], freqs[i+1]) for i in range(n_bands)]

        # Mid-range weight: 500Hz-5kHz gets 1.5x weight
        def band_weight(f_lo, f_hi):
            cf = np.sqrt(f_lo * f_hi)
            return 1.5 if 500 <= cf <= 5000 else 1.0

        def rms_band(x, fl, fh):
            try:
                filtered = bpf(x, sr, f_lo=fl if fl > 20 else None, f_hi=min(fh, sr/2 * 0.95))
                return float(np.sqrt(np.mean(filtered**2)) + 1e-10)
            except Exception:
                return 1e-10

        board = Pedalboard([])
        for f_lo, f_hi in band_edges:
            r_rms = rms_band(ref,  f_lo, f_hi)
            m_rms = rms_band(mono, f_lo, f_hi)
            w     = band_weight(f_lo, f_hi)
            raw_g = lin_to_db(r_rms) - lin_to_db(m_rms)
            g     = float(np.clip(raw_g * w, -9.0, 9.0))
            cf    = float(np.sqrt(f_lo * f_hi))
            bw    = f_hi - f_lo
            q     = float(np.clip(cf / max(bw, 1.0) * 0.5, 0.3, 8.0))
            if abs(g) > 0.3:
                board.append(PeakFilter(cutoff_frequency_hz=float(cf), gain_db=g, q=q))

        # Spectral tilt matching: linear regression on log-frequency of avg spectrum
        n_fft = 4096
        ref_D  = np.abs(librosa.stft(ref,  n_fft=n_fft))
        mix_D  = np.abs(librosa.stft(mono, n_fft=n_fft))
        frqs   = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        valid  = frqs > 20
        log_f  = np.log10(frqs[valid] + 1e-10)
        ref_spec  = np.log10(np.mean(ref_D[valid],  axis=1) + 1e-10)
        mix_spec  = np.log10(np.mean(mix_D[valid],  axis=1) + 1e-10)
        try:
            ref_slope  = float(np.polyfit(log_f, ref_spec, 1)[0])
            mix_slope  = float(np.polyfit(log_f, mix_spec, 1)[0])
            tilt_diff  = ref_slope - mix_slope  # positive = ref brighter
            tilt_db    = float(np.clip(tilt_diff * 3.0, -4.0, 4.0))
            if abs(tilt_db) > 0.5:
                board.append(HighShelfFilter(cutoff_frequency_hz=5000.0, gain_db=tilt_db))
        except Exception:
            pass

        result = board(ensure_stereo(audio).astype(np.float32), sr).astype(np.float64)

        # Harmonic/percussive balance matching
        try:
            ref_h, ref_p = librosa.effects.hpss(ref)
            mix_h, mix_p = librosa.effects.hpss(mono)
            ref_hp_ratio = float(np.sqrt(np.mean(ref_h**2)) / (np.sqrt(np.mean(ref_p**2)) + 1e-10))
            mix_hp_ratio = float(np.sqrt(np.mean(mix_h**2)) / (np.sqrt(np.mean(mix_p**2)) + 1e-10))
            hp_diff = np.clip((ref_hp_ratio - mix_hp_ratio) / (max(ref_hp_ratio, mix_hp_ratio) + 1e-10), -0.15, 0.15)
            if abs(hp_diff) > 0.01:
                result = result * (1.0 + hp_diff)
        except Exception:
            pass

        return result
    except Exception:
        return audio


def auto_gain_stage(audio, sr, stem_type, target_lufs=None):
    """Normalize to psychoacoustic target level per stem type."""
    if target_lufs is None:
        target_lufs = LUFS_TARGETS.get(stem_type, -20.0)
    audio = ensure_stereo(audio).astype(np.float64)
    meter = pyln.Meter(sr)
    try:
        cur = meter.integrated_loudness(audio.T)
        if cur < -70 or np.isnan(cur) or np.isinf(cur): return audio
        gain_db = np.clip(target_lufs - cur, -20.0, 20.0)
        return audio * db_to_lin(gain_db)
    except Exception:
        return audio


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2 — PROFESSIONAL DUAL-LAYER REVERB
# ─────────────────────────────────────────────────────────────────────────────

def _allpass_diffuse(x, sr):
    """Schroeder allpass cascade — smears each noise sample into a dense, decaying
    cluster so the tail has NO discrete spikes (true plate diffusion). Allpass is
    energy-preserving (flat magnitude), so it densifies WITHOUT colouring the level.
    This is the diffusion the IR docstring always promised but never applied; its
    absence left the raw-noise tail sparse, and individual loud samples read as
    discrete echoes (the 'slap / actual delay' on the quiet lead reverb)."""
    from scipy.signal import lfilter
    for ms, g in [(4.77, 0.75), (3.59, 0.75), (12.7, 0.625), (9.31, 0.625)]:
        M = max(1, int(ms * sr / 1000.0))
        b = np.zeros(M + 1); b[0] = -g; b[M] = 1.0
        a = np.zeros(M + 1); a[0] = 1.0; a[M] = -g
        x = lfilter(b, a, x)
    return x


def _synthesize_plate_ir(sr, decay_s=1.8, density=80, width=0.8, smooth=False):
    """
    Synthesize a stereo plate reverb impulse response.

    Uses a Feedback Delay Network (FDN) approach:
      - Multiple delay lines at prime-number lengths for maximal density
      - Frequency-dependent decay (HF decays 2x faster than LF — like real air absorption)
      - Stereo decorrelation via different delay combinations per channel
      - Diffusion through allpass filters

    smooth=True (OPT-IN, used by the lead vocal): DROP the discrete early reflections
    and run the noise tail through allpass diffusion, so the wet is a dense, spike-free
    'air' with no discrete transient copies behind the words. Default False keeps the
    original plate (discrete early reflections + raw noise tail) for instruments.

    This produces far more natural reverb than Freeverb-class algorithms.
    """
    from scipy.signal import fftconvolve

    n_samples = int(decay_s * sr)
    ir_L = np.zeros(n_samples, dtype=np.float64)
    ir_R = np.zeros(n_samples, dtype=np.float64)

    # Prime delay lengths (in samples) for maximal mode density
    primes_ms = [7.1, 11.3, 13.7, 17.9, 23.3, 29.7, 37.1, 41.3, 47.9, 53.7]
    delays = [int(p * sr / 1000.0) for p in primes_ms[:density // 10 + 4]]

    # Early reflections (discrete echoes, 5-50ms). These are literal delayed copies
    # of the input; with a tight pre-delay they land 17-57ms behind the dry — past the
    # ~45ms echo-fusion threshold — so on a quiet lead they read as a discrete repeat.
    # smooth=True drops them entirely (the lead wants air, not reflections).
    if not smooth:
        early_times_ms = [5.3, 8.7, 12.1, 18.9, 23.4, 31.2, 38.7, 44.1]
        early_gains = [0.8, 0.65, 0.55, 0.4, 0.35, 0.25, 0.2, 0.15]
        for t, g in zip(early_times_ms, early_gains):
            idx = int(t * sr / 1000.0)
            if idx < n_samples:
                ir_L[idx] += g * (1.0 + width * 0.2 * (1 if t > 20 else -0.5))
                ir_R[idx] += g * (1.0 - width * 0.2 * (1 if t > 20 else -0.5))

    # Late reverb: dense tail via noise shaped by exponential decay
    np.random.seed(42)  # deterministic for consistency
    noise_L = np.random.randn(n_samples) * 0.3
    noise_R = np.random.randn(n_samples) * 0.3

    # smooth=True: DIFFUSE the raw noise into a dense, spike-free tail. Without this
    # the tail is sparse white noise — individual loud samples act as discrete echoes
    # in the first ~80ms (the measured 56-80ms 'slap'). Allpass diffusion smears every
    # sample into a dense cluster, so the wet becomes continuous 'air', not a repeat.
    if smooth:
        noise_L = _allpass_diffuse(noise_L, sr)
        noise_R = _allpass_diffuse(noise_R, sr)

    # Frequency-dependent decay envelope
    t = np.arange(n_samples) / sr
    # LF decay (slower)
    lf_decay = np.exp(-3.0 * t / decay_s)
    # HF decay (faster — simulates air absorption)
    hf_decay = np.exp(-6.0 * t / decay_s)

    # Split noise into low and high frequency, apply different decays
    noise_L_lo = bpf(noise_L, sr, f_hi=2000, order=2)
    noise_L_hi = noise_L - noise_L_lo
    noise_R_lo = bpf(noise_R, sr, f_hi=2000, order=2)
    noise_R_hi = noise_R - noise_R_lo

    tail_L = noise_L_lo * lf_decay + noise_L_hi * hf_decay
    tail_R = noise_R_lo * lf_decay + noise_R_hi * hf_decay

    # Build up density over time (avoid unrealistic instant density)
    buildup = np.minimum(t * 20.0, 1.0)  # ramp to full density over 50ms
    tail_L *= buildup
    tail_R *= buildup

    ir_L += tail_L
    ir_R += tail_R

    # Normalize to UNIT ENERGY (not peak). A peak-normalized noise tail of length
    # decay_s carries enormous total energy, so convolving a vocal with it produced a
    # wet ~8 dB LOUDER than the dry vocal — the "muffled / verses inaudible" wash, and
    # (when normalization ran after reverb) the cause of the deflated dry vocal. Unit-
    # energy makes `wet` a TRUE send level: convolution with a ~white tail of unit
    # energy approximately preserves RMS, so wet=0.14 lands the reverb ~17 dB under the
    # input — and the level no longer balloons with decay length.
    energy = np.sqrt(np.sum(ir_L ** 2) + np.sum(ir_R ** 2)) + 1e-12
    ir_L /= energy
    ir_R /= energy

    return np.array([ir_L, ir_R])


# Cache synthesized IRs to avoid recomputing
_ir_cache = {}

def professional_reverb(audio, sr, bpm=120, room_size=0.25, wet=0.14, pre_delay_s=None, width=0.8, smooth=False):
    """
    Hybrid convolution reverb: synthesized plate IR convolved with audio.

    Uses a synthesized FDN plate impulse response with:
      - Frequency-dependent decay (HF decays faster — natural air absorption)
      - Discrete early reflections for spatial definition
      - Dense late tail with gradual density buildup
      - HPF at 200Hz on reverb return to prevent mud
      - 8kHz shimmer shelf on return
      - Tempo-synced pre-delay

    Falls back to Pedalboard Reverb if convolution fails.
    """
    from scipy.signal import fftconvolve

    audio = ensure_stereo(audio).astype(np.float64)
    n = audio.shape[1]

    if not bpm or bpm <= 0:
        bpm = 120.0
    ts = get_tempo_sync_values(bpm)
    sixteenth_s = ts['sixteenth_note_ms'] / 1000.0

    # Pre-delay: honor an explicit pre_delay_s when given (a vocal plate wants the
    # wet sitting TIGHT behind the onset, ~10-20 ms). Only fall back to the
    # tempo-synced sixteenth (~125 ms at 120 BPM) when the caller passes nothing —
    # that baked-in default was the "late on the beat / muffled" smear on the lead.
    if pre_delay_s is not None:
        pre_delay_samples = max(0, int(pre_delay_s * sr))
    else:
        pre_delay_samples = int(sixteenth_s * sr)

    # Map room_size (0-1) to decay time (0.5-3.0s)
    decay_s = 0.5 + room_size * 2.5

    # Get or synthesize IR
    cache_key = (sr, round(decay_s, 2), round(width, 2), bool(smooth))
    if cache_key not in _ir_cache:
        _ir_cache[cache_key] = _synthesize_plate_ir(sr, decay_s=decay_s, width=width,
                                                    smooth=smooth)
    ir = _ir_cache[cache_key]

    try:
        # Convolve each channel
        reverb_L = fftconvolve(audio[0], ir[0], mode='full')[:n]
        reverb_R = fftconvolve(audio[1], ir[1], mode='full')[:n]
        reverb = np.array([reverb_L, reverb_R])

        # Apply pre-delay
        if pre_delay_samples > 0:
            pad = np.zeros((2, pre_delay_samples), dtype=reverb.dtype)
            reverb = np.concatenate([pad, reverb], axis=1)[:, :n]

        # HPF reverb at 200Hz to prevent mud
        reverb = bpf(reverb, sr, f_lo=200, order=4)

        # Shimmer: gentle HF shelf on reverb return
        if PEDALBOARD_AVAILABLE:
            reverb = _pb(reverb, sr, [
                HighShelfFilter(cutoff_frequency_hz=8000.0, gain_db=1.5)
            ]).astype(np.float64)

        # Wet/dry mix
        result = audio + reverb * wet
        return result.astype(np.float32)

    except Exception as e:
        print(f"[DSP] Convolution reverb failed, using fallback: {e}")
        # Fallback to basic Pedalboard reverb
        if PEDALBOARD_AVAILABLE:
            reverb = Pedalboard([
                Reverb(room_size=room_size, wet_level=wet, dry_level=1.0, width=width)
            ])(ensure_stereo(audio).astype(np.float32), sr)
            return reverb
        return audio.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3 — THREE-STAGE VOCAL COMPRESSION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def three_stage_vocal_compress(audio, sr, threshold_db=-18.0):
    """
    Stage 1: Gentle leveler   threshold=-24, ratio=1.5, attack=30ms, release=200ms
    Stage 2: Character (1176) threshold=threshold_db, ratio=4.0, attack=3ms, release=50ms, +3dB
    Stage 3: Gentle peak tamer threshold=-3, ratio=3.0, attack=2ms, release=100ms
    (was ratio=10 attack=0.5 release=20 — functionally a brick-wall limiter that caused pumping)
    """
    if not PEDALBOARD_AVAILABLE:
        return audio
    audio = ensure_stereo(audio).astype(np.float32)
    # Stage 1: leveler — even out phrase-to-phrase loudness
    audio = Pedalboard([
        Compressor(threshold_db=-24.0, ratio=1.5, attack_ms=30.0, release_ms=200.0),
    ])(audio, sr)
    # Stage 2: character — fast attack for body, makeup gain
    audio = Pedalboard([
        Compressor(threshold_db=float(threshold_db), ratio=4.0, attack_ms=3.0, release_ms=50.0),
        Gain(gain_db=3.0),
    ])(audio, sr)
    # Stage 3: gentle peak tamer — catches remaining peaks without squashing dynamics
    audio = Pedalboard([
        Compressor(threshold_db=-3.0, ratio=3.0, attack_ms=2.0, release_ms=100.0),
    ])(audio, sr)
    return audio


def two_stage_vocal_compress(audio, sr, threshold_db=-20.0):
    """
    Stage 1: Gentle leveler   threshold=-24, ratio=1.5, attack=30ms, release=200ms
    Stage 2: Character comp   threshold=threshold_db, ratio=4.0, attack=3ms, release=50ms, +3dB
    """
    if not PEDALBOARD_AVAILABLE:
        return audio
    audio = ensure_stereo(audio).astype(np.float32)
    audio = Pedalboard([
        Compressor(threshold_db=-24.0, ratio=1.5, attack_ms=30.0, release_ms=200.0),
    ])(audio, sr)
    audio = Pedalboard([
        Compressor(threshold_db=float(threshold_db), ratio=4.0, attack_ms=3.0, release_ms=50.0),
        Gain(gain_db=3.0),
    ])(audio, sr)
    return audio


# ─────────────────────────────────────────────────────────────────────────────
# TASK 4 — SIDECHAIN KICK→BASS
# ─────────────────────────────────────────────────────────────────────────────

def sidechain_compress(bass_audio, kick_audio, sr, threshold_db=-20, ratio=4.0, attack_ms=5, release_ms=80):
    """Duck bass whenever kick exceeds threshold, using RMS envelope follower."""
    bass_audio = ensure_stereo(bass_audio).astype(np.float64)
    kick_mono  = ensure_mono(kick_audio)

    n = bass_audio.shape[1]
    if len(kick_mono) < n:
        kick_mono = np.pad(kick_mono, (0, n - len(kick_mono)))
    else:
        kick_mono = kick_mono[:n]

    attack_samples  = max(1, int(attack_ms  * sr / 1000.0))
    release_samples = max(1, int(release_ms * sr / 1000.0))
    attack_coeff    = np.exp(-1.0 / attack_samples)
    release_coeff   = np.exp(-1.0 / release_samples)

    # RMS envelope follower
    envelope = np.zeros(n)
    env = 0.0
    for i in range(n):
        level = kick_mono[i] ** 2
        if level > env:
            env = attack_coeff  * env + (1 - attack_coeff)  * level
        else:
            env = release_coeff * env + (1 - release_coeff) * level
        envelope[i] = np.sqrt(max(env, 0.0))

    threshold_linear = db_to_lin(threshold_db)

    # Compute gain reduction
    gain = np.ones(n)
    above = envelope > threshold_linear
    if above.any():
        kick_rms_safe = np.where(above, np.maximum(envelope, 1e-10), 1.0)
        # Standard compressor GR formula, envelope-driven
        gr = threshold_linear / kick_rms_safe * (1.0 - 1.0/ratio) + 1.0/ratio
        gain = np.where(above, gr, 1.0)

    gain = np.clip(gain, 0.0, 1.0)
    return (bass_audio * gain[np.newaxis, :]).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 5 — DYNAMIC EQ
# ─────────────────────────────────────────────────────────────────────────────

def dynamic_eq(audio, sr, freq_hz, threshold_db=-30, reduction_db=-6, bandwidth_hz=200, attack_ms=5, release_ms=50):
    """
    Cuts at freq_hz only when energy at that band exceeds threshold.
    Frame-by-frame STFT processing.
    """
    audio = ensure_stereo(audio).astype(np.float64)

    n_fft   = 2048
    hop     = 512
    n_ch    = audio.shape[0]
    results = []

    attack_frames  = max(1, int(attack_ms  * sr / (1000.0 * hop)))
    release_frames = max(1, int(release_ms * sr / (1000.0 * hop)))
    att_coeff  = np.exp(-1.0 / attack_frames)
    rel_coeff  = np.exp(-1.0 / release_frames)

    threshold_linear = db_to_lin(threshold_db)
    gain_reduction   = db_to_lin(reduction_db)   # < 1.0

    frqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band_mask = (frqs >= freq_hz - bandwidth_hz/2) & (frqs <= freq_hz + bandwidth_hz/2)

    for ch in range(n_ch):
        D     = librosa.stft(audio[ch], n_fft=n_fft, hop_length=hop)
        mag   = np.abs(D)
        phase = np.angle(D)
        n_frames = D.shape[1]

        # Compute band energy per frame
        band_energy = np.mean(mag[band_mask, :], axis=0) if band_mask.any() else np.zeros(n_frames)

        # Smooth with attack/release
        smooth_env = np.zeros(n_frames)
        env = 0.0
        for t in range(n_frames):
            lvl = float(band_energy[t])
            if lvl > env:
                env = att_coeff * env + (1 - att_coeff) * lvl
            else:
                env = rel_coeff * env + (1 - rel_coeff) * lvl
            smooth_env[t] = env

        # Apply gain reduction to band where energy exceeds threshold
        gain_per_frame = np.ones(n_frames)
        above = smooth_env > threshold_linear
        if above.any():
            # Linear interpolation of GR based on excess
            gain_per_frame[above] = gain_reduction

        # Apply to STFT
        gain_matrix = np.ones_like(mag)
        gain_matrix[band_mask, :] = gain_per_frame[np.newaxis, :]
        D_proc = mag * gain_matrix * np.exp(1j * phase)

        ch_out = librosa.istft(D_proc, hop_length=hop, length=audio.shape[1])
        results.append(ch_out)

    return np.array(results).astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 6 — ANALOG WARMTH STACK (3-stage saturation)
# ─────────────────────────────────────────────────────────────────────────────

def analog_warmth_stack(audio, sr, character='tape', intensity=0.5):
    """
    3-stage saturation simulating analog signal chain.
    Stage 1: Input transformer  (drive=0.05, mix=0.3)
    Stage 2: Console strip      (drive=0.1,  mix=0.4)
    Stage 3: Bus saturation     (drive=0.08, mix=0.25)
    intensity scales all drive values linearly.
    """
    audio = ensure_stereo(audio).astype(np.float64)
    intensity = float(np.clip(intensity, 0.0, 1.0))

    # Stage 1: Input transformer — very gentle
    audio = harmonic_saturate(audio, character=character,
                              drive=0.05 * intensity, mix=0.3)
    # Stage 2: Console channel strip — gentle
    audio = harmonic_saturate(audio, character=character,
                              drive=0.1  * intensity, mix=0.4)
    # Stage 3: Bus saturation — subtle
    audio = harmonic_saturate(audio, character=character,
                              drive=0.08 * intensity, mix=0.25)
    return audio


# ─────────────────────────────────────────────────────────────────────────────
# TASK 7 — PHASE CORRELATION CHECK
# ─────────────────────────────────────────────────────────────────────────────

def check_phase_correlation(audio):
    """
    Returns correlation between L and R channels.
    +1.0 = mono compatible, -1.0 = phase cancellation (bad).
    """
    if audio is None:
        return {'correlation': 1.0, 'mono_safe': True, 'warning': None}

    if audio.ndim == 1:
        return {'correlation': 1.0, 'mono_safe': True, 'warning': None}

    # Normalise shape to [channels, samples]
    a = audio if audio.shape[0] <= audio.shape[1] else audio.T
    if a.shape[0] < 2:
        return {'correlation': 1.0, 'mono_safe': True, 'warning': None}

    L = a[0].astype(np.float64)
    R = a[1].astype(np.float64)

    try:
        corr = float(np.corrcoef(L, R)[0, 1])
        if np.isnan(corr):
            corr = 1.0
    except Exception:
        corr = 1.0

    mono_safe = corr >= 0.3
    warning = "Phase cancellation risk — reduce stereo width" if corr < 0.3 else None
    return {
        'correlation': round(corr, 3),
        'mono_safe':   mono_safe,
        'warning':     warning,
    }


# ─────────────────────────────────────────────────────────────────────────────
# TASK 8 — MONO COMPATIBILITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

def mono_compatibility_check(audio, sr):
    """
    Compares stereo vs mono LUFS. Pro mixes lose < 1.5 LUFS when summed to mono.
    """
    if audio is None:
        return {'stereo_lufs': -99.0, 'mono_lufs': -99.0, 'loss_db': 0.0, 'mono_safe': True}

    meter = pyln.Meter(sr)

    # Ensure stereo shape [channels, samples]
    stereo = ensure_stereo(audio).astype(np.float64)

    try:
        stereo_lufs = float(meter.integrated_loudness(stereo.T))
        if np.isnan(stereo_lufs) or np.isinf(stereo_lufs) or stereo_lufs < -200:
            stereo_lufs = -99.0
    except Exception:
        stereo_lufs = -99.0

    mono = ((stereo[0] + stereo[1]) / 2.0)
    mono_2ch = np.stack([mono, mono]).T

    try:
        mono_lufs = float(meter.integrated_loudness(mono_2ch))
        if np.isnan(mono_lufs) or np.isinf(mono_lufs) or mono_lufs < -200:
            mono_lufs = -99.0
    except Exception:
        mono_lufs = -99.0

    if stereo_lufs < -90 or mono_lufs < -90:
        return {'stereo_lufs': stereo_lufs, 'mono_lufs': mono_lufs, 'loss_db': 0.0, 'mono_safe': True}

    loss_db  = stereo_lufs - mono_lufs
    mono_safe = loss_db < 1.5
    return {
        'stereo_lufs': round(stereo_lufs, 1),
        'mono_lufs':   round(mono_lufs, 1),
        'loss_db':     round(loss_db, 2),
        'mono_safe':   mono_safe,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PER-STEM PROCESSING CHAINS
# ─────────────────────────────────────────────────────────────────────────────

def _pb(audio, sr, chain_list):
    """Helper: run a pedalboard chain on stereo float32 audio."""
    if not PEDALBOARD_AVAILABLE: return audio
    return Pedalboard(chain_list)(ensure_stereo(audio).astype(np.float32), sr)


def process_lead_vocal(audio, sr, params=None):
    """
    Conservative-by-default lead vocal chain.

    DEFAULT (params empty) runs ONLY non-destructive, alignment-preserving
    stages — measured to preserve the source waveform (Pearson ~0.9 vs input):
      1. NoiseGate            — clean silent gaps between phrases
      2. HighpassFilter 100Hz — remove rumble
      3. 6-band corrective EQ — mud/boxiness cut, gentle presence/clarity/air
      4. Bus compressor       — glue (3:1 @ -16dB), not crushing
      5. Gentle de-esser      — tame sibilance without lisp
      6. LUFS normalize       — gain staging

    OPT-IN ONLY — every stage below defaults to 0/OFF because each one rebuilds
    or colours the waveform. Verified on the real lead stem: vocal_magic 0.20
    drops input correlation 0.91→0.42 and reverb 0.10 drops it 0.91→0.48; with
    the old defaults the full chain collapsed it to ~0.23, which is what made a
    prior run sound "rebuilt"/unnatural. Pass an explicit value > 0 to enable:
      • vocal_magic       resonance-notch + multiband + internal warmth
      • pitch_correction  pyworld vocoder resynthesis
      • reverb_wet        plate reverb (bake room at MIX time, not into the stem)
      • stereo_width      ADT phase-vocoder doubling (keep the lead centred)
      • saturation_drive  tanh harmonic saturation
    """
    p = _normalize_param_aliases(params or {})
    audio = ensure_stereo(audio).astype(np.float32)

    # BPM for tempo-synced effects (vocal stems often lack BPM → default 120)
    bpm = float(p.get('bpm', 0) or 0)
    if bpm <= 0:
        bpm = 120.0

    # ── 1a. vocal_magic (OPT-IN, default OFF) — resonance notch + multiband ─
    # Has an internal warmth/saturation stack; measured to roughly halve the
    # input waveform correlation, so it is off unless explicitly requested.
    vm = p.get('vocal_magic', 0.0)
    if vm > 0:
        audio = vocal_magic(audio, sr, intensity=vm).astype(np.float32)

    # ── 1b. Pitch correction (OPT-IN, default OFF) — pyworld vocoder ────────
    # WORLD analysis/resynthesis regenerates phase. Off by default to protect
    # the natural lead; enable with pitch_correction>0 only when truly needed.
    # GUARDRAIL: hard-clamp strength so a poisoned profile / Nova request (seen
    # as high as 0.70) can't drive WORLD resynthesis into metallic flutter.
    pc = min(float(p.get('pitch_correction', 0.0) or 0.0), PITCH_CORRECT_MAX)
    if pc > 0:
        audio = ensure_stereo(pitch_correct(audio, sr, strength=pc)).astype(np.float32)

    # ── 2. NoiseGate + 3. Highpass + 4. Corrective EQ ──────────────────────
    # MARTIN REQUEST (harshness fix): presence boost dropped 3.0 → 2.0 dB.
    # MARTIN REQUEST (air boost):    air shelf raised 2.0 → 3.5 dB.
    # Presence (2-5kHz) is where harshness lives — pulling it back removes
    # the bite while the 10kHz shelf adds sheen up top (different zone).
    if PEDALBOARD_AVAILABLE:
        audio = Pedalboard([
            NoiseGate(threshold_db=p.get('gate_threshold_db', -45.0),
                      ratio=8, attack_ms=2, release_ms=100),
            HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 100.0)),
            PeakFilter(cutoff_frequency_hz=250.0,
                       gain_db=p.get('eq_mud_db', -2.0), q=1.5),
            PeakFilter(cutoff_frequency_hz=1200.0,
                       gain_db=p.get('eq_boxiness_db', -1.5), q=2.0),
            PeakFilter(cutoff_frequency_hz=p.get('eq_presence_freq_hz', 3000.0),
                       gain_db=p.get('eq_presence_db', 2.0), q=1.5),
            PeakFilter(cutoff_frequency_hz=5500.0,
                       gain_db=p.get('eq_clarity_db', 1.0), q=1.5),
            HighShelfFilter(cutoff_frequency_hz=10000.0,
                            gain_db=p.get('eq_air_db', 3.5)),
        ])(audio, sr)

    # ── 4. Single bus compressor — gentle glue, not crushing ───────────────
    # 3:1 at -16dB (2-stage variant for harmony/bg uses lighter -18dB).
    # No multi-stage cascade, no parallel comp — those were smearing transients.
    if p.get('_two_stage_compress'):
        audio = two_stage_vocal_compress(
            audio, sr,
            threshold_db=p.get('compress_threshold_db', -18.0)
        ).astype(np.float32)
    else:
        audio = three_stage_vocal_compress(
            audio, sr,
            threshold_db=p.get('compress_threshold_db', -16.0)
        ).astype(np.float32)

    # ── 5. tanh saturation (OPT-IN, default OFF) — harmonic colour ─────────
    # The primary "crunch" source Martin flagged; off by default.
    sat_amount = p.get('saturation_drive', 0.0)
    if sat_amount > 0:
        a64 = audio.astype(np.float64)
        a64 = a64 + sat_amount * np.tanh(a64 * 1.5) - sat_amount * a64
        audio = a64.astype(np.float32)

    # ── 6. De-esser — gentle, transparent (on the DRY vocal) ────────────────
    # Threshold -14dB keeps it from squashing the air boost we just added. Runs
    # on the dry vocal, before reverb, so we never de-ess the reverb tail.
    audio = deess(audio, sr,
                  threshold_db=p.get('deess_threshold_db', -14.0),
                  frequency_hz=7000).astype(np.float32)

    # ── 7. ADT doubling / widening (OPT-IN, default OFF) ────────────────────
    # Micro pitch-shifted (±5 cents) Haas-delayed double via phase vocoder. Off
    # by default to keep the lead centred and natural; backgrounds opt in to
    # this deliberately (they want width to sit behind the lead).
    # GUARDRAIL: ADT doubling is what makes a mono lead sound like it's "singing
    # through a fan" — two micro-detuned copies beat against each other and the
    # phase vocoder smears the result. It is only ever appropriate for BACKGROUND
    # stacks that deliberately sit wide BEHIND the lead. The true lead is
    # dispatched into this chain directly (PROCESSING_CHAINS) and never sets
    # _allow_widen, so NO Nova param (stereo_width, ms_width, …) can fan it.
    # Backgrounds opt in explicitly via _vocal_with_defaults.
    haas_blend = p.get('stereo_width', 0.0)
    if p.get('_allow_widen', False) and (haas_blend > 0 or p.get('ms_width', 1.0) > 1.0):
        audio = vocal_stereo_widen(
            audio, sr,
            delay_ms=p.get('haas_delay_ms', 10.0),
            pitch_cents=p.get('haas_pitch_cents', 5.0),
            dry_wet=haas_blend,
            ms_width=p.get('ms_width', 1.0),
        ).astype(np.float32)

    # ── 8. LUFS normalization — lock the DRY vocal's level ──────────────────
    # Runs BEFORE reverb so the wet tail (which fills the gaps between phrases)
    # cannot inflate the integrated LUFS the normalizer targets and thereby pull
    # the dry vocal DOWN. This is the fix for "the vocals are silenced to the point
    # that the instrumental is louder" — the dry level is locked here, and the
    # reverb in stage 9 only adds a proportional tail on top of it.
    audio = auto_gain_stage(audio, sr, 'lead_vocal', p.get('target_lufs')).astype(np.float32)

    # ── 9. Plate reverb (OPT-IN, default OFF) — added LAST, on top of dry ───
    # Reverb decorrelates the stem from its source and is a mix-bus decision, not a
    # per-stem one; off by default so the stem stays dry and aligned. Added AFTER
    # normalization (stage 8) so the plate only adds a proportional tail BEHIND the
    # locked dry vocal — it can no longer steal the vocal's level.
    #
    # pre_delay_s (~12 ms): a vocal plate wants the wet sitting TIGHT behind the
    # onset. Without it, professional_reverb fell back to a tempo-synced sixteenth
    # (~125 ms at the stems' default 120 BPM) — the "late on the beat" smear.
    #
    # reverb_mono (OPT-IN, default OFF): for a lead that must stay FRONT-AND-CENTRE,
    # sum the WET to mono before re-adding. professional_reverb returns dry+wet, so
    # we isolate the wet (out - dry), average L/R, and re-add it equally — the plate
    # still adds depth/tail behind the lead, but in the centre, with ~0 dB mono
    # fold-down (measured: corr stays 1.000). The stereo `width` knob on this plate
    # barely moves fold-down (~2.4 dB at any width), so mono-summing is the only
    # reliable way to keep a wet lead mono-robust and centred.
    rev_wet = p.get('reverb_wet', 0.0)
    if rev_wet > 0:
        wet_out = professional_reverb(
            audio, sr,
            bpm=bpm,
            room_size=p.get('reverb_room_size', 0.15),
            wet=rev_wet,
            pre_delay_s=p.get('reverb_pre_delay_s', 0.012),
            width=p.get('reverb_width', 0.6),
            smooth=p.get('reverb_smooth', False),
        ).astype(np.float32)
        if p.get('reverb_mono', False):
            dry64 = audio.astype(np.float64)
            wet64 = wet_out.astype(np.float64) - dry64       # isolate the wet tail
            wet_m = (wet64[0] + wet64[1]) * 0.5              # sum wet to mono
            audio = (dry64 + np.stack([wet_m, wet_m])).astype(np.float32)
        else:
            audio = wet_out

    return audio


def _vocal_with_defaults(audio, sr, params, defaults, two_stage=False):
    """Merge defaults+params and call process_lead_vocal.
    two_stage=True uses 2-stage compression instead of 3-stage (harmony/bg).
    """
    merged = {**defaults, **(params or {})}
    if two_stage:
        merged['_two_stage_compress'] = True
    # Harmony/adlib/background stacks deliberately want ADT width to sit behind
    # the lead — opt them into the widener the true lead is locked out of.
    merged['_allow_widen'] = True
    return process_lead_vocal(audio, sr, merged)

def process_harmony_vocal(audio, sr, params=None):
    # Harmony/adlib/BG: NO reverb (lead provides the room tone, stacking would
    # pile up echo wash) and NO pitch correction (artifact source).
    return _vocal_with_defaults(audio, sr, params, {
        'vocal_magic':      0.2,    'pitch_correction': 0.0,
        'stereo_width':     0.25,   'ms_width': 1.2,
        'reverb_wet':       0.0,    'delay_wet': 0.0,
        'compress_threshold_db': -20.0, 'compress_ratio': 3.0,
        'eq_presence_db':   1.5,    'eq_air_db': 1.0,
        'saturation_drive': 0.05,
        'target_lufs':      LUFS_TARGETS['harmony_vocal'],
    }, two_stage=True)

def process_adlib_vocal(audio, sr, params=None):
    return _vocal_with_defaults(audio, sr, params, {
        'vocal_magic':      0.2,    'pitch_correction': 0.0,
        'stereo_width':     0.30,   'ms_width': 1.2,
        'reverb_wet':       0.0,    'delay_wet': 0.0,
        'eq_air_db':        1.0,    'saturation_drive': 0.05,
        'target_lufs':      LUFS_TARGETS['adlib_vocal'],
    }, two_stage=True)

def process_background_vocal(audio, sr, params=None):
    return _vocal_with_defaults(audio, sr, params, {
        'vocal_magic':      0.15,   'pitch_correction': 0.0,
        'stereo_width':     0.25,   'ms_width': 1.2,
        'reverb_wet':       0.0,    'delay_wet': 0.0,
        'compress_threshold_db': -22.0, 'compress_ratio': 4.0,
        'eq_air_db':        1.0,    'saturation_drive': 0.05,
        'target_lufs':      LUFS_TARGETS['background_vocal'],
    }, two_stage=True)


def process_kick(audio, sr, params=None):
    p = params or {}
    audio = ensure_stereo(audio).astype(np.float32)
    audio = transient_shape(audio, sr,
        attack_gain_db=p.get('transient_attack_db', 3.0),
        sustain_gain_db=p.get('transient_sustain_db', -1.5)).astype(np.float32)
    audio = _pb(audio, sr, [
        HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 30.0)),
        LowShelfFilter(cutoff_frequency_hz=60,   gain_db=p.get('sub_boost_db', 3.0)),
        PeakFilter(cutoff_frequency_hz=200,       gain_db=p.get('mud_cut_db', -3.0), q=1.5),
        PeakFilter(cutoff_frequency_hz=4000,      gain_db=p.get('click_boost_db', 2.5), q=2.0),
        Compressor(threshold_db=p.get('compress_threshold_db', -16.0),
                   ratio=p.get('compress_ratio', 5.0),
                   attack_ms=p.get('compress_attack_ms', 2.0),
                   release_ms=p.get('compress_release_ms', 80.0)),
    ])
    if p.get('parallel_compression_blend', 0.3) > 0:
        audio = parallel_compress(audio, sr, blend=p.get('parallel_compression_blend', 0.3),
                                  threshold_db=-20, ratio=8).astype(np.float32)
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.0), mono_below_hz=120).astype(np.float32)
    return auto_gain_stage(audio, sr, 'kick', p.get('target_lufs')).astype(np.float32)


def process_snare(audio, sr, params=None):
    p = params or {}
    audio = ensure_stereo(audio).astype(np.float32)
    audio = transient_shape(audio, sr,
        attack_gain_db=p.get('transient_attack_db', 2.5),
        sustain_gain_db=p.get('transient_sustain_db', -1.0)).astype(np.float32)
    audio = _pb(audio, sr, [
        HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 100.0)),
        PeakFilter(cutoff_frequency_hz=250,  gain_db=p.get('body_boost_db', 2.0), q=1.5),
        PeakFilter(cutoff_frequency_hz=5000, gain_db=p.get('crack_boost_db', 3.0), q=2.0),
        Compressor(threshold_db=p.get('compress_threshold_db', -18.0),
                   ratio=p.get('compress_ratio', 4.0),
                   attack_ms=2.0, release_ms=60.0),
    ])
    if p.get('parallel_compression_blend', 0.3) > 0:
        audio = parallel_compress(audio, sr, blend=p.get('parallel_compression_blend', 0.3)).astype(np.float32)
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.2)).astype(np.float32)
    return auto_gain_stage(audio, sr, 'snare', p.get('target_lufs')).astype(np.float32)


def process_hihat(audio, sr, params=None):
    p = params or {}
    audio = _pb(ensure_stereo(audio), sr, [
        HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 800.0)),
        Compressor(threshold_db=-20, ratio=2.5, attack_ms=1, release_ms=30),
        HighShelfFilter(cutoff_frequency_hz=10000, gain_db=p.get('air_boost_db', 1.5)),
    ])
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.3)).astype(np.float32)
    return auto_gain_stage(audio, sr, 'hihat', p.get('target_lufs')).astype(np.float32)


def process_drum_full(audio, sr, params=None):
    p = params or {}
    audio = multiband_compress(ensure_stereo(audio), sr).astype(np.float32)
    audio = parallel_compress(audio, sr, blend=p.get('parallel_compression_blend', 0.3)).astype(np.float32)
    audio = _pb(audio, sr, [
        HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 30.0)),
        LowShelfFilter(cutoff_frequency_hz=80,   gain_db=p.get('sub_boost_db', 2.0)),
        PeakFilter(cutoff_frequency_hz=250,       gain_db=p.get('mud_cut_db', -2.0), q=1.5),
        PeakFilter(cutoff_frequency_hz=4000,      gain_db=p.get('presence_boost_db', 1.5), q=1.5),
    ])
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.3)).astype(np.float32)
    return auto_gain_stage(audio, sr, 'drum_full', p.get('target_lufs')).astype(np.float32)


def process_bass(audio, sr, params=None):
    p = params or {}
    audio = ensure_stereo(audio).astype(np.float64)
    sub, upper = lr_crossover(audio, sr, 120)

    sub_proc = _pb(sub, sr, [
        HighpassFilter(cutoff_frequency_hz=30),
        LowShelfFilter(cutoff_frequency_hz=60, gain_db=p.get('sub_boost_db', 2.0)),
        Compressor(threshold_db=-16, ratio=4, attack_ms=20, release_ms=200),
    ])
    sub_mono = ensure_mono(sub_proc)
    sub_stereo = np.stack([sub_mono, sub_mono])

    upper_proc = harmonic_saturate(upper, character='tube', drive=0.3, mix=0.5)
    upper_proc = _pb(upper_proc, sr, [
        PeakFilter(cutoff_frequency_hz=800, gain_db=p.get('upper_mid_boost_db', 2.0), q=1.5),
        Compressor(threshold_db=-20, ratio=3, attack_ms=10, release_ms=100),
    ])

    audio = sub_stereo.astype(np.float64) + upper_proc.astype(np.float64)
    return auto_gain_stage(audio, sr, 'bass', p.get('target_lufs')).astype(np.float32)


def process_guitar(audio, sr, params=None):
    p = params or {}
    audio = _pb(ensure_stereo(audio), sr, [
        HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 100.0)),
        PeakFilter(cutoff_frequency_hz=250,  gain_db=p.get('mud_cut_db', -2.5), q=1.5),
        PeakFilter(cutoff_frequency_hz=2500, gain_db=p.get('presence_boost_db', 2.0), q=1.5),
        HighShelfFilter(cutoff_frequency_hz=8000, gain_db=p.get('air_boost_db', 1.5)),
        Compressor(threshold_db=p.get('compress_threshold_db', -22.0), ratio=3.0, attack_ms=8, release_ms=80),
        Reverb(room_size=p.get('reverb_room_size', 0.15), wet_level=p.get('reverb_wet', 0.08), dry_level=0.92),
    ])
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.2)).astype(np.float32)
    return auto_gain_stage(audio, sr, 'guitar', p.get('target_lufs')).astype(np.float32)

def process_keys(audio, sr, params=None):
    return process_guitar(audio, sr, {**{'highpass_hz': 60.0, 'stereo_width': 1.3, 'reverb_room_size': 0.2, 'reverb_wet': 0.12}, **(params or {})})

def process_synth(audio, sr, params=None):
    return process_guitar(audio, sr, {**{'highpass_hz': 40.0, 'stereo_width': 1.4, 'reverb_room_size': 0.18, 'reverb_wet': 0.1}, **(params or {})})

def process_pad(audio, sr, params=None):
    p = params or {}
    audio = _pb(ensure_stereo(audio), sr, [
        HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 60.0)),
        LowpassFilter(cutoff_frequency_hz=p.get('lowpass_hz', 12000.0)),
        Compressor(threshold_db=-24, ratio=2.0, attack_ms=30, release_ms=300),
        Reverb(room_size=0.5, wet_level=0.3, dry_level=0.7, width=1.0),
    ])
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.6)).astype(np.float32)
    return auto_gain_stage(audio, sr, 'pad', p.get('target_lufs')).astype(np.float32)

def process_strings(audio, sr, params=None):
    return process_pad(audio, sr, {**{'highpass_hz': 60.0, 'stereo_width': 1.5, 'reverb_room_size': 0.4, 'reverb_wet': 0.2}, **(params or {})})

def process_brass(audio, sr, params=None):
    p = params or {}
    audio = _pb(ensure_stereo(audio), sr, [
        HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 100.0)),
        PeakFilter(cutoff_frequency_hz=800,  gain_db=p.get('body_boost_db', 1.5), q=1.5),
        PeakFilter(cutoff_frequency_hz=3000, gain_db=p.get('presence_boost_db', 2.0), q=1.5),
        Compressor(threshold_db=-20, ratio=3.0, attack_ms=5, release_ms=60),
        Reverb(room_size=0.2, wet_level=0.1, dry_level=0.9),
    ])
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.2)).astype(np.float32)
    return auto_gain_stage(audio, sr, 'brass', p.get('target_lufs')).astype(np.float32)

def process_fx(audio, sr, params=None):
    p = params or {}
    audio = _pb(ensure_stereo(audio), sr, [
        Compressor(threshold_db=-20, ratio=2.0, attack_ms=10, release_ms=100),
        Reverb(room_size=0.3, wet_level=0.2, dry_level=0.8),
    ])
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.5)).astype(np.float32)
    return auto_gain_stage(audio, sr, 'fx', p.get('target_lufs')).astype(np.float32)

def process_backing_track(audio, sr, params=None):
    """
    Professionally produced backing track (purchased instrumental, karaoke, etc.).
    DO NOT apply reverb, saturation, compression, or heavy EQ — the track is
    already professionally mixed and mastered. Only normalize to sit correctly
    in the final mix.
    """
    p = params or {}
    audio = ensure_stereo(audio).astype(np.float32)
    # Gentle high-pass only (remove sub-rumble from digital artifacts)
    if PEDALBOARD_AVAILABLE:
        audio = _pb(audio, sr, [
            HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 30.0)),
        ]).astype(np.float32)
    # LUFS match to target (default -14 so it sits at master level)
    return auto_gain_stage(audio, sr, 'backing_track', p.get('target_lufs', -14.0)).astype(np.float32)


def process_instrument(audio, sr, params=None):
    p = params or {}
    audio = multiband_compress(ensure_stereo(audio), sr).astype(np.float32)
    audio = _pb(audio, sr, [
        HighpassFilter(cutoff_frequency_hz=p.get('highpass_hz', 30.0)),
        PeakFilter(cutoff_frequency_hz=250,   gain_db=p.get('mud_cut_db', -2.0), q=1.5),
        HighShelfFilter(cutoff_frequency_hz=10000, gain_db=p.get('air_boost_db', 2.0)),
        Compressor(threshold_db=p.get('compress_threshold_db', -20.0), ratio=2.5, attack_ms=10, release_ms=100),
    ])
    audio = parallel_compress(audio, sr, blend=p.get('parallel_compression_blend', 0.2)).astype(np.float32)
    audio = stereo_image(audio, sr, width=p.get('stereo_width', 1.1), mono_below_hz=120).astype(np.float32)
    return auto_gain_stage(audio, sr, 'instrument', p.get('target_lufs')).astype(np.float32)


PROCESSING_CHAINS = {
    'lead_vocal': process_lead_vocal,
    'harmony_vocal': process_harmony_vocal,
    'adlib_vocal': process_adlib_vocal,
    'background_vocal': process_background_vocal,
    'vocal_auto': process_lead_vocal,
    'kick': process_kick, 'snare': process_snare,
    'hihat': process_hihat, 'drum_full': process_drum_full,
    'bass': process_bass, 'guitar': process_guitar,
    'keys': process_keys, 'synth': process_synth,
    'pad': process_pad, 'strings': process_strings,
    'brass': process_brass, 'fx': process_fx,
    'instrument': process_instrument,
    'backing_track': process_backing_track,
}


def _separation_eq_for_stem(stem_type):
    """
    Return a pedalboard chain for collision-fix separation EQ, by stem type.
    Applied as the final stage in process_stem() so that:
      1. The processed stems on disk have the EQ baked in.
      2. detect_frequency_collisions() runs on the processed stems and sees
         the corrected (lower) energy in collision-prone bands.
    These cuts are subtle (2-4 dB) to preserve tonal character while carving
    enough separation to eliminate the collision flags.
    """
    chains = {
        # Guitar/keys/synth: HPF clears bass range; upper-mid dips carve vocal window
        'guitar':           [HighpassFilter(cutoff_frequency_hz=150),
                             PeakFilter(cutoff_frequency_hz=2500, gain_db=-3.0, q=1.5),
                             PeakFilter(cutoff_frequency_hz=3500, gain_db=-2.0, q=1.5)],
        'synth':            [HighpassFilter(cutoff_frequency_hz=150),
                             PeakFilter(cutoff_frequency_hz=2500, gain_db=-3.0, q=1.5),
                             PeakFilter(cutoff_frequency_hz=3500, gain_db=-2.0, q=1.5)],
        'keys':             [HighpassFilter(cutoff_frequency_hz=130),
                             PeakFilter(cutoff_frequency_hz=2500, gain_db=-3.0, q=1.5),
                             PeakFilter(cutoff_frequency_hz=3500, gain_db=-2.0, q=1.5)],
        'instrument':       [HighpassFilter(cutoff_frequency_hz=130)],
        # Bass: notch at typical kick fundamental to reduce sub-band collision
        'bass':             [PeakFilter(cutoff_frequency_hz=70,  gain_db=-3.0, q=2.0)],
        # Drums: cut low-mid mud so they stop masking vocal body
        'drum_full':        [PeakFilter(cutoff_frequency_hz=300, gain_db=-3.0, q=1.5)],
        'snare':            [PeakFilter(cutoff_frequency_hz=300, gain_db=-3.0, q=1.5)],
        # Brass: HPF keeps it out of the bass range
        'brass':            [HighpassFilter(cutoff_frequency_hz=100)],
        # Lead vocal: presence boost to cut through mix, HPF cleans up low rumble
        'lead_vocal':       [HighpassFilter(cutoff_frequency_hz=80),
                             PeakFilter(cutoff_frequency_hz=2500, gain_db=+3.0, q=1.5),
                             PeakFilter(cutoff_frequency_hz=5000, gain_db=+2.0, q=2.0)],
        # Harmony/BG/adlib vocals: subtle shaping only — the STEM_GAIN_DB
        # relative offsets (after per-stem LUFS normalization) handle level.
        # Aggressive EQ cuts here compound with those gains and kill the stems.
        'harmony_vocal':    [HighpassFilter(cutoff_frequency_hz=100),
                             PeakFilter(cutoff_frequency_hz=300, gain_db=-2.0, q=1.5)],
        'background_vocal': [HighpassFilter(cutoff_frequency_hz=100),
                             PeakFilter(cutoff_frequency_hz=350, gain_db=-2.0, q=1.5)],
        'adlib_vocal':      [HighpassFilter(cutoff_frequency_hz=100),
                             PeakFilter(cutoff_frequency_hz=350, gain_db=-2.0, q=1.5)],
    }
    return chains.get(stem_type)


def process_stem(audio_path, output_path, stem_type, params=None, sections=None):
    """Main entry: load → process → save. Handles sections if provided."""
    try:
        audio, sr = sf.read(audio_path, always_2d=True)
        audio = audio.T
        if sections:
            return _process_with_sections(audio, sr, stem_type, sections, output_path)
        fn = PROCESSING_CHAINS.get(stem_type, process_instrument)
        processed = ensure_stereo(fn(audio, sr, params))
        # Final separation EQ — baked into the processed stem so collision
        # detection (which re-runs on processed stems) sees corrected energy levels
        sep_eq = _separation_eq_for_stem(stem_type)
        if sep_eq:
            processed = _pb(processed.astype(np.float32), sr, sep_eq).astype(np.float32)
        processed = np.clip(processed, -0.98, 0.98).astype(np.float32)
        sf.write(output_path, processed.T, sr)
        return True
    except Exception as e:
        print(f"process_stem error [{stem_type}]: {e}")
        return False


def _apply_section_automations(params, section_name, stem_type=None):
    """
    Task 9: Apply automatic section multipliers unless explicitly overridden.
    Returns a copy of params with automations applied.

    GUARDRAIL: the width / air-exciter / extra-presence automations are the
    documented vocal artifact generators (fan + harshness). They are SKIPPED for
    vocal stems — a section name must never be able to re-colour the lead behind
    Martin's back — and remain available for instruments only.
    """
    p = dict(params)
    name = (section_name or '').lower()
    is_vocal = stem_type in VOCAL_TYPES

    if name == 'chorus':
        if 'compress_ratio' not in params:
            p['compress_ratio'] = p.get('compress_ratio', 4.0) * 1.2
        if 'reverb_wet' not in params:
            p['reverb_wet'] = p.get('reverb_wet', 0.14) * 1.3
        # Presence bump undoes Martin's harshness fix (3.0→2.0 dB) on vocals.
        # Instruments may still get the lift.
        if not is_vocal and 'eq_presence_db' not in params:
            p['eq_presence_db'] = p.get('eq_presence_db', 3.0) + 1.5
        if 'parallel_compression_blend' not in params:
            p['parallel_compression_blend'] = p.get('parallel_compression_blend', 0.35) * 1.15

    elif name == 'bridge':
        # Auto-widen + air exciter: instruments only. NEVER on a vocal (this is
        # what the bridge was secretly doing to the lead → the fan).
        if not is_vocal:
            if 'stereo_width' not in params:
                p['stereo_width'] = p.get('stereo_width', 1.05) * 1.15
            if 'air_exciter_amount' not in params:
                p['air_exciter_amount'] = p.get('air_exciter_amount', 0.25) * 1.2

    elif name == 'outro':
        if 'target_lufs' not in params:
            p['target_lufs'] = p.get('target_lufs', -16.0) - 2.0
        if 'reverb_wet' not in params:
            p['reverb_wet'] = p.get('reverb_wet', 0.14) * 1.5

    # verse: base params unchanged
    return p


def _process_with_sections(audio, sr, stem_type, sections, output_path):
    """Process different time regions with different param sets, with crossfades."""
    fn       = PROCESSING_CHAINS.get(stem_type, process_instrument)
    n        = audio.shape[1]
    output   = np.zeros((2, n), dtype=np.float64)
    sections = sorted(sections, key=lambda x: x.get('start_seconds', 0))

    for sec in sections:
        s0 = int(sec.get('start_seconds', 0) * sr)
        s1 = min(int(sec.get('end_seconds', n/sr) * sr), n)
        if s0 >= s1: continue
        seg = audio[:, s0:s1]
        # Task 9: Apply section automations
        sec_params = _apply_section_automations(
            sec.get('params', {}),
            sec.get('name', ''),
            stem_type
        )
        proc = ensure_stereo(fn(seg, sr, sec_params)).astype(np.float64)
        fade = min(int(0.08 * sr), (s1-s0)//4)
        if fade > 0:
            if s0 > 0: proc[:, :fade] *= np.linspace(0, 1, fade)
            if s1 < n: proc[:, -fade:] *= np.linspace(1, 0, fade)
        write_len = min(proc.shape[1], s1-s0)
        output[:, s0:s0+write_len] += proc[:, :write_len]

    output = np.clip(output, -0.98, 0.98).astype(np.float32)
    sf.write(output_path, output.T, sr)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# MASTER CHAIN
# ─────────────────────────────────────────────────────────────────────────────

def _infer_vocal_role(stem_type, filename, all_lead_filenames):
    """
    Resolve a lead_vocal stem into a sub-role based on filename context.
    Returns one of:
      'lead_primary'        — the main lead, full +8 dB, dead center
      'lead_double'         — a second full-song lead, +2 dB, slight width
      'lead_chorus_support' — chorus-only doubles, -2 dB, more width
    Falls back to 'lead_vocal' (legacy +8 dB) if stem isn't a lead.

    Heuristic:
      • Filename contains 'chorus only' / 'chorus_only' → chorus_support
      • Filename contains 'double' / 'dub' → double
      • First full-song lead (alphabetical) → primary; rest → double
    """
    if stem_type != 'lead_vocal':
        return stem_type
    name = (filename or '').lower()
    if 'chorus only' in name or 'chorus_only' in name or 'choruss only' in name:
        return 'lead_chorus_support'
    if 'double' in name or '_dub' in name or ' dub' in name:
        return 'lead_double'
    # Determine if this is the primary among full-song leads
    full_song = sorted([
        f for f in all_lead_filenames
        if 'chorus only' not in (f or '').lower()
        and 'chorus_only' not in (f or '').lower()
    ])
    if full_song and filename == full_song[0]:
        return 'lead_primary'
    if filename in full_song:
        return 'lead_double'
    # Single lead vocal in the session — treat as primary
    return 'lead_primary'


def _measure_lufs(audio_arr, sr):
    """Integrated LUFS for a channels-first (ch, N) array. Returns None when the
    stem is silent / unmeasurable (loudness non-finite or below -70 LUFS)."""
    try:
        meter = pyln.Meter(sr)
        loud = meter.integrated_loudness(audio_arr.T.astype(np.float64))  # expects (N, ch)
        return float(loud) if np.isfinite(loud) and loud > -70 else None
    except Exception as e:
        print(f"[measure_lufs] error: {e}")
        return None


def _group_normalize_offset(arrays, stem_types, sr, target_lufs=-20.0):
    """
    Compute ONE gain offset (dB) to apply UNIFORMLY to every stem, so the mix lands
    in a sane loudness range WITHOUT flattening the artist's delivered balance.

    The anchor is the lead vocal if present (the mix's focal point), otherwise the
    loudest measurable stem. Because the same offset is applied to all stems, every
    delivered loudness *relationship* survives exactly. This replaces per-stem
    normalization, which yanked each stem to the same LUFS and discarded the
    delivered balance (e.g. pulling a deliberately-hot adlib ~13 dB down just to
    match the lead). Returns 0.0 if nothing is measurable.
    """
    lead_anchors = ('lead_primary', 'lead_vocal', 'lead_double')
    anchor_lufs = None
    for arr, st in zip(arrays, stem_types):
        if st in lead_anchors:
            anchor_lufs = _measure_lufs(arr, sr)
            if anchor_lufs is not None:
                break
    if anchor_lufs is None:
        measured = [m for m in (_measure_lufs(a, sr) for a in arrays) if m is not None]
        if not measured:
            return 0.0
        anchor_lufs = max(measured)
    return float(np.clip(target_lufs - anchor_lufs, -24.0, 24.0))


# ─────────────────────────────────────────────────────────────────────────────
# DATA-DRIVEN LEAD BALANCE  (port of render_rebuild._compute_lead_gain so the app
# reproduces the DELIVERED lead-vs-track balance instead of the +8 dB default that
# buried the bass). Measures the artist's delivered balance from the raw uploads,
# the processed balance from the chain output, and returns the lead_role_gain_db
# that lands the master's lead at (delivered balance + nudge).
# ─────────────────────────────────────────────────────────────────────────────
_BAL_LEAD_TYPES  = {'lead_vocal', 'lead_primary'}
_BAL_VOCAL_TYPES = {'lead_vocal', 'lead_primary', 'lead_double', 'lead_chorus_support',
                    'adlib_vocal', 'harmony_vocal', 'background_vocal', 'vocal_auto'}


def _lufs_of_files_sum(paths):
    """Integrated LUFS of the SUM of a set of stems (padded to common length).
    Returns None if empty or below the gate."""
    arrs, sr0 = [], None
    for p in paths:
        try:
            a, sr = sf.read(p, always_2d=True)   # (N, ch)
        except Exception:
            continue
        if sr0 is None:
            sr0 = sr
        if a.shape[1] == 1:
            a = np.repeat(a, 2, axis=1)
        arrs.append(a[:, :2].astype(np.float64))
    if not arrs or sr0 is None:
        return None
    n = max(a.shape[0] for a in arrs)
    mix = np.zeros((n, 2), dtype=np.float64)
    for a in arrs:
        mix[:a.shape[0]] += a
    try:
        l = pyln.Meter(sr0).integrated_loudness(mix)
    except Exception:
        return None
    if l is None or np.isnan(l) or np.isinf(l) or l < -70:
        return None
    return float(l)


def compute_lead_role_gain_db(stems, nudge_db=0.0):
    """Return (gain_db|None, info). `stems` is a list of dicts with keys
    'stem_type', 'upload_path', 'processed_path'. Mirrors render_rebuild: solve
    G = (delivered_rel + nudge) - processed_rel, clamped to [-12, +8]. Returns
    (None, info) if it cannot be measured — the caller should then fall back to the
    existing default rather than fake a balance."""
    lead = [s for s in stems if s.get('stem_type') in _BAL_LEAD_TYPES]
    inst = [s for s in stems if s.get('stem_type') not in _BAL_VOCAL_TYPES]
    info = {'n_lead': len(lead), 'n_inst': len(inst)}
    if not lead or not inst:
        info['reason'] = f"need >=1 lead and >=1 instrumental (got {len(lead)}/{len(inst)})"
        return None, info

    def _up(s):  return s.get('upload_path')
    def _pp(s):  return s.get('processed_path') or s.get('upload_path')

    dl = _lufs_of_files_sum([_up(s) for s in lead])
    di = _lufs_of_files_sum([_up(s) for s in inst])
    pl = _lufs_of_files_sum([_pp(s) for s in lead])
    pi = _lufs_of_files_sum([_pp(s) for s in inst])
    info.update(delivered_lead=dl, delivered_inst=di, processed_lead=pl, processed_inst=pi)
    if None in (dl, di, pl, pi):
        info['reason'] = "one or more LUFS measurements failed (stem too quiet/invalid)"
        return None, info

    delivered_rel = dl - di
    processed_rel = pl - pi
    target_rel    = delivered_rel + float(nudge_db)
    g             = float(np.clip(target_rel - processed_rel, -12.0, 8.0))
    info.update(delivered_rel=delivered_rel, processed_rel=processed_rel,
                nudge=float(nudge_db), target_rel=target_rel, g=g)
    return g, info


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE LOW-END DEVELOPMENT  (reproduce the approved 'full' bottom on any song)
#
# Gap-driven: measure the summed master's low bands relative to a stable 1-4 kHz
# mid anchor, compare to a TARGET shape, and close the gap with bounded filters.
# Target = the per-song reference's low-end shape when a reference is provided,
# else the stored HOUSE target (the low-band shape of the master Martin approved,
# master_lowmatch_full.wav). Because it closes a GAP, a song that already has a
# full low end gets little/no boost (it can't boom). The deep sub (20-55 Hz) is
# SYNTHESIZED (octave-down of the existing bass) because a shelf can't create a
# fundamental that isn't there — that's the band the song was empty in.
# ─────────────────────────────────────────────────────────────────────────────
LOW_END_ANCHOR_HZ = (1000, 4000)
# Approved 'full' master low-band shape, RELATIVE to the 1-4 kHz anchor
# (loudness-independent). Measured from master_lowmatch_full.wav.
HOUSE_LOW_END_TARGET_REL_DB = {
    (20, 60):   -3.2,
    (60, 120):  -0.5,
    (120, 160): -3.5,
}


def _band_rms_db_mono(mono, sr, lo, hi):
    hi = min(hi, sr / 2 - 100)
    if hi <= lo:
        return -120.0
    sos = butter(4, [lo, hi], btype='band', fs=sr, output='sos')
    y = sosfilt(sos, mono)
    return 20 * np.log10(max(np.sqrt(np.mean(y * y)), 1e-12))


def _rbj_lowshelf_sos(sr, f0, Q, gain_db):
    A = 10 ** (gain_db / 40.0); w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * Q); cw = np.cos(w0); sa = 2 * np.sqrt(A) * alpha
    b0 = A * ((A + 1) - (A - 1) * cw + sa); b1 = 2 * A * ((A - 1) - (A + 1) * cw)
    b2 = A * ((A + 1) - (A - 1) * cw - sa); a0 = (A + 1) + (A - 1) * cw + sa
    a1 = -2 * ((A - 1) + (A + 1) * cw); a2 = (A + 1) + (A - 1) * cw - sa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _rbj_peak_sos(sr, f0, Q, gain_db):
    A = 10 ** (gain_db / 40.0); w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * Q); cw = np.cos(w0)
    b0 = 1 + alpha * A; b1 = -2 * cw; b2 = 1 - alpha * A
    a0 = 1 + alpha / A; a1 = -2 * cw; a2 = 1 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _apply_sos_stereo(audio, sos):
    out = np.empty_like(audio)
    for ch in range(audio.shape[0]):
        out[ch] = sosfilt(sos, audio[ch])
    return out


def _synth_sub_octave(mono, sr, pre_lp_hz=140.0, sub_lp_hz=60.0, decim=4):
    """Octave-down the existing low band to fill the empty deep sub (20-55 Hz).
    Done at a decimated rate (HF-artifact-free + fast), like build_sublayer.py."""
    lp = butter(4, min(pre_lp_hz, sr / 2 - 50), btype='low', fs=sr, output='sos')
    band = sosfilt(lp, mono)
    dsr = max(sr // decim, 8000)
    band_d = resample_poly(band, 1, decim)
    try:
        shifted = librosa.effects.pitch_shift(band_d.astype(np.float32), sr=dsr, n_steps=-12)
    except Exception:
        return np.zeros_like(mono)
    slp = butter(4, min(sub_lp_hz, dsr / 2 - 20), btype='low', fs=dsr, output='sos')
    shifted = sosfilt(slp, shifted.astype(np.float64))
    sub = resample_poly(shifted, decim, 1)
    if len(sub) < len(mono):
        sub = np.concatenate([sub, np.zeros(len(mono) - len(sub))])
    return sub[:len(mono)]


def low_end_targets_from_reference(reference_path, sr):
    """Reference's low-band shape relative to the 1-4 kHz anchor, or None."""
    try:
        ref, _ = librosa.load(reference_path, sr=sr, mono=True)
    except Exception:
        return None
    anchor = _band_rms_db_mono(ref, sr, *LOW_END_ANCHOR_HZ)
    if anchor <= -119:
        return None
    return {band: _band_rms_db_mono(ref, sr, *band) - anchor
            for band in HOUSE_LOW_END_TARGET_REL_DB}


def develop_low_end(audio, sr, reference_path=None, max_shelf_db=6.0,
                    max_bell_db=6.0, max_sub_fill_db=12.0, trim_db=2.0, log=False):
    """Adaptively bring the summed master's low end toward the target shape.
    `audio` is channels-first (2, N). Returns channels-first float32."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 1:
        audio = np.stack([audio, audio])

    target = None
    if reference_path and os.path.exists(reference_path):
        target = low_end_targets_from_reference(reference_path, sr)
    if target is None:
        target = dict(HOUSE_LOW_END_TARGET_REL_DB)

    mono = audio.mean(0)
    anchor = _band_rms_db_mono(mono, sr, *LOW_END_ANCHOR_HZ)
    if anchor <= -119:
        return audio.astype(np.float32)

    rep = {'anchor_db': round(anchor, 2)}

    # 60-120: lift EXISTING content with a bounded low-shelf @120 ...
    cur = _band_rms_db_mono(mono, sr, 60, 120)
    shelf_db = float(np.clip((anchor + target[(60, 120)]) - cur, -trim_db, max_shelf_db))
    if abs(shelf_db) >= 0.1:
        audio = _apply_sos_stereo(audio, _rbj_lowshelf_sos(sr, 120, 0.707, shelf_db))
    rep['shelf120_db'] = round(shelf_db, 2)

    # ... then a bell @90 for whatever 60-120 gap remains
    mono = audio.mean(0)
    cur = _band_rms_db_mono(mono, sr, 60, 120)
    bell_db = float(np.clip((anchor + target[(60, 120)]) - cur, 0.0, max_bell_db))
    if bell_db >= 0.1:
        audio = _apply_sos_stereo(audio, _rbj_peak_sos(sr, 90, 1.2, bell_db))
    rep['bell90_db'] = round(bell_db, 2)

    # 20-60: SYNTHESIZE a sub-octave to fill the empty deep band (centred/mono)
    mono = audio.mean(0)
    cur20 = _band_rms_db_mono(mono, sr, 20, 60)
    tgt20 = anchor + target[(20, 60)]
    rep['sub_fill_db'] = 0.0
    if tgt20 - cur20 > 2.0:
        sub = _synth_sub_octave(audio.mean(0), sr)
        sub_e = _band_rms_db_mono(sub, sr, 20, 60)
        if sub_e > -119:
            g = float(np.clip(tgt20 - sub_e, -60.0, 40.0))
            sub *= db_to_lin(g)
            audio = audio + np.stack([sub, sub])
            # safety: never overshoot the 20-60 target by more than ~1.5 dB
            post = _band_rms_db_mono(audio.mean(0), sr, 20, 60)
            if post - tgt20 > 1.5:
                audio = audio - np.stack([sub, sub])
                sub *= db_to_lin(tgt20 + 1.0 - post)
                audio = audio + np.stack([sub, sub])
            rep['sub_fill_db'] = round(float(np.clip(g, 0.0, max_sub_fill_db)), 2)

    if log:
        print(f"   [low-end develop] target={'reference' if (reference_path and os.path.exists(reference_path)) else 'house'} {rep}")
    return audio.astype(np.float32)


def master_mix(stem_paths, output_path, params=None, reference_path=None, stems_meta=None):
    """Full mastering chain. Returns dict with final_lufs, sidechain_applied, phase_correlation, mono_compatibility."""
    params = params or {}
    if not stem_paths: return None

    # Collect filenames of lead_vocal stems first so we can infer primary vs double
    all_lead_filenames = []
    if stems_meta:
        for m in stems_meta:
            if m.get('stem_type') == 'lead_vocal':
                fn = m.get('original_filename') or ''
                all_lead_filenames.append(fn)

    # Load + align, tracking RESOLVED stem types (with vocal role) if stems_meta provided
    max_len, sr_out = 0, None
    raw = []
    for i, path in enumerate(stem_paths):
        try:
            a, sr = sf.read(path, always_2d=True)
            a = ensure_stereo(a.T)
            if sr_out is None: sr_out = sr
            if a.shape[1] > max_len: max_len = a.shape[1]
            stem_type = ''
            trim_db = 0.0
            if stems_meta and i < len(stems_meta):
                raw_stem_type = stems_meta[i].get('stem_type', '')
                fname = stems_meta[i].get('original_filename', '')
                # Resolve lead_vocal stems into primary/double/chorus_support
                stem_type = _infer_vocal_role(raw_stem_type, fname, all_lead_filenames)
                # Optional per-stem user level trim (dB), added ON TOP of the role gain.
                # Decoupled from the role/balance maths — lets the artist fine-tune the
                # relationship between two stems (e.g. a chorus octave vs the deep lead)
                # in small steps the coarse role table can't express. Default 0 = no-op.
                try:
                    trim_db = float(stems_meta[i].get('gain_trim_db', 0.0) or 0.0)
                except (TypeError, ValueError):
                    trim_db = 0.0
            raw.append((a, sr, stem_type, path, trim_db))
        except Exception as e:
            print(f"master_mix load error {path}: {e}")

    if not raw: return None

    # Trim trailing silence — find actual musical content length across all stems
    # This prevents purchased instrumentals with embedded silence from padding the mix
    content_len = 0
    for a, sr, _, _, _ in raw:
        mono = a.mean(axis=0)
        chunk = max(sr // 4, 1)  # quarter-second chunks
        last_active = 0
        for j in range(0, len(mono) - chunk, chunk):
            if np.sqrt(np.mean(mono[j:j+chunk]**2)) > 0.0005:
                last_active = j + chunk
        # Add 2-second tail after last sound
        stem_content = min(last_active + sr * 2, a.shape[1])
        content_len = max(content_len, stem_content)
    # Use content_len as mix length (fallback to max_len if detection failed)
    mix_len = content_len if content_len > sr_out * 5 else max_len

    # Task 1: Tempo-synced glue comp release
    bpm = float(params.get('bpm', 0) or 0)
    if bpm <= 0:
        bpm = 120.0
    ts = get_tempo_sync_values(bpm)
    glue_release_ms = ts['quarter_note_ms'] * 2.0   # two quarter notes

    # Task 4: Detect kick and bass stems for sidechain
    kick_audio_arr = None
    bass_indices   = []
    for i, (a, sr, st, path, _trim) in enumerate(raw):
        if st in ('kick',):
            kick_audio_arr = a
        if st == 'bass':
            bass_indices.append(i)

    sidechain_applied = False

    # Sum with content-length padding (trims embedded silence from stems)
    mix = np.zeros((2, mix_len), dtype=np.float64)
    raw_arrays = []
    stem_types_ordered = []
    stem_trims_ordered = []
    for a, _, st, _, trim in raw:
        pad = np.zeros((2, mix_len), dtype=np.float64)
        copy_len = min(a.shape[1], mix_len)
        pad[:, :copy_len] = a[:, :copy_len]
        raw_arrays.append(pad)
        stem_types_ordered.append(st)
        stem_trims_ordered.append(trim)

    # Group normalization — preserve the artist's DELIVERED inter-stem balance.
    # The old per-stem normalization yanked EVERY stem to the same integrated LUFS,
    # discarding the relative loudness the artist exported (it pulled a deliberately
    # hot adlib ~13 dB down just to match the lead). Instead we measure ONE anchor —
    # the lead vocal if present, else the loudest stem — and shift the WHOLE group by
    # a single offset so the anchor sits near -20 LUFS. Every stem keeps its delivered
    # level relative to the lead; the STEM_GAIN_DB table below then shapes the vocal
    # hierarchy on top of that preserved balance instead of on top of a flattened one.
    STEM_NORMALIZE_LUFS = -20.0
    group_offset_db = _group_normalize_offset(raw_arrays, stem_types_ordered, sr_out, STEM_NORMALIZE_LUFS)
    if abs(group_offset_db) > 1e-6:
        _grp_scale = db_to_lin(group_offset_db)
        raw_arrays = [(arr * _grp_scale).astype(arr.dtype) for arr in raw_arrays]

    # Task 4: Apply sidechain before summing
    if kick_audio_arr is not None and bass_indices:
        kick_pad = np.zeros((2, mix_len), dtype=np.float64)
        kl = min(kick_audio_arr.shape[1], mix_len)
        kick_pad[:, :kl] = kick_audio_arr[:, :kl]
        for bi in bass_indices:
            raw_arrays[bi] = sidechain_compress(
                raw_arrays[bi], kick_pad, sr_out,
                threshold_db=params.get('sidechain_threshold_db', -20),
                ratio=params.get('sidechain_ratio', 4.0),
            ).astype(np.float64)
        sidechain_applied = True

    # NOTE: separation EQ is baked into processed stems by process_stem().
    # Do NOT re-apply here — stems from processed_paths are already EQ'd.

    # Stem-type aware gain — the group offset above anchored the lead near -20 LUFS
    # while PRESERVING the delivered balance; these are role offsets that shape the
    # vocal hierarchy (lead forward, backgrounds behind) on top of that balance.
    #
    # Role-aware lead hierarchy (NEW): when a session has multiple lead_vocal stems,
    # _infer_vocal_role() resolves them into primary/double/chorus_support so the
    # chorus doesn't pile 4× lead vocals at +8 dB onto the center channel.
    #
    #   lead_primary        — main lead, full dominance, dead center
    #   lead_double         — second full-song lead, supports primary
    #   lead_chorus_support — chorus-only doubles, sits below leads in the chorus
    # The lead role gain is the single biggest lever on lead-vs-track balance.
    # It is now a PARAM (default +8.0 preserves all prior behavior + every test) so a
    # caller that has MEASURED the delivered balance can land the lead at "slightly
    # louder than the track." The hardcoded +8 stacked on top of the instrument
    # chain's ~12 dB attenuation put the lead ~+16 dB over the instrumental — what
    # Martin heard as "several notches too loud." render_rebuild.py computes the
    # corrected value from delivered-vs-processed LUFS instead of guessing.
    lead_role_gain_db = float(params.get('lead_role_gain_db', 8.0))
    STEM_GAIN_DB = {
        'lead_primary':        lead_role_gain_db,  # primary lead — front and center
        'lead_double':         +2.0,   # second full-song lead — supports primary
        'lead_chorus_support': -2.0,   # chorus-only doubles — beneath leads
        'lead_vocal':          lead_role_gain_db,  # legacy fallback if role wasn't resolved
        'adlib_vocal':         -8.0,   # adlibs are background texture
        'harmony_vocal':       -4.0,   # harmonies audible but supporting
        'background_vocal':    -6.0,   # BG beneath harmonies
        'vocal_auto':          +2.0,   # unknown vocal — slight boost
        # All instrument types default to 0.0 (baseline)
    }

    # Role-specific MS width: primary lead stays mono-centered; doubles and
    # chorus support get widened in the mix bus so the lead reads as the focal point.
    # Width is applied per-stem on the side channel only.
    ROLE_SIDE_BOOST_DB = {
        'lead_primary':        -3.0,   # narrow toward center
        'lead_double':         +2.0,   # slight width
        'lead_chorus_support': +4.0,   # wider — fills chorus stereo field
    }

    for i, arr in enumerate(raw_arrays):
        st = stem_types_ordered[i] if i < len(stem_types_ordered) else ''
        gain_db = STEM_GAIN_DB.get(st, 0.0)
        # Per-stem user trim sits on top of the role gain (default 0 = no-op).
        trim_db = stem_trims_ordered[i] if i < len(stem_trims_ordered) else 0.0
        if abs(trim_db) > 1e-6:
            print(f"[master_mix] stem {i} ({st}) user trim {trim_db:+.1f} dB")
        # Apply role-aware side-channel shaping for lead vocals
        side_db = ROLE_SIDE_BOOST_DB.get(st)
        if side_db is not None:
            mid = (arr[0] + arr[1]) * 0.5
            side = (arr[0] - arr[1]) * 0.5 * db_to_lin(side_db)
            arr = np.array([mid + side, mid - side])
        mix += arr * db_to_lin(gain_db + trim_db)

    # Headroom management: reduce sum level by -3dB before processing
    # (soft_clip here would generate harmonics that downstream EQ amplifies)
    mix *= db_to_lin(-3.0)

    # Optional reference matching
    if reference_path and os.path.exists(reference_path):
        mix = reference_spectral_match(mix, sr_out, reference_path).astype(np.float64)

    # M/S mastering — preserve vocal stereo width from ADT processing
    # (old default side_gain_db=-1.0 was destroying the width we created)
    mix = ms_process(mix,
        mid_gain_db=params.get('mid_gain_db', 0.0),
        side_gain_db=params.get('side_gain_db', 0.5),
        side_width=params.get('master_side_width', 1.1),   # was 1.4→1.2→1.1 — push phase correlation above 0.70 threshold
        mono_bass_hz=120, sr=sr_out)

    # 5-band multiband
    mb_int = params.get('multiband_intensity', 0.8)
    if mb_int > 0:
        mb = multiband_compress(mix, sr_out).astype(np.float64)
        blend = mb_int * 0.3
        mix = mix * (1.0 - blend) + mb * blend

    # Master EQ
    # HOTFIX: master_air_db reduced 2.0 → 0.5. Master air shelf at +2dB was
    # stacking on top of the vocal chain's own air shelf, double-hyping the top.
    mix = _pb(mix, sr_out, [
        HighpassFilter(cutoff_frequency_hz=params.get('master_hp_hz', 20.0)),
        LowShelfFilter(cutoff_frequency_hz=120,   gain_db=params.get('master_low_shelf_db', 1.0)),
        PeakFilter(cutoff_frequency_hz=250,        gain_db=params.get('master_mud_cut_db', -1.5), q=2.0),
        PeakFilter(cutoff_frequency_hz=3000,       gain_db=params.get('master_presence_db', 1.0), q=1.5),
        HighShelfFilter(cutoff_frequency_hz=10000, gain_db=params.get('master_air_db', 0.5)),
    ]).astype(np.float64)

    # HOTFIX: master-bus air_excite disabled by default. Was applied here AND on
    # every vocal stem — duplicate HF enhancement was a primary harshness source.
    master_air = params.get('master_air_excite_amount', 0.0)
    if master_air > 0:
        mix = air_excite(mix, sr_out, amount=master_air).astype(np.float64)

    # Master analog warmth — reduced 0.4 → 0.15. Subtle glue only, not character.
    mix = analog_warmth_stack(mix, sr_out, character='tape',
                              intensity=params.get('master_warmth', 0.15)).astype(np.float64)

    # Task 1: Tempo-synced glue comp release
    mix = _pb(mix, sr_out, [
        Compressor(threshold_db=params.get('glue_threshold_db', -16.0),
                   ratio=1.5, attack_ms=30,
                   release_ms=min(glue_release_ms, 500.0))
    ]).astype(np.float64)

    # Adaptive low-end development — close the gap between the summed master's low
    # bands (relative to a stable 1–4 kHz anchor) and a TARGET shape: the per-song
    # reference if one was supplied, else the stored "house" curve (the low-end
    # shape of the master Martin approved in the car, master_lowmatch_full.wav).
    # This is what makes that radio-ready bottom reproducible on future uploads
    # regardless of stem topology — it runs on the SUM, so one instrumental stem
    # or many is irrelevant. Lifts 60–120 with shelf+bell and SYNTHESIZES a
    # sub-octave to fill 20–55 Hz a shelf can't create. Gap-driven => a mix that
    # already has the bottom gets little/no boost (no boom). Placed post-glue so
    # the developed bottom isn't squashed by the comp (matches how the approved
    # winner was built: EQ + sub added onto the finished balance, then re-normalised).
    if params.get('low_end_develop', True):
        _led_ref = reference_path if (reference_path and os.path.exists(reference_path)) else None
        mix = develop_low_end(mix, sr_out, reference_path=_led_ref, log=True).astype(np.float64)

    # DC block — the warmth/saturation stages add a small DC offset (the stems are
    # DC-clean). Remove the 0 Hz component before limiting/export. Tone-neutral
    # mean-subtraction (see dc_block / test_master_dcblock.py); reclaims the headroom
    # DC was stealing from the true-peak limiter.
    mix = dc_block(mix)

    # Loudness + TRUE-PEAK limiting.
    # OLD chain: normalize-to-LUFS -> soft_clip(0.95) -> sample-peak Limiter ->
    # hard np.clip(0.99). That let inter-sample peaks through (master measured
    # +0.94 dBTP) and the hard clip both DISTORTED the master and shoved its
    # loudness ~4 LU past target. NEW chain drives gain into an OVERSAMPLED
    # true-peak limiter at a -1 dBTP ceiling, iterating until integrated loudness
    # lands on target — loud, but with no inter-sample overs and no hard clipping.
    target_lufs = params.get('target_lufs', -9.5)
    ceiling_db  = params.get('limiter_ceiling_dbtp', -1.0)
    meter = pyln.Meter(sr_out)

    def _loudness(sig):
        try:
            l = meter.integrated_loudness(sig.T)
            return float(l) if not (np.isnan(l) or np.isinf(l) or l < -70) else None
        except Exception:
            return None

    cur = _loudness(mix)
    if cur is not None:
        mix *= db_to_lin(np.clip(target_lufs - cur, -24, 24))
    limited = true_peak_limit(mix, sr_out, ceiling_db)
    for _ in range(3):                       # drive to target, re-limiting each pass
        l = _loudness(limited)
        if l is None or abs(l - target_lufs) <= 0.4:
            break
        mix *= db_to_lin(np.clip(target_lufs - l, -6, 6))
        limited = true_peak_limit(mix, sr_out, ceiling_db)

    mix = limited.astype(np.float32)
    sf.write(output_path, mix.T, sr_out, subtype='PCM_24')   # preserve delivered 24-bit depth

    # Task 7: Phase correlation check
    phase_corr = check_phase_correlation(mix)

    # Task 8: Mono compatibility check
    mono_compat = mono_compatibility_check(mix, sr_out)

    try:
        final = meter.integrated_loudness(mix.T)
        final_lufs = round(float(final), 1) if not (np.isnan(final) or np.isinf(final)) else target_lufs
    except Exception:
        final_lufs = target_lufs

    return {
        'final_lufs':        final_lufs,
        'sidechain_applied': sidechain_applied,
        'phase_correlation': phase_corr,
        'mono_compatibility': mono_compat,
    }


# ─────────────────────────────────────────────────────────────────────────────
# v9: NOVA'S HEARING — SPECTRAL INTELLIGENCE
# ─────────────────────────────────────────────────────────────────────────────

def get_spectral_report(audio_path, sr_target=22050):
    """
    Comprehensive spectral analysis for Nova.
    Called before any Claude API call so Nova diagnoses real audio, not guesses.

    Returns:
        lufs, dynamic_range_db, band_energy_db (7 bands),
        resonant_peaks (top 6 problem freqs with descriptions),
        pitch data, harmonic_ratio, tonal_notes, duration_seconds
    """
    try:
        audio, sr = librosa.load(audio_path, sr=sr_target, mono=True)
        if len(audio) < sr * 0.5:
            return {'error': 'file too short'}

        # LUFS
        meter = pyln.Meter(sr)
        try:
            lufs = round(float(meter.integrated_loudness(np.stack([audio, audio]).T)), 1)
            if lufs < -200 or np.isnan(lufs): lufs = -99.0
        except Exception:
            lufs = -99.0

        # Dynamic range
        rms  = float(np.sqrt(np.mean(audio**2)))
        peak = float(np.max(np.abs(audio)))
        dynamic_range_db = round(20 * np.log10(peak / (rms + 1e-10)), 1)

        # STFT
        D    = np.abs(librosa.stft(audio, n_fft=4096, hop_length=512))
        frqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
        spec = np.mean(D, axis=1)

        # 7-band energy
        BANDS = {
            'sub':       (20,   80),
            'low':       (80,   250),
            'low_mid':   (250,  500),
            'mid':       (500,  2000),
            'upper_mid': (2000, 5000),
            'high':      (5000, 10000),
            'air':       (10000, 22050),
        }
        band_energy = {}
        for nm, (fl, fh) in BANDS.items():
            m = (frqs >= fl) & (frqs <= fh)
            band_energy[nm] = round(20*np.log10(float(np.mean(spec[m]))+1e-10), 1) if m.any() else -80.0

        # Resonant peak detection — this is the key "hearing" output
        smooth = savgol_filter(spec, window_length=71, polyorder=3)
        resid  = spec - smooth
        pidx, _ = find_peaks(resid, height=np.std(resid)*1.3, distance=15,
                              prominence=np.std(resid)*0.8)
        resonant_peaks = []
        for idx in pidx:
            freq = float(frqs[idx])
            if 60 < freq < 18000:
                excess = round(20*np.log10(abs(resid[idx])+1e-10), 1)
                if   freq < 150:  desc = f"low-end boom at {freq:.0f}Hz"
                elif freq < 350:  desc = f"muddiness at {freq:.0f}Hz"
                elif freq < 700:  desc = f"boxiness at {freq:.0f}Hz"
                elif freq < 1500: desc = f"honky resonance at {freq:.0f}Hz"
                elif freq < 3000: desc = f"nasal harshness at {freq:.0f}Hz"
                elif freq < 6000: desc = f"sibilance spike at {freq:.0f}Hz"
                else:             desc = f"high-freq harshness at {freq:.0f}Hz"
                resonant_peaks.append({'freq_hz': round(freq), 'excess_db': excess, 'description': desc})

        resonant_peaks.sort(key=lambda x: x['excess_db'], reverse=True)
        resonant_peaks = resonant_peaks[:6]

        # Harmonic ratio
        h, p_comp = librosa.effects.hpss(audio)
        h_rms = float(np.sqrt(np.mean(h**2)))
        p_rms = float(np.sqrt(np.mean(p_comp**2)))
        harmonic_ratio = round(h_rms / (h_rms + p_rms + 1e-10), 2)

        # Spectral centroid
        centroid = round(float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))), 0)

        # Pitch analysis (vocals only)
        pitch = {}
        try:
            f0, vf, _ = librosa.pyin(audio, fmin=librosa.note_to_hz('C2'),
                                     fmax=librosa.note_to_hz('C7'), sr=sr, frame_length=2048)
            if vf is not None:
                vf0 = f0[vf & (f0 > 0)]
                if len(vf0) > 10:
                    avg = float(np.nanmedian(vf0))
                    std = float(np.nanstd(vf0))
                    pitch = {
                        'avg_hz':    round(avg, 1),
                        'avg_note':  librosa.hz_to_note(avg),
                        'stability': round(1.0 - min(std/(avg+1e-10), 1.0), 2),
                        'voiced_pct': round(float(np.mean(vf))*100, 0),
                    }
        except Exception:
            pass

        # Plain-language tonal assessment for Nova
        tonal_notes = []
        sub_e, low_e = band_energy.get('sub', -80), band_energy.get('low', -80)
        mid_e, air_e = band_energy.get('mid', -80), band_energy.get('air', -80)
        if sub_e > low_e + 4:   tonal_notes.append("heavy sub-bass — may need tightening below 80Hz")
        if low_e > mid_e + 6:   tonal_notes.append("muddy low-mids — likely needs cut around 200-300Hz")
        if mid_e < air_e - 10:  tonal_notes.append("recessed mids — push 1-3kHz for presence")
        if air_e < -52:         tonal_notes.append("dull top end — boost air shelf at 10kHz+")
        if lufs > -10:          tonal_notes.append("very loud level — headroom may be limited")
        if dynamic_range_db < 4: tonal_notes.append("heavily compressed signal — limited dynamic range")

        return _to_python({
            'lufs': lufs,
            'dynamic_range_db': dynamic_range_db,
            'duration_seconds': round(len(audio)/sr, 1),
            'spectral_centroid_hz': centroid,
            'harmonic_ratio': harmonic_ratio,
            'band_energy_db': band_energy,
            'resonant_peaks': resonant_peaks,
            'pitch': pitch,
            'tonal_notes': tonal_notes,
        })
    except Exception as e:
        return {'error': str(e)}


def detect_frequency_collisions(stems_data):
    """
    Cross-stem masking/collision detection.
    stems_data: list of {'type': str, 'spectral_report': dict}
    Returns list of collision objects for Nova's context and the UI collision map.
    """
    collisions = []
    if not stems_data or len(stems_data) < 2:
        return collisions

    # Thresholds calibrated for PROCESSED, normalized stems — not raw uploads.
    # Professional music intentionally has energy coexisting in all frequency bands.
    # We only flag collisions where BOTH groups are extremely loud (> -15 dB) in
    # the same band — a level that indicates truly problematic masking, not normal overlap.
    CHECKS = [
        {
            # Only check the sub band (20-80Hz) — drums and bass legitimately share the
            # 80-250Hz low band by design. Flag only extreme sub clash (both > 0dB STFT mag).
            'group_a': ['kick', 'drum_full'],
            'group_b': ['bass', 'instrument'],
            'band': 'sub',
            'freq_range': '40-200Hz',
            'check_bands': ['sub'],
            'threshold_db': 0,
            'fix': 'notch bass at kick fundamental (~60-80Hz); consider sidechain compression',
        },
        {
            # Flag only when instruments are extremely loud (avg > -12dB) in the vocal
            # presence range — our separation EQ cuts keys/synths well below this.
            'group_a': ['lead_vocal', 'harmony_vocal', 'vocal_auto'],
            'group_b': ['guitar', 'keys', 'synth', 'instrument'],
            'band': 'upper_mid',
            'freq_range': '2-5kHz',
            'check_bands': ['upper_mid'],
            'threshold_db': -12,
            'fix': 'cut guitar/keys 2-4kHz by 3-4dB to carve a vocal window',
        },
        {
            # Vocals average ~6dB in low_mid after processing; threshold=7 only fires
            # if vocals are abnormally loud here (which processing prevents).
            'group_a': ['snare', 'drum_full'],
            'group_b': ['lead_vocal', 'harmony_vocal'],
            'band': 'low_mid',
            'freq_range': '200-600Hz',
            'check_bands': ['low_mid'],
            'threshold_db': 7,
            'fix': 'cut snare body at 300Hz or use dynamic EQ on vocal low-mids',
        },
        {
            # Keys/synths average ~1.1dB in low band after HPF at 130-150Hz;
            # threshold=2 clears this while still catching unprocessed material.
            'group_a': ['bass'],
            'group_b': ['guitar', 'keys', 'synth'],
            'band': 'low',
            'freq_range': '100-300Hz',
            'check_bands': ['low', 'low_mid'],
            'threshold_db': 2,
            'fix': 'highpass guitar/keys above 120-150Hz to clean up bass range',
        },
    ]

    for check in CHECKS:
        sa = [s for s in stems_data if s['type'] in check['group_a'] and 'spectral_report' in s]
        sb = [s for s in stems_data if s['type'] in check['group_b'] and 'spectral_report' in s]
        if not sa or not sb: continue

        for band in check['check_bands']:
            ea = float(np.mean([s['spectral_report']['band_energy_db'].get(band, -80) for s in sa]))
            eb = float(np.mean([s['spectral_report']['band_energy_db'].get(band, -80) for s in sb]))
            thr = check['threshold_db']
            if ea > thr and eb > thr:
                severity = 'high' if (ea > thr+8 and eb > thr+8) else 'medium'
                collisions.append({
                    'group_a':    [s['type'] for s in sa],
                    'group_b':    [s['type'] for s in sb],
                    'band':       check['band'],
                    'freq_range': check['freq_range'],
                    'severity':   severity,
                    'energy_a_db': round(ea, 1),
                    'energy_b_db': round(eb, 1),
                    'recommendation': check['fix'],
                })
                break

    return collisions


# ─────────────────────────────────────────────────────────────────────────────
# v9: VERSION MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class VersionManager:
    """A/B versioning — saves snapshots of processed stems after each processing run."""

    def __init__(self, outputs_dir):
        self.outputs_dir = outputs_dir

    def save_version(self, session_id, stem_files, master_file=None, label=None):
        ts  = datetime.now().strftime('%Y%m%d_%H%M%S')
        vid = f"v_{ts}"
        if label:
            vid += '_' + label.replace(' ', '_')[:20]
        vdir = os.path.join(self.outputs_dir, session_id, 'versions', vid)
        os.makedirs(vdir, exist_ok=True)
        saved = []
        for i, sp in enumerate(stem_files):
            if sp and os.path.exists(sp):
                dst = os.path.join(vdir, f'stem_{i}.wav')
                shutil.copy2(sp, dst)
                saved.append(dst)
        if master_file and os.path.exists(master_file):
            shutil.copy2(master_file, os.path.join(vdir, 'master.wav'))
        meta = {
            'version_id':  vid,
            'timestamp':   ts,
            'label':       label or f"Version {ts}",
            'stem_count':  len(saved),
            'has_master':  bool(master_file and os.path.exists(master_file)),
            'created_at':  datetime.now().isoformat(),
        }
        with open(os.path.join(vdir, 'metadata.json'), 'w') as f:
            json.dump(meta, f, indent=2)
        return meta

    def list_versions(self, session_id):
        vdir = os.path.join(self.outputs_dir, session_id, 'versions')
        if not os.path.exists(vdir): return []
        versions = []
        for vid in sorted(os.listdir(vdir), reverse=True):
            mp = os.path.join(vdir, vid, 'metadata.json')
            if os.path.exists(mp):
                with open(mp) as f:
                    versions.append(json.load(f))
        return versions

    def restore_version(self, session_id, version_id, stem_paths, master_path=None):
        vdir = os.path.join(self.outputs_dir, session_id, 'versions', version_id)
        if not os.path.exists(vdir): return False
        for i, dst in enumerate(stem_paths):
            src = os.path.join(vdir, f'stem_{i}.wav')
            if os.path.exists(src) and dst:
                shutil.copy2(src, dst)
        if master_path:
            src_m = os.path.join(vdir, 'master.wav')
            if os.path.exists(src_m):
                shutil.copy2(src_m, master_path)
        return True

    def get_version_master_path(self, session_id, version_id):
        return os.path.join(self.outputs_dir, session_id, 'versions', version_id, 'master.wav')


# ─────────────────────────────────────────────────────────────────────────────
# v9: DEMUCS STEM SEPARATION
# ─────────────────────────────────────────────────────────────────────────────

def separate_stems_demucs(audio_path, output_dir, model='htdemucs', four_stem=True):
    """
    Separate a stereo mix into stems using Demucs v4.
    Requires: pip install demucs
    Returns dict of {stem_name: file_path}.
    """
    if not DEMUCS_AVAILABLE:
        raise ImportError("Demucs not installed. Run: pip install demucs --break-system-packages")

    import subprocess
    os.makedirs(output_dir, exist_ok=True)

    import sys
    python_exe = sys.executable  # use the same Python that's running this process
    if four_stem:
        cmd = [python_exe, '-m', 'demucs', '-n', model, '-o', output_dir, audio_path]
    else:
        cmd = [python_exe, '-m', 'demucs', '--two-stems', 'vocals', '-n', model, '-o', output_dir, audio_path]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"Demucs separation failed: {result.stderr[-500:]}")

    basename    = os.path.splitext(os.path.basename(audio_path))[0]
    sep_dir     = os.path.join(output_dir, model, basename)
    if not os.path.exists(sep_dir):
        raise RuntimeError(f"Demucs output not found: {sep_dir}")

    stem_files = {}
    for fn in os.listdir(sep_dir):
        if fn.endswith(('.wav', '.mp3')):
            stem_files[os.path.splitext(fn)[0]] = os.path.join(sep_dir, fn)
    return stem_files


def check_demucs_available():
    return DEMUCS_AVAILABLE
