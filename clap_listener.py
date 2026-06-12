"""
MartinMix Studio — CLAP Perceptual Listener
============================================
Uses Microsoft/LAION CLAP (Contrastive Language-Audio Pretraining) to give
Nova actual perceptual intelligence about your music — not just numbers.

Instead of "vocal LUFS: -22, centroid: 2400Hz" Nova now gets:
  • professional_score: 0.41  (how close to a pro mix — 0=amateur, 1=pro)
  • reference_similarity: 0.58 (how close to YOUR reference track)
  • perceptual_diagnosis: ["lacks air/brightness", "sounds mono/narrow"]
  • per-prompt scores so Nova can tune specific parameters accordingly

Model: laion/larger_clap_music_and_speech (music-specific, ~600MB, cached after first run)
Device: MPS on Apple Silicon, CPU fallback
"""

import os
import numpy as np

# ── Lazy globals ────────────────────────────────────────────────────────────
_model     = None
_processor = None
_device    = None

CLAP_MODEL_ID = "laion/larger_clap_music_and_speech"

# ── Quality prompts per stem type ────────────────────────────────────────────
STEM_PROMPTS = {
    'lead_vocal': {
        'positive': [
            "professional studio vocal recording with clear presence and air",
            "bright airy polished lead vocal mix",
            "wide stereo vocal with depth and clarity",
            "clean crisp intimate vocal performance",
            "radio-ready vocal with warmth and presence",
        ],
        'negative': [
            "muddy muffled dull amateur vocal recording",
            "narrow mono flat thin vocal",
            "distant quiet home recording poor quality",
            "harsh sibilant pitchy vocal",
        ],
    },
    'vocal_auto': {
        'positive': [
            "professional studio vocal recording with clear presence and air",
            "bright airy polished lead vocal mix",
            "wide stereo vocal with depth and clarity",
        ],
        'negative': [
            "muddy muffled dull amateur vocal recording",
            "narrow mono flat thin vocal",
        ],
    },
    'backing_track': {
        'positive': [
            "professionally mastered instrumental backing track",
            "clean polished karaoke instrumental",
            "wide dynamic professional music production",
        ],
        'negative': [
            "distorted clipped over-processed instrumental",
            "muddy low quality backing track",
        ],
    },
    'instrument': {
        'positive': [
            "professionally mixed instrument in a song",
            "clean balanced instrument recording",
        ],
        'negative': [
            "amateur recording poor mix balance",
        ],
    },
    '_mix': {
        'positive': [
            "professional mastered song polished production",
            "radio-ready music wide stereo dynamic",
            "clean balanced professional music mix",
            "polished pop song with bright clear vocals",
        ],
        'negative': [
            "amateur poorly mixed song lo-fi home recording",
            "muddy unbalanced music production",
            "flat quiet narrow amateur music",
        ],
    },
}

# Default fallback prompts for any stem type not in STEM_PROMPTS
DEFAULT_PROMPTS = STEM_PROMPTS['instrument']


def _load_model():
    """Lazy-load CLAP model on first call. Cached in ~/.cache/huggingface."""
    global _model, _processor, _device
    if _model is not None:
        return
    try:
        import torch
        from transformers import ClapModel, ClapProcessor

        print("[CLAP] Loading perceptual listener model (first run: ~600MB download)...")
        _processor = ClapProcessor.from_pretrained(CLAP_MODEL_ID)
        _model     = ClapModel.from_pretrained(CLAP_MODEL_ID)

        # Use MPS on Apple Silicon, otherwise CPU
        if torch.backends.mps.is_available():
            _device = torch.device("mps")
            print("[CLAP] Using Apple Silicon MPS acceleration")
        else:
            _device = torch.device("cpu")
            print("[CLAP] Using CPU")

        _model = _model.to(_device)
        _model.eval()
        print("[CLAP] Model ready.")
    except Exception as e:
        print(f"[CLAP] Failed to load model: {e}")
        _model = None


def _load_audio_for_clap(audio_path, duration_s=30):
    """Load audio at CLAP's native 48kHz, mono, truncated to duration_s seconds."""
    try:
        import librosa
        audio, _ = librosa.load(audio_path, sr=48000, mono=True, duration=duration_s)
        return audio.astype(np.float32)
    except Exception as e:
        print(f"[CLAP] Audio load error {audio_path}: {e}")
        return None


def _get_audio_embedding(audio_np):
    """Convert raw audio array → CLAP audio embedding tensor."""
    import torch
    inputs = _processor(
        audio=audio_np,
        return_tensors="pt",
        sampling_rate=48000,
    )
    inputs = {k: v.to(_device) for k, v in inputs.items()}
    with torch.no_grad():
        out = _model.get_audio_features(**inputs)
    # transformers 5.9 returns BaseModelOutputWithPooling, not a raw tensor
    emb = out.pooler_output if hasattr(out, 'pooler_output') else out
    return emb  # shape [1, 512]


def _get_text_embedding(text):
    """Convert text string → CLAP text embedding tensor."""
    import torch
    inputs = _processor(
        text=text,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(_device) for k, v in inputs.items()}
    with torch.no_grad():
        out = _model.get_text_features(**inputs)
    # transformers 5.9 returns BaseModelOutputWithPooling, not a raw tensor
    emb = out.pooler_output if hasattr(out, 'pooler_output') else out
    return emb  # shape [1, 512]


def _cosine_sim(a, b):
    """Cosine similarity between two embedding tensors, returns float 0-1."""
    import torch
    sim = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return float(sim.cpu().item())


def score_stem(audio_path, stem_type='instrument'):
    """
    Score a single stem against quality prompts for its type.

    Returns dict:
        professional_score  float 0-1  — weighted avg of positive minus negative sims
        positive_scores     dict       — individual positive prompt scores
        negative_scores     dict       — individual negative prompt scores
        diagnosis           list[str]  — human-readable findings Nova can act on
    """
    _load_model()
    if _model is None:
        return _clap_unavailable()

    audio = _load_audio_for_clap(audio_path)
    if audio is None:
        return _clap_unavailable()

    try:
        prompts = STEM_PROMPTS.get(stem_type, DEFAULT_PROMPTS)
        audio_emb = _get_audio_embedding(audio)

        pos_scores = {}
        for p in prompts['positive']:
            pos_scores[p] = round(_cosine_sim(audio_emb, _get_text_embedding(p)), 3)

        neg_scores = {}
        for p in prompts['negative']:
            neg_scores[p] = round(_cosine_sim(audio_emb, _get_text_embedding(p)), 3)

        avg_pos = float(np.mean(list(pos_scores.values()))) if pos_scores else 0.5
        avg_neg = float(np.mean(list(neg_scores.values()))) if neg_scores else 0.5

        # Professional score: positive similarity minus negative similarity, scaled 0-1
        raw = (avg_pos - avg_neg + 1.0) / 2.0
        professional_score = round(float(np.clip(raw, 0.0, 1.0)), 3)

        diagnosis = _diagnose_stem(stem_type, pos_scores, neg_scores, professional_score)

        return {
            'professional_score': professional_score,
            'avg_positive_sim':   round(avg_pos, 3),
            'avg_negative_sim':   round(avg_neg, 3),
            'positive_scores':    pos_scores,
            'negative_scores':    neg_scores,
            'diagnosis':          diagnosis,
            'clap_available':     True,
        }
    except Exception as e:
        print(f"[CLAP] score_stem error: {e}")
        return _clap_unavailable()


def compare_to_reference(audio_path, reference_path):
    """
    Compute perceptual similarity between a stem/mix and a reference track.
    Returns float 0-1: 1.0 = identical sound, 0.0 = completely different.
    Also scores reference quality so Nova knows how high the bar is.
    """
    _load_model()
    if _model is None:
        return {'similarity': None, 'clap_available': False}

    audio = _load_audio_for_clap(audio_path)
    ref   = _load_audio_for_clap(reference_path)
    if audio is None or ref is None:
        return {'similarity': None, 'clap_available': False}

    try:
        audio_emb = _get_audio_embedding(audio)
        ref_emb   = _get_audio_embedding(ref)
        similarity = round(_cosine_sim(audio_emb, ref_emb), 3)

        # Score the reference itself so Nova knows what "great" looks like for THIS song
        mix_prompts = STEM_PROMPTS['_mix']
        ref_pos, ref_neg = [], []
        for p in mix_prompts['positive']:
            ref_pos.append(_cosine_sim(ref_emb, _get_text_embedding(p)))
        for p in mix_prompts['negative']:
            ref_neg.append(_cosine_sim(ref_emb, _get_text_embedding(p)))

        ref_quality = round(
            float(np.clip((np.mean(ref_pos) - np.mean(ref_neg) + 1.0) / 2.0, 0, 1)), 3
        )

        gap_description = _describe_gap(similarity)

        return {
            'similarity':        similarity,
            'reference_quality': ref_quality,
            'gap_description':   gap_description,
            'clap_available':    True,
        }
    except Exception as e:
        print(f"[CLAP] compare_to_reference error: {e}")
        return {'similarity': None, 'clap_available': False}


def full_perceptual_report(stems_info, reference_path=None):
    """
    Run CLAP on all stems + the mix, return a complete perceptual report
    for Nova to use when generating mixing parameters.

    stems_info: list of dicts with keys: path, stem_type, name
    reference_path: optional path to reference WAV

    Returns:
        per_stem: {stem_name: score_result}
        mix_quality: overall mix score (if mix preview exists)
        reference_comparison: compare_to_reference result (if reference provided)
        nova_guidance: list of actionable strings Nova should follow
    """
    _load_model()
    if _model is None:
        return {
            'clap_available': False,
            'nova_guidance': ['CLAP unavailable — use spectral data only'],
        }

    results = {}
    for s in stems_info:
        path      = s.get('path', '')
        stype     = s.get('stem_type', 'instrument')
        name      = s.get('name', os.path.basename(path))
        if not os.path.exists(path):
            continue
        print(f"[CLAP] Analysing {name} ({stype})...")
        results[name] = score_stem(path, stype)

    ref_result = None
    if reference_path and os.path.exists(reference_path):
        # Compare the first vocal stem to the reference (proxy for overall vocal quality)
        vocal_paths = [s['path'] for s in stems_info
                       if s.get('stem_type') in ('lead_vocal', 'vocal_auto')
                       and os.path.exists(s.get('path', ''))]
        target_path = vocal_paths[0] if vocal_paths else (
            stems_info[0]['path'] if stems_info else None
        )
        if target_path:
            print("[CLAP] Comparing to reference...")
            ref_result = compare_to_reference(target_path, reference_path)

    nova_guidance = _build_nova_guidance(results, ref_result)

    return {
        'clap_available':      True,
        'per_stem':            results,
        'reference_comparison': ref_result,
        'nova_guidance':       nova_guidance,
    }


# ── Internal helpers ─────────────────────────────────────────────────────────

def _diagnose_stem(stem_type, pos_scores, neg_scores, professional_score):
    """Turn CLAP scores into human-readable findings Nova can act on."""
    findings = []

    if professional_score < 0.45:
        findings.append("QUALITY: Significantly below professional standard — aggressive processing needed")
    elif professional_score < 0.60:
        findings.append("QUALITY: Moderately below professional standard — moderate processing needed")
    else:
        findings.append("QUALITY: Meets professional standard — light touch processing")

    if stem_type in ('lead_vocal', 'vocal_auto'):
        # Check specific vocal dimensions
        air_score = max(
            (v for k, v in pos_scores.items() if 'bright' in k or 'air' in k), default=0
        )
        width_score = max(
            (v for k, v in pos_scores.items() if 'wide' in k or 'stereo' in k), default=0
        )
        mono_score = max(
            (v for k, v in neg_scores.items() if 'mono' in k or 'narrow' in k), default=0
        )
        muddy_score = max(
            (v for k, v in neg_scores.items() if 'muddy' in k or 'muffled' in k), default=0
        )

        if air_score < 0.25:
            findings.append("AIR: Lacks brightness/air — lift eq_air_db (10kHz shelf) a few dB. Do NOT use an air exciter on the lead (artifact).")
        if mono_score > 0.25 or width_score < 0.22:
            findings.append("WIDTH: Reads narrow/mono — that is CORRECT for a centred lead. Add width with background/double stems, never by widening the lead itself (that is the 'fan').")
        if muddy_score > 0.28:
            findings.append("CLARITY: Sounds muddy/muffled — increase highpass_hz to 100, cut 300-500Hz")

    return findings


def _describe_gap(similarity):
    """Human description of audio-audio similarity score."""
    if similarity >= 0.85:
        return "Very close to reference — minor polish needed"
    elif similarity >= 0.70:
        return "Reasonably close — noticeable gap, focused adjustments needed"
    elif similarity >= 0.55:
        return "Moderate gap — significant processing adjustments needed"
    elif similarity >= 0.40:
        return "Large gap — aggressive processing and spectral matching needed"
    else:
        return "Very large gap — fundamental sound character difference from reference"


def _build_nova_guidance(per_stem, ref_result):
    """Synthesise all CLAP findings into a prioritised action list for Nova."""
    guidance = []

    for name, result in per_stem.items():
        if not result.get('clap_available'):
            continue
        score = result.get('professional_score', 0.5)
        diagnosis = result.get('diagnosis', [])
        guidance.append(f"STEM [{name}] perceptual score: {score:.2f}/1.00")
        for d in diagnosis:
            guidance.append(f"  → {d}")

    if ref_result and ref_result.get('clap_available'):
        sim  = ref_result.get('similarity', 0)
        rq   = ref_result.get('reference_quality', 0)
        desc = ref_result.get('gap_description', '')
        guidance.append(f"REFERENCE: quality={rq:.2f}, your-mix-similarity={sim:.2f} — {desc}")
        if sim < 0.60:
            guidance.append(
                "  → PRIORITY: large perceptual gap vs reference — push all parameters "
                "harder, especially stereo width, air, and master LUFS"
            )

    if not guidance:
        guidance.append("CLAP analysis complete — no critical issues detected")

    return guidance


def _clap_unavailable():
    return {
        'professional_score': None,
        'diagnosis':          ['CLAP model unavailable'],
        'clap_available':     False,
    }
