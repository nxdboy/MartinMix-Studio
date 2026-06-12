"""
Voice Clone Training — MartinMix
Train a personal RVC voice model on your singing samples using Replicate.

Workflow:
  1. collect_samples() — gather all lead vocal stems from MartinMix sessions
  2. prepare_dataset() — bundle into a zip file Replicate's training expects
  3. train_voice_model() — submit training job to Replicate
  4. get_training_status() — poll for completion
  5. save_trained_model() — persist the resulting model URL for use in RVC

Output: an RVC v2 model trained on YOUR voice that can be applied to any
        AI-generated song to make it sound like you.

Cost: ~$0.32 per training run (Replicate L40S GPU, ~6 min)
"""

import os
import json
import time
import shutil
import zipfile
import tempfile
import requests
from typing import Dict, List, Optional

# Replicate training model ID (latest stable as of research)
REPLICATE_TRAIN_MODEL = 'replicate/train-rvc-model:cf360587a27f67500c30fc31de1e0f0f9aa26dcd7b866e6ac937a07bd104bad9'

# Where we store training metadata + final model URL
_STATE_FILE = 'voice_clone_state.json'


def _state_path(base_dir: str) -> str:
    voice_models_dir = os.path.join(base_dir, 'voice_models')
    os.makedirs(voice_models_dir, exist_ok=True)
    return os.path.join(voice_models_dir, _STATE_FILE)


def load_state(base_dir: str) -> Dict:
    """Load the persistent training state."""
    p = _state_path(base_dir)
    if not os.path.isfile(p):
        return {'status': 'untrained', 'trained_model_url': None, 'history': []}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {'status': 'untrained', 'trained_model_url': None, 'history': []}


def save_state(base_dir: str, state: Dict):
    p = _state_path(base_dir)
    try:
        with open(p, 'w') as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f'[voice_clone] save_state error: {e}')


def collect_samples(base_dir: str, min_duration_sec: float = 300) -> Dict:
    """
    Gather lead vocal stems from MartinMix's projects/uploads/outputs folders.
    Returns dict with list of paths and total duration.

    min_duration_sec: minimum total vocal duration to consider "ready to train"
                      (Replicate's RVC works well with 5-10 min of clean vocal)
    """
    import soundfile as sf
    candidates = []
    seen_paths = set()

    # Use the existing voice_trainer collection (already gathers lead vocals)
    try:
        import voice_trainer
        outputs_dir = os.path.join(base_dir, 'outputs')
        projects_dir = os.path.join(base_dir, 'projects')
        stems = voice_trainer.collect_vocal_stems(projects_dir, outputs_dir)
        for s in stems:
            path = s.get('path') if isinstance(s, dict) else s
            if path and path not in seen_paths and os.path.isfile(path):
                candidates.append(path)
                seen_paths.add(path)
    except Exception as e:
        print(f'[voice_clone] voice_trainer.collect_vocal_stems failed: {e}')

    # Also scan uploads/ for files with "Lead" or "lead" or "Vocal" in name
    uploads = os.path.join(base_dir, 'uploads')
    if os.path.isdir(uploads):
        for root, _, files in os.walk(uploads):
            for f in files:
                if f.lower().endswith(('.wav', '.flac', '.mp3', '.aif', '.aiff')):
                    low = f.lower()
                    if ('lead' in low or 'vocal' in low) and 'background' not in low and 'harmony' not in low and '_processed' not in low and '_mastered' not in low:
                        full = os.path.join(root, f)
                        if full not in seen_paths:
                            candidates.append(full)
                            seen_paths.add(full)

    # Compute total duration
    total_sec = 0.0
    sample_info = []
    for path in candidates:
        try:
            info = sf.info(path)
            dur = info.frames / info.samplerate
            sample_info.append({
                'path': path,
                'filename': os.path.basename(path),
                'duration_sec': round(dur, 1),
                'samplerate': info.samplerate,
                'channels': info.channels,
            })
            total_sec += dur
        except Exception:
            continue

    return {
        'samples': sample_info,
        'total_duration_sec': round(total_sec, 1),
        'total_duration_min': round(total_sec / 60, 1),
        'sample_count': len(sample_info),
        'min_duration_sec': min_duration_sec,
        'ready_to_train': total_sec >= min_duration_sec,
    }


def prepare_dataset_zip(
    base_dir: str,
    sample_paths: List[str],
    output_zip: str,
    max_total_minutes: float = 10.0,
    max_zip_mb: int = 200,
) -> Dict:
    """
    Build a zip file Replicate's training expects.
    Smart-samples across all available vocals to maximize variety within size limit.

    Strategy:
      - Cap total dataset at 10 min (RVC sweet spot, smaller = faster training)
      - Take excerpts from multiple files (variety > one long file)
      - Use int16 PCM (50% smaller than float32)
      - 48kHz mono (RVC v2 standard)
    """
    import soundfile as sf
    import numpy as np
    import librosa

    if not sample_paths:
        return {'error': 'No sample paths provided'}

    tmpdir = tempfile.mkdtemp(prefix='rvc_dataset_')
    target_sr = 48000
    target_total_sec = max_total_minutes * 60
    max_excerpt_sec = 30.0  # max per source file
    bundled = []
    accumulated_sec = 0.0

    try:
        # Per-file budget: spread across all sources for variety
        per_file_budget = min(max_excerpt_sec, target_total_sec / max(len(sample_paths), 1))
        # If we have many files, ensure we still get reasonable excerpts (min 8s)
        per_file_budget = max(8.0, per_file_budget)

        for i, path in enumerate(sample_paths):
            if accumulated_sec >= target_total_sec:
                break
            try:
                audio, sr = sf.read(path)
                # Mono
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                # Resample
                if sr != target_sr:
                    audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=target_sr)
                # Trim to budget
                remaining = target_total_sec - accumulated_sec
                this_budget_sec = min(per_file_budget, remaining)
                max_samples = int(this_budget_sec * target_sr)

                # If file is longer than budget, take middle portion (usually best quality)
                if len(audio) > max_samples:
                    start = (len(audio) - max_samples) // 2
                    audio = audio[start:start + max_samples]

                if len(audio) < target_sr * 2:  # skip clips shorter than 2s
                    continue

                # Normalize amplitude
                peak = float(np.max(np.abs(audio)))
                if peak > 0:
                    audio = audio * (0.95 / peak)
                # int16 PCM (half the size of float32)
                audio_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
                out_name = f"sample_{i:03d}.wav"
                out_path = os.path.join(tmpdir, out_name)
                sf.write(out_path, audio_int16, target_sr, subtype='PCM_16')
                bundled.append(out_name)
                accumulated_sec += len(audio) / target_sr
            except Exception as e:
                print(f'[voice_clone] skipped {path}: {e}')
                continue

        if not bundled:
            return {'error': 'No samples could be processed'}

        # Zip everything
        with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
            for name in bundled:
                zf.write(os.path.join(tmpdir, name), name)

        zip_size_mb = round(os.path.getsize(output_zip) / 1024 / 1024, 1)
        if zip_size_mb > max_zip_mb:
            os.remove(output_zip)
            return {'error': f'Zip too large ({zip_size_mb} MB > {max_zip_mb} MB limit). Try reducing dataset.'}

        return {
            'ok': True,
            'zip_path': output_zip,
            'samples_in_zip': len(bundled),
            'zip_size_mb': zip_size_mb,
            'total_duration_min': round(accumulated_sec / 60, 1),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def upload_zip_to_replicate(zip_path: str, token: str) -> Optional[str]:
    """Upload the dataset zip to Replicate, returning a public URL."""
    try:
        import replicate
        client = replicate.Client(api_token=token)
        with open(zip_path, 'rb') as f:
            file = client.files.create(file=f)
        return file.urls['get']
    except Exception as e:
        print(f'[voice_clone] upload failed: {e}')
        return None


def start_training(
    base_dir: str,
    token: str,
    sample_paths: List[str],
    epochs: int = 50,
    batch_size: int = 7,
    voice_name: str = 'martin_voice',
) -> Dict:
    """
    Train a voice clone model on the user's samples.
    Returns dict with prediction_id (use get_training_status to poll).
    """
    if not token:
        return {'error': 'Replicate API token required'}
    if not sample_paths:
        return {'error': 'No sample paths provided'}

    # Step 1: prepare zip
    zip_path = os.path.join(tempfile.gettempdir(), f'{voice_name}_dataset.zip')
    prep = prepare_dataset_zip(base_dir, sample_paths, zip_path)
    if 'error' in prep:
        return prep

    # Step 2: upload zip
    zip_url = upload_zip_to_replicate(zip_path, token)
    if not zip_url:
        return {'error': 'Failed to upload dataset zip to Replicate'}

    # Step 3: submit training job
    try:
        import replicate
        client = replicate.Client(api_token=token)
        # Use predictions.create so we can poll asynchronously
        prediction = client.predictions.create(
            version=REPLICATE_TRAIN_MODEL.split(':')[1],
            input={
                'dataset_zip': zip_url,
                'sample_rate': '48k',
                'version': 'v2',
                'f0method': 'rmvpe_gpu',
                'epoch': epochs,
                'batch_size': batch_size,
            },
        )

        # Persist state
        state = load_state(base_dir)
        state['status'] = 'training'
        state['prediction_id'] = prediction.id
        state['voice_name'] = voice_name
        state['started_at'] = time.time()
        state['epochs'] = epochs
        state['sample_count'] = prep['samples_in_zip']
        save_state(base_dir, state)

        return {
            'ok': True,
            'prediction_id': prediction.id,
            'voice_name': voice_name,
            'samples_in_zip': prep['samples_in_zip'],
            'zip_size_mb': prep['zip_size_mb'],
            'estimated_cost_usd': 0.32,
            'estimated_time_minutes': max(4, epochs / 10),  # ~10 epochs/min
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {'error': str(e)}


def get_training_status(base_dir: str, token: str) -> Dict:
    """Poll Replicate for current training status."""
    state = load_state(base_dir)
    prediction_id = state.get('prediction_id')
    if not prediction_id:
        return {'status': state.get('status', 'untrained'), 'message': 'No active training'}

    if not token:
        return {'error': 'Replicate API token required'}

    try:
        import replicate
        client = replicate.Client(api_token=token)
        pred = client.predictions.get(prediction_id)
        status = pred.status  # 'starting', 'processing', 'succeeded', 'failed', 'canceled'

        result = {
            'status': status,
            'prediction_id': prediction_id,
            'voice_name': state.get('voice_name'),
            'started_at': state.get('started_at'),
        }

        if status == 'succeeded':
            output = pred.output
            # Output is usually a URL or dict with a URL
            model_url = None
            if isinstance(output, str):
                model_url = output
            elif isinstance(output, dict):
                model_url = output.get('weights') or output.get('model') or output.get('url')
            elif isinstance(output, list) and output:
                first = output[0]
                model_url = str(first.url) if hasattr(first, 'url') else str(first)
            if hasattr(output, 'url'):
                model_url = str(output.url)

            state['status'] = 'trained'
            state['trained_model_url'] = model_url
            state['completed_at'] = time.time()
            state.setdefault('history', []).append({
                'prediction_id': prediction_id,
                'voice_name': state.get('voice_name'),
                'model_url': model_url,
                'trained_at': time.time(),
            })
            save_state(base_dir, state)
            result['trained_model_url'] = model_url
        elif status in ('failed', 'canceled'):
            state['status'] = 'failed'
            state['error'] = str(pred.error or 'Unknown')
            save_state(base_dir, state)
            result['error'] = state['error']

        return result
    except Exception as e:
        return {'error': str(e)}


def get_my_voice_model_url(base_dir: str) -> Optional[str]:
    """Get the URL of the most recently trained voice model."""
    state = load_state(base_dir)
    return state.get('trained_model_url')
