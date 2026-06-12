"""
Local RVC Bridge — MartinMix
Calls into the isolated .venv-rvc (Python 3.10) environment to run RVC
inference/training entirely on your Mac. Zero cloud cost per song.

How it works:
  - MartinMix runs on Python 3.11 (Flask)
  - RVC requires Python 3.10 due to fairseq dataclass issues
  - We keep them isolated and bridge via subprocess + JSON stdin/stdout
  - All paths are absolute; no temp file ambiguity

Public functions mirror rvc_integration.py so the UI doesn't change:
  - is_local_available()
  - list_local_voices()
  - convert_local()
  - download_voice_model_url(url, local_path)
"""

import os
import json
import subprocess
import tempfile
import urllib.request
from typing import Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(BASE_DIR, '.venv-rvc', 'bin', 'python')
INFER_SCRIPT = os.path.join(BASE_DIR, '_rvc_subprocess', 'infer.py')
LOCAL_MODELS_DIR = os.path.join(BASE_DIR, 'voice_models', 'rvc_local')

os.makedirs(LOCAL_MODELS_DIR, exist_ok=True)


def is_local_available() -> bool:
    """Check if the local RVC environment is set up correctly."""
    return os.path.isfile(VENV_PYTHON) and os.path.isfile(INFER_SCRIPT)


def list_local_voices() -> List[Dict]:
    """List voice models stored in voice_models/rvc_local/."""
    voices = []
    if not os.path.isdir(LOCAL_MODELS_DIR):
        return voices
    for fname in sorted(os.listdir(LOCAL_MODELS_DIR)):
        if fname.endswith('.pth'):
            full = os.path.join(LOCAL_MODELS_DIR, fname)
            base, _ = os.path.splitext(full)
            index_path = base + '.index'
            voices.append({
                'id': os.path.splitext(fname)[0],
                'name': os.path.splitext(fname)[0].replace('_', ' ').title(),
                'path': full,
                'index_path': index_path if os.path.isfile(index_path) else None,
                'size_mb': round(os.path.getsize(full) / 1024 / 1024, 1),
            })
    return voices


def download_voice_model(url: str, voice_id: str) -> Dict:
    """
    Download a .pth voice model from a URL into voice_models/rvc_local/.
    Returns dict with paths.
    """
    if not url:
        return {'error': 'URL required'}
    # Sanitize id
    safe_id = ''.join(c for c in voice_id if c.isalnum() or c in '-_').strip('_')
    if not safe_id:
        return {'error': 'Invalid voice_id'}

    out_path = os.path.join(LOCAL_MODELS_DIR, safe_id + '.pth')
    if os.path.isfile(out_path):
        return {'ok': True, 'path': out_path, 'already_existed': True}

    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            with open(out_path, 'wb') as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
        return {
            'ok': True,
            'path': out_path,
            'size_mb': round(os.path.getsize(out_path) / 1024 / 1024, 1),
        }
    except Exception as e:
        return {'error': str(e)}


def convert_local(
    input_audio: str,
    output_audio: str,
    model_path: str,
    index_path: Optional[str] = None,
    pitch_change: int = 0,
    f0_method: str = 'rmvpe',
    index_rate: float = 0.5,
    filter_radius: int = 3,
    rms_mix_rate: float = 0.25,
    protect: float = 0.33,
    device: str = 'mps',
    timeout: int = 900,
) -> Dict:
    """
    Convert audio using the local RVC subprocess.
    Returns the dict the subprocess produced.
    """
    if not is_local_available():
        return {'error': 'Local RVC env not installed. Run setup first.'}
    if not os.path.isfile(input_audio):
        return {'error': f'Input audio not found: {input_audio}'}
    if not os.path.isfile(model_path):
        return {'error': f'Model file not found: {model_path}'}

    args = {
        'model_path': model_path,
        'input_audio': input_audio,
        'output_audio': output_audio,
        'index_path': index_path or '',
        'pitch_change': pitch_change,
        'f0_method': f0_method,
        'index_rate': index_rate,
        'filter_radius': filter_radius,
        'rms_mix_rate': rms_mix_rate,
        'protect': protect,
        'device': device,
    }

    try:
        proc = subprocess.run(
            [VENV_PYTHON, INFER_SCRIPT],
            input=json.dumps(args).encode('utf-8'),
            capture_output=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.decode('utf-8', errors='replace')[-2000:]
            stdout = proc.stdout.decode('utf-8', errors='replace')[-2000:]
            # Try to parse stdout as JSON (subprocess script outputs JSON even on error)
            try:
                return json.loads(stdout)
            except Exception:
                return {'error': f'Subprocess failed (exit {proc.returncode}): {stderr or stdout}'}

        # Parse stdout JSON
        stdout = proc.stdout.decode('utf-8', errors='replace').strip()
        # Subprocess may emit logs before the JSON; take last line that parses
        for line in reversed(stdout.split('\n')):
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except Exception:
                continue
        return {'error': f'No parseable JSON from subprocess. Output: {stdout[:500]}'}
    except subprocess.TimeoutExpired:
        return {'error': f'Conversion timed out after {timeout}s'}
    except Exception as e:
        return {'error': str(e)}


def convert_and_save_local(
    input_audio: str,
    output_audio: str,
    model_path: str,
    **kwargs,
) -> Dict:
    """One-shot wrapper matching the cloud convert_and_save signature."""
    result = convert_local(input_audio, output_audio, model_path, **kwargs)
    if result.get('ok'):
        result['local_path'] = output_audio
        result['saved'] = True
    return result
