"""
ACE-Step Client — MartinMix Integration
Talks to the ACE-Step 1.5 REST API server (default: localhost:8001).

Capabilities:
  - Text-to-music generation (instrumental backing tracks)
  - Audio continuation (extend an existing clip)
  - Audio repainting (restyle a section of audio)
  - Random sample generation (LLM-generated creative prompts)
  - Lyrics/caption formatting (LLM enhancement)

This is a purely additive module — does NOT modify any existing MartinMix code.
"""

import os
import json
import time
import requests
from typing import Optional, Dict, Any, List

ACESTEP_API_BASE = os.getenv("ACESTEP_API_URL", "http://127.0.0.1:8001")

# ─────────────────────────────────────────────────────────────────────
# Health / status
# ─────────────────────────────────────────────────────────────────────

def is_available() -> bool:
    """Check if the ACE-Step API server is reachable."""
    try:
        r = requests.get(f"{ACESTEP_API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_models() -> List[Dict[str, Any]]:
    """List available ACE-Step models."""
    try:
        r = requests.get(f"{ACESTEP_API_BASE}/v1/models", timeout=5)
        if r.status_code == 200:
            data = r.json()
            return data.get("data", data) if isinstance(data, dict) else data
    except Exception:
        pass
    return []


# ─────────────────────────────────────────────────────────────────────
# Core generation
# ─────────────────────────────────────────────────────────────────────

def generate_music(
    prompt: str,
    lyrics: str = "",
    *,
    duration: float = 60.0,
    bpm: Optional[int] = None,
    key_scale: str = "",
    time_signature: str = "4/4",
    instrumental: bool = True,
    inference_steps: int = 8,
    guidance_scale: float = 7.0,
    seed: int = -1,
    audio_format: str = "wav",
    model: Optional[str] = None,
    thinking: bool = False,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """
    Submit a text-to-music generation job.

    Returns dict with 'task_id' on success, or 'error' on failure.
    """
    payload = {
        "prompt": prompt,
        "lyrics": lyrics if not instrumental else "",
        "audio_duration": duration,
        "time_signature": time_signature,
        "inference_steps": inference_steps,
        "guidance_scale": guidance_scale,
        "use_random_seed": seed == -1,
        "seed": seed,
        "audio_format": audio_format,
        "task_type": "text2music",
        "thinking": thinking,
        "batch_size": batch_size,
    }
    if bpm is not None:
        payload["bpm"] = bpm
    if key_scale:
        payload["key_scale"] = key_scale
    if model:
        payload["model"] = model

    try:
        r = requests.post(
            f"{ACESTEP_API_BASE}/release_task",
            json=payload,
            timeout=30,
        )
        result = r.json()
        # ACE-Step wraps in {"data": ..., "code": ...}
        if isinstance(result, dict) and "data" in result:
            task_data = result["data"]
            if isinstance(task_data, dict) and "task_id" in task_data:
                return {"task_id": task_data["task_id"], "status": "queued"}
        return {"error": "Unexpected response", "raw": result}
    except requests.ConnectionError:
        return {"error": "ACE-Step server not reachable. Start it with: ./ace-step/start_api_server_macos.sh"}
    except Exception as e:
        return {"error": str(e)}


def generate_random_sample(
    query: str = "",
    duration: float = 60.0,
    audio_format: str = "wav",
) -> Dict[str, Any]:
    """
    Generate a random music sample using LLM-generated parameters.
    Useful for creative exploration / inspiration.
    """
    payload = {
        "prompt": "",
        "sample_mode": True,
        "sample_query": query,
        "audio_duration": duration,
        "audio_format": audio_format,
        "use_random_seed": True,
        "task_type": "text2music",
    }
    try:
        r = requests.post(
            f"{ACESTEP_API_BASE}/release_task",
            json=payload,
            timeout=30,
        )
        result = r.json()
        if isinstance(result, dict) and "data" in result:
            task_data = result["data"]
            if isinstance(task_data, dict) and "task_id" in task_data:
                return {"task_id": task_data["task_id"], "status": "queued"}
        return {"error": "Unexpected response", "raw": result}
    except requests.ConnectionError:
        return {"error": "ACE-Step server not reachable."}
    except Exception as e:
        return {"error": str(e)}


def repaint_audio(
    src_audio_path: str,
    prompt: str,
    lyrics: str = "",
    *,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    repaint_mode: str = "balanced",
    repaint_strength: float = 0.5,
    inference_steps: int = 8,
    guidance_scale: float = 7.0,
    audio_format: str = "wav",
) -> Dict[str, Any]:
    """
    Repaint / restyle a section of existing audio.
    """
    payload = {
        "prompt": prompt,
        "lyrics": lyrics,
        "src_audio_path": src_audio_path,
        "repainting_start": start_sec,
        "task_type": "text2music",
        "repaint_mode": repaint_mode,
        "repaint_strength": repaint_strength,
        "inference_steps": inference_steps,
        "guidance_scale": guidance_scale,
        "audio_format": audio_format,
        "use_random_seed": True,
    }
    if end_sec is not None:
        payload["repainting_end"] = end_sec

    try:
        r = requests.post(
            f"{ACESTEP_API_BASE}/release_task",
            json=payload,
            timeout=30,
        )
        result = r.json()
        if isinstance(result, dict) and "data" in result:
            task_data = result["data"]
            if isinstance(task_data, dict) and "task_id" in task_data:
                return {"task_id": task_data["task_id"], "status": "queued"}
        return {"error": "Unexpected response", "raw": result}
    except requests.ConnectionError:
        return {"error": "ACE-Step server not reachable."}
    except Exception as e:
        return {"error": str(e)}


def format_input(
    prompt: str,
    lyrics: str = "",
) -> Dict[str, Any]:
    """
    Use the LLM to enhance / format a caption and lyrics.
    Returns improved prompt and lyrics text.
    """
    payload = {
        "prompt": prompt,
        "lyrics": lyrics,
    }
    try:
        r = requests.post(
            f"{ACESTEP_API_BASE}/format_input",
            json=payload,
            timeout=30,
        )
        return r.json()
    except requests.ConnectionError:
        return {"error": "ACE-Step server not reachable."}
    except Exception as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────────────────────────────
# Result polling
# ─────────────────────────────────────────────────────────────────────

def query_result(task_ids: List[str]) -> Dict[str, Any]:
    """
    Query the status / results for one or more task IDs.
    Returns a dict mapping task_id -> result info.

    NOTE: ACE-Step expects 'task_id_list' parameter name (not 'task_ids').
    The 'result' field is a JSON-STRING (not a dict) containing the actual data.
    Status codes: 0=running, 1=completed, 2=failed (per ACE-Step convention).
    """
    payload = {"task_id_list": task_ids}
    try:
        r = requests.post(
            f"{ACESTEP_API_BASE}/query_result",
            json=payload,
            timeout=15,
        )
        raw = r.json()

        # Parse the nested JSON-string 'result' field for each task
        if isinstance(raw, dict) and 'data' in raw and isinstance(raw['data'], list):
            for item in raw['data']:
                if isinstance(item, dict) and isinstance(item.get('result'), str):
                    try:
                        parsed = json.loads(item['result'])
                        if isinstance(parsed, list) and len(parsed) > 0:
                            item['result_parsed'] = parsed[0]
                        else:
                            item['result_parsed'] = parsed
                    except Exception:
                        item['result_parsed'] = {}
        return raw
    except Exception as e:
        return {"error": str(e)}


def wait_for_result(
    task_id: str,
    poll_interval: float = 2.0,
    timeout: float = 600.0,
) -> Dict[str, Any]:
    """
    Block until a task completes or times out.
    Returns the final result dict.
    """
    start = time.time()
    while time.time() - start < timeout:
        result = query_result([task_id])
        if "error" in result:
            return result

        data = result.get("data", result)
        if isinstance(data, dict):
            task_result = data.get(task_id, data)
        elif isinstance(data, list) and len(data) > 0:
            task_result = data[0]
        else:
            task_result = data

        if isinstance(task_result, dict):
            status = task_result.get("status", "")
            if status in ("completed", "done", "success", "failed", "error"):
                return task_result

        time.sleep(poll_interval)

    return {"error": "Timeout waiting for generation", "task_id": task_id}


def download_audio(audio_url: str, save_path: str) -> bool:
    """
    Download a generated audio file from the ACE-Step server.
    audio_url can be a relative path like /v1/audio?path=...
    """
    if audio_url.startswith("/"):
        audio_url = f"{ACESTEP_API_BASE}{audio_url}"

    try:
        r = requests.get(audio_url, timeout=60, stream=True)
        if r.status_code == 200:
            with open(save_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True
    except Exception:
        pass
    return False
