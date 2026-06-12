"""
AI Takes Manager — MartinMix
Manages multi-take generation, rating, and preference learning.

Each AI generation can produce N "takes". User rates them 1-5 stars
+ optional notes. Ratings are stored in a JSON sidecar file.

These ratings are the foundation for:
  - Showing best-rated takes first
  - Future LoRA fine-tuning data (high-rated takes = "good" examples)
  - Prompt-pattern correlation (which prompts produce best results)
"""

import os
import json
import time
import threading
from typing import Dict, List, Optional

RATINGS_FILE = '_ai_ratings.json'  # placed inside _ai_generated/ folder


class TakesManager:
    def __init__(self, base_folder: str):
        self.base_folder = base_folder
        os.makedirs(base_folder, exist_ok=True)
        self.ratings_path = os.path.join(base_folder, RATINGS_FILE)
        self._lock = threading.Lock()
        self._cache = None

    def _load(self) -> Dict:
        if self._cache is not None:
            return self._cache
        if not os.path.isfile(self.ratings_path):
            self._cache = {'takes': {}, 'prompts': {}}
            return self._cache
        try:
            with open(self.ratings_path, 'r') as f:
                self._cache = json.load(f)
                if 'takes' not in self._cache:
                    self._cache['takes'] = {}
                if 'prompts' not in self._cache:
                    self._cache['prompts'] = {}
                return self._cache
        except Exception:
            self._cache = {'takes': {}, 'prompts': {}}
            return self._cache

    def _save(self):
        with self._lock:
            try:
                with open(self.ratings_path, 'w') as f:
                    json.dump(self._cache, f, indent=2)
            except Exception as e:
                print(f"[takes_manager] Save error: {e}")

    def register_take(
        self,
        filename: str,
        prompt: str = '',
        lyrics: str = '',
        bpm: Optional[int] = None,
        key_scale: str = '',
        duration: float = 0,
        inference_steps: int = 8,
        seed: Optional[int] = None,
        take_set_id: Optional[str] = None,
    ) -> Dict:
        """Register a new generation take with its metadata."""
        self._load()
        info = {
            'filename': filename,
            'prompt': prompt,
            'lyrics': lyrics,
            'bpm': bpm,
            'key_scale': key_scale,
            'duration': duration,
            'inference_steps': inference_steps,
            'seed': seed,
            'take_set_id': take_set_id,
            'rating': None,
            'notes': '',
            'created_at': time.time(),
        }
        self._cache['takes'][filename] = info
        self._save()
        return info

    # Supported rating dimensions
    RATING_DIMENSIONS = ('raw', 'mastered', 'production', 'lyrics', 'vocals', 'overall')

    def rate_take(self, filename: str, rating: int, notes: str = '', rating_type: str = 'raw') -> bool:
        """
        Rate a take 1-5 stars on a specific dimension.

        rating_type one of:
          - raw        — raw AI generation quality (for fine-tuning data)
          - mastered   — quality after MartinMix mastering
          - production — instrumentation, mix, polish
          - lyrics     — words, story, hook strength
          - vocals     — vocal performance / timbre / pitch / character
          - overall    — your gut overall rating

        Storing dimensions separately lets us learn what we're good at vs not.
        """
        if rating_type not in self.RATING_DIMENSIONS:
            return False
        self._load()
        if filename not in self._cache['takes']:
            self._cache['takes'][filename] = {
                'filename': filename,
                'created_at': time.time(),
            }
        # Generic dimension storage
        self._cache['takes'][filename][f'rating_{rating_type}'] = int(rating)
        self._cache['takes'][filename][f'notes_{rating_type}'] = notes
        self._cache['takes'][filename][f'rated_{rating_type}_at'] = time.time()

        # Legacy compatibility
        if rating_type == 'raw':
            self._cache['takes'][filename]['rating'] = int(rating)
            self._cache['takes'][filename]['notes'] = notes
            self._cache['takes'][filename]['rated_at'] = time.time()

        # Prompt-pattern correlation feeds off raw rating (the ML training signal)
        prompt = self._cache['takes'][filename].get('prompt', '').strip()
        if prompt and rating_type == 'raw':
            if prompt not in self._cache['prompts']:
                self._cache['prompts'][prompt] = {'total': 0, 'sum_rating': 0, 'avg': 0}
            p = self._cache['prompts'][prompt]
            p['total'] += 1
            p['sum_rating'] += rating
            p['avg'] = round(p['sum_rating'] / p['total'], 2)
        self._save()
        return True

    def get_dimension_averages(self) -> Dict[str, float]:
        """Returns avg rating per dimension across all rated takes — useful insight."""
        self._load()
        sums = {d: [0, 0] for d in self.RATING_DIMENSIONS}  # [sum, count]
        for take in self._cache['takes'].values():
            for d in self.RATING_DIMENSIONS:
                r = take.get(f'rating_{d}')
                if r:
                    sums[d][0] += r
                    sums[d][1] += 1
        return {d: round(s/c, 2) if c > 0 else None for d, (s, c) in sums.items()}

    def get_take(self, filename: str) -> Optional[Dict]:
        self._load()
        return self._cache['takes'].get(filename)

    def list_takes(self, sort_by: str = 'created_at', limit: int = 100) -> List[Dict]:
        """List all takes with metadata, sorted."""
        self._load()
        takes = list(self._cache['takes'].values())
        # Filter to files that still exist
        existing = []
        for t in takes:
            fname = t.get('filename')
            if fname and os.path.isfile(os.path.join(self.base_folder, fname)):
                existing.append(t)
        # Sort
        if sort_by == 'rating':
            existing.sort(key=lambda x: (x.get('rating') or 0, x.get('created_at', 0)), reverse=True)
        elif sort_by == 'created_at':
            existing.sort(key=lambda x: x.get('created_at', 0), reverse=True)
        return existing[:limit]

    def list_take_set(self, take_set_id: str) -> List[Dict]:
        """List all takes from a single multi-take generation."""
        self._load()
        return [t for t in self._cache['takes'].values()
                if t.get('take_set_id') == take_set_id]

    def get_best_rated(self, limit: int = 10) -> List[Dict]:
        """Get the user's highest-rated takes (for fine-tuning later)."""
        self._load()
        rated = [t for t in self._cache['takes'].values() if t.get('rating') is not None]
        rated.sort(key=lambda x: x['rating'], reverse=True)
        return rated[:limit]

    def get_prompt_stats(self) -> List[Dict]:
        """Get prompt-pattern correlation: which prompts produce best ratings."""
        self._load()
        out = []
        for prompt, stats in self._cache['prompts'].items():
            if stats['total'] > 0:
                out.append({
                    'prompt': prompt,
                    'avg_rating': stats['avg'],
                    'total_takes': stats['total'],
                })
        out.sort(key=lambda x: x['avg_rating'], reverse=True)
        return out

    def remove_take(self, filename: str) -> bool:
        """Remove a take's metadata (does not delete the file)."""
        self._load()
        if filename in self._cache['takes']:
            del self._cache['takes'][filename]
            self._save()
            return True
        return False
