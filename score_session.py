"""
score_session.py — run the HONEST scorecard (scoring.build_context + score_master,
the exact path the Flask /api/master route now uses) on a session's masters and
print them side by side.

For Carinito it scores the SHIPPED master (clipped / 16-bit) vs the REBUILT master
(clean / 24-bit) so the new honest numbers are visible next to the old fake "100".

Run:  venv/bin/python score_session.py
      venv/bin/python score_session.py projects/Carinito_Cover_645b5049.json
"""
import os
import sys
import json

import audit_master as am
import scoring as sc

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT = os.path.join(HERE, "projects", "Carinito_Cover_645b5049.json")


def _stems_with(meta, sid, processed_dir):
    """Normalized stem list (upload + processed paths) for build_context."""
    stems = []
    for s in sorted(meta['stems'], key=lambda x: x['index']):
        i = s['index']
        pp = os.path.join(processed_dir, f"stem_{i}_processed.wav")
        stems.append({
            'index': i,
            'upload_path': s.get('upload_path'),
            'processed_path': pp if os.path.exists(pp) else None,
            'stem_type': s.get('stem_type', 'instrument'),
            'original_filename': s.get('original_filename', ''),
        })
    return stems


def score_master_file(master_path, stems, collisions, ref_path):
    if not os.path.exists(master_path):
        return None
    mix_lufs = am.measure_master(master_path)['lufs']
    ctx = sc.build_context(stems, collisions=collisions, ref_path=ref_path, mix_lufs=mix_lufs)
    return sc.score_master(master_path, ctx)


def main(project_json):
    meta = json.load(open(project_json))
    sid = meta['session_id']
    collisions = len(meta.get('collision_map', []) or [])
    ref_path = meta.get('reference_path')
    out_dir = os.path.join(HERE, "outputs", sid)

    shipped_master = os.path.join(out_dir, "master.wav")
    rebuilt_master = os.path.join(out_dir, "rebuilt", "master.wav")

    shipped_stems = _stems_with(meta, sid, out_dir)                       # shipped processed stems
    rebuilt_stems = _stems_with(meta, sid, os.path.join(out_dir, "rebuilt"))

    print("=" * 80)
    print(f"HONEST SCORECARD — {meta.get('project_name', sid)}")
    print(f"reference track: {ref_path or 'NONE (commercial readiness cannot be certified)'}")
    print(f"collisions on record: {collisions}")
    print("=" * 80)

    shipped = score_master_file(shipped_master, shipped_stems, collisions, ref_path)
    rebuilt = score_master_file(rebuilt_master, rebuilt_stems, collisions, ref_path)

    if shipped:
        print("\n################  SHIPPED master (the one that scored ~100 on the old meter)")
        print(sc.format_scorecard_text(shipped))
    else:
        print("\n(shipped master not found)")

    if rebuilt:
        print("\n\n################  REBUILT master (clean render)")
        print(sc.format_scorecard_text(rebuilt))
    else:
        print("\n\n(rebuilt master not found — run render_rebuild.py first)")

    if shipped and rebuilt:
        print("\n\n" + "=" * 80)
        print("SIDE BY SIDE")
        print(f"  {'lane':<26}{'shipped':>10}{'rebuilt':>10}")
        labels = {'technical': 'A Technical Safety', 'vocal': 'B Vocal Quality',
                  'instrument': 'C Instrument Mix', 'commercial': 'D Commercial Ready'}
        for k, lab in labels.items():
            print(f"  {lab:<26}{shipped['categories'][k]['score']:>10}"
                  f"{rebuilt['categories'][k]['score']:>10}")
        print(f"  {'OVERALL':<26}{shipped['overall']:>10}{rebuilt['overall']:>10}")
        print("=" * 80)
    return 0


if __name__ == "__main__":
    pj = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROJECT
    raise SystemExit(main(pj))
