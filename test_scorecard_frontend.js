/*
 * test_scorecard_frontend.js — proves the Health-tab renderer in templates/index.html
 * DISPLAYS the audited backend scorecard instead of inventing its own 0-100.
 *
 * Why this exists: the old updateMixHealth() computed a "Radio Ready" score in the
 * browser from LUFS/phase/mono — a number that could (and did) read ~100 on a master
 * that actually hard-failed technical safety. The rebuild moved scoring to the backend
 * (scoring.score_master). This test extracts the LIVE render code from the template and
 * runs it against the REAL scorecard JSON for the Carinito shipped (hard-fail, 55) and
 * rebuilt (clean, 87) masters, asserting the DOM it produces matches the audited truth.
 *
 * Run:  node test_scorecard_frontend.js     (exit 0 = all assertions pass)
 *
 * It re-reads templates/index.html every run, so if someone breaks updateMixHealth the
 * test breaks too. Fixtures below are verbatim backend output (scoring.score_master).
 */
const fs = require('fs');
const path = require('path');

const TEMPLATE = path.join(__dirname, 'templates', 'index.html');

// ── extract the live scorecard render block from the template by stable markers ──
function loadRenderCode() {
  const html = fs.readFileSync(TEMPLATE, 'utf8');
  const start = html.indexOf('const _SC_STATUS = {');
  const end = html.indexOf('// ── ACE-Step AI Generation');
  if (start < 0 || end < 0 || end <= start) {
    throw new Error('could not locate scorecard render block in template (markers moved)');
  }
  return html.slice(start, end);
}

// ── minimal DOM stub ─────────────────────────────────────────────────────────
function mkEl(id) {
  return { id, style: {}, _html: '', _text: '',
    set innerHTML(v) { this._html = v; }, get innerHTML() { return this._html; },
    set textContent(v) { this._text = String(v); }, get textContent() { return this._text; },
    classList: { add() {}, remove() {} } };
}
const ELS = {};
global.document = {
  getElementById(id) { return ELS[id] || (ELS[id] = mkEl(id)); },
  querySelectorAll() { return []; },
};

// eval the live render code into this scope (defines updateMixHealth + helpers)
eval(loadRenderCode());

// ── real backend fixtures (scoring.score_master output, captured 2026-06-01) ─────
const SHIPPED = {
  "overall": 55,
  "gates": [
    "Technical Safety hard-failed (clipping / inter-sample overs / bit-depth truncation / truncated length) — not safe to ship at any musical quality, capped at 55.",
    "Commercial Readiness capped at 70 — no commercial reference was provided, so radio-readiness cannot be certified by measurement."
  ],
  "verdict": "NOT SAFE TO SHIP — failing technical checks below, regardless of how it sounds.",
  "needs_listening": true,
  "caveat": "Lanes B/C/D are measured PROXIES, not a substitute for listening against a commercial reference.",
  "categories": {
    "technical": { "label": "A. Technical Safety", "confidence": "measured", "score": 0, "hard_fail": true, "checks": [
      { "name": "True peak", "status": "fail", "detail": "+0.94 dBTP — inter-sample OVERS, clips on lossy encode" },
      { "name": "Hard clipping", "status": "warn", "detail": "sample peak -0.09 dBFS — no headroom" },
      { "name": "Bit depth", "status": "fail", "detail": "PCM_16 — truncated from delivered 24-bit" },
      { "name": "Sample rate", "status": "pass", "detail": "44100 Hz" },
      { "name": "Length", "status": "pass", "detail": "9994823 smp matches delivered" },
      { "name": "Stereo phase", "status": "pass", "detail": "L/R corr +0.62 (mono-safe)" },
      { "name": "DC offset", "status": "warn", "detail": "-0.00637 — DC present" } ] },
    "vocal": { "label": "B. Vocal Quality", "confidence": "proxy — needs your ears", "score": 85, "hard_fail": false, "checks": [
      { "name": "Lead/layer alignment", "status": "pass", "detail": "vocal layers aligned, formats consistent" },
      { "name": "Harshness (proxy)", "status": "pass", "detail": "presence/high -8.3 dB vs mid — not spiky" },
      { "name": "Lead presence (proxy)", "status": "pass", "detail": "lead -3.0 dB vs mix — in pocket" } ] },
    "instrument": { "label": "C. Instrument Mix", "confidence": "proxy — needs your ears", "score": 88, "hard_fail": false, "checks": [
      { "name": "Delivered balance", "status": "pass", "detail": "inter-stem spread preserved (2.60->3.47 dB)" },
      { "name": "Frequency collisions", "status": "warn", "detail": "1 collision(s) — minor masking" },
      { "name": "Low-end (proxy)", "status": "pass", "detail": "low band +5.7 dB vs mid" } ] },
    "commercial": { "label": "D. Commercial Readiness", "confidence": "proxy — needs ears + reference", "score": 70, "hard_fail": false, "capped_no_reference": true, "checks": [
      { "name": "Loudness", "status": "pass", "detail": "-10.4 LUFS in target -12..-8" },
      { "name": "Dynamics", "status": "pass", "detail": "crest 14.0 dB — healthy" },
      { "name": "Reference match", "status": "unknown", "detail": "NO commercial reference supplied — cannot certify radio-ready blind" } ] }
  },
  "master_metrics": { "lufs": -10.45, "true_peak_dbtp": 0.94, "peak_dbfs": -0.09, "crest_db": 13.99, "plr_db": 11.38, "subtype": "PCM_16", "sr": 44100, "frames": 9994823 }
};

const REBUILT = {
  "overall": 87,
  "gates": [ "Commercial Readiness capped at 70 — no commercial reference was provided, so radio-readiness cannot be certified by measurement." ],
  "verdict": "Technically sound; the musical polish lanes are proxies — trust your ears.",
  "needs_listening": true,
  "caveat": "Lanes B/C/D are measured PROXIES, not a substitute for listening against a commercial reference.",
  "categories": {
    "technical": { "label": "A. Technical Safety", "confidence": "measured", "score": 100, "hard_fail": false, "checks": [
      { "name": "True peak", "status": "pass", "detail": "-1.25 dBTP (within -1.0 ceiling)" },
      { "name": "Hard clipping", "status": "pass", "detail": "sample peak -1.31 dBFS — clean headroom" },
      { "name": "Bit depth", "status": "pass", "detail": "PCM_24 >= delivered 24-bit" },
      { "name": "Sample rate", "status": "pass", "detail": "44100 Hz" },
      { "name": "Length", "status": "pass", "detail": "9994823 smp matches delivered" },
      { "name": "Stereo phase", "status": "pass", "detail": "L/R corr +0.95 (mono-safe)" },
      { "name": "DC offset", "status": "pass", "detail": "+0.00021 (negligible)" } ] },
    "vocal": { "label": "B. Vocal Quality", "confidence": "proxy — needs your ears", "score": 85, "hard_fail": false, "checks": [
      { "name": "Lead/layer alignment", "status": "pass", "detail": "vocal layers aligned, formats consistent" },
      { "name": "Harshness (proxy)", "status": "pass", "detail": "presence/high -9.1 dB vs mid — not spiky" },
      { "name": "Lead presence (proxy)", "status": "pass", "detail": "lead -4.8 dB vs mix — in pocket" } ] },
    "instrument": { "label": "C. Instrument Mix", "confidence": "proxy — needs your ears", "score": 88, "hard_fail": false, "checks": [
      { "name": "Delivered balance", "status": "pass", "detail": "inter-stem spread preserved (2.60->2.76 dB)" },
      { "name": "Frequency collisions", "status": "warn", "detail": "1 collision(s) — minor masking" },
      { "name": "Low-end (proxy)", "status": "pass", "detail": "low band +3.4 dB vs mid" } ] },
    "commercial": { "label": "D. Commercial Readiness", "confidence": "proxy — needs ears + reference", "score": 70, "hard_fail": false, "capped_no_reference": true, "checks": [
      { "name": "Loudness", "status": "pass", "detail": "-10.7 LUFS in target -12..-8" },
      { "name": "Dynamics", "status": "pass", "detail": "crest 13.3 dB — healthy" },
      { "name": "Reference match", "status": "unknown", "detail": "NO commercial reference supplied — cannot certify radio-ready blind" } ] }
  },
  "master_metrics": { "lufs": -10.65, "true_peak_dbtp": -1.25, "peak_dbfs": -1.31, "crest_db": 13.3, "plr_db": 9.4, "subtype": "PCM_24", "sr": 44100, "frames": 9994823 }
};

// ── harness ──────────────────────────────────────────────────────────────────
let passed = 0, failed = 0;
function check(name, cond, detail) {
  (cond ? passed++ : failed++);
  console.log(`  ${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`);
}
function reset() { for (const k in ELS) delete ELS[k]; }
function noLeak(s) { return s.indexOf('undefined') < 0 && s.indexOf('[object Object]') < 0 && s.indexOf('NaN') < 0; }

console.log('honest scorecard frontend render test (Task #2)');

// 1) SHIPPED master — hard-fail, gated, capped
console.log('\n1. SHIPPED master renders the hard-fail / gated path (overall 55)');
reset();
updateMixHealth({ scorecard: SHIPPED });
check('overall number shown = 55', ELS['health-score'].textContent === '55', `got ${ELS['health-score'].textContent}`);
check('overall colored RED (hard-fail)', ELS['health-score'].style.color === 'var(--red)', ELS['health-score'].style.color);
check('bar width = 55%', ELS['health-bar'].style.width === '55%', ELS['health-bar'].style.width);
check('verdict = NOT SAFE TO SHIP', /NOT SAFE TO SHIP/.test(ELS['health-verdict'].textContent));
const sCats = ELS['health-cats'].innerHTML;
check('all four lane labels present',
  ['A. Technical Safety', 'B. Vocal Quality', 'C. Instrument Mix', 'D. Commercial Readiness'].every(l => sCats.includes(l)));
check('technical lane shows its 0 score', /A\. Technical Safety[\s\S]*?>0</.test(sCats));
check('real check detail rendered (True peak / inter-sample OVERS)', sCats.includes('inter-sample OVERS'));
check('warn check rendered (no headroom)', sCats.includes('no headroom'));
const sGates = ELS['health-gates'].innerHTML;
check('Gates applied block present', sGates.includes('Gates applied'));
check('hard-fail gate text present', sGates.includes('hard-failed'));
check('no-reference cap gate present', sGates.includes('capped at 70'));
check('proxy caveat present', sGates.includes('measured PROXIES'));
check('hint hidden when card present', ELS['health-hint'].style.display === 'none');
check('no undefined/object/NaN leak (cats)', noLeak(sCats));
check('no undefined/object/NaN leak (gates)', noLeak(sGates));

// 2) REBUILT master — clean, technical 100, green
console.log('\n2. REBUILT master renders the clean path (overall 87)');
reset();
updateMixHealth({ scorecard: REBUILT });
check('overall number shown = 87', ELS['health-score'].textContent === '87', `got ${ELS['health-score'].textContent}`);
check('overall colored GREEN (>=80)', ELS['health-score'].style.color === 'var(--green)', ELS['health-score'].style.color);
check('verdict = Technically sound', /Technically sound/.test(ELS['health-verdict'].textContent));
const rCats = ELS['health-cats'].innerHTML;
check('technical lane shows 100', /A\. Technical Safety[\s\S]*?>100</.test(rCats));
check('DC offset now negligible (rebuilt)', rCats.includes('negligible'));
check('true-peak now within ceiling', rCats.includes('within -1.0 ceiling'));
const rGates = ELS['health-gates'].innerHTML;
check('NO hard-fail gate (technical passed)', !rGates.includes('hard-failed'));
check('still capped-no-reference gate', rGates.includes('capped at 70'));
check('no leak (cats)', noLeak(rCats));
check('no leak (gates)', noLeak(rGates));

// 3) FALLBACK — backend returned no scorecard: must NOT invent a number
console.log('\n3. Missing scorecard -> honest fallback (no invented score)');
reset();
updateMixHealth({ final_lufs: -10.6, phase_correlation: { correlation: 0.95 } });
check('score shows em-dash (no fake number)', ELS['health-score'].textContent === '—', `got ${ELS['health-score'].textContent}`);
check('hint says unavailable', /unavailable/i.test(ELS['health-hint'].textContent));
check('raw LUFS surfaced in fallback', ELS['health-gates'].innerHTML.includes('-10.6'));
check('no lane HTML in fallback', ELS['health-cats'].innerHTML === '');

// 4) ERROR object -> graceful message
console.log('\n4. Scorecard error object -> graceful message');
reset();
updateMixHealth({ scorecard: { error: 'master not found: x.wav' } });
check('score em-dash on error', ELS['health-score'].textContent === '—');
check('error surfaced in hint', ELS['health-hint'].textContent.includes('master not found'));

console.log(`\nFRONTEND SCORECARD TEST: ${passed} passed, ${failed} failed`);
process.exit(failed === 0 ? 0 : 1);
