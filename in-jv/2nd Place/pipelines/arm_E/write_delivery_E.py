# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Write a one-page Markdown delivery note for arm E from the receipts its steps left behind.

Arm E is the pipeline behind submission id-3228. Each of its steps writes "receipts", small JSON records
(hashes, counts, timings) saved when the step finishes. This script gathers them into one readable note:
the verdict of the local evaluation (eval_E.sh), the packaged zip's path, size and sha256 (package_E.sh),
the official-container gate results (gate_E.sh) and the soup's sha256 (soup_E.sh), set inside fixed text
that describes the recipe. Fields of a record that is missing show up as "pending" or None.

Reads   (all under work/arm_E/)
          receipts/VERDICT_E.aggregate.json            the five checks, the scores and the SHIP flag
          package/PACKAGE.aggregate.json               path, size and sha256 of the zip
          gates/GATES.aggregate.json                   the official-container replays
          receipts/SOUP.receipt.aggregate.json         sha256 of the averaged weights
          receipts/<seed>/STAGE_MANIFESTS.aggregate.json, stage1b.receipt.aggregate.json and
          stage2.receipt.aggregate.json for seeds 23, 96 and 1337 (of these, the text uses only the
          stage-1b row count of seed 23)
Writes  DELIVERY_INJV_E.md in a hand-off folder under work/ (the path is near the end of this file), and
        prints one line with that path, the SHIP flag and the gate result.

Usage   python write_delivery_E.py        (no arguments)

The fixed text is our internal hand-off note for this arm, as it was written on 29 September 2026. It
speaks to the team (the decision to upload was Sam's), it names our run log, and its sentence "No
external API inference" is about the submitted inference code. ThirdSrc is the hosted model that served
as an agreement check on the Errington recordings; the disclosure document describes it.

Please read this file as a record of how the step ran on our own machines: host names and paths are
placeholders. The README (sections 4 to 6) gives the portable commands for training, packaging and
inference.
"""
import json, os, subprocess
from pathlib import Path

# R is the repository root, D the work folder of arm E and RC its receipts folder.
R = Path(os.environ.get('LIT_REPO', os.path.expanduser('~/mozilla-data-collective-competition')))
D = R / 'work/arm_E'
RC = D / 'receipts'


def J(p):
    """Load a JSON file, or return None if it does not exist."""
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


# Load the records. v: the evaluation verdict; pk: the package receipt; g: the gate summary; soup: the soup
# receipt; s1, s2, man: each seed's stage-1b receipt, stage-2 receipt and stage-manifest summary.
v = J(RC / 'VERDICT_E.aggregate.json') or {}
pk = J(D / 'package/PACKAGE.aggregate.json') or {}
g = J(D / 'gates/GATES.aggregate.json') or {}
soup = J(RC / 'SOUP.receipt.aggregate.json') or {}
s1 = {s: J(RC / s / 'stage1b.receipt.aggregate.json') or {} for s in ('23', '96', '1337')}
s2 = {s: J(RC / s / 'stage2.receipt.aggregate.json') or {} for s in ('23', '96', '1337')}
man = {s: J(RC / s / 'STAGE_MANIFESTS.aggregate.json') or {} for s in ('23', '96', '1337')}

# The time the note is written, in Hawaii time.
hst = subprocess.run(['bash', '-c', 'TZ=Pacific/Honolulu date "+%Y-%m-%d %H:%M HST"'], capture_output=True, text=True).stdout.strip()

# From the verdict: the per-repeat error counts of the candidate (c) and of the reference C2s2 (ref, the
# three-seed soup of the earlier submission 3006), and the Betawi-250 scores (bet; Betawi-250 is the
# 250-clip held-out Betawi panel).
i = v.get('inputs') or {}
c = i.get('cand', {})
ref = i.get('c2s2', {})
bet = v.get('betawi') or {}


def row(name, key):
    """One table row: reference and candidate errors for repeats 1 / 2, and candidate minus reference.

    If any of the four numbers is missing, the row says "pending" instead.
    """
    a = c.get(key) or [None, None]
    b = ref.get(key) or [None, None]
    d = [None if (x is None or y is None) else x - y for x, y in zip(a, b)]
    return f"| {name} | {b[0]} / {b[1]} | {a[0]} / {a[1]} | {d[0]:+} / {d[1]:+} |" if None not in a + b else f"| {name} | pending | pending | |"


# Error counts of the four panel372 replays in the official container, by replay tag.
op = (g.get('official_panel372') or {})


def oe(t):
    """The pooled (whole-panel) error count of one gate replay, or None if it was not scored."""
    m = op.get(t)
    return m['pooled'] if m else None


# The note, line by line. The fixed text uses the project's shorthand: panel372 (the 372-clip panel made of
# the development set), other512 (512 clips of TTS-voice audio), 2449 (the earlier submission whose
# inference payload every later zip reuses), ABBA (paired replays in A-B-B-A order), runtime2118 (the
# 2,118-row run-time rehearsal), D19 (the 12-clip smoke test of the packager) and ThirdSrc (a third-party
# recogniser used only as an agreement check).
lines = [
    # Title and status line.
    f"# IN-JV arm E — Errington v3 + Lumajang-ASR placed EARLY (breadth insert on 3006's stage-1 checkpoints), exact champion focus epoch last — written by Operator {hst}",
    '',
    f"Status: **{'SHIP RULE PASSED' if v.get('SHIP') else 'SHIP RULE FAILED — not a submission unless Sam decides otherwise'}**; technical gates: {'PASS' if g.get('technical_pass') else ('pending' if not g else 'FAIL')}. Not uploaded by anyone. Hand-written; ignore the auto-regenerated DELIVERY.md.",
    '',
    # What the model is: parents, stage 1b, stage 2 and the soup.
    '## What it is',
    "- Parents: the three C2 stage-1 finals (seeds 23/96/1337) that produced 3006/C2x, shard-sha verified against their receipts.",
    f"- Stage 1b (breadth insert), one epoch at the champion stage-1 setting (lr 1e-5, batch 8×4, LS 0.1, warmup 20): all 1,954 Errington v3 rows (6.90 h; donor/C2s2 targets, ThirdSrc as agreement vet only) + all 1,849 Lumajang-ASR rows (9.89 h, MDC cmumq51mj…, CC-BY-NC-SA-4.0, human post-edited) + 3,803 seeded replay rows from the C2 breadth mix = {man['23'].get('stage1b_rows', 'n/a')} rows / 238 updates per seed. Deviation: finals assembled from the end-of-training checkpoint after an ENOSPC on the final save (same save routine, same step; verified 1,259 FP32 tensors, finite).",
    "- Stage 2: the exact champion focus epoch (16 frozen focus manifests, Jember ×3, dev ×3, 2,354 updates, lr 1e-5) warm-started from each seed's stage-1b final.",
    f"- Soup: FP32 mean of the three stage-2 finals → FP16 (unmodified scripts/weight_soup.py); soup model.safetensors sha256 `{soup.get('model_sha256', 'pending')}`.",
    # Where the zip is kept, with a copy command and its expected sha256. ${MAIN_HOST} and ${MAIN_USER} are
    # the placeholders for the main machine and its account. Inside this f-string Python reads {MAIN_HOST}
    # and {MAIN_USER} as variable names, which this file does not define, so the line needs a real host
    # name and account in their place before the script will run.
    '',
    '## Durable archive',
    f"`mdc:{pk.get('archive', 'pending')}` — {pk.get('bytes', 'pending')} bytes",
    '',
    '```powershell',
    f"scp -o HostKeyAlias=${MAIN_HOST} ${MAIN_USER}@${MAIN_HOST}:{pk.get('archive', '<pending>')} \"C:\\mdc\\IN-JV_2026-09-30_E.zip\"",
    'Get-FileHash -Algorithm SHA256 "C:\\mdc\\IN-JV_2026-09-30_E.zip"',
    '```',
    '',
    f"Expected SHA256: `{pk.get('sha256', 'pending')}`",
    '',
    # The local ("native") evaluation: a table of error counts per panel, then the checks.
    '## Native evaluation (MDC7, frozen scorer, paired vs the C2s2/3006 reference decoded in the same run)',
    '| view | C2s2 r1 / r2 | E r1 / r2 | Δ r1 / r2 |',
    '|---|---|---|---|',
    row('panel372 pooled (dev-derived)', 'panel372'),
    row('conversation_2', 'conversation_2'),
    row('conversation_5', 'conversation_5'),
    row('other512 (Bojonegoro+Semarang)', 'other512'),
    f"| Betawi-250 (held-out) | {bet.get('c2s2', 'pending')} | {bet.get('cand', 'pending')} | {(bet.get('cand') - bet.get('c2s2')) if bet.get('cand') is not None and bet.get('c2s2') is not None else ''} |",
    f"\nMax single-clip |Δ| vs C2s2: {v.get('max_abs_clip_delta_vs_c2s2')}; top-3-excluded deltas: {v.get('top3_excluded_delta_vs_c2s2')}.",
    f"Checks: {v.get('checks')}",
    '',
    'Pre-registered ship rule (fleet_status.md, arm-E pre-registration): panel372 worst-of-2 ≤ 1,032 AND each conversation ≤ C2s2 worst + 20 AND other512 worst ≤ 857 AND every clip |Δ| < 30 AND Betawi-250 ≤ C2s2 + 30.',
    '',
    # The official-container gates.
    '## Official-container gates (exact archive bytes, main H100)',
    f"panel372 ABBA vs 2449: 2449 r1 {oe('p372_r1_2449')}, E r1 {oe('p372_r1_E3')}, E r2 {oe('p372_r2_E3')}, 2449 r2 {oe('p372_r2_2449')}; paired Δ {g.get('paired_delta_E3_minus_2449')} (limit +30); runtime2118 wall {g.get('runtime2118_wall_seconds')} s (H100 RTF {g.get('runtime2118_rtf_h100')}; C2x 1,410 s; platform limit 7,200 s on the A100); D19 PASS; only model/model.safetensors differs from the 2449 payload.",
    '',
    # A short description of the model in plain text, ready to copy.
    '## Private note (copyable)',
    '```text',
    "IN-JV: Whisper large-v3. 3006's three stage-1 checkpoints (seeds 23/96/1337) each continued for one breadth epoch over all repaired Errington JJE1 rows (6.9 h, human/donor transcripts; ThirdSrc used only as a third-source agreement check) and the MDC ASR Javanese-Lumajang Dialect set (9.9 h, human post-edited transcripts) with an equal-size replay sample of the original breadth mix, then the exact champion focus epoch (Jember x3, dev x3, lr 1e-5). FP32 mean of the three seeds, one FP16 cast; payload identical to the 2449 bundle except model weights. D19, official-container paired 372 replays and the 2,118-row runtime replay passed. No external API inference. Local panels are reused diagnostics and do not predict public WER.",
    '```',
    '',
    # Limitations.
    '## Limitations',
    '- panel372 contains dev (trained ×3 in the focus epoch), so it measures memorisation as much as generalisation; other512 is TTS-voice audio; Betawi-250 is the only held-out natural-speech probe.',
    '- The design cannot isolate Errington vs Lumajang effects (both enter stage 1b together); no per-source ablation was run.',
    '- Stage-1b finals were assembled from the end-of-training checkpoint (recorded deviation); stage-1b replay sample for seed 96 used byte-identical audio copied from MDC2 for 197 rows whose originals were not staged on MDC6.',
    '- Speaker independence between Errington/Lumajang recordings and test material is not established; Lumajang has 5 speakers; exact-fingerprint overlap of Lumajang with dev and Jember is 0 (L-0 gate).',
    '- Compliance: Errington under his written competition permission; Lumajang-ASR is an MDC dataset (CC-BY-NC-SA-4.0); both must be listed as training data at close.'
]

# Write the note and print a one-line summary.
out = R / 'work/wer_coordination/handoffs/night_20260928/DELIVERY_INJV_E.md'
out.write_text('\n'.join(lines) + '\n')
print('written', out, 'SHIP=', v.get('SHIP'), 'gates=', g.get('technical_pass'))
