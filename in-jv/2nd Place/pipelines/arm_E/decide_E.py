# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Apply the four-check ship rule to one local evaluation run and report the result as JSON.

run_cases_E.py decodes a candidate model ("cand") and the reference model ("c2s2": C2s2, the three-seed
soup of the earlier submission 3006) on our local panels. For every decode it leaves a score file and a
file of per-clip error counts. This script reads those files and nothing else: it works with error counts
only, never with transcripts.

It was first written for an earlier experiment called E3 (a continuation of the 3006 weights on the
Errington v3 rows), which is why "e3" appears in the default run name and in the output file name. Arm E,
the pipeline behind submission id-3228, uses the same four checks: eval_E.sh calls this script with the run
name "e_arm" and then adds a fifth check of its own.

The rule was written down before any candidate number existed. All four checks must pass:
  B1  panel372 (the 372 clips of the development set): the candidate's worse repeat has at most 1,032
      word errors.
  B2  other512 (512 clips of TTS-voice audio): the candidate's worse repeat has at most 857 word errors.
  B3  conversation_2 and conversation_5, two groups scored inside panel372: in each, the candidate's worse
      repeat is at most 20 errors above the reference's worse repeat.
  B4  no single clip differs from the reference by 30 word errors or more, in either panel or repeat.
Each panel is decoded twice; the "worse repeat" (worst-of-2) is the larger of the two error counts.

A third model name, "ctrl" (a control), is optional. When its scores are present, the differences
candidate-minus-control and candidate-minus-reference are added under "disclosed"; they never change the
verdict. eval_E.sh decodes only cand and c2s2, so for arm E the ctrl entries stay empty (None).

Reads   work/arm_E/results/<run>/<panel>_r<repeat>_<model>.score.json                     error counts
        work/arm_E/results/<run>/private/<panel>_r<repeat>_<model>.perclip.private.json   errors per clip
Writes  work/arm_E/results/<run>/VERDICT_E3RULE.aggregate.json, and prints the same JSON on one line.
        Its "verdict" is SHIP_AS_NEXT_INJV_SUBMITTABLE, RULE_FAILED_NOT_PACKAGED, or INCOMPLETE when a
        number the rule needs is missing.

Usage   python decide_E.py [RUN]        RUN defaults to "e3"; eval_E.sh passes "e_arm"

Please read this file as a record of how the step ran on our own machines: the results path below is a
placeholder for the folder on the evaluation machine. The README (sections 4 to 6) gives the portable
commands for training, packaging and inference.
"""
from pathlib import Path
import json, os, sys

# Where run_cases_E.py keeps its results, one sub-folder per run.
RESULTS = Path(os.environ.get('LIT_REPO', os.path.expanduser('~/mozilla-data-collective-competition'))) / 'work/arm_E/results'
run = sys.argv[1] if len(sys.argv) > 1 else 'e3'
D = RESULTS / run


def score(tag):
    """Load the score file of one decode (a tag looks like 'panel372_r1_cand'); None if it does not exist."""
    p = D / f'{tag}.score.json'
    return json.loads(p.read_text()) if p.exists() else None


def errors(tag, key):
    """Return the word-error count of one decode for the metric group `key`, or None if it is not there."""
    s = score(tag)
    if not s:
        return None
    m = s['metrics']
    return m[key]['errors'] if key in m else None


def perclip(tag):
    """Load the per-clip error counts of one decode ({audio file name: errors}); None if there is no file."""
    p = D / 'private' / f'{tag}.perclip.private.json'
    return json.loads(p.read_text()) if p.exists() else None


# Step 1 - collect the error counts of both repeats for every model: the whole panel ('all372'), its two
# conversation groups, and other512. A score that is missing shows up as None.
models = ['cand', 'ctrl', 'c2s2']
out = {'run': run, 'inputs': {}, 'max_abs_clip_delta_vs_c2s2': {}, 'top3_excluded_delta_vs_c2s2': {}}
for m in models:
    out['inputs'][m] = {
        'panel372': [errors(f'panel372_r{r}_{m}', 'all372') for r in (1, 2)],
        'conversation_2': [errors(f'panel372_r{r}_{m}', 'conversation_2') for r in (1, 2)],
        'conversation_5': [errors(f'panel372_r{r}_{m}', 'conversation_5') for r in (1, 2)],
        'other512': [errors(f'other512_r{r}_{m}', 'other512') for r in (1, 2)],
    }

# Step 2 - compare candidate and reference clip by clip, for each panel and repeat. We keep the largest
# absolute difference, the total difference, and the total without the three largest differences (a quick
# view of how much of the gap sits in a few clips). A missing file, or two files that do not cover the same
# clips, marks the run as incomplete.
worst_clip = 0
complete = True
for view in ('panel372', 'other512'):
    for r in (1, 2):
        a, b = perclip(f'{view}_r{r}_cand'), perclip(f'{view}_r{r}_c2s2')
        if not a or not b or set(a) != set(b):
            complete = False
            continue
        deltas = sorted(((a[k] - b[k]) for k in a), key=abs, reverse=True)
        mx = max(abs(d) for d in deltas)
        out['max_abs_clip_delta_vs_c2s2'][f'{view}_r{r}'] = mx
        out['top3_excluded_delta_vs_c2s2'][f'{view}_r{r}'] = {
            'total_delta': sum(deltas),
            'delta_without_top3': sum(deltas[3:])
        }
        worst_clip = max(worst_clip, mx)

# Step 3 - apply the rule, but only when every candidate and reference number is available.
i = out['inputs']
have = all(x is not None for m in ('cand', 'c2s2') for k in i[m] for x in i[m][k]) and complete
checks = {}
if have:
    checks['B1_panel372_worst_le_1032'] = max(i['cand']['panel372']) <= 1032
    checks['B2_other512_worst_le_857'] = max(i['cand']['other512']) <= 857
    checks['B3_conversations_le_c2s2_worst_plus_20'] = all(
        max(i['cand'][c]) <= max(i['c2s2'][c]) + 20 for c in ('conversation_2', 'conversation_5')
    )
    checks['B4_no_clip_abs_delta_ge_30'] = worst_clip < 30
    # The number behind B4, kept for the record. It is not one of the four pass/fail checks.
    checks['B4_worst_clip_abs_delta'] = worst_clip
    ship = all(
        checks[k]
        for k in (
            'B1_panel372_worst_le_1032',
            'B2_other512_worst_le_857',
            'B3_conversations_le_c2s2_worst_plus_20',
            'B4_no_clip_abs_delta_ge_30'
        )
    )

    # For information only: differences on the worse repeat, candidate minus control and candidate minus
    # reference. They are filled in only when the control model has all of its scores.
    disclosed = {}
    if all(x is not None for k in i['ctrl'] for x in i['ctrl'][k]):
        disclosed = {
            'cand_minus_ctrl_panel372_worst': max(i['cand']['panel372']) - max(i['ctrl']['panel372']),
            'cand_minus_ctrl_other512_worst': max(i['cand']['other512']) - max(i['ctrl']['other512']),
            'cand_minus_c2s2_panel372_worst': max(i['cand']['panel372']) - max(i['c2s2']['panel372']),
            'cand_minus_c2s2_other512_worst': max(i['cand']['other512']) - max(i['c2s2']['other512'])
        }
    out.update(
        checks=checks,
        verdict='SHIP_AS_NEXT_INJV_SUBMITTABLE' if ship else 'RULE_FAILED_NOT_PACKAGED',
        disclosed=disclosed,
        complete=True
    )
else:
    out.update(complete=False, verdict='INCOMPLETE')

# Step 4 - save the result next to the score files and print it for the caller.
(D / 'VERDICT_E3RULE.aggregate.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
