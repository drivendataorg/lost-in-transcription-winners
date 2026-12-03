#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# gate_E.sh - technical gates for a packaged submission zip, run in the official competition container.
#
# Usage:   gate_E.sh <absolute path of the zip> <sha256 of the zip>
# package_E.sh calls it right after packaging the arm E zip (arm E is the pipeline behind submission
# id-3228). It runs on our main machine, which has the official container image and an H100 GPU.
#
# The gate "replays" a zip: our replay tool executes the zip in the official container image.
#   1. panel372, paired, in ABBA order. panel372 is the 372-clip panel made of the development set.
#      A is the zip of submission 2449 (the earlier submission whose inference payload every later zip
#      reuses), B is the candidate zip. Four replays - A, B, B, A - and each one is scored.
#   2. runtime2118, a run-time rehearsal: one replay of the candidate on a fixture with 2,118 rows (the
#      row count of the test set; 46,170 s of audio; no reference transcripts).
#
# Pass criteria, fixed before the run (in the spirit of the gate used for the earlier "C2x" zip; C2 is the
# two-stage curriculum behind submission 3006):
#   - in both paired repeats the candidate has at most 30 more word errors than 2449, pooled over the panel;
#   - coverage and validation pass on every replay (in this script: all five replays exit with code 0);
#   - the rehearsal takes less than 3,600 s on the H100. The platform allows 7,200 s on an A100, which was
#     taken to be about twice as slow; for scale, the C2x zip took 1,410 s.
#
# A word on names: E3, E3SHA and the "_E3" in the replay tags come from an earlier experiment, E3 (a
# continuation of the 3006 weights on the Errington v3 rows), for which this gate was first written. Here
# they simply mean "the candidate zip passed on the command line".
#
# Reads:   the candidate zip, the 2449 zip, the two fixtures, the replay tool and the scorer (paths below).
# Writes:  work/arm_E/gates/GATES.aggregate.json   the summary; "technical_pass" is the overall result
#          work/arm_E/gates/progress.log           one line per finished step
#          work/arm_E/gates/<tag>.*                per replay: stdout, stderr (private), wall time, exit
#                                                  code and a short report; for the panel372 replays also
#                                                  the score and <tag>.keep/ (JSON files, predictions)
# Exit:    2 = the replay tool cannot be read. Every other outcome is recorded in GATES.aggregate.json.
#
# Please read this file as a record of how the step ran on our own machines: host names and paths are
# placeholders, and it relies on the container image, fixtures, lock files and tools of that machine. The
# README (sections 4 to 6) gives the portable commands for training, packaging and inference.

set -u

# The candidate zip and its expected sha256, from the command line.
E3=$1
E3SHA=$2

REPO=${LIT_REPO:-$HOME/mozilla-data-collective-competition}
# The replay tool: given a zip, a data directory, a run directory and the zip's expected sha256, it runs
# the zip in the official container.
RB=$REPO/work/fleet_night_20260928/job_c3r/evaluation_direct_v2/replay_docker_bundle.py
# The Python of our "parity" environment, which mirrors the package versions of the official runtime.
PY=$HOME/venv-parity/bin/python
# Fixtures: FX holds the 372 development clips, RT the 2,118-row run-time rehearsal.
FX=$REPO/work/fleet_night_20260924/soup3_gate/official_fixture
RT=$REPO/work/fleet_night_20260924/soup3_gate/runtime_fixture_2118
# The zip of submission 2449 (side A of the paired replays) and its sha256.
P2449=$REPO/work/fleet_exactzip_20260922/private/assets/candidate.zip
S2449=2b7535c505d3c5ae6062407c0dd69407c4597821a4e30eba8a0be584f67f52b3
# OUT collects the results; G is scratch space on the RAM disk for the unpacked runs.
OUT=$REPO/work/arm_E/gates
G=/dev/shm/E_gate
# The two GPU lock files of this machine. Each replay holds both, so it never shares the GPU with another
# job that takes the same locks.
L1=$REPO/work/gpu_horizon.lock
L2=$REPO/work/wer_coordination/gpu_horizon.lock
# The scorer: takes a predictions CSV and writes the error counts as JSON.
SC=$REPO/work/arm_E3/code/score_e3.py
mkdir -p $OUT $G

# Stop right away if the replay tool cannot be read.
[ "$(sha256sum $RB | cut -c1-16)" != "" ] || exit 2

# Mark the gate as running. The summary step at the end replaces this file.
echo "{\"status\":\"running\",\"started_hst\":\"$(TZ=Pacific/Honolulu date +%FT%T)\"}" > $OUT/GATES.aggregate.json

# replay TAG ZIP SHA DATA - run one zip in the official container on one fixture.
# The replay holds both GPU locks while it runs (it waits up to 7,200 s for each). Its exit code goes to
# <tag>.rc and the elapsed seconds to <tag>.wall. The clock starts before the locks are requested, so any
# time spent waiting for them is part of the wall time.
replay() {
    local tag=$1 zip=$2 sha=$3 data=$4
    local run=$G/$tag
    rm -rf "$run"
    local start=$(date +%s)
    flock -w 7200 $L1 -c "flock -w 7200 $L2 -c '$PY $RB --archive $zip --data-dir $data --run $run --expected-sha256 $sha'" > $OUT/$tag.replay.stdout 2> $OUT/$tag.replay.stderr.private
    local rc=$?
    local end=$(date +%s)
    echo "$tag rc=$rc wall=$((end-start))" | tee -a $OUT/progress.log
    echo $((end-start)) > $OUT/$tag.wall
    echo $rc > $OUT/$tag.rc

    # The replay tool leaves its own JSON report in the run directory. The embedded Python finds it (the
    # JSON file that has both "status" and "archive_sha256") and copies six fields into
    # <tag>.report.aggregate.json: status, wall seconds, container exit code, zip sha256, the last
    # no-activity time and the failure class.
    $PY - "$run" "$OUT/$tag.report.aggregate.json" <<'EOF'
import json,sys,glob
from pathlib import Path
run=Path(sys.argv[1]); out={}
for p in glob.glob(str(run/'*.json')):
    try: d=json.load(open(p))
    except Exception: continue
    if isinstance(d,dict) and 'status' in d and 'archive_sha256' in d:
        out={k:d.get(k) for k in ('status','wall_seconds','container_exit_code','archive_sha256','last_no_activity_seconds','private_failure_class')}
Path(sys.argv[2]).write_text(json.dumps(out)+'\n'); print(json.dumps(out))
EOF
}

# score TAG - score a finished replay, keep its small outputs and free the RAM disk.
score() {
    local tag=$1
    local run=$G/$tag

    # Score the predictions if the replay produced any; otherwise just log that there are none.
    if [ -s "$run/submission/submission.csv" ]; then $PY $SC "$run/submission/submission.csv" "$OUT/$tag.score.json" | tee -a $OUT/progress.log; else echo "$tag: no submission.csv" | tee -a $OUT/progress.log; fi

    # Keep the run's JSON files and its predictions in <tag>.keep/, then delete the unpacked run so that
    # five replays do not pile up on the RAM disk.
    mkdir -p $OUT/$tag.keep
    cp -f "$run"/*.json $OUT/$tag.keep/ 2>/dev/null
    cp -f "$run/submission/submission.csv" $OUT/$tag.keep/ 2>/dev/null
    rm -rf "$run" 2>/dev/null
    echo "$tag: scratch cleared (shm free $(df -BG /dev/shm | tail -1 | awk '{print $4}'))" >> $OUT/progress.log
}

# Test 1 - panel372 in ABBA order: 2449, candidate, candidate, 2449. Each replay is scored as soon as it ends.
replay p372_r1_2449 $P2449 $S2449 $FX
score p372_r1_2449
replay p372_r1_E3 $E3 $E3SHA $FX
score p372_r1_E3
replay p372_r2_E3 $E3 $E3SHA $FX
score p372_r2_E3
replay p372_r2_2449 $P2449 $S2449 $FX
score p372_r2_2449

# Test 2 - the run-time rehearsal: one replay of the candidate on the 2,118-row fixture. It has no
# reference transcripts, so it is timed but not scored.
replay runtime2118_E3 $E3 $E3SHA $RT

# Summary - the embedded Python gathers everything into GATES.aggregate.json and prints it:
#   official_panel372            error counts of the four scored replays, per group ("pooled" = whole panel)
#   paired_delta_E3_minus_2449   candidate minus 2449, pooled errors, for repeat 1 and repeat 2
#   paired_check_le_plus30       true if both differences are at most +30
#   replay_rc                    the exit codes of the replays
#   all_replays_complete         true if all five exit codes exist and are 0
#   runtime2118_wall_seconds     wall time of the rehearsal
#   runtime2118_rtf_h100         that wall time divided by the 46,170 s of audio (real-time factor)
#   runtime_check_lt_3600        true if the rehearsal took less than 3,600 s
#   technical_pass               true only if all four scores exist and the three checks above are true
$PY - "$OUT" <<'EOF'
import json,sys,os
from pathlib import Path
O=Path(sys.argv[1]); g={'status':'complete','finished_hst':__import__('subprocess').run(['bash','-c','TZ=Pacific/Honolulu date +%FT%T'],capture_output=True,text=True).stdout.strip()}
def err(tag):
    p=O/f'{tag}.score.json'
    return json.load(open(p))['metrics'] if p.exists() else None
res={t:err(t) for t in ('p372_r1_2449','p372_r1_E3','p372_r2_E3','p372_r2_2449')}
g['official_panel372']={t:({k:v['errors'] for k,v in m.items()} if m else None) for t,m in res.items()}
ok=all(res.values())
if ok:
    d1=res['p372_r1_E3']['pooled']['errors']-res['p372_r1_2449']['pooled']['errors']; d2=res['p372_r2_E3']['pooled']['errors']-res['p372_r2_2449']['pooled']['errors']
    g['paired_delta_E3_minus_2449']={'r1':d1,'r2':d2}; g['paired_check_le_plus30']=(d1<=30 and d2<=30)
rc={t:int(open(O/f'{t}.rc').read()) for t in ('p372_r1_2449','p372_r1_E3','p372_r2_E3','p372_r2_2449','runtime2118_E3') if (O/f'{t}.rc').exists()}
g['replay_rc']=rc; g['all_replays_complete']=all(v==0 for v in rc.values()) and len(rc)==5
w=int(open(O/'runtime2118_E3.wall').read()) if (O/'runtime2118_E3.wall').exists() else None
g['runtime2118_wall_seconds']=w; g['runtime2118_rtf_h100']=(w/46170) if w else None; g['runtime_check_lt_3600']=(w is not None and w<3600)
g['technical_pass']=bool(ok and g.get('paired_check_le_plus30') and g['all_replays_complete'] and g['runtime_check_lt_3600'])
(O/'GATES.aggregate.json').write_text(json.dumps(g,indent=1)+'\n'); print(json.dumps(g))
EOF
