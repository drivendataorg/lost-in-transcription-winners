# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Decode a set of models on our local evaluation panels and score them (the "native" evaluation).

"Native" means that the inference code runs directly on the evaluation machine's GPU (MDC7, an H100)
rather than inside the official competition container. For every panel, repeat and model - one "case" -
the script sets up a small run directory, has the model decoded, scores the predictions with the
organisers' scoring script and saves the counts.

The script was first written for an earlier experiment called E3 (a continuation of the 3006 weights on
the Errington v3 rows); that is where the "E3" and "e3" in some path names come from. eval_E.sh uses it for
arm E, the pipeline behind submission id-3228, with two models: cand (the arm E "soup", the uniform average
of its three seeds) and c2s2 (the reference: C2s2, the three-seed soup of the earlier submission 3006).

Panels, called "views" in the code
  panel372  the 372 clips of the development set; decoded --repeats times per model
  other512  512 clips of TTS-voice audio from two MDC dialect corpora (Bojonegoro and Semarang); decoded
            --repeats times per model
  betawi    the 250-clip held-out Betawi panel; decoded once per model
On even-numbered repeats the models are decoded in reverse order, so two models and two repeats give the
order A-B-B-A.

How a case is decoded
  The inference code is the template of submission 2449, the earlier submission whose payload every later
  zip reuses: main.py, asr_engine.py and the second model, model_ind. All three are pinned by hash; the
  pins of main.py and asr_engine.py match the copies in submission_src/. An evaluation library on the
  machine does the decoding: run_decode for panel372 (decode plus scoring) and run_decode_generic for the
  other panels (decode only; generic_score below does the scoring). The library selects the model under
  test for each case through the template's LIT_MODEL override and runs the template with the Python of our
  "parity" environment, which mirrors the package versions of the official runtime.

Safeguards
  * Both GPU lock files of the machine are held for the whole run. They are taken without waiting, so the
    run fails at once if another job holds one of them. The GPU must also be idle at the start.
  * Before the first decode, hash pins are checked for the scoring script, the panel372 and other512
    fixtures, the Betawi fixture (when that view is requested), the panel372 metadata and the inference
    template. Each panel's row count (372, 512 and 250 rows) is checked just before that panel is decoded.
  * A case that already has a score file is skipped, so a second run with the same --run-id only decodes
    what is missing.

Reads   the fixtures, reference transcripts, template and scoring script staged under BASE (a RAM disk),
        the Betawi files next to it, the model folders named in --models, and the evaluation library
Writes  work/arm_E/results/<run-id>/
          <view>_r<repeat>_<model>.score.json                     counts and metadata of one case
          STATUS.aggregate.json                                   progress, model hashes, final status
          private/<view>_r<repeat>_<model>.perclip.private.json   word errors per clip (numbers only)
          failure.private.txt                                     the traceback, if the run failed
        The predictions themselves stay in the run directories on the RAM disk (BASE/cases/<run-id>/).

Usage
  python run_cases_E.py --models name=/path[,name=/path...] --run-id ID [--repeats 2] [--views panel372,other512]
  eval_E.sh runs it with
  --models cand=<soup>,c2s2=<reference> --repeats 2 --views panel372,other512,betawi --run-id e_arm

Please read this file as a record of how the step ran on our own machines: host names and paths are
placeholders, and it relies on fixtures, lock files and an evaluation library that live on those machines.
The README (sections 4 to 6) gives the portable commands for training, packaging and inference.
"""
from pathlib import Path
import argparse, csv, datetime, fcntl, hashlib, importlib.util, json, math, os, shutil, subprocess, sys, time, traceback

REPO = Path(os.environ.get('LIT_REPO', os.path.expanduser('~/mozilla-data-collective-competition')))
# BASE is the staging area on the RAM disk: fixtures, the inference template and the per-case run directories.
BASE = Path('/dev/shm/errpost')
RESULTS = REPO / 'work/arm_E/results'
GPU = None  # the GPU's UUID; main() fills it in from nvidia-smi (the machine has a single GPU)
PY = os.path.expanduser('~/venv-parity/bin/python')
CASE_CAP = 1800  # not referenced further down in this file
# The name under which generic_score files the whole-view totals. main() sets it to the view being scored.
VIEW_NAME = ['other512']


def sha(p):
    """Return the sha256 hex digest of a file, read in 4 MiB blocks."""
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def module(name, path):
    """Import a Python source file by its path and return the module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save(path, value):
    """Write `value` as JSON to `path`: into a .tmp file first, which is then moved into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def utc():
    """Return the current time in UTC, in ISO 8601 format."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def hst():
    """Return the current time in Hawaii (UTC-10), formatted as 'YYYY-MM-DDTHH:MM:SS HST'."""
    return datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=-10))
    ).strftime('%Y-%m-%dT%H:%M:%S HST')


def generic_score(output, reference, groups, scorer, EVAL):
    """Score one predictions file for a view other than panel372 (other512 or betawi).

    Returns one entry for the whole view, named after the view, and one entry per `source` value found in
    the groups file. Each entry holds the number of clips, the reference words, the word errors with their
    breakdown (substitutions, deletions, insertions) and the WER.

    The counts come from jiwer, on text normalised with the official scorer's normalize_text. The WER comes
    from the official scorer's own function. The assert requires the two to agree (errors / words == WER),
    which is what the "official_metric_parity" flag in the result stands for.
    """
    import numpy as np, jiwer
    predictions = EVAL.aligned(reference, EVAL.rows(output))
    src = {r['audio_filename']: r['source'] for r in groups}

    # Row indices per group: the whole view first, then one list per source.
    views = {VIEW_NAME[0]: list(range(len(reference)))}
    for i, r in enumerate(reference):
        views.setdefault(src[r['audio_filename']], []).append(i)

    result = {}
    for name, ii in views.items():
        refs = [reference[i]['transcript'] for i in ii]
        hyps = [predictions[i] for i in ii]
        count = jiwer.process_words(
            [scorer.normalize_text(x) for x in refs],
            [scorer.normalize_text(x) for x in hyps]
        )
        words = count.hits + count.substitutions + count.deletions
        errors = count.substitutions + count.deletions + count.insertions
        value = float(scorer._word_error_rate(
            np.asarray(hyps, dtype=object).reshape(-1, 1),
            np.asarray(refs, dtype=object).reshape(-1, 1),
            scorer.normalize_text
        ))
        assert words > 0 and math.isclose(value, errors / words, abs_tol=1e-12, rel_tol=0), \
            'official_count_parity'
        result[name] = {
            'clips': len(ii), 'reference_words': words, 'errors': errors,
            'substitutions': count.substitutions, 'deletions': count.deletions,
            'insertions': count.insertions, 'wer': value, 'official_metric_parity': True
        }
    return result


def per_clip_errors(output, reference, scorer, EVAL):
    """Return {audio file name: word errors} for one predictions file.

    decide_E.py uses these per-clip numbers to see how much of the difference between two models sits in a
    few clips. Only counts are returned, never text.
    """
    import jiwer
    predictions = EVAL.aligned(reference, EVAL.rows(output))
    out = {}
    for r, h in zip(reference, predictions):
        c = jiwer.process_words([scorer.normalize_text(r['transcript'])], [scorer.normalize_text(h)])
        out[r['audio_filename']] = c.substitutions + c.deletions + c.insertions
    return out


def main():
    """Run every requested case and keep STATUS.aggregate.json up to date along the way.

    Errors raised inside the `try` block (a lock that is already held, a pin that does not match, a decode
    that fails) are caught there. The traceback goes to failure.private.txt, the status becomes "failed"
    with the error class, and the function still ends by printing the final status as one line of JSON.
    """
    global GPU
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True, help='name=/path,name=/path')
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--views', default='panel372,other512')
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()

    # Files created from here on are readable by the current user only.
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')

    # Identify the GPU by its UUID (the first one nvidia-smi lists).
    q = subprocess.run(
        ['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'],
        capture_output=True, text=True, check=True
    )
    GPU = q.stdout.strip().splitlines()[0].strip()

    models = dict(kv.split('=', 1) for kv in a.models.split(','))
    views = a.views.split(',')

    # The evaluation library is loaded straight from its file on this machine. It supplies the decode
    # functions (run_decode, run_decode_generic) and the helpers used below (rows, aligned, import_file,
    # gpu_status, cleanup).
    EVAL = module('errpost_eval', REPO / 'work/arm_E3/code/evaluation_library.py')

    run_root = BASE / 'cases' / a.run_id
    status_path = RESULTS / a.run_id / 'STATUS.aggregate.json'
    state = {
        'status': 'starting', 'started_utc': utc(), 'started_hst': hst(), 'run_id': a.run_id,
        'completed': [], 'host': os.uname().nodename, 'gpu_uuid': GPU
    }
    leases = []
    try:
        # Take both GPU locks without waiting, then make sure that nothing else is using the GPU.
        for rel in ['work/gpu_horizon.lock', 'work/wer_coordination/gpu_horizon.lock']:
            lease = (REPO / rel).open('a+b')
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            leases.append(lease)
        used, pids = EVAL.gpu_status(GPU)
        assert not pids and used < 1000, 'gpu_busy'

        # Record the sha256 of every model's weight file in the status.
        full = {n: sha(Path(p) / 'model.safetensors') for n, p in models.items()}
        state.update(status='decoding', model_sha256=full, locks_held=2)
        save(status_path, state)

        # Load the organisers' scoring script and check it against its pinned sha256.
        scorer = EVAL.import_file('errpost_official_scorer', BASE / 'fixtures/metadata/official_score.py')
        assert sha(BASE / 'fixtures/metadata/official_score.py') == \
            '0009174e27522d644cedbc5fce597864e8a40cba2f021edf25a3b103d08895e3', 'frozen_scorer_pin'

        # Check the other pinned inputs against the copies staged on this machine. Each pin is the first
        # 16 hex digits of a sha256: of the file itself or, for a folder, of its file listing (see tree16).
        PINS = {
            'panel372_tree': '7181f309f105fc9a', 'other512_tree': 'ba4d187a76a460f8',
            'eval_tsv': 'bd0621c2eebc0d2d', 'ground_truth': '8857456d9b1f4afc',
            'main_py': 'bcce26409bf18fe7', 'asr_engine_py': '339bfb2fbcd0c8f4',
            'model_ind_tree': '4f85984e7d532214'
        }

        def tree16(d):
            """Fingerprint a folder: the sha256 of the `sha256sum` listing of its files (sorted by path),
            cut to the first 16 hex digits."""
            import subprocess as sp
            return sp.run(
                "find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-16",
                shell=True, cwd=d, capture_output=True, text=True, check=True
            ).stdout.strip()

        assert tree16(BASE / 'fixtures/panel372') == PINS['panel372_tree'], 'panel372_fixture_pin'
        assert tree16(BASE / 'fixtures/other512') == PINS['other512_tree'], 'other512_fixture_pin'
        if 'betawi' in views:
            assert tree16(Path('/dev/shm/e3_betawi/fixture')) == '93e78929fba280ab', \
                'betawi_fixture_pin'
        assert tree16(BASE / 'template/model_ind') == PINS['model_ind_tree'], 'model_ind_pin'
        assert sha(BASE / 'fixtures/metadata/eval.tsv')[:16] == PINS['eval_tsv'] \
            and sha(BASE / 'fixtures/metadata/eval_ground_truth.csv')[:16] == PINS['ground_truth'], \
            'metadata_pin'
        assert sha(BASE / 'template/main.py')[:16] == PINS['main_py'] \
            and sha(BASE / 'template/asr_engine.py')[:16] == PINS['asr_engine_py'], 'template_pin'
        state['input_pins'] = PINS

        # For each view: the fixture folder that is decoded, the reference transcripts, the grouping file
        # and the number of times the view is decoded.
        fixtures = {
            'panel372': {
                'fixture': BASE / 'fixtures/panel372',
                'reference': BASE / 'fixtures/metadata/eval_ground_truth.csv',
                'groups': BASE / 'fixtures/metadata/eval.tsv',
                'repeats': a.repeats
            },
            'other512': {
                'fixture': BASE / 'fixtures/other512/fixture',
                'reference': BASE / 'fixtures/other512/reference.csv',
                'groups': BASE / 'fixtures/other512/groups.csv',
                'repeats': a.repeats
            },
            'betawi': {
                'fixture': Path('/dev/shm/e3_betawi/fixture'),
                'reference': Path('/dev/shm/e3_betawi/private/references.csv'),
                'groups': Path('/dev/shm/e3_betawi/private/groups.csv'),
                'repeats': 1
            },
        }
        for view in views:
            fx = fixtures[view]
            reference = EVAL.rows(fx['reference'])
            groups = EVAL.rows(fx['groups'], '\t' if str(fx['groups']).endswith('.tsv') else ',')

            # The panels are frozen, so check the expected number of rows (and, for panel372, the total of
            # 17,485 reference words after the scorer's text normalisation).
            if view == 'panel372':
                assert len(reference) == 372 and len(groups) == 372, 'frozen_372_rows'
                assert sum(
                    len(scorer.normalize_text(r['transcript']).split()) for r in reference
                ) == 17485, 'frozen_17485_words'
            elif view == 'betawi':
                assert len(reference) == 250 and len(groups) == 250, 'frozen_250_rows'
            else:
                assert len(reference) == 512 and len(groups) == 512, 'frozen_512_rows'

            for repeat in range(1, fx['repeats'] + 1):
                # Odd repeats decode the models in the order given, even repeats in reverse (A-B-B-A).
                order = list(models.items()) if repeat % 2 == 1 else list(models.items())[::-1]
                for name, path in order:
                    tag = f'{view}_r{repeat}_{name}'

                    # A case that already has a score file is noted as cached and skipped.
                    if (RESULTS / a.run_id / f'{tag}.score.json').exists():
                        state['completed'].append({'tag': tag, 'cached': True})
                        continue

                    # Build a fresh run directory for this case: links to the inference template and to
                    # the view's fixture. The predictions will be written under its private/ folder.
                    run = run_root / tag
                    if run.exists():
                        shutil.rmtree(run)
                    (run / 'template').mkdir(parents=True)
                    for item in ('main.py', 'asr_engine.py', 'model_ind'):
                        os.symlink(BASE / 'template' / item, run / 'template' / item)
                    (run / 'private').mkdir()
                    os.symlink(fx['fixture'], run / 'private/fixture')
                    EVAL.RUN = run
                    cfg = {'gpu_uuid': GPU, 'python': PY, 'no_activity_failure_seconds': 1800}
                    state['current'] = tag
                    save(status_path, state)

                    # Decode. For panel372 the library decodes and scores in one call. Its scoring is
                    # specific to that panel, so the other views are decoded with run_decode_generic and
                    # scored here with generic_score. The library's cleanup runs in every case.
                    try:
                        if view == 'panel372':
                            score = EVAL.run_decode(
                                tag, None, name, Path(path), {'model_sha256': full[name]}, cfg, None, leases,
                                reference, groups, scorer
                            )
                        else:
                            VIEW_NAME[0] = view
                            score = EVAL.run_decode_generic(
                                tag, name, Path(path), {'model_sha256': full[name]}, cfg, leases
                            )
                            score['metrics'] = generic_score(
                                run / 'private/predictions' / f'{tag}.csv', reference, groups, scorer, EVAL
                            )
                    finally:
                        EVAL.cleanup()

                    # Save the per-clip error counts in a private file (numbers keyed by file name; they
                    # are never printed). The score file records that file's sha256, which ties the two
                    # together.
                    pred = run / 'private/predictions' / f'{tag}.csv'
                    pc = per_clip_errors(pred, reference, scorer, EVAL)
                    pcp = RESULTS / a.run_id / 'private' / f'{tag}.perclip.private.json'
                    save(pcp, pc)
                    score['per_clip_errors_sha256'] = sha(pcp)

                    # Add the case's details and save the score file. runtime_scope is a fixed label: this
                    # was a native decode on the evaluation machine, not a run in the official container.
                    score.update(
                        case=name, repeat=repeat, view=view, run_id=a.run_id, finished_hst=hst(),
                        runtime_scope='native same-host MDC7 H100 (Fleet delta8400 method); not official container'
                    )
                    save(RESULTS / a.run_id / f'{tag}.score.json', score)

                    # Update the status with the case's error counts and its elapsed time.
                    state['completed'].append({
                        'tag': tag,
                        'errors': {k: v['errors'] for k, v in score['metrics'].items()},
                        'elapsed_seconds': round(score['elapsed_seconds'], 1)
                    })
                    save(status_path, state)
        state.update(status='complete', finished_utc=utc(), finished_hst=hst(), current=None)
    except BaseException as e:
        # Whatever went wrong: clean up, keep the traceback in a private file and record the error class
        # in the status (for a failed assert, also its short code such as 'gpu_busy').
        EVAL.cleanup()
        (RESULTS / a.run_id).mkdir(parents=True, exist_ok=True)
        (RESULTS / a.run_id / 'failure.private.txt').write_text(traceback.format_exc())
        state.update(
            status='failed', error_class=type(e).__name__,
            error_code=str(e)[:80] if isinstance(e, AssertionError) else None
        )
    finally:
        # In every case: release the locks and write the final status.
        for lease in reversed(leases):
            lease.close()
        state['locks_released_utc'] = utc()
        save(status_path, state)
    print(json.dumps({'status': state['status']}))


if __name__ == '__main__':
    main()
