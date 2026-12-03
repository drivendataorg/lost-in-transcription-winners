# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Build the training lists for one seed of "arm E", the pipeline behind submission id-3228.

Arm E adds one short training epoch between the broad first stage (stage 1) and the final focus epoch
(stage 2). That extra epoch is called stage 1b, or the "breadth insert". This script prepares the input
lists for both remaining epochs.

Writes, in OUT_DIR (created if needed):
  stage1b.tsv                     the stage-1b manifest: every Errington v3 row (field recordings with
                                  repaired transcripts), every Lumajang-ASR row, and an equally large
                                  "replay" sample of the stage-1 training rows
  stage2_manifests.txt            the paths of the 16 focus-epoch manifests, one per line
  STAGE_MANIFESTS.aggregate.json  a summary: row counts, replay rows per source, sha256 hashes

The same summary is printed to stdout as one JSON line. It holds counts and hashes only, no rows, and the
runner run_E.sh stores that line as a receipt (a small record a step leaves behind when it finishes).

Usage:
  build_stage_manifests.py SEED OUT_DIR --stage1-dir DIR --errington TSV --lumajang TSV
                           [--errington-prefix PREFIX] [--lumajang-clips DIR]
                           [--expect-errington N] [--expect-lumajang N]

  SEED                integer seed of the replay sample
  --stage1-dir        directory with the 36 stage-1 manifests, named B_stage1_*.tsv (the replay pool), and the
                      16 focus manifests, named B_focus_*.tsv. The order and row counts of the stage-1
                      manifests are listed in pipelines/stage1_curriculum/STAGE1_C2_MANIFESTS.json.
  --errington         manifest with the 1,954 Errington v3 rows
  --errington-prefix  optional: use only the rows of --errington whose clip path lies under this directory.
                      On the team's hosts the input was a per-seed candidate manifest from another of the
                      team's experiments, and this option selected the rows under the Errington audio
                      directory.
  --lumajang          manifest with the 1,849 Lumajang-ASR rows
  --lumajang-clips    optional: look each Lumajang clip up by file name in this directory instead of using
                      the path given in the manifest
  --expect-errington  number of Errington rows to require (default 1954, the count of our run)
  --expect-lumajang   number of Lumajang-ASR rows to require (default 1849, the count of our run); a fresh
                      preparation of the corpus can differ by a few rows

Environment:
  ARM_E_REPLAY_OVERRIDE  optional root directory, tried for replay audio that is not at its listed path
                         (see the replay step below)

Every manifest is a tab-separated file with a header line; the script uses the columns clip and text. It
checks its inputs as it goes and stops with an assertion if a row count, a file count or an audio file is
not as expected.

How the replay rows are drawn: the rows of the 36 B_stage1_*.tsv files are concatenated in sorted file-name
order, and random.Random(SEED).sample(range(len(pool)), 1954 + 1849) picks the row indices. On the team's
hosts the pool had 173,541 rows.

All input locations are command-line options, so the script runs anywhere. run_E.sh, the record of how
training ran on the team's machines, calls it with SEED and OUT_DIR only, because there the input
locations were set inside the script; the README shows the full command.
"""
import argparse, csv, hashlib, json, os, random, sys
from pathlib import Path

# ---- Command line ----
ap = argparse.ArgumentParser()
ap.add_argument('seed', type=int)
ap.add_argument('out')
ap.add_argument('--stage1-dir', required=True)
ap.add_argument('--errington', required=True)
ap.add_argument('--errington-prefix', default=None)
ap.add_argument('--lumajang', required=True)
ap.add_argument('--lumajang-clips', default=None)
ap.add_argument('--expect-errington', type=int, default=1954)
ap.add_argument('--expect-lumajang', type=int, default=1849)
a = ap.parse_args()

seed = a.seed
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

MAN = Path(a.stage1_dir)        # holds the B_stage1_*.tsv and B_focus_*.tsv manifests
cand = Path(a.errington)        # Errington manifest
ERR_DIR = a.errington_prefix    # optional path prefix that selects the Errington rows
LUM_DIR = Path(a.lumajang_clips) if a.lumajang_clips else None    # optional directory of Lumajang clips
lum_src = Path(a.lumajang)      # Lumajang-ASR manifest


# ---- Small helpers ----
def rows(p):
    """Read a tab-separated manifest with a header line; return its rows as a list of dictionaries."""
    with open(p, encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def write(p, rs):
    """Write rows as a two-column manifest (clip, text): tab-separated, with a header line."""
    with open(p, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['clip', 'text'])
        for r in rs:
            w.writerow([r['clip'], r['text']])


def sha(p):
    """Return the sha256 of a file as a hex string."""
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


# ---- 1. Errington v3 rows ----
# Take the rows under the Errington audio directory, or every row if no prefix was given.
# There must be exactly 1,954 of them, and each audio file must exist.
err = [r for r in rows(cand) if ERR_DIR is None or r['clip'].startswith(ERR_DIR.rstrip('/') + '/')]
assert len(err) == a.expect_errington, ('errington_rows', len(err))
assert all(os.path.exists(r['clip']) for r in err), 'errington_audio_missing'

# ---- 2. Lumajang-ASR rows ----
# With --lumajang-clips each clip is looked up by file name in that directory; otherwise the path in the
# manifest is used as it is. There must be exactly 1,849 rows, each with its audio file in place.
lum = []
for r in rows(lum_src):
    p = (LUM_DIR / os.path.basename(r['clip'])) if LUM_DIR else Path(r['clip'])
    assert p.exists(), ('lumajang_missing', p.name[:8])
    lum.append({'clip': str(p), 'text': r['text']})
assert len(lum) == a.expect_lumajang, ('lumajang_rows', len(lum))

# ---- 3. Replay sample of the stage-1 data ----
# The pool is every row of the 36 stage-1 manifests, read in sorted file-name order. These manifests are
# the broad training mix of "C2", the two-stage curriculum behind the earlier submission 3006. Every
# listed row is a candidate, including the voice-note channel copies of the clean corpora. Each row
# remembers which file it came from, for the summary.
breadth = []
files = sorted(MAN.glob('B_stage1_*.tsv'))
assert len(files) == 36, ('stage1_manifests', len(files))
for f in files:
    for r in rows(f):
        breadth.append({'clip': r['clip'], 'text': r['text'], 'src': f.name})

# Draw as many replay rows as there are new rows (1,954 + 1,849 = 3,803), without repeats, using a
# generator seeded with SEED. Sorting the drawn indices keeps the replay rows in pool order.
n = len(err) + len(lum)
rng = random.Random(seed)
idx = sorted(rng.sample(range(len(breadth)), n))
rep = [breadth[i] for i in idx]

# Optional fallback for replay audio that is not at its listed path on this machine. If the environment
# variable ARM_E_REPLAY_OVERRIDE names a root directory and the file exists at <root><listed path>, the row
# is pointed there. On the team's hosts that root held identical, hash-named originals copied from another
# host. After this step every replay audio file must exist.
OVR = os.environ.get('ARM_E_REPLAY_OVERRIDE')
overridden = 0
for r in rep:
    if not os.path.exists(r['clip']) and OVR and os.path.exists(OVR + r['clip']):
        r['clip'] = OVR + r['clip']
        overridden += 1
missing = [r['clip'] for r in rep if not os.path.exists(r['clip'])]
assert not missing, ('replay_audio_missing', len(missing))

# The stage-1b manifest: Errington rows, then Lumajang rows, then the replay rows.
mixed = err + lum + [{'clip': r['clip'], 'text': r['text']} for r in rep]
write(out / 'stage1b.tsv', mixed)

# ---- 4. Stage 2 (the focus epoch) ----
# Stage 2 trains on the 16 manifests of the "champion focus recipe", the focus-epoch recipe of the team's
# earlier best single model, exactly as they are. Nothing is rebuilt here: only their paths are written
# down, in sorted file-name order, and the trainer reads the files directly.
focus = sorted(MAN.glob('B_focus_*.tsv'))
assert len(focus) == 16, ('focus_manifests', len(focus))
(out / 'stage2_manifests.txt').write_text('\n'.join(str(f) for f in focus) + '\n')

# ---- 5. Summary (counts and hashes only) ----
from collections import Counter
agg = {
    'seed': seed,
    'errington_rows': len(err),
    'lumajang_rows': len(lum),
    'replay_rows': len(rep),
    'replay_paths_overridden': overridden,
    'breadth_pool_rows': len(breadth),
    # Replay rows per source manifest, most frequent first. The label is the part of the file name after
    # its third underscore (or after its last one, for shorter names), without the ".tsv" ending.
    'replay_by_source': dict(
        Counter(r['src'].split('_', 3)[-1].replace('.tsv', '') for r in rep).most_common()
    ),
    'stage1b_rows': len(mixed),
    'stage1b_sha256': sha(out / 'stage1b.tsv'),
    'focus_manifests': len(focus),
    # Total rows of the 16 focus manifests as listed, and one sha256 over their bytes joined in list order.
    'focus_rows_nominal': sum(len(rows(f)) for f in focus),
    'focus_concat_sha256': hashlib.sha256(b''.join(Path(f).read_bytes() for f in focus)).hexdigest()
}

# Save the summary next to the manifests and print it as one line for the caller.
json.dump(agg, open(out / 'STAGE_MANIFESTS.aggregate.json', 'w'), indent=1)
print(json.dumps(agg))
