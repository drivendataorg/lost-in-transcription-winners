# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Assemble the stage-1b `final` model directory from the trainer's end-of-training checkpoint.

Stage 1b is the short "breadth insert" epoch of arm E, the pipeline behind submission id-3228. The trainer
finishes a run by writing a checkpoint and then a `final` directory. This script is for the case where
that final save runs out of space on the RAM disk (/dev/shm). The checkpoint's weight files are written by
the same save routine at the same training step, so the script checks them and turns them into `final`.

Usage:
  salvage_stage1b.py SEED

Reads:
  /dev/shm/E/SEED/stage1b/checkpoint-*   the trainer's checkpoint (the last one in sorted order is used)
  /dev/shm/E/SEED/parent/stage1          the stage-1 model that stage 1b started from (the "parent")

Writes:
  /dev/shm/E/SEED/stage1b/final          the assembled model directory (the checkpoint itself is removed)
  work/arm_E/receipts/SEED/stage1b.receipt.aggregate.json, under the team's repository directory
                                         a receipt (a small record of the step): tensor count, data type,
                                         file list and the sha256 of both weight files

It also prints a one-line summary with the first 12 characters of each hash.

Please read this file as a record of how the step ran on our own machines: its locations are fixed to
their layout, and the paths are placeholders. With enough free space for the trainer's final save the
step is not needed; the README (sections 4 and 7) gives the portable training commands and the disk
space to keep free.
"""
import json, os, shutil, sys, hashlib
from pathlib import Path
import torch
from safetensors import safe_open

# ---- Locations on the training host ----
# W is the seed's work directory on the RAM disk, O the stage-1b output directory, P the parent model,
# and RC the directory where this seed's receipts are kept.
seed = sys.argv[1]
W = Path(f'/dev/shm/E/{seed}')
O = W / 'stage1b'
P = W / 'parent/stage1'
RC = Path(os.environ.get('LIT_REPO', os.path.expanduser('~/mozilla-data-collective-competition'))) / f'work/arm_E/receipts/{seed}'
RC.mkdir(parents=True, exist_ok=True)

# ---- 1. Find the checkpoint and its two weight files ("shards") ----
# The last checkpoint directory in sorted name order is used. It must hold exactly two weight files.
ck = sorted(O.glob('checkpoint-*'))[-1]
shards = sorted(ck.glob('model-*.safetensors'))
assert len(shards) == 2, ('shards', len(shards))

# ---- 2. Check the weights ----
# Each shard must have a same-named file of the same size in the parent model.
for s in shards:
    ps = P / s.name
    assert ps.exists() and ps.stat().st_size == s.stat().st_size, ('shard_size_mismatch', s.name)

# Read every tensor once: count them, note their data types, and look for NaN or infinite values.
n = 0
finite = True
dtypes = set()
for s in shards:
    with safe_open(str(s), framework='pt') as f:
        for k in f.keys():
            t = f.get_tensor(k)
            n += 1
            dtypes.add(str(t.dtype))
            if not torch.isfinite(t).all():
                finite = False
assert finite, 'non_finite'
assert dtypes == {'torch.float32'}, ('dtype', dtypes)

# The checkpoint must also hold the shard index and the two model config files.
assert (ck / 'model.safetensors.index.json').exists() and (ck / 'config.json').exists() \
    and (ck / 'generation_config.json').exists()

# ---- 3. Build `final` ----
# Start from an empty directory, removing any earlier `final`.
final = O / 'final'
if final.exists():
    shutil.rmtree(final)
final.mkdir()

# Move the configs, the index and the weights out of the checkpoint. A rename stays on the RAM disk and
# copies nothing.
for name in ['config.json', 'generation_config.json', 'model.safetensors.index.json'] \
        + [s.name for s in shards]:
    os.rename(ck / name, final / name)

# Copy the tokenizer and audio-preprocessor files from the parent model, the model stage 1b started from.
for name in [
    'added_tokens.json', 'merges.txt', 'normalizer.json', 'preprocessor_config.json',
    'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json'
]:
    shutil.copy2(P / name, final / name)

# Delete what is left of the checkpoint (the optimizer state, for one).
shutil.rmtree(ck)


def sha(p):
    """Return the sha256 of a file as a hex string, reading it in 4 MiB blocks."""
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---- 4. Receipt ----
# Same file name as the stage-1b receipt that run_E.sh writes. The 'reason' entry is a fixed text that
# describes the case this script is for.
rec = {
    'stage': 'stage1b',
    'seed': int(seed),
    'host': os.uname().nodename,
    'assembled_from_checkpoint': ck.name,
    'reason': 'final save hit ENOSPC on /dev/shm after 238/238 updates; checkpoint model shards are written by the same trainer.save_model routine at the same step',
    'tensors': n,
    'dtype': sorted(dtypes),
    'finite': finite,
    'files': sorted(p.name for p in final.iterdir()),
    'shards_sha256': {s.name: sha(final / s.name) for s in shards},
    'final': str(final)
}
json.dump(rec, open(RC / 'stage1b.receipt.aggregate.json', 'w'), indent=1)

# Short summary for the terminal: a few receipt fields and the start of each hash.
print(
    json.dumps(
        {k: rec[k] for k in ('seed', 'host', 'assembled_from_checkpoint', 'tensors', 'dtype', 'finite')}
    ),
    {k: v[:12] for k, v in rec['shards_sha256'].items()}
)
