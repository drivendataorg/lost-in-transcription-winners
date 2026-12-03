# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# model_integrity.py - small integrity helpers that the curriculum controller (train_controller.py) imports.
# It has no command line of its own. Like the controller, it is the record of how the curriculum ran on the
# team's machines; the README gives the portable command.
#
# What you will find below:
#   sha(path)                    sha256 of one regular file, read in 4 MiB blocks. It refuses symlinks and checks
#                                that the file did not change (inode, size, mtime) while it was being read.
#   inspect_model(directory)     checks the final model a training stage saved before anything is built on it:
#                                config, preprocessor and tokenizer files are present; the config keeps the output
#                                projection tied to the decoder embeddings; every tensor is finite; there are
#                                exactly 1,259 stored tensors (1,260 counting the tied projection), all FP32, the
#                                precision the trainer saves in (reported as "native_save_dtype"). It returns a
#                                short report: the sha256 of every file, the total size, the tensor counts and a
#                                sha256 of the tensor names, dtypes and shapes.
#   verify_files(directory, expected)   true when a directory holds exactly the expected files with the expected
#                                sha256 values; used to check copies of a saved model.
#   fsync_tree(directory)        flushes every file of a model directory, and the directory itself, to disk.
#
# Everything here runs on the CPU and only reads the model files.
#
# The text below the marker is byte for byte the file that ran: remove everything down to and including the
# marker line and its sha256 equals the value recorded for "model_integrity.py" in controller_config.json (in
# this folder).
# ---- The text below this line is unchanged from the run. ----
"""CPU-only native final-weight inspection and durable-copy helpers."""
from pathlib import Path
import hashlib
import json
import os


def sha(path):
    path = Path(path)
    assert path.is_file() and not path.is_symlink()
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    after = path.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
    return h.hexdigest()


def inspect_model(directory):
    import torch
    from safetensors import safe_open
    directory = Path(directory).resolve(strict=True)
    assert (directory/'config.json').is_file()
    assert (directory/'preprocessor_config.json').is_file()
    assert (directory/'tokenizer_config.json').is_file()
    assert json.loads((directory/'config.json').read_text()).get('tie_word_embeddings', True) is True
    tensors = {}
    tied = {}
    for file in sorted(directory.glob('*.safetensors')):
        with safe_open(file, framework='pt', device='cpu') as source:
            for key in source.keys():
                assert key not in tensors
                value = source.get_tensor(key)
                assert bool(torch.isfinite(value).all()), 'nonfinite_saved_weights'
                tensors[key] = {'dtype': str(value.dtype), 'shape': list(value.shape)}
                if key in ('proj_out.weight','model.decoder.embed_tokens.weight'):
                    tied[key] = value.clone()
    assert tensors and 'model.decoder.embed_tokens.weight' in tensors
    # HF safe serialization omits the tied projection; it is restored on load.
    if 'proj_out.weight' in tensors:
        assert tensors['proj_out.weight'] == tensors['model.decoder.embed_tokens.weight']
        assert torch.equal(tied['proj_out.weight'],tied['model.decoder.embed_tokens.weight'])
    logical = dict(tensors)
    logical.setdefault('proj_out.weight', logical['model.decoder.embed_tokens.weight'])
    assert len(tensors) == 1259 and len(logical) == 1260, 'unexpected_tensor_count'
    assert {v['dtype'] for v in tensors.values()} == {'torch.float32'}, 'native_precision_changed'
    files = {p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()}
    assert all(p.is_file() and not p.is_symlink() for p in directory.iterdir())
    return {'files_sha256': files, 'size_bytes': sum(p.stat().st_size for p in directory.iterdir()),
            'serialized_tensor_count': len(tensors), 'logical_tensor_count': len(logical),
            'native_save_dtype': 'torch.float32', 'all_finite': True,
            'tied_proj_out': 'serialized' if 'proj_out.weight' in tensors else 'HF_config_tie',
            'tensor_schema_sha256': hashlib.sha256(json.dumps(logical, sort_keys=True).encode()).hexdigest()}


def verify_files(directory, expected):
    directory = Path(directory)
    assert directory.is_dir() and not directory.is_symlink()
    assert {p.name for p in directory.iterdir()} == set(expected)
    return all(sha(directory/name) == digest for name,digest in expected.items())


def fsync_tree(directory):
    directory = Path(directory)
    for path in directory.iterdir():
        assert path.is_file() and not path.is_symlink()
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
