# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Run the two-stage training curriculum on one GPU host, one (arm, seed) job after another.

What it is for
    A training host gets a queue of (arm, seed) jobs. For each job this controller trains stage 1 (the
    breadth epoch, starting from the pinned openai/whisper-large-v3) and then stage 2 (the focus epoch,
    starting from that stage-1 result). Each stage is one epoch of the unchanged trainer,
    training/finetune_whisper.py, started through the wrapper native_entry.py. The controller looks after
    everything around the trainer:

    * Before a run: the code, the manifests and the audio files must be the pinned versions, the assigned
      H100 must be idle, and enough RAM, RAM disk (/dev/shm) and disk must be free.
    * During a run: it reads the wrapper's progress file every 10 seconds and stops the trainer on a
      non-finite loss, a stall, low resources or a stop request. There is no overall time limit; the
      budget is one epoch.
    * After a run: it inspects the saved weights, copies them from the RAM disk to durable storage (a disk
      on this host or a separate storage host), verifies the copy by SHA-256, and only then writes the
      stage's receipt, a small JSON record of hashes, counts and timings.
    * After a restart: stages that already have a valid receipt are skipped. A stage gets at most two
      attempts.

Words used below
    arm       A curriculum variant, C1 or C2; it selects the stage-1 manifest list. C2 is the two-stage
              curriculum behind submission 3006. Its stage 1 is also the stage 1 of submission id-3228,
              which continues from it with stage 1b (README.md, section 4). Its 36 stage-1
              manifests, which include 24 kbps Opus "voice-note channel" copies, are listed in
              STAGE1_C2_MANIFESTS.json. C1 has the same list without those copies.
    seed      23, 96 or 1337. Each seed is trained on its own; the three models are averaged later.
    champion  The focus-epoch recipe (16 manifests plus trainer flags) of the team's earlier best single
              model. Stage 2 is that recipe started from the stage-1 model; stage 1 uses the same flags.

What it reads
    --config            A JSON file with the host settings and the job queue (controller_config.json shows
                        the fields). It names the frozen-data JSON, which lists every manifest with its
                        SHA-256 and points to the list of audio files. The controller only checks
                        manifests and audio; the trainer is what reads them.
    control/<arm>.STOP  An optional marker file under the study directory. While it exists, no work is
                        started for that arm and a running trainer of that arm is stopped.

What it writes (under the study directory, STUDY)
    <arm>/<seed>/<stage>/attemptN/                the status files of one attempt and the trainer's log
    <arm>/<seed>/<stage>.receipt.aggregate.json   the stage receipt
    models/<arm>/<seed>/<stage>/                  the durable copy of the final model (on the storage
                                                  host, if the config names one)
    control/                                      the queue status of each host, and a failure record
                                                  for an arm whose job failed
    Files named *.aggregate.json are small status records, meant for reporting. Files named *.private.log
    hold the trainer's full output and the controller's tracebacks, and stay on the host. The trainer's
    own output directory is on the RAM disk, under the shm_root named in the config.

How to run it
    python train_controller.py --config CONFIG.json --config-sha256 SHA256 [--preflight]

    SHA256 is the hash of the config file. --preflight performs every start-up check, prints one "ready"
    line and exits. On the team's hosts the controller was started detached (tmux or nohup), once the
    host had been reserved for this work and its regular job queue paused.

Good to know
    This file documents how the step ran on the team's machines; host names and paths are placeholders.
    It expects that setup (repository layout, lock files, RAM disk, H100 GPUs). README.md, section 4,
    gives the portable command for stage 1.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid

# Helpers from model_integrity.py in this folder: sha() hashes one file, inspect_model() checks saved
# weights and returns their file hashes, verify_files() compares a directory with such a set of hashes,
# and fsync_tree() flushes a directory to disk.
from model_integrity import fsync_tree, inspect_model, sha, verify_files


# ---- Settings ----

# REPO is the working repository on a training host. STUDY is this curriculum's directory inside it:
# status files, receipts and the durable model copies live there.
REPO = Path(os.environ.get('LIT_REPO', os.path.expanduser('~/mozilla-data-collective-competition')))
STUDY = REPO/'work/stage1_curriculum'

# Timestamps in the status files are in Hawaii Standard Time (UTC-10).
HST = dt.timezone(dt.timedelta(hours=-10))

# SHA-256 values that three files in the host's repository must have before anything is trained: the
# champion focus recipe (its runner script), the trainer and the text normaliser.
PINNED = {
    'work/run_jpsbhv.sh': '572202c5d2c6bb1afb850701e90cdf22e6912f8517774affd585b86372dae56c',
    'training/finetune_whisper.py': '8ef0f20e430330569875bac587d45207b3e9b98d28b23c478ffccf48b313c30e',
    'training/text_norm.py': '63d72c55b987861d09b028ba164d92c2c65f6c366aff7b418a5f1db568791e3b'}

# Set to True by SIGTERM or SIGINT (see main). The queue loop and the watch loop check it.
STOP = False

# Free space in GiB that must remain on the disk holding STUDY. main() replaces this default with the
# value from the config.
ROOT_RESERVE_GIB = 24

# ssh options for the storage host: never prompt, accept known host keys only, and give up on a
# connection that stops answering.
SSH_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=20',
               '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6']


class StageFailure(RuntimeError):
    """A stage cannot continue. The message is a short failure code such as 'nonfinite_loss'.

    The code is written to the status files, and run_stage() uses it to decide whether to try again.
    """
    pass


# ---- Small helpers: time, JSON files, path checks ----

def now():
    """Current time as an ISO-8601 string in Hawaii Standard Time."""
    return dt.datetime.now(HST).isoformat()


def publish(path, value):
    """Write `value` to `path` as JSON without ever leaving a half-written file behind.

    The text goes to a uniquely named temporary file in the same directory and is flushed to disk. The
    temporary file is then renamed over `path`, and the directory is flushed too. NaN and infinity are
    refused (allow_nan=False), so every status file is strictly valid JSON.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.is_symlink()

    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(path):
    """Load a JSON file. It must be a regular file, not a symlink, and smaller than 128 MiB."""
    path = Path(path)
    assert path.is_file() and not path.is_symlink() and path.stat().st_size < 128*1024**2
    return json.loads(path.read_text())


def checked_inside(path, root):
    """Return `path` as a Path after checking that it really lies inside `root`.

    The path must be absolute, must have `root` among its parents, and must already be in resolved form
    (no symlinks and no ".." on the way). The controller calls this before it creates, fills or deletes a
    directory, and for files named in the config.
    """
    path, root = Path(path), Path(root)
    assert path.is_absolute() and root in path.parents and path.resolve(strict=False) == path
    return path


# ---- Processes and locks ----

def proc(pid):
    """Describe process `pid` from /proc/<pid>/stat, or return None if there is no such process.

    The start time and the boot id are kept so that live() can later tell this process apart from
    another one that happens to get the same pid.
    """
    try:
        text = (Path('/proc')/str(pid)/'stat').read_text()
        # Split what follows the "(command name)" field. Counting from 0: state, parent pid, process
        # group and session come first, 11 and 12 are user and system CPU ticks, and 19 is the start
        # time in clock ticks since boot.
        pieces = text[text.rfind(')')+2:].split()
        return {'pid': int(pid), 'state': pieces[0], 'ppid': int(pieces[1]),
                'pgid': int(pieces[2]), 'session': int(pieces[3]), 'start': int(pieces[19]),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                'cpu_ticks': int(pieces[11])+int(pieces[12])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def live(record):
    """True if the process saved in `record` (see proc) still exists as that same process, not a zombie."""
    current = proc(record['pid']) if record else None
    return bool(current and current['start'] == record['start']
                and current['boot_id'] == record.get('boot_id') and current['state'] != 'Z')


def stop_owned(child, record):
    """Stop the trainer that this controller started, if it is still running.

    The whole process group gets SIGTERM and up to 30 seconds to exit, then SIGKILL and 15 seconds more.
    Signalling the group reaches the trainer's worker processes as well. The assertion first confirms
    that the child leads its own group and session, which is how train_attempt() starts it.
    """
    if not child or not live(record):
        return
    current = proc(child.pid)
    assert current['pgid'] == child.pid == current['session']
    for sig, limit in ((signal.SIGTERM, 30), (signal.SIGKILL, 15)):
        if not live(record):
            break
        os.killpg(child.pid, sig)
        try:
            child.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            pass
    if child.poll() is None:
        raise StageFailure('owned_process_cleanup_failed')


def parent_death(parent):
    """Tie the trainer's life to the controller's.

    Called in the new child process, right before it becomes the trainer. prctl(1, SIGTERM) sets
    PR_SET_PDEATHSIG: the kernel sends the trainer SIGTERM if the controller dies. If the controller is
    already gone at this point, the child exits at once with status 97.
    """
    assert ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) == 0
    if os.getppid() != parent:
        os._exit(97)


def leases(paths):
    """Take an exclusive lock on each file in `paths` and return the open file descriptors.

    The locks are held for as long as the descriptors stay open. Nothing waits: if a lock is already held
    elsewhere, everything opened so far is closed and the error is passed on. Lock files are created if
    missing, and a symlink in place of a lock file is refused.
    """
    result = []
    try:
        for path in paths:
            descriptor = os.open(path, os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW, 0o600)
            result.append(descriptor)
            fcntl.flock(descriptor, fcntl.LOCK_EX|fcntl.LOCK_NB)
        return result
    except BaseException:
        for descriptor in result:
            os.close(descriptor)
        raise


# ---- Host checks: GPU, memory, disk ----

def gpu_check(gpu_uuid, idle=True):
    """Check the assigned GPU with nvidia-smi and return its uuid, name and total memory in MiB.

    The card with this uuid must exist and be an H100. With idle=True it must also have no compute
    process on it; otherwise the stage fails with 'assigned_gpu_busy'.
    """
    assert re.fullmatch(r'GPU-[0-9a-fA-F-]+', gpu_uuid)
    result = subprocess.run(
        ['nvidia-smi', '--id='+gpu_uuid, '--query-gpu=uuid,name,memory.total',
         '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=20)
    values = [item.strip() for item in result.stdout.strip().split(',')]
    assert values[0] == gpu_uuid and 'H100' in values[1], 'H100_required'

    if idle:
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader,nounits'],
            check=True, capture_output=True, text=True, timeout=20)
        if any(line.strip().endswith(gpu_uuid) for line in result.stdout.splitlines()):
            raise StageFailure('assigned_gpu_busy')
    return {'uuid': gpu_uuid, 'name': values[1], 'memory_total_mib': float(values[2])}


def resources(output):
    """Measure free memory and disk space, in GiB.

    The three values are the available RAM (MemAvailable in /proc/meminfo), the free space on the RAM disk
    (the file system holding `output`) and the free space on the disk holding STUDY.
    """
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        memory[key] = int(value.strip().split()[0])*1024
    return {'ram_available_gib': memory['MemAvailable']/2**30,
            'shm_free_gib': shutil.disk_usage(output).free/2**30,
            'root_free_gib': shutil.disk_usage(STUDY).free/2**30}


def check_resources(output, launch=False):
    """Return the resource measurements, or fail if any of them is below its floor.

    The floors for RAM and RAM disk are higher at launch than during training (see `limits`). The failure
    code is 'resource_budget_unavailable' at launch and 'resource_reserve_breached' during training.
    """
    item = resources(output)
    limits = {'ram_available_gib': 40 if launch else 12,
              'shm_free_gib': 12 if launch else 3,
              'root_free_gib': ROOT_RESERVE_GIB}
    if any(item[key] < value for key, value in limits.items()):
        raise StageFailure('resource_budget_unavailable' if launch else 'resource_reserve_breached')
    return item


# ---- Code and data checks ----

def verify_sources(config):
    """Check that the code on this host is exactly the code the config was written for.

    The three files in PINNED must match their hashes. Each controller file named in the config must
    match the hash given there, and the config must cover at least this script, the wrapper
    native_entry.py, model_integrity.py and base_model_pins.json (the file hashes of the base model).
    """
    for relative, digest in PINNED.items():
        assert sha(REPO/relative) == digest, 'champion_source_changed'
    for name, digest in config['controller_sources_sha256'].items():
        assert Path(name).name == name and sha(Path(__file__).parent/name) == digest
    assert {'train_controller.py', 'native_entry.py', 'model_integrity.py',
            'base_model_pins.json'} <= set(config['controller_sources_sha256'])


def verify_data(config):
    """Check that the training inputs are the frozen ones and return the frozen-data description.

    The frozen-data JSON lists the stage-1 manifests of each arm and the stage-2 manifests, each with its
    SHA-256, and points to two more files: the audio verification list (clip path, SHA-256, size) and
    this host's stat snapshot (size, modification time, device and inode of every clip). A clip whose
    current stat matches the snapshot is accepted as it is; any other clip is hashed again and must still
    have the recorded content.

    The returned dictionary gets one extra entry, '_audio_audit': how many clips were checked and how many
    of them had to be hashed again.
    """
    # The frozen-data file must have the SHA-256 given in the config and must name the pinned trainer and
    # text normaliser. Its stage-2 list must have 16 manifests, the size of the champion focus recipe.
    frozen_path = checked_inside(config['frozen_data'], STUDY)
    assert sha(frozen_path) == config['frozen_data_sha256']
    frozen = read(frozen_path)
    assert frozen['trainer_sha256'] == PINNED['training/finetune_whisper.py']
    assert frozen['normalizer_sha256'] == PINNED['training/text_norm.py']
    assert len(frozen['stage2']['manifests']) == 16

    # Every manifest a queued job will train on: stage 1 of each queued arm, plus stage 2.
    for arm in {item['arm'] for item in config['queue']}:
        for entry in frozen['stage1'][arm]['manifests']+frozen['stage2']['manifests']:
            assert sha(entry['path']) == entry['sha256'], 'frozen_manifest_changed'

    # The audio verification list and the stat snapshot must have their recorded hashes, the snapshot
    # must refer to that list, and both must cover the same number of clips, each listed once.
    audio = frozen['audio_verification']
    assert sha(audio['path']) == audio['sha256']
    snapshot_path = audio['stat_snapshot_path']
    assert sha(snapshot_path) == config['audio_stat_snapshot_sha256']
    snapshot = read(snapshot_path)
    assert snapshot['verification_sha256'] == audio['sha256']
    verification = read(audio['path'])
    entries = verification['files'] if isinstance(verification, dict) else verification
    expected = {item['clip']: item for item in entries}
    assert len(expected) == len(entries) == snapshot['files_count'] == len(snapshot['files'])

    # Go through the clips. `info` describes the audio file and `alias` the path entry itself; the two
    # differ when the path is a symlink to the original file. If both are as recorded, the clip is
    # unchanged. Otherwise its content is hashed again.
    rehashed = 0
    for item in snapshot['files']:
        path = Path(item['clip'])
        pinned = expected.pop(str(path))
        assert path.is_absolute() and STUDY in path.parents
        assert item['sha256'] == pinned['sha256'] and item['bytes'] == pinned['bytes']
        info = path.stat()
        alias = path.lstat()
        current = (info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino,
                   alias.st_mtime_ns, alias.st_ino)
        previous = (item['bytes'], item['mtime_ns'], item['device'], item['inode'],
                    item['alias_mtime_ns'], item['alias_inode'])
        if current != previous:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(4*1024**2), b''):
                    digest.update(block)
            # The file must not have changed while it was being read.
            after = path.stat()
            assert (info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino) == (
                after.st_size, after.st_mtime_ns, after.st_dev, after.st_ino)
            assert digest.hexdigest() == pinned['sha256'] and info.st_size == pinned['bytes'], \
                'audio_content_changed'
            rehashed += 1

    # Every clip of the verification list has now been seen.
    assert not expected

    frozen['_audio_audit'] = {'files_verified': snapshot['files_count'], 'changed_stat_rehashed': rehashed,
                              'verification_sha256': audio['sha256'],
                              'stat_snapshot_sha256': config['audio_stat_snapshot_sha256']}
    return frozen


# ---- The trainer's command line ----

def training_args(manifests, seed, model, output):
    """Build the trainer's arguments. The flags are those of the champion recipe, for both stages.

    Only the manifest list, the starting model, the seed and the output directory change from run to run.
    """
    return ['--manifest', *[entry['path'] for entry in manifests],
            '--clips-root', 'work/jember_clips/clips', '--model-id', str(model),
            '--language', 'javanese', '--fold-diacritics', '--epochs', '1', '--lr', '1e-5',
            '--batch-size', '8', '--grad-accum', '4', '--num-workers', '8',
            '--label-smoothing', '0.1', '--save-total-limit', '1', '--seed', str(seed),
            '--output-dir', str(output)]


# ---- Durable storage: copying finished models off the RAM disk ----

def remote_python(host, source, payload):
    """Run a short Python program on the storage host over ssh and return the JSON it prints.

    `source` is the program text; `payload` is passed to it as JSON on standard input.
    """
    assert re.fullmatch(r'(?:[A-Za-z0-9._-]+@)?[A-Za-z0-9.-]+', host)
    command = ['ssh', '-T', *SSH_OPTIONS, host, 'python3', '-c', shlex.quote(source)]
    result = subprocess.run(command, input=json.dumps(payload), capture_output=True, text=True)
    if result.returncode:
        raise StageFailure('persistent_store_unavailable')
    try:
        return json.loads(result.stdout)
    except Exception:
        raise StageFailure('persistent_store_response_invalid') from None


# The program that checks a model directory on the storage host (run through remote_python). It refuses a
# path that is outside the models root or goes through a symlink. Then it reports whether the directory
# holds exactly the expected files, each a regular file with the expected SHA-256, by printing
# {"verified": true} or {"verified": false}.
REMOTE_VERIFY = '''import hashlib,json,os,pathlib,sys
x=json.load(sys.stdin);p=pathlib.Path(x['path']);root=pathlib.Path(x['root'])
assert root in p.parents and p.resolve(strict=False)==p and not p.is_symlink()
def h(q):
 d=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):d.update(b)
 return d.hexdigest()
ok=p.is_dir() and {q.name for q in p.iterdir()}==set(x['files']) and all(q.is_file() and not q.is_symlink() and h(q)==x['files'][q.name] for q in p.iterdir())
print(json.dumps({'verified':ok}))'''


def durable_verify(receipt):
    """True if the durable model copy named in `receipt` still matches the file hashes recorded there.

    The copy is checked where it lives: on this host, or on the storage host with REMOTE_VERIFY.
    """
    path, host = receipt['persistent_directory'], receipt['persistent_host']
    if host == 'local':
        return verify_files(path, receipt['model']['files_sha256'])
    return remote_python(host, REMOTE_VERIFY, {'path': path, 'root': str(STUDY/'models'),
                                               'files': receipt['model']['files_sha256']})['verified']


def export_final(config, arm, seed, stage, attempt, final, model):
    """Copy the finished model in `final` to durable storage and return where it now lives.

    The durable home is STUDY/models/<arm>/<seed>/<stage>, on this host ('local') or on the storage host
    named in the config. The files are first collected in a staging directory next to it, named
    "<stage>.incoming-<host label>". They are checked against the hashes in `model` and flushed to disk,
    and only then is the staging directory renamed into place, so the final directory is either absent or
    complete. An interrupted copy can be picked up again. The target must have room for the model plus
    24 GiB.
    """
    host = config['persistent_host']
    destination = STUDY/'models'/arm/str(seed)/stage
    incoming = destination.with_name(stage+'.incoming-'+config['host_label'])

    if host == 'local':
        if destination.exists():
            # A copy is already in place. It must be this same model.
            assert verify_files(destination, model['files_sha256']), 'persistent_final_conflict'
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(destination.parent).free < model['size_bytes']+24*2**30:
                raise StageFailure('persistent_store_capacity')

            # The staging directory may be left over from an interrupted copy. It may hold only the
            # model's own files and their unfinished ".copytmp" versions.
            incoming.mkdir(exist_ok=True)
            checked_inside(incoming, STUDY/'models')
            allowed = set(model['files_sha256'])|{name+'.copytmp' for name in model['files_sha256']}
            assert {path.name for path in incoming.iterdir()} <= allowed

            # Copy each file that is not there yet with the right hash: copy under a temporary name,
            # check the hash, then rename.
            for name, digest in model['files_sha256'].items():
                target = incoming/name
                if target.exists() and sha(target) == digest:
                    continue
                temporary = incoming/(name+'.copytmp')
                assert not temporary.is_symlink() and not target.is_symlink()
                shutil.copy2(final/name, temporary)
                assert sha(temporary) == digest
                os.replace(temporary, target)

            # Check the complete set, flush it to disk and move the directory into place.
            assert verify_files(incoming, model['files_sha256'])
            fsync_tree(incoming)
            os.rename(incoming, destination)
            fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    else:
        # The program that prepares the storage host: the staging path must be inside the models root,
        # there must be room for the model plus 24 GiB, and the staging directory is created.
        setup = '''import json,pathlib,shutil,sys
x=json.load(sys.stdin);p=pathlib.Path(x['path']);root=pathlib.Path(x['root'])
assert root in p.parents and p.resolve(strict=False)==p
p.parent.mkdir(parents=True,exist_ok=True)
assert shutil.disk_usage(p.parent).free>x['size']+24*2**30
p.mkdir(exist_ok=True)
print(json.dumps({'ready':True}))'''

        # Look first for a verified copy that is already in place; if there is one, nothing is sent.
        # Together with rsync --partial this lets an interrupted export pick up where it stopped.
        existing = remote_python(host, REMOTE_VERIFY, {'path': str(destination), 'root': str(STUDY/'models'),
                                                       'files': model['files_sha256']})
        if not existing['verified']:
            remote_python(host, setup, {'path': str(incoming), 'root': str(STUDY/'models'),
                                        'size': model['size_bytes']})

            # Send the files with rsync over ssh. On the storage host only the owner can read them.
            remote_shell = shlex.join(['ssh', *SSH_OPTIONS])
            result = subprocess.run(['rsync', '-a', '--partial', '--chmod=Du=rwx,Dgo=,Fu=rw,Fgo=',
                                     '-e', remote_shell, str(final)+'/', host+':'+str(incoming)+'/'],
                                    capture_output=True)
            if result.returncode:
                raise StageFailure('persistent_export_failed')

            # Finish on the storage host with the verification program, whose last line is replaced: it
            # now insists on a match, flushes every file, renames the staging directory into place (the
            # final directory must not exist yet) and flushes the parent directory.
            commit = REMOTE_VERIFY.replace("print(json.dumps({'verified':ok}))", '''assert ok
for q in p.iterdir():
 with q.open('rb') as f:os.fsync(f.fileno())
dest=pathlib.Path(x['destination']);assert not dest.exists();os.rename(p,dest)
fd=os.open(dest.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
print(json.dumps({'verified':True}))''')
            remote_python(host, commit, {'path': str(incoming), 'root': str(STUDY/'models'),
                                         'files': model['files_sha256'], 'destination': str(destination)})
    return {'persistent_host': host, 'persistent_directory': str(destination)}


def fetch_model(config, receipt, destination):
    """Return a local directory that holds the model described by `receipt`.

    This provides the stage-2 starting model when the stage-1 output is no longer on the RAM disk. A
    complete, verified copy already at `destination` is reused. If durable storage is on this host, the
    durable copy is used where it is. Otherwise the files are pulled from the storage host with rsync and
    verified.
    """
    # A copy left by an earlier fetch must be a plain directory inside the RAM-disk working area that holds
    # nothing but expected files.
    if destination.exists():
        assert destination.is_dir() and not destination.is_symlink()
        checked_inside(destination, Path(config['shm_root']))
        assert all(path.is_file() and not path.is_symlink() for path in destination.iterdir())
        assert {path.name for path in destination.iterdir()} <= set(receipt['model']['files_sha256'])
        if {path.name for path in destination.iterdir()} == set(receipt['model']['files_sha256']) \
                and verify_files(destination, receipt['model']['files_sha256']):
            return destination

    if receipt['persistent_host'] == 'local':
        assert durable_verify(receipt)
        return Path(receipt['persistent_directory'])

    destination.parent.mkdir(parents=True, exist_ok=True)
    host = receipt['persistent_host']
    assert re.fullmatch(r'(?:[A-Za-z0-9._-]+@)?[A-Za-z0-9.-]+', host)
    result = subprocess.run(['rsync', '-a', '--partial', '-e',
                             shlex.join(['ssh', *SSH_OPTIONS]),
                             host+':'+receipt['persistent_directory']+'/', str(destination)+'/'],
                            capture_output=True)
    if result.returncode or not verify_files(destination, receipt['model']['files_sha256']):
        raise StageFailure('warm_start_fetch_failed')
    return destination


# ---- Receipts ----

def verify_receipt(path, config, arm, seed, stage):
    """Load and check the receipt of a finished stage. Returns None if there is no receipt yet.

    A receipt counts only if it belongs to this arm, seed and stage, was made with the same frozen data,
    the same PINNED files and the same controller files as the current config, records a complete epoch
    with finite weights, and its durable model copy still matches the recorded hashes.
    """
    if not path.exists():
        return None
    receipt = read(path)
    assert receipt['status'] == 'complete' \
        and (receipt['arm'], receipt['seed'], receipt['stage']) == (arm, seed, stage)
    assert receipt['frozen_data_sha256'] == config['frozen_data_sha256']
    assert receipt['champion_source_sha256'] == PINNED
    assert receipt['controller_sources_sha256'] == config['controller_sources_sha256'], \
        'completed_controller_provenance_mismatch'
    assert receipt['epoch_budget_complete'] and receipt['model']['all_finite']
    assert durable_verify(receipt), 'completed_weight_hash_verification_failed'
    return receipt


# ---- One training attempt ----

def train_attempt(config, frozen, arm, seed, stage, attempt, stage1, lock_fds):
    """Make one attempt at one stage and return its receipt.

    Two directories are involved: `control`, on disk under STUDY, holds the small status files and the
    trainer's log; `output`, on the RAM disk, is the trainer's output directory. The steps are:

      1. pre-flight checks (memory, disk, code, data, GPU) and the choice of the starting model;
      2. start the trainer through native_entry.py and watch it until it exits;
      3. check the wrapper's evidence that the epoch is complete and the final save returned;
      4. inspect the saved weights, copy them to durable storage, verify the copy, write the receipt;
      5. remove this attempt's checkpoints and optimizer files from the RAM disk.

    If an earlier run of the controller already finished training for this attempt, steps 1 and 2 are
    skipped and the work resumes at step 3. `stage1` is the stage-1 receipt (needed for stage 2), and
    `lock_fds` are the controller's lock descriptors, which the trainer inherits.
    """
    control = STUDY/arm/str(seed)/stage/f'attempt{attempt}'
    output = Path(config['shm_root'])/arm/str(seed)/stage/f'attempt{attempt}'
    checked_inside(output, Path('/dev/shm'))
    control.mkdir(parents=True, exist_ok=True)

    # The status files of this attempt. The wrapper rewrites `progress` at every training step (status,
    # step counters, timings) and writes `evidence` when the epoch ends, marking it once more after the
    # final save has returned. The controller writes `state_file`.
    progress = control/'progress.aggregate.json'
    evidence = control/'training_evidence.aggregate.json'
    state_file = control/'attempt.aggregate.json'
    state = read(state_file) if state_file.exists() else None
    if state and live(state.get('child')):
        raise StageFailure('owned_stage_already_live')

    # Resume case: training already finished here, and only steps 3 to 5 are left.
    recover = evidence.exists() and read(evidence).get('final_save_returned') is True \
        and (output/'final').is_dir()

    if not recover:
        # An attempt number is used once. If a state file exists but training did not finish, this number
        # is spent and run_stage() moves on to the next one.
        if state is not None:
            raise StageFailure('attempt_already_used')

        # ---- Step 1: pre-flight checks and starting model ----
        output.mkdir(parents=True, exist_ok=False)
        check_resources(output, launch=True)
        verify_sources(config)
        fresh_data = verify_data(config)
        gpu = gpu_check(config['gpu_uuid'])

        # Stage 1 starts from the base model; the wrapper checks its cached files against
        # base_model_pins.json. Stage 2 starts from this seed's stage-1 result: the copy still on the RAM
        # disk if there is one, otherwise a copy fetched from durable storage (after which the resource
        # floors are checked again).
        model = 'openai/whisper-large-v3'
        if stage == 'stage2':
            assert stage1 and stage1['seed'] == seed and stage1['arm'] == arm
            previous = Path(stage1['local_final_directory'])
            if previous.exists():
                assert verify_files(previous, stage1['model']['files_sha256'])
                model = previous
            else:
                model = fetch_model(config, stage1, Path(config['shm_root'])/arm/str(seed)/'warm_start')
                check_resources(output, launch=True)
        manifests = (frozen['stage1'][arm] if stage == 'stage1' else frozen['stage2'])['manifests']

        # The command line. The wrapper runs the pinned trainer unchanged, reports progress, and skips the
        # writing of intermediate checkpoints. The trainer still saves its `final` directory at the end.
        argv = [config['python'], str(Path(__file__).parent/'native_entry.py'),
                '--trainer', str(REPO/'training/finetune_whisper.py'),
                '--trainer-sha256', PINNED['training/finetune_whisper.py'],
                '--progress', str(progress), '--evidence', str(evidence),
                '--suppress-intermediate-checkpoints', '--',
                *training_args(manifests, seed, model, output)]

        # Record the launch. From here on the state file exists, which marks this attempt number as used.
        state = {'status': 'launching', 'arm': arm, 'seed': seed, 'stage': stage, 'attempt': attempt,
                 'started_hst': now(), 'gpu': gpu, 'argv': argv,
                 'intermediate_checkpoint_policy': 'suppressed_io_only',
                 'parent': proc(os.getpid()), 'output_directory': str(output),
                 'resources_at_launch': resources(output), 'child': None}
        state['audio_verification'] = fresh_data['_audio_audit']
        publish(state_file, state)

        # ---- Step 2: run the trainer and watch it ----
        child = None
        record = None
        try:
            parent = os.getpid()
            with (control/'trainer.private.log').open('xb') as log:
                # The trainer's environment: only the assigned GPU is visible, the model libraries work
                # offline from the local cache, CPU thread pools are capped, and temporary files go to
                # the output directory on the RAM disk.
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=config['gpu_uuid'], HF_HUB_OFFLINE='1',
                           TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                           PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true',
                           TMPDIR=str(output))

                # Start the trainer in its own session and process group, with all of its output going to
                # the log file. It inherits the lock descriptors, so the locks stay held for as long as it
                # runs, and parent_death() makes it stop if the controller dies.
                child = subprocess.Popen(argv, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                         pass_fds=tuple(lock_fds),
                                         preexec_fn=lambda: parent_death(parent))
                record = proc(child.pid)
                assert record and record['pgid'] == child.pid
                state.update(status='training', child=record)
                publish(state_file, state)

                # Look at the trainer every 10 seconds until it exits.
                last_step = -1
                last_progress = time.monotonic()
                last_cpu = -1
                last_cpu_activity = time.monotonic()
                while child.poll() is None:
                    # Stop requests: a signal to the controller, or a "<arm>.STOP" marker file.
                    if STOP:
                        raise StageFailure('requested_stop')
                    if (STUDY/'control'/f'{arm}.STOP').exists():
                        raise StageFailure('arm_stop_requested')

                    state['resources'] = check_resources(output)

                    # Two conditions the wrapper reports through the progress file: a non-finite loss, and
                    # an out-of-memory error in the trainer.
                    observed = read(progress) if progress.exists() else {}
                    if observed.get('status') == 'nonfinite':
                        raise StageFailure('nonfinite_loss')
                    if observed.get('status') == 'resource_budget_unavailable':
                        raise StageFailure('resource_budget_unavailable')

                    # Note when the step counter last moved and when the trainer last used CPU time.
                    step = observed.get('step', -1)
                    if step != last_step:
                        last_progress = time.monotonic()
                        last_step = step
                    current = proc(child.pid)
                    if current and current['cpu_ticks'] != last_cpu:
                        last_cpu = current['cpu_ticks']
                        last_cpu_activity = time.monotonic()
                    no_step = time.monotonic()-last_progress

                    # Stall checks. There is no overall time limit: a healthy run takes as long as it needs.
                    # During training, a run is stalled after an hour without an optimizer step (or after
                    # 100 average step times, if that is longer). While loading or saving, it is stalled
                    # only if the trainer has also used no CPU time for 15 minutes.
                    if observed.get('status') == 'training' \
                            and no_step > max(3600, 100*observed.get('seconds_per_step', 0)):
                        raise StageFailure('optimizer_progress_stalled')
                    if observed.get('status') != 'training' and no_step > 3600 \
                            and time.monotonic()-last_cpu_activity > 900:
                        raise StageFailure('initialization_or_save_stalled')

                    state.update(updated_hst=now(), progress=observed)
                    publish(state_file, state)
                    time.sleep(10)

                # The trainer has exited. A non-zero exit status is a failure; the progress file tells
                # which kind, if the wrapper recorded one.
                if child.returncode:
                    observed = read(progress) if progress.exists() else {}
                    failure = {'nonfinite': 'nonfinite_loss',
                               'resource_budget_unavailable': 'resource_budget_unavailable'}.get(
                        observed.get('status'), 'trainer_exit_nonzero')
                    raise StageFailure(failure)
        except BaseException as error:
            # Whatever went wrong, a stop request included: make sure the trainer is gone, record the
            # failure code in the state file, and pass the error on.
            stop_owned(child, record)
            state.update(status='failed',
                         failure_code=str(error) if isinstance(error, StageFailure) else type(error).__name__,
                         finished_hst=now())
            publish(state_file, state)
            raise

    # ---- Step 3: the wrapper's evidence ----
    # The epoch must be complete: last step reached, final save returned, and the loss checked for
    # finite values along the way.
    evidence_value = read(evidence)
    assert evidence_value['epoch_budget_complete'] and evidence_value['final_save_returned']
    assert evidence_value['step'] == evidence_value['max_steps'] and evidence_value['finite_loss_checks'] > 0

    # ---- Step 4: inspect, export, receipt ----
    # inspect_model() (model_integrity.py) requires finite FP32 weights with the expected tensor count and
    # returns the SHA-256 of every file. Those hashes are what the durable copy is verified against.
    model = inspect_model(output/'final')
    publish(control/'final_model.aggregate.json', model)
    location = export_final(config, arm, seed, stage, attempt, output/'final', model)

    # The receipt says what was trained, from which data and code, and where the result is. It is written
    # only after the durable copy has been verified once more.
    result = {'schema_version': 1, 'status': 'complete', 'arm': arm, 'seed': seed, 'stage': stage,
              'attempt': attempt, 'completed_hst': now(), 'host_label': config['host_label'],
              'gpu_uuid': config['gpu_uuid'], 'local_final_directory': str(output/'final'),
              'model': model, **location,
              'epoch_budget_complete': True, 'global_step': evidence_value['step'],
              'training_rows': evidence_value['training_rows'], 'training_evidence': evidence_value,
              'frozen_data_sha256': config['frozen_data_sha256'], 'champion_source_sha256': PINNED,
              'controller_sources_sha256': config['controller_sources_sha256'],
              'intermediate_checkpoint_policy': 'suppressed_io_only',
              'warm_start_stage1_receipt_sha256':
                  sha(STUDY/arm/str(seed)/'stage1.receipt.aggregate.json') if stage == 'stage2' else None}
    assert durable_verify(result)
    publish(STUDY/arm/str(seed)/(stage+'.receipt.aggregate.json'), result)
    state = read(state_file)
    state.update(status='complete', finished_hst=now())
    publish(state_file, state)

    # ---- Step 5: free RAM-disk space ----
    # Only this attempt's checkpoint directories and optimizer files are removed, and only now that the
    # durable copy is verified. The `final` directory stays; main() removes it after both stages.
    for path in output.glob('checkpoint-*'):
        checked_inside(path, output)
        assert path.is_dir() and not path.is_symlink()
        shutil.rmtree(path)
    for path in output.rglob('optimizer.pt'):
        checked_inside(path, output)
        assert not path.is_symlink()
        path.unlink()
    return result


# ---- Retry policy ----

def run_stage(config, frozen, arm, seed, stage, stage1, lock_fds):
    """Complete one stage of one job and return its receipt. At most two attempts are made.

    A stage with a valid receipt is not trained again. Otherwise attempt 1 runs, and attempt 2 runs only
    if attempt 1 failed with a code that is not on the no-retry list in the code below (examples of
    retried failures: the trainer exited with an error, or it stalled). No attempt number is trained
    twice, also across restarts of the controller.
    """
    if (STUDY/'control'/f'{arm}.STOP').exists():
        raise StageFailure('arm_stop_requested')

    # A valid receipt means the stage is done.
    receipt_path = STUDY/arm/str(seed)/(stage+'.receipt.aggregate.json')
    result = verify_receipt(receipt_path, config, arm, seed, stage)
    if result:
        return result

    for attempt in (1, 2):
        # Look at what an earlier run of the controller left for this attempt number, if anything.
        attempt_dir = STUDY/arm/str(seed)/stage/f'attempt{attempt}'
        state_path = attempt_dir/'attempt.aggregate.json'
        state = read(state_path) if state_path.exists() else None
        if state and live(state.get('child')):
            raise StageFailure('owned_stage_already_live')
        if state and state.get('status') == 'failed':
            # A failed attempt is not repeated. These three failure codes end the stage; any other code
            # moves on to the next attempt number.
            if state.get('failure_code') in ('nonfinite_loss', 'resource_budget_unavailable',
                                             'resource_reserve_breached'):
                raise StageFailure(state['failure_code'])
            continue

        try:
            return train_attempt(config, frozen, arm, seed, stage, attempt, stage1, lock_fds)
        except StageFailure as error:
            # The no-retry list: the stage is already running, the GPU is busy, a stop was requested, the
            # loss was non-finite, memory or disk ran short, or durable storage failed.
            if str(error) in ('owned_stage_already_live', 'assigned_gpu_busy', 'requested_stop',
                              'arm_stop_requested', 'nonfinite_loss', 'resource_budget_unavailable',
                              'resource_reserve_breached', 'persistent_store_capacity',
                              'persistent_store_unavailable', 'persistent_export_failed',
                              'persistent_store_response_invalid', 'warm_start_fetch_failed'):
                raise
            if attempt == 2:
                raise StageFailure('training_retry_exhausted') from None
    raise StageFailure('training_retry_exhausted')


# ---- Entry point ----

def main():
    """Check the config and the host, take the locks, then work through the queue.

    Every assertion in the first half must hold before any GPU work starts. With --preflight the
    controller goes as far as the locks, the GPU check and the resource check, prints one "ready" line
    and exits.
    """
    global STOP, SSH_OPTIONS, ROOT_RESERVE_GIB

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    # Files and directories created from here on are accessible to their owner only.
    os.umask(0o077)

    # SIGTERM and SIGINT only set a flag. The loops notice it and stop the trainer in an orderly way.
    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    # The config must have the SHA-256 given on the command line, and its host label must be a known one.
    assert sha(args.config) == args.config_sha256
    config = read(args.config)
    assert config['schema_version'] == 1
    assert config['host_label'] in ('mdc', 'mdc2', 'mdc3', 'mdc5', 'mdc6', 'mdc7')

    # Disk reserve in GiB: each host has a minimum, and the config may ask for more but not for less.
    ROOT_RESERVE_GIB = {'mdc': 24, 'mdc2': 20, 'mdc3': 24, 'mdc5': 12, 'mdc6': 12,
                        'mdc7': 24}[config['host_label']]
    assert config['root_disk_reserve_gib'] >= ROOT_RESERVE_GIB
    ROOT_RESERVE_GIB = config['root_disk_reserve_gib']

    # The config must be for this host and must name the expected interpreter and RAM-disk working area.
    assert config['hostname'] == socket.gethostname()
    assert config['python'] == os.path.expanduser('~/venv-lit/bin/python')
    assert config['shm_root'] == '/dev/shm/stage1_curriculum'

    # If finished models go to a storage host, ssh trusts only the known-hosts file pinned in the config.
    if config['persistent_host'] != 'local':
        known = checked_inside(config['ssh_known_hosts'], STUDY)
        assert sha(known) == config['ssh_known_hosts_sha256']
        SSH_OPTIONS += ['-o', 'UserKnownHostsFile='+str(known), '-o', 'HostKeyAlgorithms=ssh-ed25519']

    # The queue: at least one job, no job twice, and only the known arms and seeds.
    assert config['queue'] and len({(q['arm'], q['seed']) for q in config['queue']}) == len(config['queue'])
    assert all(q['arm'] in ('C1', 'C2') and q['seed'] in (23, 96, 1337) for q in config['queue'])

    # The host must have been reserved for this work (its claim file exists), and its regular job queue
    # must be paused (a PAUSE marker file is present).
    assert Path(config['claim']).is_file()
    assert config['claim'] == str(REPO/'work/wer_coordination/claims/stage1-curriculum/claim.json')
    assert (REPO/'work/fleet_night_20260924/queue'/config['queue_host_label']/'PAUSE').is_file()

    # Code and data must be the pinned ones. The working area on the RAM disk is created for this user
    # only.
    verify_sources(config)
    frozen = verify_data(config)
    Path(config['shm_root']).mkdir(mode=0o700, exist_ok=True)
    checked_inside(config['shm_root'], Path('/dev/shm'))

    # The queue status of this host. `complete` and `failed` fill up as the queue advances.
    queue_root = STUDY/'control'/config['host_label']
    queue_root.mkdir(parents=True, exist_ok=True)
    descriptors = []
    failed = []
    complete = []
    state = {'status': 'preflight', 'host_label': config['host_label'], 'controller': proc(os.getpid()),
             'config_sha256': args.config_sha256, 'started_hst': now(), 'completed': complete,
             'failed': failed}
    try:
        # Three locks: one controller per host label, plus the two GPU lock files that the other training
        # runners on these hosts take as well (for example pipelines/arm_E/run_E.sh). If any of them is
        # held, the controller stops here.
        descriptors = leases([queue_root/'controller.lock', REPO/'work/gpu_horizon.lock',
                              REPO/'work/wer_coordination/gpu_horizon.lock'])
        state['gpu'] = gpu_check(config['gpu_uuid'])
        state['resources'] = check_resources(config['shm_root'], launch=True)

        if args.preflight:
            print(json.dumps({'status': 'ready', 'host_label': config['host_label'],
                              'resources': state['resources']}))
            return

        state['status'] = 'running'
        publish(queue_root/'queue.aggregate.json', state)

        stopped_arms = set()
        for item in config['queue']:
            arm, seed = item['arm'], item['seed']
            if STOP:
                break
            # After a failure, the remaining jobs of that arm are skipped for the rest of this run. A
            # "<arm>.STOP" marker file has the same effect.
            if arm in stopped_arms or (STUDY/'control'/f'{arm}.STOP').exists():
                continue
            try:
                # Stage 1, then stage 2, which starts from the stage-1 result.
                stage1 = None
                for stage in ('stage1', 'stage2'):
                    state.update(current={'arm': arm, 'seed': seed, 'stage': stage}, updated_hst=now())
                    publish(queue_root/'queue.aggregate.json', state)
                    result = run_stage(config, frozen, arm, seed, stage, stage1, descriptors)
                    complete.append({
                        'arm': arm, 'seed': seed, 'stage': stage,
                        'receipt_sha256': sha(STUDY/arm/str(seed)/(stage+'.receipt.aggregate.json')),
                        'global_step': result['global_step'],
                        'native_save_dtype': result['model']['native_save_dtype']})
                    if stage == 'stage1':
                        stage1 = result
                    publish(queue_root/'queue.aggregate.json', state)

                # Both stages are done and both models are in durable storage (verify_receipt checks the
                # hashes again). Free the RAM disk: remove the local final directories, but only ones
                # inside the working area whose files still match their receipt.
                for stage in ('stage1', 'stage2'):
                    result = verify_receipt(STUDY/arm/str(seed)/(stage+'.receipt.aggregate.json'),
                                            config, arm, seed, stage)
                    final = Path(result['local_final_directory'])
                    if final.exists():
                        checked_inside(final, Path(config['shm_root']))
                        assert verify_files(final, result['model']['files_sha256'])
                        shutil.rmtree(final)
            except BaseException as error:
                # Record the failure, append the traceback to the controller's log, and take this arm out
                # of the rest of the queue. `arm_wide_stop` is true for the five failure codes listed.
                code = str(error) if isinstance(error, StageFailure) else type(error).__name__
                failed.append({
                    'schema_version': 1, 'arm': arm, 'seed': seed, 'stage': state['current']['stage'],
                    'failure_code': code, 'hst': now(), 'host_label': config['host_label'],
                    'config_sha256': args.config_sha256, 'frozen_data_sha256': config['frozen_data_sha256'],
                    'controller_sources_sha256': config['controller_sources_sha256'],
                    'arm_wide_stop': code in ('nonfinite_loss', 'resource_budget_unavailable',
                                              'resource_reserve_breached', 'persistent_store_capacity',
                                              'training_retry_exhausted')})
                with (queue_root/'controller.private.log').open('a') as log:
                    traceback.print_exc(file=log)
                stopped_arms.add(arm)
                publish(STUDY/'control'/f'{arm}.stopped.{config["host_label"]}.aggregate.json', failed[-1])
                publish(queue_root/'queue.aggregate.json', state)

        state.update(status='stopped' if STOP else ('complete_with_failures' if failed else 'complete'),
                     finished_hst=now(), current=None)
        publish(queue_root/'queue.aggregate.json', state)
    finally:
        # Closing the descriptors releases the locks.
        for descriptor in reversed(descriptors):
            os.close(descriptor)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        # Report one JSON line with the exception class and exit with status 1. The message text is left
        # out because errors that depend on the data can contain file paths.
        print(json.dumps({'status': 'controller_failed', 'error_class': type(error).__name__}))
        raise SystemExit(1)
