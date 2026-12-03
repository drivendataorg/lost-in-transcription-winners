#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Make "voice-note channel" copies (WhatsApp-style Opus) of the clips in a training manifest.

What it is for:
    In stage 1 of training (the breadth stage, one epoch over all of the stage-1 data), each manifest that
    is not voice-note audio appears twice: once as it is, and once as a copy that has been through a
    voice-note style audio channel. This script makes such a copy. Every clip is encoded once with libopus
    (mono, application=voip, 24 kbps by default) and decoded straight back to a mono, 16 kHz, 16-bit PCM
    WAV. The transcripts are carried over unchanged.

    Copies were made for the 15 stage-1 manifests that are not voice notes already. The Jember corpus and
    the development set are voice notes to begin with, so they are not copied.

What it reads:
    IN_MANIFEST.tsv   a tab-separated manifest with a header row and the columns `clip` (audio path)
                      and `text`

What it writes:
    OUT_DIR/<sha256 of the clip path>.wav   the channel copy of each clip
    OUT_MANIFEST.tsv                        columns `clip` and `text`: the same rows in the same order, with
                                            `clip` now pointing at the copy (absolute path)
    The script itself prints one summary line: row count, bitrate and manifest path.

How to run it (ffmpeg with libopus must be on the PATH):
    python scripts/opus_channel_copy.py IN_MANIFEST.tsv OUT_DIR OUT_MANIFEST.tsv [--kbps 24] [--workers 8]

Good to know:
    * This is the encode step of the channel builder that the stage-1 curriculum used, and the two ffmpeg
      commands below are that builder's commands. On the training machines the builder also chose the
      bitrate by measurement first: pipelines/stage1_curriculum/DATA_AUDIT.md records how 24 kbps was
      selected over 16 and 12 kbps by spectral roll-off.
    * scripts/codec_augment.py is an earlier augmenter that sends each clip through a randomly chosen codec
      or keeps it as it is. It was not used for submission id-3228.
"""

import argparse, concurrent.futures, csv, hashlib, os, subprocess, tempfile
from pathlib import Path

# ffmpeg options shared by both calls: no interaction on standard input, no banner, error messages only,
# overwrite output files. "-threads 1" here applies to decoding the input; each call repeats it before its
# output file, where it applies to the encoder.
COMMON = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-threads', '1', '-y']


def encode(src, dest, kbps):
    """Write the channel copy of the clip `src` to `dest` and return `dest`.

    A copy that already exists is kept as it is, so an interrupted run can simply be started again. Only
    the file name is checked, so a copy made earlier at another bitrate is kept too.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest

    # Work in a temporary folder next to the destination and move the finished WAV into place at the very
    # end, so a half-written file never carries the final name.
    with tempfile.TemporaryDirectory(prefix='codec-', dir=str(dest.parent)) as td:
        opus = Path(td) / 'a.ogg'
        wav = Path(td) / 'a.wav'

        # Step 1, encode: audio only, mono, 16 kHz, libopus at `kbps` kbit/s in voip mode.
        subprocess.run(
            COMMON + [
                '-i', str(src),
                '-vn', '-ac', '1', '-ar', '16000',
                '-c:a', 'libopus', '-b:a', f'{kbps}k', '-application', 'voip',
                '-threads', '1',
                str(opus)
            ],
            check=True
        )

        # Step 2, decode: back to a mono, 16 kHz, 16-bit PCM WAV.
        subprocess.run(
            COMMON + [
                '-i', str(opus),
                '-ac', '1', '-ar', '16000',
                '-c:a', 'pcm_s16le',
                '-threads', '1',
                str(wav)
            ],
            check=True
        )

        os.replace(wav, dest)
    return dest


def main():
    """Read the manifest, make the copy for every row in parallel, then write the new manifest."""
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('out_dir')
    ap.add_argument('out_manifest')
    ap.add_argument('--kbps', type=int, default=24)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()

    # Read every row. Each copy is named after the SHA-256 of its source clip path (the path text, not the
    # audio), so the same source path always maps to the same file.
    rows = list(csv.DictReader(open(a.manifest, encoding='utf-8'), delimiter='\t'))
    dests = [Path(a.out_dir) / (hashlib.sha256(r['clip'].encode()).hexdigest() + '.wav') for r in rows]

    # Encode with a pool of worker threads. A thread only waits for its ffmpeg processes, which run with
    # "-threads 1". list(...) collects every result, so a failed ffmpeg call raises here and no manifest is
    # written.
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda x: encode(x[0]['clip'], x[1], a.kbps), zip(rows, dests)))

    # Write the new manifest: same rows, same order, same text. `clip` holds the absolute path of the copy.
    with open(a.out_manifest, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['clip', 'text'])
        w.writerows([str(d.resolve()), r['text']] for r, d in zip(rows, dests))

    # One summary line; no clip names and no transcripts.
    print({'rows': len(rows), 'kbps': a.kbps, 'out_manifest': a.out_manifest})


if __name__ == '__main__':
    main()
