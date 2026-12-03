"""Stream OpenSLR 92 (Highland Puebla Nahuatl) transcripts and audio into the data volume as 16 kHz FLAC.

Source: competition code, originally `src/data/ingest_openslr92.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

OpenSLR 92 (Highland Puebla Nahuatl / Cuetzalan, azz) -> Modal Volume.

Source: https://www.openslr.org/92 (Amith et al.). Permission: the corpus owner's written permission
for this competition; page license field says CC BY-NC-SA 3.0.

Files (identical on every mirror, all support HTTP Range; checked 2026-09-30):
    Puebla-Nahuatl-Manifest.tgz                 0.81 GiB  transcripts (.trs/.eaf), metadata,
                                                          + 151 Tepetzintla nhi field WAVs
    Sound-Files-Puebla-Nahuatl.tgz.part00..09   10 x 7.86 GiB = 78.6 GiB, ONE gzip tarball
                                                split into 10 pieces (cat part0* | tar xz)
    SpeechTranslation_Nahuatl_Manifest.tgz      4 MB, Spanish translations (not needed)
Mirrors: www.openslr.org (US), openslr.elda.org, openslr.trmal.net (EU),
openslr.magicdatatech.com (CN). us.openslr.org has a broken TLS certificate.

Because the audio is a single gzip stream, it can only be read front to back: we stream the
10 parts in order (parallel Range requests keep the pipe full), decompress on the fly, and
keep only what we want from each WAV as it passes. Nothing is stored as an 85 GB archive.

Run (set UTF-8 first or the modal CLI crashes in PowerShell):
    $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"
    modal run src/data/ingest_openslr92.py::probe            # mirror speeds + first tar members
    modal run src/data/ingest_openslr92.py::manifest         # transcripts + metadata -> volume
"""

from __future__ import annotations

import io
import json
import tarfile
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

import pipeline_lib as lib

MIRRORS = [
    "https://www.openslr.org/resources/92",
    "https://openslr.trmal.net/resources/92",
    "https://openslr.elda.org/resources/92",
    "https://openslr.magicdatatech.com/resources/92",
]
MANIFEST = "Puebla-Nahuatl-Manifest.tgz"
PARTS = [f"Sound-Files-Puebla-Nahuatl.tgz.part{i:02d}" for i in range(10)]
OUT_DIR = f"{lib.DATA_MOUNT}/openslr92"
UA = {"User-Agent": "Mozilla/5.0 (nahuatl-asr research)"}

app = modal.App("nahuatl-ingest-openslr92")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install("numpy", "soundfile", "soxr")
    .add_local_python_source("pipeline_lib", "trs_lib")
)


# ----------------------------------------------------------------------------- HTTP helpers
def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def get_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} of {end - start + 1}")
            return data
        except Exception:  # noqa: BLE001 - transient network errors
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt))
    return b""


class OrderedRangeStream(io.RawIOBase):
    """Reads several remote files back to back as one stream. `workers` Range requests
    are kept in flight ahead of the reader; bytes are delivered strictly in order."""

    def __init__(self, files: list[tuple[str, int]], chunk: int = 16 << 20, workers: int = 8,
                 start: int = 0, limit: int | None = None) -> None:
        self.chunks = []
        global_off = 0
        for url, size in files:
            for off in range(0, size, chunk):
                lo, hi = global_off + off, global_off + min(off + chunk, size)
                if hi <= start or (limit is not None and lo >= start + limit):
                    continue
                self.chunks.append((url, off, min(off + chunk, size) - 1))
            global_off += size
        self.pool = ThreadPoolExecutor(workers)
        self.pending: deque = deque()
        self.next_idx = 0
        self.workers = workers
        self.buf, self.pos = b"", 0
        self.bytes_read = 0
        self._fill()

    def _fill(self) -> None:
        while len(self.pending) < 2 * self.workers and self.next_idx < len(self.chunks):
            self.pending.append(self.pool.submit(get_range, *self.chunks[self.next_idx]))
            self.next_idx += 1

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while self.pos >= len(self.buf):
            if not self.pending:
                return 0
            self.buf, self.pos = self.pending.popleft().result(), 0
            self._fill()
        n = min(len(b), len(self.buf) - self.pos)
        b[:n] = self.buf[self.pos:self.pos + n]
        self.pos += n
        self.bytes_read += n
        return n

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().close()


# ----------------------------------------------------------------------------- probe
@app.function(image=image, volumes={lib.DATA_MOUNT: data_vol}, timeout=60 * 30, cpu=4.0)
def probe(test_mb: int = 64, mirrors: str = "") -> dict:
    """Per-mirror speed (1 connection vs 8 parallel) and the first members of the audio tar.
    Measured 2026-09-30 from Modal: openslr.org 3.3 / 17.0 MB/s, trmal.net 2.7 / 23.3,
    elda.org 28.2 / 82.8 (1 conn / 8 parallel); magicdatatech (CN) hung -> excluded."""
    sizes = {name: head_size(f"{MIRRORS[0]}/{name}") for name in [MANIFEST] + PARTS}
    print({k: round(v / 2**30, 2) for k, v in sizes.items()}, flush=True)
    results = {}
    for base in ([m for m in mirrors.split(",") if m] or MIRRORS[:3]):
        url = f"{base}/{PARTS[3]}"
        try:
            t0 = time.monotonic()
            get_range(url, 1 << 30, (1 << 30) + (test_mb << 20) - 1)
            single = test_mb / (time.monotonic() - t0)
            stream = OrderedRangeStream([(url, sizes[PARTS[3]])], chunk=8 << 20, workers=8,
                                        start=2 << 30, limit=(test_mb * 4) << 20)
            t0 = time.monotonic()
            while stream.read(1 << 20):
                pass
            parallel = stream.bytes_read / 2**20 / (time.monotonic() - t0)
            stream.close()
        except Exception as exc:  # noqa: BLE001
            print(f"{base}: FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        results[base] = {"mb_s_1": round(single, 1), "mb_s_8": round(parallel, 1)}
        print(f"{base}: 1 conn {single:.1f} MB/s, 8 parallel {parallel:.1f} MB/s", flush=True)

    best = max(results, key=lambda b: results[b]["mb_s_8"])
    total_gib = sum(sizes[p] for p in PARTS) / 2**30
    eta_h = total_gib * 1024 / results[best]["mb_s_8"] / 3600
    print(f"fastest mirror {best}: full audio ({total_gib:.1f} GiB) ~{eta_h:.1f} h at "
          f"{results[best]['mb_s_8']} MB/s (download only)", flush=True)

    # first members of the audio tarball (order tells us whether a prefix is a useful subset)
    stream = OrderedRangeStream([(f"{best}/{p}", sizes[p]) for p in PARTS], workers=8)
    members = []
    t0 = time.monotonic()
    with tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode="r|gz") as tf:
        for member in tf:
            members.append({"name": member.name, "mb": round(member.size / 1e6, 1)})
            print(f"  member {len(members)}: {member.name} ({member.size / 1e6:.0f} MB)", flush=True)
            if len(members) >= 6:
                break
    secs = time.monotonic() - t0
    print(f"  compressed bytes read for {len(members)} members: {stream.bytes_read / 1e6:.0f} MB "
          f"in {secs:.0f}s ({stream.bytes_read / 1e6 / secs:.1f} MB/s incl. gunzip)", flush=True)
    stream.close()
    return {"speeds": results, "best": best, "eta_h_download": round(eta_h, 2),
            "first_members": members}


# ----------------------------------------------------------------------------- manifest
@app.function(image=image, volumes={lib.DATA_MOUNT: data_vol}, timeout=60 * 60, cpu=4.0)
def manifest(mirror: str = MIRRORS[0]) -> dict:
    """Stream the 0.81 GiB manifest; extract everything except WAV audio to
    /data/openslr92/manifest/ and write a listing of all members (incl. skipped WAVs)."""
    url = f"{mirror}/{MANIFEST}"
    size = head_size(url)
    out = Path(OUT_DIR) / "manifest"
    out.mkdir(parents=True, exist_ok=True)
    listing, extracted, skipped = [], 0, 0
    stream = OrderedRangeStream([(url, size)], workers=8)
    with tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode="r|gz") as tf:
        for member in tf:
            listing.append({"name": member.name, "size": member.size, "type": "dir" if member.isdir() else "file"})
            if not member.isfile():
                continue
            if member.name.lower().endswith((".wav", ".mp3", ".flac")):
                skipped += 1
                continue
            dest = out / member.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, dest.open("wb") as fh:
                fh.write(src.read())
            extracted += 1
    stream.close()
    (Path(OUT_DIR) / "manifest_listing.json").write_text(json.dumps(listing, indent=1), encoding="utf-8")
    data_vol.commit()
    by_ext: dict = {}
    for item in listing:
        if item["type"] == "file":
            ext = Path(item["name"]).suffix.lower() or "<none>"
            by_ext.setdefault(ext, [0, 0])
            by_ext[ext][0] += 1
            by_ext[ext][1] += item["size"]
    summary = {"members": len(listing), "extracted": extracted, "skipped_audio": skipped,
               "by_ext": {k: {"n": v[0], "mb": round(v[1] / 1e6, 1)} for k, v in sorted(by_ext.items())},
               "top_dirs": sorted({i["name"].split("/")[1] for i in listing if i["name"].count("/") >= 1})[:40]}
    print(json.dumps(summary, indent=1), flush=True)
    return summary


# ----------------------------------------------------------------------------- audio
AUDIO_DIR = f"{OUT_DIR}/audio16k"
FAST_MIRRORS = [MIRRORS[2], MIRRORS[1], MIRRORS[0]]  # elda fastest, then trmal, openslr.org


def get_range_any(urls: tuple[str, ...], start: int, end: int) -> bytes:
    """get_range on the first mirror, falling back to the others (same file path)."""
    last: Exception | None = None
    for url in urls:
        try:
            return get_range(url, start, end, retries=4)
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"  [range] {url.split('/')[2]} failed {start}-{end}: {exc}; next mirror",
                  flush=True)
    raise IOError(f"all mirrors failed for {start}-{end}") from last


class MirrorStream(OrderedRangeStream):
    """OrderedRangeStream whose chunks can be served by any mirror."""

    def __init__(self, parts: list[tuple[str, int]], mirrors: list[str], **kw) -> None:
        self.mirrors = mirrors
        super().__init__(parts, **kw)

    def _fill(self) -> None:
        while len(self.pending) < 2 * self.workers and self.next_idx < len(self.chunks):
            name, lo, hi = self.chunks[self.next_idx]
            urls = tuple(f"{m}/{name}" for m in self.mirrors)
            self.pending.append(self.pool.submit(get_range_any, urls, lo, hi))
            self.next_idx += 1


def _convert_member(name: str, data: bytes) -> dict:
    """48 kHz stereo WAV bytes -> 16 kHz FLAC (channels kept for per-speaker cutting)."""
    import numpy as np
    import soundfile as sf
    import soxr

    stem = Path(name).stem
    dest = Path(AUDIO_DIR) / f"{stem}.flac"
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if sr != 16000:
        audio = soxr.resample(audio, sr, 16000, quality="HQ")
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), np.clip(audio, -1, 1), 16000, subtype="PCM_16", format="FLAC")
    return {"stem": stem, "tar_name": name, "orig_sr": sr, "channels": int(audio.shape[1]),
            "duration": round(audio.shape[0] / 16000, 3)}


@app.function(image=image, volumes={lib.DATA_MOUNT: data_vol}, timeout=60 * 60 * 5,
              cpu=16.0, memory=49152)
def audio(workers: int = 12, max_members: int = 0) -> dict:
    """Stream all 10 parts once (single gzip tar), convert every WAV to 16 kHz FLAC in
    /data/openslr92/audio16k/. Resumable: existing FLACs are skipped (still streamed past)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor as Pool

    sizes = [(p, head_size(f"{FAST_MIRRORS[0]}/{p}")) for p in PARTS]
    total = sum(s for _, s in sizes)
    print(f"[audio] {total / 2**30:.1f} GiB compressed across {len(PARTS)} parts", flush=True)
    Path(AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    existing = {p.stem for p in Path(AUDIO_DIR).glob("*.flac")}
    manifest_path = Path(OUT_DIR) / "audio16k_manifest.json"
    done = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    print(f"[audio] resume: {len(existing)} FLACs already on the volume", flush=True)

    stream = MirrorStream(sizes, FAST_MIRRORS, chunk=16 << 20, workers=10)
    gate = threading.Semaphore(workers + 2)  # bounds members held in RAM (~350 MB each)
    pool = Pool(workers)
    futures, errors = [], []
    t0, n_seen = time.monotonic(), 0

    def run(name: str, data: bytes) -> dict | None:
        try:
            return _convert_member(name, data)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            return None
        finally:
            gate.release()

    with tarfile.open(fileobj=io.BufferedReader(stream, 4 << 20), mode="r|gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.lower().endswith(".wav"):
                continue
            n_seen += 1
            stem = Path(member.name).stem
            if stem in existing and stem in done:
                continue
            data = tf.extractfile(member).read()
            gate.acquire()
            futures.append(pool.submit(run, member.name, data))
            if n_seen % 20 == 0:
                rate = stream.bytes_read / 1e6 / (time.monotonic() - t0)
                print(f"[audio] {n_seen} wavs, {stream.bytes_read / total:.1%} of stream, "
                      f"{rate:.0f} MB/s, eta {(total - stream.bytes_read) / 1e6 / max(rate, 1) / 60:.0f} min",
                      flush=True)
            if n_seen % 100 == 0:
                for f in futures:
                    r = f.result()
                    if r:
                        done[r["stem"]] = r
                futures = []
                manifest_path.write_text(json.dumps(done, indent=1))
                data_vol.commit()
            if max_members and n_seen >= max_members:
                break
    for f in futures:
        r = f.result()
        if r:
            done[r["stem"]] = r
    pool.shutdown()
    stream.close()
    manifest_path.write_text(json.dumps(done, indent=1))
    data_vol.commit()
    hours = sum(v["duration"] for v in done.values()) / 3600
    summary = {"wavs_seen": n_seen, "converted_total": len(done), "hours": round(hours, 1),
               "errors": errors[:20], "n_errors": len(errors),
               "minutes": round((time.monotonic() - t0) / 60, 1)}
    print(json.dumps(summary, indent=1), flush=True)
    return summary


@app.local_entrypoint()
def main() -> None:
    print("Use ::probe, ::manifest or ::audio (see module docstring).")
