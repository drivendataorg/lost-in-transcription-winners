"""Fetch only the transcribed Western Huasteca recordings from the corpus owner's distribution zip (HTTP Range) into the data volume as 16 kHz FLAC.

Source: competition code, originally `src/data/ingest_huasteca.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Western Huasteca Nahuatl (nhw) audio: fetch ONLY the recordings that have transcripts.

Source: the corpus owner's distribution for MDC challenge participants (permission = his
written license for this competition, which names "Western Hidalgo"):
    http://balsas-nahuatl.org/MDC-challenge/Western-Huasteca-Nahuatl-audios.zip
    57 GiB, 236 WAVs (48 kHz / 16-bit, mostly stereo = one head-worn mic per speaker).

The server supports HTTP Range, so we never download the whole zip:
  1. read the zip's central directory (~40 KB) -> member names, offsets, sizes, CRCs
  2. parse the 63 transcripts on the volume (/data/huasteca_trs, uploaded with
     `modal volume put`) and match each one to zip members by (village code, UID), falling
     back to the transcript file name, then to its speaker codes
  3. for every matched member: stream its compressed bytes (resumable), inflate, check the
     CRC, resample 48 kHz -> 16 kHz KEEPING BOTH CHANNELS (channel = speaker), and write
     /data/huasteca_audio16k/<member stem>.flac
Multi-candidate matches (an original + a `_corregido` version) are all fetched; the
alignment step (src/data/build_huasteca_asr.py) picks the one that fits the transcript.

Run (set UTF-8 first or the modal CLI crashes in PowerShell):
    $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"
    modal run src/data/ingest_huasteca.py::probe            # plan + download-speed test
    modal run --detach src/data/ingest_huasteca.py          # full fetch (spawned, resumable)
Progress: /data/huasteca_audio16k/manifest.json on the volume.
"""

from __future__ import annotations

import io
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

import modal

import pipeline_lib as lib
import trs_lib

ZIP_URL = "http://balsas-nahuatl.org/MDC-challenge/Western-Huasteca-Nahuatl-audios.zip"
TRS_DIR = f"{lib.DATA_MOUNT}/huasteca_trs"
AUDIO_DIR = f"{lib.DATA_MOUNT}/huasteca_audio16k"
UA = {"User-Agent": "Mozilla/5.0 (nahuatl-asr research)"}

app = modal.App("nahuatl-ingest-huasteca")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install("numpy", "soundfile", "soxr")
    .add_local_python_source("pipeline_lib", "trs_lib")
)


# ----------------------------------------------------------------------------- HTTP helpers
class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file (enough for zipfile to read the index)."""

    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as resp:
            self.size = int(resp.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        data = _get_range(self.pos, min(self.size, self.pos + n) - 1)
        self.pos += len(data)
        return data


def _open_range(start: int, end: int, timeout: int = 120):
    req = urllib.request.Request(ZIP_URL, headers={**UA, "Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req, timeout=timeout)


def _get_range(start: int, end: int, retries: int = 5) -> bytes:
    for attempt in range(retries):
        try:
            with _open_range(start, end) as resp:
                return resp.read()
        except Exception:  # noqa: BLE001 - transient network errors
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return b""


# ----------------------------------------------------------------------------- plan
def build_plan() -> dict:
    """Match every transcript to zip members. Pure metadata, no audio downloaded."""
    zf = zipfile.ZipFile(HttpRangeFile(ZIP_URL))
    members = [i for i in zf.infolist() if i.filename.lower().endswith(".wav")]
    by_key: dict = {}
    for m in members:
        by_key.setdefault(trs_lib.recording_key(Path(m.filename).name), []).append(m)

    entries, unmatched = [], []
    for path in sorted(Path(TRS_DIR).iterdir()):
        if path.suffix.lower() not in (".trs", ".eaf"):
            continue
        doc = trs_lib.parse_transcript(path)
        audio = doc["audio_filename"]
        cands, how = [], None
        for source, key in (("audio_filename", trs_lib.recording_key(audio)),
                            ("transcript name", trs_lib.recording_key(path.name))):
            if None not in key and key in by_key:
                cands, how = by_key[key], f"village+uid ({source})"
                break
        if not cands:
            codes = trs_lib.speaker_codes(audio) or trs_lib.speaker_codes(path.name)
            cands = [m for m in members if codes and all(c in m.filename for c in codes)]
            how = f"speaker codes {codes}"
            if len(cands) > 4:
                cands = []
        segs = doc["segments"]
        entry = {
            "transcript": path.name,
            "audio_filename": audio,
            "match": how if cands else None,
            "n_segments": len(segs),
            "transcribed_hours": round(sum(s["end"] - s["start"] for s in segs) / 3600, 3),
            "last_end": max((s["end"] for s in segs), default=0.0),
            "candidates": [
                {"member": m.filename, "header_offset": m.header_offset,
                 "compress_size": m.compress_size, "file_size": m.file_size, "crc": m.CRC,
                 "compress_type": m.compress_type}
                for m in cands
            ],
        }
        (entries if cands else unmatched).append(entry)

    fetch: dict = {}
    for e in entries:
        for c in e["candidates"]:
            fetch[c["member"]] = c
    return {
        "zip_url": ZIP_URL,
        "zip_members_wav": len(members),
        "transcripts": len(entries) + len(unmatched),
        "matched": entries,
        "unmatched": unmatched,
        "fetch": sorted(fetch.values(), key=lambda c: c["member"]),
        "fetch_compressed_gb": round(sum(c["compress_size"] for c in fetch.values()) / 1e9, 2),
        "fetch_wav_gb": round(sum(c["file_size"] for c in fetch.values()) / 1e9, 2),
    }


def summarize_plan(plan: dict) -> None:
    print(f"zip wav members: {plan['zip_members_wav']}  transcripts: {plan['transcripts']}  "
          f"matched: {len(plan['matched'])}  unmatched: {len(plan['unmatched'])}")
    print(f"members to fetch: {len(plan['fetch'])}  ({plan['fetch_compressed_gb']} GB compressed, "
          f"{plan['fetch_wav_gb']} GB WAV)")
    for e in plan["matched"]:
        if len(e["candidates"]) > 1 or not e["match"].startswith("village+uid (audio"):
            print(f"  {e['transcript'][:58]:58s} {e['match']:32s} -> "
                  f"{[Path(c['member']).name[:60] for c in e['candidates']]}")
    for e in plan["unmatched"]:
        print(f"  UNMATCHED: {e['transcript']}  (audio_filename={e['audio_filename']})")


# ----------------------------------------------------------------------------- fetch one member
def _stream_member(cand: dict, tmp_wav: Path, log_prefix: str) -> dict:
    """Download + inflate one zip member to tmp_wav. Resumes the compressed stream on errors."""
    hdr = _get_range(cand["header_offset"], cand["header_offset"] + 29)
    if hdr[:4] != b"PK\x03\x04":
        raise RuntimeError(f"bad local header for {cand['member']}")
    name_len, extra_len = struct.unpack("<HH", hdr[26:30])
    data_start = cand["header_offset"] + 30 + name_len + extra_len
    total = cand["compress_size"]
    if cand["compress_type"] not in (0, 8):
        raise RuntimeError(f"unsupported compression {cand['compress_type']}")
    inflater = zlib.decompressobj(-15) if cand["compress_type"] == 8 else None

    received, crc, written, attempt = 0, 0, 0, 0
    t0 = time.monotonic()
    with tmp_wav.open("wb") as out:
        while received < total:
            try:
                with _open_range(data_start + received, data_start + total - 1, timeout=300) as resp:
                    while True:
                        chunk = resp.read(4 << 20)
                        if not chunk:
                            break
                        received += len(chunk)
                        raw = inflater.decompress(chunk) if inflater else chunk
                        crc = zlib.crc32(raw, crc)
                        written += len(raw)
                        out.write(raw)
                attempt = 0
            except Exception as exc:  # noqa: BLE001 - resume from `received`
                attempt += 1
                if attempt > 8:
                    raise
                print(f"{log_prefix} retry {attempt} at {received / 1e6:.0f} MB "
                      f"({type(exc).__name__})", flush=True)
                time.sleep(min(60, 2 ** attempt))
        if inflater:
            raw = inflater.flush()
            crc = zlib.crc32(raw, crc)
            written += len(raw)
            out.write(raw)
    secs = time.monotonic() - t0
    if (crc & 0xFFFFFFFF) != cand["crc"] or written != cand["file_size"]:
        raise RuntimeError(f"CRC/size mismatch for {cand['member']}: crc {crc:08x} vs "
                           f"{cand['crc']:08x}, size {written} vs {cand['file_size']}")
    return {"download_s": round(secs, 1), "mb_per_s": round(total / 1e6 / max(secs, 1e-6), 2)}


def _resample_to_flac(src_wav: Path, dest: Path) -> dict:
    """48 kHz -> 16 kHz, channels preserved, streamed in 60 s blocks (low memory)."""
    import numpy as np
    import soundfile as sf
    import soxr

    tmp_dest = dest.with_suffix(".partial.flac")
    stats: dict = {}
    with sf.SoundFile(str(src_wav)) as src:
        sr, ch = src.samplerate, src.channels
        stats.update({"orig_sr": sr, "channels": ch, "orig_subtype": src.subtype,
                      "duration": round(src.frames / sr, 3)})
        stream = soxr.ResampleStream(sr, lib.TARGET_SR, ch, dtype="float32", quality="HQ")
        peak = np.zeros(ch)
        sumsq = np.zeros(ch)
        n_out = 0
        with sf.SoundFile(str(tmp_dest), "w", samplerate=lib.TARGET_SR, channels=ch,
                          format="FLAC", subtype="PCM_16") as dst:
            blocks = src.blocks(blocksize=sr * 60, dtype="float32", always_2d=True)
            prev = next(blocks, None)
            while prev is not None:
                nxt = next(blocks, None)
                y = stream.resample_chunk(prev, last=nxt is None)
                if y.ndim == 1:
                    y = y[:, None]
                y = np.clip(y, -1.0, 1.0)
                if len(y):
                    dst.write(y)
                    peak = np.maximum(peak, np.abs(y).max(axis=0))
                    sumsq += (y.astype("float64") ** 2).sum(axis=0)
                    n_out += len(y)
                prev = nxt
    tmp_dest.replace(dest)
    rms = np.sqrt(sumsq / max(1, n_out))
    stats.update({
        "frames_16k": int(n_out),
        "peak": [round(float(p), 4) for p in peak],
        "rms_dbfs": [round(float(20 * np.log10(r + 1e-12)), 1) for r in rms],
    })
    return stats


def _process(cand: dict, force: bool) -> dict:
    stem = Path(cand["member"]).stem
    dest = Path(AUDIO_DIR) / f"{stem}.flac"
    prefix = f"[{stem[:48]}]"
    if dest.exists() and not force:
        return {"member": cand["member"], "flac": str(dest), "status": "cached"}
    tmp_wav = Path("/tmp/huasteca") / f"{stem}.wav"
    tmp_wav.parent.mkdir(parents=True, exist_ok=True)
    try:
        dl = _stream_member(cand, tmp_wav, prefix)
        print(f"{prefix} downloaded {cand['compress_size'] / 1e6:.0f} MB in {dl['download_s']}s "
              f"({dl['mb_per_s']} MB/s), CRC ok", flush=True)
        stats = _resample_to_flac(tmp_wav, dest)
    finally:
        tmp_wav.unlink(missing_ok=True)
    return {"member": cand["member"], "flac": str(dest), "status": "fetched", **dl, **stats}


# ----------------------------------------------------------------------------- Modal functions
@app.function(image=image, volumes={lib.DATA_MOUNT: data_vol}, timeout=60 * 20, cpu=2.0)
def probe(test_mb: int = 64) -> dict:
    """Plan (metadata only) + a download-speed test on the smallest candidate."""
    plan = build_plan()
    summarize_plan(plan)
    Path(AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    (Path(AUDIO_DIR) / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    data_vol.commit()

    from concurrent.futures import ThreadPoolExecutor

    cand = max(plan["fetch"], key=lambda c: c["compress_size"])
    size = test_mb << 20

    def grab(i: int) -> float:
        t0 = time.monotonic()
        with _open_range(cand["header_offset"] + i * size, cand["header_offset"] + (i + 1) * size - 1) as r:
            n = len(r.read())
        return n / 1e6 / (time.monotonic() - t0)

    single = grab(0)
    t0 = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(grab, range(1, 7)))
    aggregate = 6 * size / 1e6 / (time.monotonic() - t0)
    est_h = plan["fetch_compressed_gb"] * 1e3 / max(aggregate, 1e-6) / 3600
    print(f"speed: 1 connection {single:.1f} MB/s, 6 connections {aggregate:.1f} MB/s total "
          f"-> full fetch ~{est_h:.1f} h", flush=True)
    return {"matched": len(plan["matched"]), "unmatched": len(plan["unmatched"]),
            "fetch_gb": plan["fetch_compressed_gb"], "mb_s_1": round(single, 1),
            "mb_s_6": round(aggregate, 1)}


@app.function(image=image, volumes={lib.DATA_MOUNT: data_vol}, timeout=60 * 60 * 20,
              cpu=8.0, memory=16384)  # temp WAVs (<= workers x 1.4 GB) fit the default disk
def fetch(workers: int = 6, force: bool = False) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    Path(AUDIO_DIR).mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    summarize_plan(plan)
    (Path(AUDIO_DIR) / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    manifest_path = Path(AUDIO_DIR) / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    data_vol.commit()

    todo = sorted(plan["fetch"], key=lambda c: -c["compress_size"])  # big ones first
    done_mb, t0, failures = 0.0, time.monotonic(), []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(_process, c, force): c for c in todo}
        for i, fut in enumerate(as_completed(futures), start=1):
            cand = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001 - keep going, report at the end
                failures.append({"member": cand["member"], "error": f"{type(exc).__name__}: {exc}"})
                print(f"[FAIL] {cand['member']}: {type(exc).__name__}: {exc}", flush=True)
                continue
            if result["status"] == "fetched" or cand["member"] not in manifest:
                manifest[cand["member"]] = result
            done_mb += cand["compress_size"] / 1e6
            elapsed = time.monotonic() - t0
            print(f"[{i}/{len(todo)}] {result['status']} {Path(cand['member']).name[:60]}  "
                  f"total {done_mb / 1e3:.1f}/{plan['fetch_compressed_gb']} GB, "
                  f"{done_mb / max(elapsed, 1):.1f} MB/s avg", flush=True)
            manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            data_vol.commit()

    summary = {"fetched_or_cached": len(manifest), "failures": failures,
               "hours_16k": round(sum(m.get("duration", 0) for m in manifest.values()) / 3600, 2)}
    (Path(AUDIO_DIR) / "fetch_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    data_vol.commit()
    print(f"[done] {summary}", flush=True)
    return summary


@app.local_entrypoint()
def main(workers: int = 6, force: bool = False) -> None:
    call = fetch.spawn(workers, force)
    print(f"spawned function_call_id = {call.object_id}")
    print("Launch with `modal run --detach` so the app outlives this terminal.")
    print("Progress: modal volume get nahuatl-data huasteca_audio16k/manifest.json -")
