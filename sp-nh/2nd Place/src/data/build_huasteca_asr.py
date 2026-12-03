"""Align long-form Western Huasteca transcripts to the original recordings and cut per-speaker clips with quality gates.

Source: competition code, originally `src/data/build_huasteca_asr.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Western Huasteca (nhw): align Amith's transcripts to the fetched audio and cut clips.

Why alignment is needed: the 63 transcripts were timed against EDITED versions of the
recordings (`T1259-ed_...`, `...AMP`, `_corregido`), while the corpus owner's distribution holds
the originals. In 10 recordings the transcript runs past the end of the audio (up to 193 s),
so the edits changed timing. Cutting clips at the transcript timestamps blindly would pair
text with the wrong audio.

Method (per recording, 0.1 s frames, no ASR model needed):
  * stereo = one head-worn mic per speaker, so "who is louder" is visible in the channel
    dominance d(t) = energy_L - energy_R (dB). The transcript gives who talks when:
    y(t) = +1 while speaker A talks alone, -1 while speaker B talks alone.
    Normalized cross-correlation of y with d over lags -> timing offset (global lag).
  * the same correlation in sliding 300 s windows -> local lag, which follows any cuts/
    insertions made by the edits (piecewise offsets)
  * mono recordings: any-speech mask vs frame energy instead of dominance
  * each speaker's channel = sign of the dominance during their solo segments (checked
    against Amith's naming rule "left-channel speaker listed first")
  * multi-candidate matches (original vs `_corregido`): keep the best-correlated candidate
Per-segment gates (thresholds are flags): lag known from a reliable window, speech present
in the speaker's own channel, own channel dominant (solo segments), 0.6-30 s long.

Outputs (volume `nahuatl-data`):
  /data/huasteca_asr/train.tsv          kept clips, Zongolica-compatible columns (+ extras)
  /data/huasteca_asr/segments_all.tsv   every segment with its keep/drop reason
  /data/huasteca_asr/alignment.json     per-recording lags, windows, channel map
  /data/huasteca_asr/alignment_report.txt
  /data/huasteca_asr/clips/<id>.flac    16 kHz mono, speaker's own channel (only with --cut)

Run:
    $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"
    modal run src/data/build_huasteca_asr.py            # diagnose only (no clips written)
    modal run src/data/build_huasteca_asr.py --cut      # also write clips + train.tsv
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

import pipeline_lib as lib
import trs_lib

TRS_DIR = f"{lib.DATA_MOUNT}/huasteca_trs"
AUDIO_DIR = f"{lib.DATA_MOUNT}/huasteca_audio16k"
OUT_DIR = f"{lib.DATA_MOUNT}/huasteca_asr"
HOP = 0.1  # feature frame (s)

app = modal.App("nahuatl-build-huasteca-asr")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install("numpy", "soundfile")
    .add_local_python_source("pipeline_lib", "trs_lib")
)

TSV_COLUMNS = ["id", "audio_path", "original_transcription_file", "original_audio_file",
               "speaker", "start", "end", "transcription", "normalized", "split",
               "lag", "window_r", "channel", "overlap", "speech_frac", "dominance_db"]


# ----------------------------------------------------------------------------- signal helpers
def frame_db(audio, sr: int):
    import numpy as np

    hop = int(HOP * sr)
    n = audio.shape[0] // hop
    x = audio[: n * hop].reshape(n, hop, audio.shape[1]).astype("float64")
    return 10 * np.log10((x ** 2).mean(axis=1) + 1e-10)  # (frames, channels)


def xcorr(y, d, lo: int, hi: int):
    """Pearson-style r(L) = corr(y(t), d(t+L)) for L in [lo, hi] frames (d zero-padded)."""
    import numpy as np

    y0 = y - y.mean()
    ny = np.sqrt((y0 ** 2).sum()) + 1e-9
    dc = d - d.mean()
    n = len(y0)
    ext = np.zeros(n + (hi - lo))
    src_lo, src_hi = max(0, lo), min(len(dc), lo + len(ext))
    if src_hi > src_lo:
        ext[src_lo - lo: src_hi - lo] = dc[src_lo:src_hi]
    dot = np.correlate(ext, y0, mode="valid")
    cs = np.concatenate([[0.0], np.cumsum(ext ** 2)])
    nd = np.sqrt(np.maximum(cs[n:] - cs[:-n], 0)) + 1e-9
    return dot / (ny * nd)


def pause_score(boundaries, energy, lo: int, hi: int):
    """Mono alignment: Transcriber Sync boundaries mostly sit in pauses, so the mean energy
    at the boundaries (shifted by lag L) dips at the right L. Returns a z-score per lag
    (higher = better), comparable to a correlation 'r' after thresholding."""
    import numpy as np

    b = np.asarray(boundaries, dtype=int)
    n = len(energy)
    lags = np.arange(lo, hi + 1)
    idx = b[None, :] + lags[:, None]
    valid = (idx >= 1) & (idx < n - 1)
    idx = np.clip(idx, 1, n - 2)
    # min over +-1 frame tolerates the 0.1 s frame grid
    local = np.minimum(np.minimum(energy[idx - 1], energy[idx]), energy[idx + 1])
    s = np.where(valid, local, np.nan)
    mean = np.nanmean(s, axis=1)
    mean = np.where(np.isnan(mean), np.nanmax(mean), mean)
    return (np.median(mean) - mean) / (mean.std() + 1e-9)


def speaker_masks(segments, speakers, n_frames: int):
    import numpy as np

    masks = {s: np.zeros(n_frames, bool) for s in speakers}
    for seg in segments:
        a, b = int(round(seg["start"] / HOP)), int(round(seg["end"] / HOP))
        if seg["speaker"] in masks:
            masks[seg["speaker"]][max(a, 0):min(b, n_frames)] = True
    union = np.zeros(n_frames, bool)
    for m in masks.values():
        union |= m
    excl = {}
    for s, m in masks.items():
        others = np.zeros(n_frames, bool)
        for s2, m2 in masks.items():
            if s2 != s:
                others |= m2
        excl[s] = m & ~others
    return masks, excl, union


# ----------------------------------------------------------------------------- one recording
def analyze(entry: dict, cut: bool, opts: dict) -> dict:
    import numpy as np
    import soundfile as sf

    doc = trs_lib.parse_transcript(Path(TRS_DIR) / entry["transcript"])
    segs = doc["segments"]
    speakers = list(doc["speakers"]) or sorted({s["speaker"] for s in segs})
    talk = {s: sum(x["end"] - x["start"] for x in segs if x["speaker"] == s) for s in speakers}
    top = sorted(speakers, key=lambda s: -talk[s])[:2]
    n_t = int(np.ceil(max((s["end"] for s in segs), default=0) / HOP)) + 1
    masks, excl, union = speaker_masks(segs, speakers, n_t)
    max_lag = int(opts["max_lag_s"] / HOP)

    # Sync boundaries (frames) for the pause-based mono alignment
    boundaries = sorted({int(round(s["start"] / HOP)) for s in segs} |
                        {int(round(s["end"] / HOP)) for s in segs})

    # ---- pick the candidate member whose audio best fits the transcript.
    # Timing = pause alignment on the combined-channel energy: Sync boundaries sit in pauses,
    # so the energy at the (shifted) boundaries dips sharply at the true lag. Works for
    # monologues too, where channel dominance carries no information (the first version
    # used dominance and lost every mostly-one-speaker stretch).
    best = None
    for cand in entry["candidates"]:
        flac = Path(AUDIO_DIR) / f"{Path(cand['member']).stem}.flac"
        if not flac.exists():
            continue
        audio, sr = sf.read(str(flac), dtype="float32", always_2d=True)
        e = frame_db(audio, sr)
        e_sum = 10 * np.log10((10 ** (e / 10)).sum(axis=1) + 1e-10)
        z = pause_score(boundaries, e_sum, -max_lag, max_lag)
        k = int(np.argmax(z))
        if best is None or z[k] > best["global_r"]:
            best = {"member": cand["member"], "flac": flac, "audio": audio, "sr": sr, "e": e,
                    "e_sum": e_sum, "global_lag": (k - max_lag) * HOP, "global_r": float(z[k])}
    if best is None:
        return {"transcript": entry["transcript"], "status": "no audio", "rows": [], "segments": []}

    audio, sr, e, e_sum = best["audio"], best["sr"], best["e"], best["e_sum"]
    n_a = e.shape[0]
    g = int(round(best["global_lag"] / HOP))
    best["stereo"] = e.shape[1] >= 2 and len(top) == 2
    d = np.clip(e[:, 0] - e[:, 1], -25, 25) if e.shape[1] >= 2 else np.zeros(n_a)
    y = (excl[top[0]].astype(float) - excl[top[1]].astype(float)) if len(top) == 2 else union.astype(float)
    # dominance agreement at the chosen lag: stereo sanity check (not used for timing)
    best["dom_r"] = round(float(xcorr(y, d, g, g)[0]), 3) if best["stereo"] else None

    # ---- sliding-window local lags (follow cuts/insertions from the audio edits)
    win, step, loc = int(opts["window_s"] / HOP), int(opts["step_s"] / HOP), int(opts["local_s"] / HOP)
    r_min = opts["pause_z_min"]
    windows = []
    for t0 in range(0, max(1, n_t - win // 2), step):
        bw = [b for b in boundaries if t0 <= b < t0 + win]
        if len(bw) < 8:
            continue
        rw = pause_score(bw, e_sum, g - loc, g + loc)
        kk = int(np.argmax(rw))
        span = min(win, n_t - t0)
        windows.append({"center": round((t0 + span / 2) * HOP, 1),
                        "lag": round((g - loc + kk) * HOP, 1), "r": round(float(rw[kk]), 3),
                        "n_boundaries": len(bw)})

    if any(entry["transcript"].startswith(p) for p in opts.get("debug", [])):
        print(f"[debug] {entry['transcript'][:40]} global lag {best['global_lag']:+.1f} "
              f"z={best['global_r']:.2f} dom_r={best['dom_r']} windows:", flush=True)
        for w in windows:
            print(f"[debug]    t={w['center']:7.1f}  lag={w['lag']:+7.1f}  z={w['r']:.2f}  "
                  f"nb={w['n_boundaries']}", flush=True)
    # Reliable = strong peak AND (agrees with the whole-recording lag OR is confirmed by a
    # neighbouring reliable window with the same lag) - rejects single-window flukes.
    good = [w for w in windows if w["r"] >= r_min]
    agree = opts["agree_s"]
    for i, w in enumerate(good):
        w["support"] = sum(1 for j, o in enumerate(good)
                           if j != i and abs(o["center"] - w["center"]) <= 3.5 * opts["step_s"]
                           and abs(o["lag"] - w["lag"]) <= agree)
    good = [w for w in good if w["support"] >= 1 or abs(w["lag"] - best["global_lag"]) <= agree]
    lags = [w["lag"] for w in good]
    constant = bool(lags) and (max(lags) - min(lags) <= opts["constant_span_s"])
    const_lag = float(np.median(lags)) if lags else None

    def lag_for(t: float):
        """(lag, strength, source). Constant-lag recordings use one lag everywhere; others
        interpolate only between windows that agree (an edit point lies between windows
        that disagree, so segments there are dropped)."""
        if not good:
            return None, 0.0, "none"
        if constant:
            return const_lag, float(np.median([w["r"] for w in good])), "constant"
        before = [w for w in good if w["center"] <= t]
        after = [w for w in good if w["center"] > t]
        wb = before[-1] if before else None
        wa = after[0] if after else None
        if wb and wa:
            if abs(wb["lag"] - wa["lag"]) <= agree:
                return (wb["lag"] + wa["lag"]) / 2, min(wb["r"], wa["r"]), "between"
            near = wb if t - wb["center"] < wa["center"] - t else wa
            if abs(near["center"] - t) <= opts["step_s"]:
                return near["lag"], near["r"], "nearest"
            return None, 0.0, "edit point"
        near = wb or wa
        if abs(near["center"] - t) <= opts["window_s"] / 2 + opts["step_s"]:
            return near["lag"], near["r"], "edge"
        return None, 0.0, "far from windows"

    # ---- per-channel activity
    floors = [float(np.percentile(e[:, c], 10)) for c in range(e.shape[1])]
    active = np.stack([e[:, c] > floors[c] + opts["active_db"] for c in range(e.shape[1])], axis=1)

    rows = []
    for seg in segs:
        lag, wr, src = lag_for((seg["start"] + seg["end"]) / 2)
        row = {"seg": seg, "lag": lag, "window_r": wr, "lag_source": src, "reason": ""}
        dur = seg["end"] - seg["start"]
        if lag is None:
            row["reason"] = f"no reliable lag ({src})"
        else:
            a = int(round((seg["start"] + lag) / HOP))
            b = int(round((seg["end"] + lag) / HOP))
            if a < 0 or b > n_a or b <= a:
                row["reason"] = "outside audio"
            else:
                row["dom"] = float(d[a:b].mean()) if best["stereo"] else 0.0
                row["active"] = active[a:b].mean(axis=0).tolist()
        if not row["reason"] and not (opts["min_s"] <= dur <= opts["max_s"]):
            row["reason"] = f"duration {dur:.1f}s"
        rows.append(row)

    # ---- speaker -> channel from solo segments' dominance (stereo)
    channel_of, filename_agrees = {}, None
    codes = trs_lib.speaker_codes(doc["audio_filename"] or entry["transcript"])
    code_of = {s: trs_lib.code_for_speaker(doc["speakers"].get(s, ""), codes) for s in speakers}
    if best["stereo"]:
        for s in speakers:
            doms = [r["dom"] for r in rows if "dom" in r and r["seg"]["speaker"] == s and not r["seg"]["overlap"]]
            med = float(np.median(doms)) if doms else 0.0
            channel_of[s] = 0 if med > opts["channel_db"] else 1 if med < -opts["channel_db"] else None
        checks = []
        for s, ch in channel_of.items():
            if ch is not None and code_of.get(s) in codes and len(codes) == 2:
                checks.append(codes.index(code_of[s]) == ch)
        filename_agrees = (sum(checks), len(checks))
    else:
        loud = int(np.argmax(e.mean(axis=0)))  # mono -> 0; one-speaker stereo -> louder ch
        channel_of = {s: loud for s in speakers}

    kept = []
    for row in rows:
        seg = row["seg"]
        if row["reason"]:
            continue
        ch = channel_of.get(seg["speaker"])
        if ch is None:
            row["reason"] = "speaker channel ambiguous"
            continue
        row["channel"] = ch
        row["speech_frac"] = row["active"][ch]
        own_dom = row["dom"] if ch == 0 else -row["dom"]
        row["own_dom"] = own_dom
        if not best["stereo"] and seg["overlap"]:
            row["reason"] = "overlap in mono"
        elif row["speech_frac"] < opts["speech_frac_min"]:
            row["reason"] = "no speech in own channel"
        elif best["stereo"] and not seg["overlap"] and own_dom < opts["own_dom_min_db"]:
            row["reason"] = "other channel dominant"
        else:
            kept.append(row)

    # ---- cut clips
    clip_dir = Path(OUT_DIR) / "clips"
    out_rows = []
    for row in kept:
        seg = row["seg"]
        spk_code = code_of.get(seg["speaker"]) or f"{Path(entry['transcript']).stem[:24]}:{seg['speaker']}"
        cid = hashlib.md5(f"{best['member']}|{seg['speaker']}|{seg['start']:.3f}|{seg['text']}"
                          .encode()).hexdigest()[:12]
        start = max(0.0, seg["start"] + row["lag"] - opts["pad_s"])
        end = min(n_a * HOP, seg["end"] + row["lag"] + opts["pad_s"])
        if cut:
            clip = audio[int(start * sr): int(end * sr), row["channel"]]
            clip_dir.mkdir(parents=True, exist_ok=True)
            sf.write(str(clip_dir / f"{cid}.flac"), clip, sr, format="FLAC", subtype="PCM_16")
        out_rows.append({
            "id": cid, "audio_path": f"clips/{cid}.flac",
            "original_transcription_file": entry["transcript"],
            "original_audio_file": Path(best["member"]).name, "speaker": spk_code,
            "start": f"{start:.3f}", "end": f"{end:.3f}", "transcription": seg["text"],
            "normalized": "", "split": "train", "lag": row["lag"], "window_r": row["window_r"],
            "channel": "LR"[row["channel"]] if best["stereo"] else "M",
            "overlap": int(seg["overlap"]), "speech_frac": round(row["speech_frac"], 3),
            "dominance_db": round(row["own_dom"], 2),
        })

    all_rows = [{"transcript": entry["transcript"], "speaker": r["seg"]["speaker"],
                 "start": r["seg"]["start"], "end": r["seg"]["end"], "overlap": int(r["seg"]["overlap"]),
                 "lag": r["lag"], "window_r": r["window_r"], "lag_source": r["lag_source"],
                 "reason": r["reason"] or "kept", "text": r["seg"]["text"]} for r in rows]
    return {
        "transcript": entry["transcript"], "status": "ok", "member": best["member"],
        "candidates_considered": len(entry["candidates"]), "stereo": best["stereo"],
        "audio_s": round(n_a * HOP, 1), "transcript_end_s": round(n_t * HOP, 1),
        "global_lag": round(best["global_lag"], 1), "global_r": round(best["global_r"], 3),
        "dominance_r": best["dom_r"],
        "windows": windows, "windows_reliable": len(good),
        "lag_range": [min(lags, default=None), max(lags, default=None)],
        "lag_mode": "constant" if constant else ("piecewise" if good else "none"),
        "channel_of": {s: ch for s, ch in channel_of.items()},
        "speaker_codes": code_of, "filename_order_agrees": filename_agrees,
        "n_segments": len(segs), "n_kept": len(out_rows),
        "kept_hours": round(sum(float(r["end"]) - float(r["start"]) for r in out_rows) / 3600, 3),
        "segment_hours": round(sum(s["end"] - s["start"] for s in segs) / 3600, 3),
        "drop_reasons": {k: sum(1 for r in all_rows if r["reason"] == k)
                         for k in sorted({r["reason"] for r in all_rows})},
        "rows": out_rows, "segments": all_rows,
    }


@app.function(image=image, volumes={lib.DATA_MOUNT: data_vol}, cpu=2.0, memory=8192, timeout=60 * 30)
def analyze_remote(entry: dict, cut: bool, opts: dict) -> dict:
    result = analyze(entry, cut, opts)
    if cut:
        data_vol.commit()
    return result


@app.function(image=image, volumes={lib.DATA_MOUNT: data_vol}, cpu=2.0, memory=4096, timeout=60 * 90)
def run(cut: bool, opts: dict) -> dict:
    import numpy as np

    plan = json.loads((Path(AUDIO_DIR) / "plan.json").read_text(encoding="utf-8"))
    entries = plan["matched"]
    if opts.get("only"):
        entries = [e for e in entries if any(e["transcript"].startswith(p) for p in opts["only"])]
    results = list(analyze_remote.map(entries, kwargs={"cut": cut, "opts": opts},
                                      return_exceptions=True))
    data_vol.reload()
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    report, kept_rows, seg_rows, summary = [], [], [], []
    for entry, res in zip(entries, results):
        if isinstance(res, Exception):
            report.append(f"ERROR {entry['transcript']}: {type(res).__name__}: {res}")
            continue
        kept_rows += res.pop("rows")
        seg_rows += res.pop("segments")
        summary.append(res)
        if res["status"] != "ok":
            report.append(f"{res['status'].upper():8s} {res['transcript']}")
            continue
        lr = res["lag_range"]
        report.append(
            f"{res['transcript'][:56]:56s} {'ST' if res['stereo'] else 'MO'} "
            f"lag {res['global_lag']:+7.1f}s z={res['global_r']:5.1f} dom_r={res['dominance_r']} "
            f"{res['lag_mode'][:5]} "
            f"local [{lr[0]}, {lr[1]}] win {res['windows_reliable']}/{len(res['windows'])} "
            f"kept {res['n_kept']}/{res['n_segments']} ({res['kept_hours']:.2f}/{res['segment_hours']:.2f} h) "
            f"fname-order {res['filename_order_agrees']} "
            f"{'cand=' + Path(res['member']).name[-22:] if res['candidates_considered'] > 1 else ''}")
    tot_seg = sum(r["segment_hours"] for r in summary if r["status"] == "ok")
    tot_kept = sum(r["kept_hours"] for r in summary if r["status"] == "ok")
    reasons: dict = {}
    for r in summary:
        for k, v in r.get("drop_reasons", {}).items():
            reasons[k] = reasons.get(k, 0) + v
    header = [f"recordings {len(summary)}/{len(entries)}; transcribed {tot_seg:.2f} h -> kept "
              f"{tot_kept:.2f} h in {len(kept_rows)} clips; speakers "
              f"{len({r['speaker'] for r in kept_rows})}",
              f"segment decisions: {reasons}", f"opts: {opts}", ""]
    text = "\n".join(header + report)
    print(text, flush=True)

    (out / "alignment_report.txt").write_text(text + "\n", encoding="utf-8")
    (out / "alignment.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")

    def write_tsv(path: Path, rows: list[dict], cols: list[str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join(str(r.get(c, "")).replace("\t", " ").replace("\n", " ")
                                   for c in cols) + "\n")

    write_tsv(out / "segments_all.tsv", seg_rows,
              ["transcript", "speaker", "start", "end", "overlap", "lag", "window_r",
               "lag_source", "reason", "text"])
    if cut:
        write_tsv(out / "train.tsv", kept_rows, TSV_COLUMNS)
    data_vol.commit()
    return {"kept_clips": len(kept_rows), "kept_hours": round(tot_kept, 2),
            "segment_hours": round(tot_seg, 2), "reasons": reasons}


@app.local_entrypoint()
def main(cut: bool = False, pause_z_min: float = 3.0,
         agree_s: float = 0.6, constant_span_s: float = 1.0, speech_frac_min: float = 0.25,
         own_dom_min_db: float = 0.0, channel_db: float = 2.0, active_db: float = 10.0,
         max_lag_s: float = 300.0, window_s: float = 300.0, step_s: float = 60.0,
         local_s: float = 90.0, min_s: float = 0.6, max_s: float = 30.0, pad_s: float = 0.15,
         only: str = "", debug: str = "") -> None:
    """--only 04_,16_ restricts to transcripts with those prefixes (diagnosis; does not
    overwrite train.tsv unless --cut). --debug 04_,16_ prints per-window lags."""
    opts = {k: v for k, v in locals().items() if k not in ("cut", "only", "debug")}
    opts["only"] = [p for p in only.split(",") if p]
    opts["debug"] = [p for p in debug.split(",") if p]
    if opts["only"] and cut:
        raise SystemExit("--only is for diagnosis; run --cut on the full set")
    print(run.remote(cut, opts))
