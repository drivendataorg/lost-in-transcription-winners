"""Parsers for Transcriber .trs and ELAN .eaf long-form transcripts.

Source: competition code, originally `src/data/trs_lib.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Parsers for Amith's transcription files: Transcriber `.trs` and ELAN `.eaf`.

Pure standard library, so it runs locally and inside any Modal image
(`.add_local_python_source("trs_lib")`).

Both parsers return the same structure:

    {
      "file": <transcript filename>,
      "audio_filename": <recording the transcript was timed against, no extension>,
      "speakers": {speaker_id: speaker_name},
      "segments": [{"start": s, "end": e, "speaker": speaker_id, "text": raw_text,
                    "overlap": bool}, ...],
    }

`text` is the raw Amith-convention transcript (vowel length `:`, `*Spanish**`, `...`), to be
mapped later with `pipeline_lib.amith_to_competition`.

Transcriber specifics handled:
  * one segment per `<Sync>` interval; end = next Sync or the Turn's endTime
  * two-speaker turns (`speaker="spk1 spk2"`): text after `<Who nb="k"/>` belongs to the k-th
    listed speaker, over the same Sync interval (`overlap=True`). Treating that text as one
    string is the bug that made the first Zacatlán updated-transcript comparison unusable.
  * `<Comment>` / `<Event>` / `<Background>` are empty elements; the text AFTER them (their
    tail) still belongs to the current segment
  * turns without a `speaker` attribute are skipped (as in Pugh's create_asr_dataset.py)
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path


class TranscriptParseError(ValueError):
    pass


def _read_xml(path: Path) -> ET.Element:
    raw = Path(path).read_bytes()
    try:
        return ET.fromstring(raw)  # honours the file's own encoding declaration
    except ET.ParseError:
        pass
    # Fallback: decode, drop the DTD line, escape stray ampersands.
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    text = re.sub(r"<\?xml[^>]*\?>", "", text)
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text)
    text = re.sub(r"&(?!\w+;|#\d+;|#x[0-9a-fA-F]+;)", "&amp;", text)
    try:
        return ET.fromstring(text)
    except ET.ParseError as exc:
        raise TranscriptParseError(f"{Path(path).name}: {exc}") from exc


def _clean(text: str) -> str:
    return " ".join(text.split())


def parse_trs(path: Path | str) -> dict:
    path = Path(path)
    root = _read_xml(path)
    speakers = {s.get("id"): (s.get("name") or "").strip() for s in root.iter("Speaker")}
    segments: list[dict] = []

    for turn in root.iter("Turn"):
        turn_speakers = (turn.get("speaker") or "").split()
        if not turn_speakers:
            continue
        turn_start = float(turn.get("startTime"))
        turn_end = float(turn.get("endTime"))
        multi = len(set(turn_speakers)) > 1

        # Walk the turn's children in order, collecting text per (sync index, who index).
        sync_times: list[float] = []
        buffers: dict[tuple[int, int], list[str]] = {}
        sync_idx, who_idx = -1, 0

        def add(text: str | None) -> None:
            if text and text.strip():
                key = (max(sync_idx, 0), who_idx)
                buffers.setdefault(key, []).append(text)

        if turn.text and turn.text.strip():  # text before the first Sync (rare)
            sync_times.append(turn_start)
            sync_idx = 0
            add(turn.text)
        for child in turn:
            if child.tag == "Sync":
                t = float(child.get("time"))
                slot_empty = not any(k[0] == sync_idx for k in buffers)
                if sync_times and sync_times[-1] == t and slot_empty:
                    pass  # duplicate Sync at the same time: keep one slot
                else:
                    sync_times.append(t)
                    sync_idx = len(sync_times) - 1
                who_idx = 0
            elif child.tag == "Who":
                who_idx = max(0, int(child.get("nb", "1")) - 1)
            add(child.tail)

        if not sync_times:
            continue
        bounds = sync_times + [turn_end]
        for (s_idx, w_idx), parts in sorted(buffers.items()):
            text = _clean(" ".join(parts))
            if not text:
                continue
            speaker = turn_speakers[w_idx] if w_idx < len(turn_speakers) else turn_speakers[0]
            start, end = bounds[s_idx], bounds[s_idx + 1]
            if end <= start:
                continue
            segments.append({
                "start": round(start, 3), "end": round(end, 3), "speaker": speaker,
                "text": text, "overlap": multi,
            })

    return {
        "file": path.name,
        "audio_filename": (root.get("audio_filename") or "").rsplit("/", 1)[-1],
        "speakers": speakers,
        "segments": segments,
    }


def parse_eaf(path: Path | str, tier_type: str = "Transcripción") -> dict:
    """ELAN: one top-level tier per speaker (LINGUISTIC_TYPE_REF == tier_type, no parent)."""
    path = Path(path)
    root = _read_xml(path)
    slots = {s.get("TIME_SLOT_ID"): s.get("TIME_VALUE") for s in root.iter("TIME_SLOT")}
    media = [m.get("MEDIA_URL") or m.get("RELATIVE_MEDIA_URL") or "" for m in root.iter("MEDIA_DESCRIPTOR")]
    speakers: dict[str, str] = {}
    segments: list[dict] = []
    for tier in root.iter("TIER"):
        if tier.get("PARENT_REF") or tier.get("LINGUISTIC_TYPE_REF") != tier_type:
            continue
        name = (tier.get("PARTICIPANT") or tier.get("TIER_ID") or "").strip()
        spk = f"spk{len(speakers) + 1}"
        speakers[spk] = name
        for ann in tier.iter("ALIGNABLE_ANNOTATION"):
            t1, t2 = slots.get(ann.get("TIME_SLOT_REF1")), slots.get(ann.get("TIME_SLOT_REF2"))
            text = _clean(ann.findtext("ANNOTATION_VALUE") or "")
            if t1 is None or t2 is None or not text:
                continue
            start, end = int(t1) / 1000, int(t2) / 1000
            if end > start:
                segments.append({"start": round(start, 3), "end": round(end, 3),
                                 "speaker": spk, "text": text, "overlap": False})
    # overlap flag: any other speaker's segment intersects this one
    segments.sort(key=lambda s: (s["start"], s["speaker"]))
    for i, seg in enumerate(segments):
        for other in segments[max(0, i - 20): i + 20]:
            if other is not seg and other["speaker"] != seg["speaker"] \
                    and other["start"] < seg["end"] and seg["start"] < other["end"]:
                seg["overlap"] = True
                break
    audio = media[0].rsplit("/", 1)[-1] if media else ""
    audio = re.sub(r"\.(wav|WAV|mp3|flac)$", "", audio)
    return {"file": path.name, "audio_filename": audio, "speakers": speakers, "segments": segments}


def parse_transcript(path: Path | str) -> dict:
    path = Path(path)
    if path.suffix.lower() == ".eaf":
        return parse_eaf(path)
    return parse_trs(path)


# ----------------------------------------------------------------------------- naming helpers
SPEAKER_CODE = re.compile(r"[A-Z]{2}[A-Za-z]\d{3}")
UID = re.compile(r"(\d{4}-\d{2}-\d{2}-[a-z])")
# 5-letter village code = first all-letter 5-char token (edit prefixes like T1259-ed_, REV2_,
# OKT965-ed_ contain digits so they never match). Mixed case allowed: `STrsa` (San Trinidad?).
VILLAGE = re.compile(r"(?:^|_)([A-Z][A-Za-z]{4})(?=[_-])")


def recording_key(name: str) -> tuple[str | None, str | None]:
    """(village code, UID) - the stable part of Amith's file names ('Axihu', '2023-10-26-c').
    Survives the edit prefixes/suffixes (T1259-ed_, REV2_, AMP, _corregido)."""
    uid = UID.search(name)
    village = VILLAGE.search(name)
    return (village.group(1) if village else None, uid.group(1) if uid else None)


def speaker_codes(name: str) -> list[str]:
    """Speaker codes in file-name order. Amith: LEFT channel speaker listed first."""
    return SPEAKER_CODE.findall(name)


def initials(full_name: str) -> str:
    """'Martha Pérez Hernández' -> 'MPH' (accents stripped) - matches code prefixes (MPH564)."""
    import unicodedata

    words = [w for w in re.split(r"[\s.]+", full_name) if w and w[0].isalpha()]
    letters = "".join(w[0] for w in words)
    letters = unicodedata.normalize("NFKD", letters).encode("ascii", "ignore").decode()
    return letters.upper()


def code_for_speaker(name: str, codes: list[str]) -> str | None:
    """Match a transcript speaker name to one of the file-name speaker codes by initials."""
    ini = initials(name)
    if not ini:
        return None
    exact = [c for c in codes if c[:3].upper() == ini[:3]]
    if len(exact) == 1:
        return exact[0]
    loose = [c for c in codes if c[0].upper() == ini[0] and c[1:3].upper() in ini[1:]]
    return loose[0] if len(loose) == 1 else None
