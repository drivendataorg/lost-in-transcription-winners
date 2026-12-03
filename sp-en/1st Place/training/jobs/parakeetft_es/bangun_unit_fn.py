"""Pemotong paket (SALINAN fungsi split_audio_into_chunks dari bangun_unit.py = qwen_asr 0.0.6) sbg modul impor-aman (28 Sep)."""
import numpy as np


def split_audio_into_chunks(wav, sr, max_chunk_sec, search_expand_sec=5.0, min_window_ms=100.0):
    """salinan qwen_asr/inference/utils.py (qwen-asr 0.0.6) — potong di titik energi terendah, tanpa tumpang/celah; potongan <0,5 dtk dipad."""
    wav = np.asarray(wav, dtype=np.float32); total_len = int(wav.shape[0])
    if total_len / float(sr) <= max_chunk_sec: return [wav]
    max_len = int(max_chunk_sec * sr); expand = int(search_expand_sec * sr); win = max(4, int((min_window_ms / 1000.0) * sr))
    chunks = []; start = 0
    while (total_len - start) > max_len:
        cut = start + max_len; left = max(start, cut - expand); right = min(total_len, cut + expand)
        if right - left <= win:
            boundary = cut
        else:
            seg_abs = np.abs(wav[left:right]); ws = np.convolve(seg_abs, np.ones(win, dtype=np.float32), mode='valid')
            mp = int(np.argmin(ws)); boundary = left + mp + int(np.argmin(seg_abs[mp:mp + win]))
        boundary = int(min(max(boundary, start + 1), total_len)); chunks.append(wav[start:boundary]); start = boundary
    chunks.append(wav[start:total_len])
    mn = int(0.5 * sr)
    return [np.pad(c, (0, mn - len(c))).astype(np.float32) if len(c) < mn else c for c in chunks]
