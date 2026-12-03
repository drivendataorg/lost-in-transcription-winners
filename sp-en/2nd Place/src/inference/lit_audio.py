"""Audio loading: any of mp3/wav/flac/webm -> mono float32 at 16 kHz.

Tries soundfile (libsndfile >= 1.1 reads mp3), then torchaudio, then librosa.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TARGET_SR = 16_000


def _resample(x: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    if sr == target:
        return x
    try:
        import torch
        import torchaudio.functional as AF

        return AF.resample(torch.from_numpy(x), sr, target).numpy()
    except Exception:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, target)
        return resample_poly(x, target // g, sr // g).astype(np.float32)


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    path = str(path)
    x = sr = None
    try:
        import soundfile as sf

        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:
        try:
            import torchaudio

            t, sr = torchaudio.load(path)
            x = t.mean(0).numpy().astype(np.float32)
        except Exception:
            import librosa

            x, sr = librosa.load(path, sr=None, mono=True)
            x = x.astype(np.float32)
    return np.ascontiguousarray(_resample(x, int(sr), target_sr), dtype=np.float32)


def duration_seconds(path: str | Path) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return info.frames / info.samplerate
    except Exception:
        return len(load_audio(path)) / TARGET_SR


def layer_norm_waveform(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Per-utterance zero-mean/unit-variance (== F.layer_norm(w, w.shape), omniASR)."""
    m = x.mean()
    v = x.var()
    return ((x - m) / np.sqrt(v + eps)).astype(np.float32)
