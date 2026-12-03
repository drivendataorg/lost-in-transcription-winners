"""CPU worker for the optional Parakeet-TDT-0.6B-v3 member (sp-en submission, a_lite). Launched by main.py as a separate
process so it runs in parallel with the GPU systems; never prints anything (stdout/stderr go to /dev/null or a debug file).

    python parakeet_worker.py --model models/parakeet-tdt-0.6b-v3-onnx --list clips.json --out hyps.jsonl --threads 16

Same decoding as the offline hypotheses (ops/lightning/family_decode.py run_parakeet, parakeet_cpu path): onnx-asr 0.12.0
(vendored, MIT) 'nemo-parakeet-tdt-0.6b-v3' fp32 ONNX (istupakov/parakeet-tdt-0.6b-v3-onnx, CC-BY-4.0) on the
onnxruntime CPU EP, one clip per call, whole clip (no chunking), audio loaded with soundfile (librosa fallback) and
resampled to 16 kHz with librosa. Each clip is processed independently. Output: one JSON line per clip {"i": index,
"t": text}, flushed as it goes; at the end <out>.done holds aggregate facts only (counts, times, exception classes).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent


def load16k(p: str) -> np.ndarray:
    import soundfile as sf

    try:
        wav, sr = sf.read(p, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
    except Exception:
        import librosa

        wav, sr = librosa.load(p, sr=None, mono=True)
    if sr != 16000:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--nice", type=int, default=5)
    a = ap.parse_args()
    try:
        os.nice(a.nice)  # the GPU pipeline's host-side work keeps priority
    except Exception:
        pass
    sys.path.insert(0, str(SRC_DIR))  # vendored onnx_asr package
    import onnxruntime as rt

    import onnx_asr

    errors: Counter = Counter()
    t0 = time.time()
    so = rt.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", a.model, quantization=None, sess_options=so,
                                providers=["CPUExecutionProvider"])
    load_s = time.time() - t0
    paths = json.loads(Path(a.list).read_text(encoding="utf-8"))
    t1 = time.time()
    n_empty = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for i, p in enumerate(paths):
            try:
                res = model.recognize([load16k(p)], sample_rate=16000)[0]
                text = (res if isinstance(res, str) else getattr(res, "text", str(res))).strip()
            except Exception as e:
                errors[type(e).__name__] += 1
                f.write(json.dumps({"i": i, "t": "", "f": 1}) + "\n")  # FAILED marker: main keeps ROVER for this clip
                f.flush()
                continue
            n_empty += not text
            f.write(json.dumps({"i": i, "t": text}, ensure_ascii=False) + "\n")
            f.flush()
    info = {"n": len(paths), "empty": n_empty, "errors": dict(errors), "load_s": round(load_s, 1),
            "decode_s": round(time.time() - t1, 1), "ort": rt.__version__, "onnx_asr": getattr(onnx_asr, "__version__", "?"),
            "threads": a.threads}
    tmp = a.out + ".done.tmp"
    Path(tmp).write_text(json.dumps(info), encoding="utf-8")
    os.replace(tmp, a.out + ".done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
