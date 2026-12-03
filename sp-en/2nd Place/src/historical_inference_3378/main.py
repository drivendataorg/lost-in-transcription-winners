"""Submission entrypoint — Lost in Transcription, Spanish-English track (Whisper / faster-whisper).

Runs inside the official runtime (Python 3.12, 1x A100 80 GB, no network, 2 h limit):

    /code_execution/data/clips/*.mp3           read-only test audio
    /code_execution/data/test_metadata.csv     audio_filename, file_duration_seconds, language
    /code_execution/src/                        this zip (main.py, rover.py, postproc.py, sub_config.json, models/)
    /code_execution/submission/submission.csv   output

sub_config.json lists decoding systems (CT2 model dir + faster-whisper options), run in order. Every
system uses the batched VAD pipeline, so the bilingual prompt is applied to every <= 30 s chunk of long
clips. With several systems the per-clip outputs are combined by word-level ROVER (rover.py). A time guard
skips the remaining systems once the budget is used up. Each clip is processed independently; logs are
aggregate progress lines only (no file names, languages or text). LIT_DATA_DIR / LIT_SUBMISSION_PATH
override the paths for local tests.

Optional CN-fusion stage (sub_config.json "optional", absent/disabled = the plain ROVER path above, unchanged): systems
marked "optional" (e.g. a fine-tuned turbo) are decoded AFTER the ROVER systems, Parakeet-TDT (onnx-asr, CPU) runs in a
separate process in parallel with the GPU work (parakeet_worker.py), Qwen3-ASR (qwen-asr, transformers backend, bf16)
runs on the GPU last, and cn_fuse.py fuses the members into the ROVER 1-best with frozen parameters, then the post
rules. A time guard (projected runtime from test_metadata.csv durations and per-stage costs; re-projected mid-run
from measured times) runs the optional members only if everything fits in the budget; otherwise, or on any failure or
incomplete member, the output is exactly the ROVER result (written to disk before the optional stage starts).
LIT_FORCE_FALLBACK=1 forces that fallback (tests). Logs: which members ran and stage times only.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
for _k, _v in (("TF_CPP_MIN_LOG_LEVEL", "3"), ("TF_ENABLE_ONEDNN_OPTS", "0"), ("TRANSFORMERS_VERBOSITY", "error"),
               ("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1"), ("TOKENIZERS_PARALLELISM", "false")):
    os.environ.setdefault(_k, _v)  # log hygiene only (the platform keeps <= 500 log lines): no effect on decoding
sys.path.insert(0, str(SRC_DIR))

import postproc  # noqa: E402
import rover  # noqa: E402

DATA_DIR = Path(os.environ.get("LIT_DATA_DIR", "/code_execution/data"))
SUBMISSION_PATH = Path(os.environ.get("LIT_SUBMISSION_PATH", "/code_execution/submission/submission.csv"))
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}"[:300], flush=True)


def extract_bundle() -> str:
    """bundle.zip (if shipped) holds the optional stage's code, the vendored onnx_asr + dist-info and the small files of
    the optional model dirs: extracted into SRC_DIR (same layout as unbundled), so the outer zip has few entries (the
    runtime entrypoint prints ~3 log lines per zip entry). The ROVER path never needs it."""
    b = SRC_DIR / "bundle.zip"
    if not b.exists():
        return ""
    import zipfile

    t0 = time.time()
    try:
        with zipfile.ZipFile(b) as z:
            n = len(z.namelist())
            z.extractall(SRC_DIR)
        return f"bundle: {n} files extracted in {time.time() - t0:.1f}s"
    except Exception as e:
        return f"bundle: extraction failed ({type(e).__name__}); optional stage will fall back"


def read_manifest() -> list[dict]:
    for name in ("test_metadata.csv", "submission_format.csv"):
        p = DATA_DIR / name
        if p.exists():
            with open(p, encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
    raise FileNotFoundError("no test_metadata.csv / submission_format.csv in data dir")


FALLBACK = "eh"  # never write an empty transcript: the platform validator rejects empty cells (read as NaN)
FAILED = "\x00FAILED\x00"  # an optional member could not decode this clip (exception / worker error); "" = a real empty decode


def fuse_or_keep(rover_final: str, pivot: str, member_texts: dict[str, str], params: dict, post: list,
                 pivot_name: str = "rover3") -> tuple[str, str, list[str]]:
    """One clip of the optional CN stage. If ANY member FAILED on this clip, the clip keeps the ROVER result (a failed
    member must never vote "" and delete words). Else CN fusion + post rules; an empty fusion also keeps ROVER.
    Returns (text, status in {"fused", "failed", "empty"}, failed member names)."""
    from cn_fuse import fuse_clip

    failed = [f for f, t in member_texts.items() if t == FAILED]
    if failed:
        return rover_final, "failed", failed
    txt = fuse_clip(pivot, member_texts, params, pivot_name)
    if not txt.strip():
        return rover_final, "empty", []
    return postproc.apply(txt, post), "fused", []


def expected_ids(rows: list[dict]) -> list[str]:
    """Row order/set of submission_format.csv when present (the validator's reference), else test_metadata."""
    p = DATA_DIR / "submission_format.csv"
    if p.exists():
        with open(p, encoding="utf-8", newline="") as f:
            return [r["audio_filename"] for r in csv.DictReader(f)]
    return [r["audio_filename"] for r in rows]


def write_submission(rows: list[dict], preds: dict[str, str]) -> None:
    """Atomic write (temp file + os.replace); every row non-empty; row set == submission_format."""
    ids = expected_ids(rows)
    assert len(ids) == len(set(ids)) == len(rows) and set(ids) == {r["audio_filename"] for r in rows}, "row set mismatch"
    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SUBMISSION_PATH.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["audio_filename", "transcript"])
        for a in ids:
            t = " ".join((preds.get(a) or "").split()) or FALLBACK
            w.writerow([a, t])
    os.replace(tmp, SUBMISSION_PATH)


def dur(r: dict) -> float:
    try:
        return float(r.get("file_duration_seconds") or 0)
    except ValueError:
        return 0.0


def sha12(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:12]


def log_startup(cfg: dict) -> None:
    """Pipeline-only facts (package, config, versions, GPU, model hashes); nothing about test data."""
    log(f"package: {json.dumps(cfg.get('_package', {}))}")
    log("config: " + json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, ensure_ascii=False)[:280])
    try:
        import ctranslate2
        import faster_whisper
        import torch

        log(f"versions: ctranslate2 {ctranslate2.__version__}, faster-whisper {faster_whisper.__version__}, "
            f"torch {torch.__version__}, compute_type {cfg.get('compute_type', 'float16')}")
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            log(f"gpu: {torch.cuda.get_device_name(0)}, free {free / 2**30:.1f}/{total / 2**30:.1f} GiB")
    except Exception as e:
        log(f"startup info unavailable: {type(e).__name__}")
    extra = [v["model"] for k, v in (cfg.get("optional") or {}).items() if isinstance(v, dict) and "model" in v]
    for m in sorted({s["model"] for s in cfg["systems"]} | set(extra)):
        d = SRC_DIR / m
        files = ", ".join(f"{f.name}:{sha12(f)}" for f in sorted(d.iterdir()) if f.is_file()) if d.exists() else "MISSING"
        log(f"model {m}: {files}"[:290])


class OptionalPlan:
    """Optional members + CN fusion with a time guard (sub_config.json "optional"). Costs are
    [fixed_s, s_per_clip, s_per_audio_s] per stage ("whisper" per ROVER system, "turbo" per optional Whisper system,
    "qwen", "parakeet" (CPU, parallel), "fusion"), measured in the official Docker image. Nothing about the test data
    is logged: only the decision, which members ran and stage times."""

    def __init__(self, cfg: dict, rows: list[dict], total_audio: float):
        self.o, self.cfg, self.rows = cfg["optional"], cfg, rows
        self.n, self.audio = len(rows), total_audio
        self.budget = float(self.o.get("budget_s", 6000))
        self.parts = int(cfg.get("progress_parts", 10))
        self.safety = float(self.o.get("safety", 1.3))
        self.opt_systems = [s for s in cfg["systems"] if s.get("optional")]
        self.n_core = len(cfg["systems"]) - len(self.opt_systems)
        self.hard = self.budget - self.safety * self.est("fusion")  # optional members must finish before this
        self.pk_proc = None
        self.active = True
        forced = os.environ.get("LIT_FORCE_FALLBACK", "") == "1" or bool(self.o.get("force_fallback"))
        gpu = (self.n_core * self.est("whisper") + sum(self.est(s.get("cost", "turbo")) for s in self.opt_systems)
               + self.est("qwen") + (self.est("omni") if "omni" in self.o else 0.0))
        proj = (time.time() - T0) + self.safety * (max(gpu, self.est("parakeet")) + self.est("fusion"))
        if forced:
            self.off("forced by LIT_FORCE_FALLBACK")
        elif proj > self.budget:
            self.off("projected runtime over budget")
        else:
            log("optional members: planned (projection within budget)")
            self.start_parakeet()

    def est(self, k: str) -> float:
        f, c, a = self.o["cost"][k]
        return float(f) + float(c) * self.n + float(a) * self.audio

    def off(self, reason: str) -> None:
        if self.active:
            log(f"fallback: ROVER result only ({reason})")
        self.active = False
        self.kill_parakeet()

    # ---- Parakeet (separate CPU process) ----
    def start_parakeet(self) -> None:
        import subprocess
        import tempfile

        pc = self.o["parakeet"]
        th = str(int(pc.get("threads", 16)))
        tmp = self.tmp = Path(tempfile.mkdtemp(prefix="lit_opt_"))
        lst = tmp / "clips.json"
        lst.write_text(json.dumps([str(DATA_DIR / "clips" / r["audio_filename"]) for r in self.rows]), encoding="utf-8")
        self.pk_out = tmp / "parakeet.jsonl"
        env = dict(os.environ, OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th)
        err = open(SUBMISSION_PATH.parent / "parakeet_worker.err", "w") if os.environ.get("LIT_DEBUG_WORKER") == "1" else subprocess.DEVNULL
        self.pk_t0 = time.time()
        self.pk_proc = subprocess.Popen([sys.executable, str(SRC_DIR / "parakeet_worker.py"), "--model", str(SRC_DIR / pc["model"]),
                                         "--list", str(lst), "--out", str(self.pk_out), "--threads", th],
                                        stdout=subprocess.DEVNULL, stderr=err, env=env)
        log(f"parakeet: started (CPU process, {th} threads)")

    def kill_parakeet(self) -> None:
        p = self.pk_proc
        if p is not None and p.poll() is None:
            p.kill()
            p.wait()
        self.pk_proc = None

    def pk_done(self) -> Path:
        return Path(str(self.pk_out) + ".done")

    def pk_remaining(self) -> float:
        if self.pk_done().exists():
            return 0.0
        k = 0
        try:
            with open(self.pk_out, encoding="utf-8") as f:
                k = sum(1 for line in f if line.endswith("\n"))
        except OSError:
            pass
        el = time.time() - self.pk_t0
        if k == 0:
            return max(0.0, self.est("parakeet") - el)
        done_a = sum(dur(r) for r in self.rows[:k])
        frac = 0.5 * (k / max(self.n, 1) + done_a / max(self.audio, 1.0))
        return el * (1 - frac) / max(frac, 1e-6)

    def pk_failed(self) -> bool:
        return self.pk_proc is None or (self.pk_proc.poll() is not None and not self.pk_done().exists())

    # ---- guard ----
    def fits(self, gpu_pred_left: float, what: str) -> bool:
        if self.pk_failed():
            self.off("parakeet worker failed")
            return False
        scale = min(10.0, max(0.3, self.gpu_t / max(self.gpu_pred, 1e-6)))
        proj = (time.time() - T0) + self.safety * (max(scale * gpu_pred_left, self.pk_remaining()) + self.est("fusion"))
        if proj > self.budget:
            self.off(f"projected runtime over budget before {what}")
            return False
        return True

    def run(self, final, pivot_raw, core_out, core_complete, t_core, post, stage_t, health, decode_errors) -> dict:
        try:
            return self._run(final, pivot_raw, core_out, core_complete, t_core, post, stage_t, health, decode_errors)
        except Exception as e:
            decode_errors[f"optional:{type(e).__name__}"] += 1
            self.off("optional stage error")
            return final
        finally:
            self.kill_parakeet()
            if getattr(self, "tmp", None) is not None:
                import shutil

                shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, final, pivot_raw, core_out, core_complete, t_core, post, stage_t, health, decode_errors) -> dict:
        import gc

        if not self.active:
            return final
        if not core_complete:
            self.off("ROVER systems incomplete")
            return final
        self.gpu_pred, self.gpu_t = self.n_core * self.est("whisper"), t_core
        members: dict[str, dict[str, str]] = {}
        for i, sysc in enumerate(self.opt_systems):
            left = (sum(self.est(s.get("cost", "turbo")) for s in self.opt_systems[i:]) + self.est("qwen")
                    + (self.est("omni") if "omni" in self.o else 0.0))
            if not self.fits(left, sysc["name"]):
                return final
            t0 = time.time()
            out = self.whisper_member(sysc, health, decode_errors)
            gc.collect()
            stage_t[sysc["name"]] = time.time() - t0
            if out is None:
                self.off(f"{sysc['name']} not finished within budget")
                return final
            members[sysc["name"]] = out
            self.gpu_pred += self.est(sysc.get("cost", "turbo"))
            self.gpu_t += time.time() - t0
        if "omni" in self.o:
            if not self.fits(self.est("omni") + self.est("qwen"), "omni"):
                return final
            t0 = time.time()
            out = self.omni_member(stage_t, decode_errors)
            gc.collect()
            stage_t["omni"] = time.time() - t0
            if out is None:
                self.off("omni not finished within budget")
                return final
            members["omni"] = out
            self.gpu_pred += self.est("omni")
            self.gpu_t += time.time() - t0
        if not self.fits(self.est("qwen"), "qwen"):
            return final
        t0 = time.time()
        out = self.qwen_member(stage_t, decode_errors)
        gc.collect()
        stage_t["qwen"] = time.time() - t0
        if out is None:
            self.off("qwen not finished within budget")
            return final
        members["qwen"] = out
        t0 = time.time()
        out = self.wait_parakeet()
        stage_t["parakeet_wait"] = time.time() - t0
        if out is None:
            return final
        members["parakeet"] = out
        t0 = time.time()
        fused = self.fuse(final, pivot_raw, core_out, members, post, health, decode_errors)
        stage_t["fusion"] = time.time() - t0
        dump = os.environ.get("LIT_DUMP_MEMBERS", "")  # LOCAL validation only (never set on the platform): member outputs
        if dump:
            Path(dump).write_text(json.dumps({"core": core_out, "members": members, "pivot_raw": pivot_raw, "rover": final,
                                              "fused": fused}, ensure_ascii=False), encoding="utf-8")
        return fused

    # ---- GPU members ----
    def whisper_member(self, sysc: dict, health, decode_errors) -> dict | None:
        """Same batched VAD decode (+ no-VAD re-decode of empty outputs) as the ROVER systems."""
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        name = sysc["name"]
        t_load = time.time()
        pipe = BatchedInferencePipeline(WhisperModel(str(SRC_DIR / sysc["model"]), device=self.cfg.get("device", "cuda"),
                                                     compute_type=self.cfg.get("compute_type", "float16")))
        log(f"{name}: loaded {sysc['model']} in {time.time() - t_load:.0f}s")
        opts = {"beam_size": 5, "task": "transcribe", "batch_size": int(self.cfg.get("batch_size", 8))} | sysc.get("options", {})
        preds: dict[str, str] = {}
        step = max(1, self.n // self.parts)
        t0 = time.time()
        for k, r in enumerate(self.rows):
            if time.time() - T0 > self.hard:
                return None
            path = str(DATA_DIR / "clips" / r["audio_filename"])
            err = False
            try:
                segs, _ = pipe.transcribe(path, **opts)
                text = " ".join(s.text.strip() for s in segs).strip()
            except Exception as e:
                decode_errors[f"{name}:batched:{type(e).__name__}"] += 1
                text, err = "", True
            if not text:
                health[f"{name}:vad_empty_redecodes"] += 1
                try:
                    seq_opts = {kk: v for kk, v in opts.items() if kk != "batch_size"}
                    segs, _ = pipe.model.transcribe(path, vad_filter=False, condition_on_previous_text=False, **seq_opts)
                    text, err = " ".join(s.text.strip() for s in segs).strip(), False
                except Exception as e:
                    decode_errors[f"{name}:novad:{type(e).__name__}"] += 1
                    text, err = "", True
            preds[r["audio_filename"]] = FAILED if err else text
            if k % step == 0:
                log(f"{name} progress {k}/{self.n} ({time.time() - t0:.0f}s)")
        del pipe
        log(f"{name} done in {time.time() - t0:.0f}s")
        return preds

    def omni_member(self, stage_t, decode_errors) -> dict | None:
        """Fine-tuned omniASR CTC 1B (omni_en oall): the offline decode path (scripts/omni_decode_panels.py): lit_audio
        load (16 kHz), omni_decoding.infer_logprobs in groups of 48 clips in manifest order (30 s chunks, 2 s overlap,
        90 s padded audio per batch, fp16 autocast on fp32-loaded weights), greedy CTC, clean_text, then the I rule."""
        import torch

        import lit_audio
        import omni_decoding as OD

        oc = self.o["omni"]
        torch.set_num_threads(max(1, (os.cpu_count() or 24) - int(self.o["parakeet"].get("threads", 16))))
        t_load = time.time()
        import contextlib

        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn), contextlib.redirect_stderr(dn):
            m = OD.load_model_dir(str(SRC_DIR / oc["model"]), device="cuda", dtype=None)
        stage_t["omni_load"] = time.time() - t_load
        log(f"omni: loaded {oc['model']} in {time.time() - t_load:.0f}s")
        gs = int(oc.get("group", 48))
        kw = dict(chunk_s=float(oc.get("chunk_s", 30.0)), overlap_s=float(oc.get("overlap_s", 2.0)),
                  max_batch_seconds=float(oc.get("max_batch_seconds", 90.0)), amp=oc.get("amp", "fp16"))

        labels, blank = m.labels, m.blank_id

        def text(lp) -> str:
            return postproc.post_i(OD.clean_text(OD.greedy_decode_logprobs(lp, labels, blank)))

        preds: dict[str, str] = {}
        step = max(1, (self.n // gs) // self.parts)
        t0 = time.time()
        try:
            for gi, i in enumerate(range(0, self.n, gs)):
                if time.time() - T0 > self.hard:
                    return None
                batch = self.rows[i:i + gs]
                try:
                    wavs = [lit_audio.load_audio(DATA_DIR / "clips" / r["audio_filename"]) for r in batch]
                    texts = [text(lp) for lp in OD.infer_logprobs(m, wavs, **kw)]
                except Exception as e:
                    decode_errors[f"omni:group:{type(e).__name__}"] += 1
                    texts = []
                    for r in batch:  # the failing group again, one clip at a time
                        try:
                            w = lit_audio.load_audio(DATA_DIR / "clips" / r["audio_filename"])
                            texts.append(text(OD.infer_logprobs(m, [w], **kw)[0]))
                        except Exception as e2:
                            decode_errors[f"omni:clip:{type(e2).__name__}"] += 1
                            texts.append(FAILED)
                for r, t in zip(batch, texts):
                    preds[r["audio_filename"]] = t
                if gi % step == 0:
                    log(f"omni progress {i}/{self.n} ({time.time() - t0:.0f}s)")
        finally:
            del m
            import gc

            gc.collect()
            torch.cuda.empty_cache()
        log(f"omni done in {time.time() - t0:.0f}s")
        return preds

    def qwen_member(self, stage_t, decode_errors) -> dict | None:
        """Qwen3-ASR zero-shot, language auto, transformers backend, bf16, batches of 8 in manifest order, max_new_tokens
        2048 (as the offline hypotheses: ops/lightning/family_decode.py run_qwen)."""
        import contextlib
        import warnings

        qc = self.o["qwen"]
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        if "vllm" not in sys.modules:
            sys.modules["vllm"] = None  # qwen_asr's optional vLLM backend is not used: skip importing vllm
        warnings.filterwarnings("ignore")
        devnull = open(os.devnull, "w")
        t_load = time.time()
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            import torch
            import transformers

            transformers.logging.set_verbosity_error()
            torch.set_num_threads(max(1, (os.cpu_count() or 24) - int(self.o["parakeet"].get("threads", 16))))
            from qwen_asr import Qwen3ASRModel

            bs = int(qc.get("batch", 8))
            m = Qwen3ASRModel.from_pretrained(str(SRC_DIR / qc["model"]), dtype=torch.bfloat16, device_map="cuda:0",
                                              max_inference_batch_size=bs, max_new_tokens=int(qc.get("max_new_tokens", 2048)))
        stage_t["qwen_load"] = time.time() - t_load
        log(f"qwen: loaded {qc['model']} in {time.time() - t_load:.0f}s")
        preds: dict[str, str] = {}
        step = max(1, (self.n // bs) // self.parts)
        t0 = time.time()
        try:
            for bi, i in enumerate(range(0, self.n, bs)):
                if time.time() - T0 > self.hard:
                    return None
                batch = self.rows[i:i + bs]
                paths = [str(DATA_DIR / "clips" / r["audio_filename"]) for r in batch]
                try:
                    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                        res = m.transcribe(audio=paths, language=None)
                    texts = [(x.text or "").strip() for x in res]
                except Exception as e:
                    decode_errors[f"qwen:batch:{type(e).__name__}"] += 1
                    texts = []
                    for p in paths:  # the failing batch again, one clip at a time
                        try:
                            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                                texts.append((m.transcribe(audio=[p], language=None)[0].text or "").strip())
                        except Exception as e2:
                            decode_errors[f"qwen:clip:{type(e2).__name__}"] += 1
                            texts.append(FAILED)
                for r, t in zip(batch, texts):
                    preds[r["audio_filename"]] = t
                if bi % step == 0:
                    log(f"qwen progress {i}/{self.n} ({time.time() - t0:.0f}s)")
        finally:
            del m
            import gc

            gc.collect()
            torch.cuda.empty_cache()
        log(f"qwen done in {time.time() - t0:.0f}s")
        return preds

    def wait_parakeet(self) -> dict | None:
        while not self.pk_done().exists():
            if self.pk_failed():
                self.off("parakeet worker failed")
                return None
            if time.time() - T0 > self.hard:
                self.off("parakeet not finished within budget")
                return None
            time.sleep(1.0)
        info = json.loads(self.pk_done().read_text(encoding="utf-8"))
        got: dict[int, str] = {}
        with open(self.pk_out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    got[int(d["i"])] = FAILED if d.get("f") else d["t"]  # "f": the worker could not decode it
        if sorted(got) != list(range(self.n)):
            self.off("parakeet output incomplete")
            return None
        log(f"parakeet: done (worker load {info.get('load_s')}s, decode {info.get('decode_s')}s, "
            f"ort {info.get('ort')}, errors {info.get('errors')})")
        return {r["audio_filename"]: got[i] for i, r in enumerate(self.rows)}

    # ---- fusion ----
    def fuse(self, final, pivot_raw, core_out, members, post, health, decode_errors) -> dict:
        from collections import Counter

        fz = self.o["fusion"]
        src = {**core_out, **members}
        mm = [(f, s) for f, s in fz["members"]]
        if any(s not in src for _, s in mm):
            self.off("fusion member missing")
            return final
        out = dict(final)
        n_failed_clips, failed_by_member = 0, Counter()
        for k, r in enumerate(self.rows):
            if k % 25 == 0 and time.time() - T0 > self.budget:
                self.off("fusion over budget")
                return final
            a = r["audio_filename"]
            try:
                txt, status, failed = fuse_or_keep(final[a], pivot_raw.get(a, ""), {f: src[s].get(a, FAILED) for f, s in mm},
                                                   fz["params"], post, fz.get("pivot", "rover3"))
            except Exception as e:
                decode_errors[f"fusion:{type(e).__name__}"] += 1
                continue  # this clip keeps the ROVER result
            if status == "failed":
                n_failed_clips += 1
                failed_by_member.update(failed)
            elif status == "empty":
                health["fused_empty_kept_rover"] += 1
            out[a] = txt
        log(f"fusion: applied (members {', '.join(f for f, _ in mm)}; ran {', '.join(members)}); "
            f"clips kept ROVER for member failures: {n_failed_clips} {dict(failed_by_member)}")
        return out


def main() -> None:
    from collections import Counter

    cfg = json.loads((SRC_DIR / "sub_config.json").read_text(encoding="utf-8"))
    bundle_msg = extract_bundle()
    log_startup(cfg)
    if bundle_msg:
        log(bundle_msg)
    rows = read_manifest()
    total_audio = sum(dur(r) for r in rows)  # used only by the time guard, never logged
    log(f"clips: {len(rows)}")
    write_submission(rows, {})  # safety net: a valid file exists even if something fails later
    plan = OptionalPlan(cfg, rows, total_audio) if (cfg.get("optional") or {}).get("enabled") else None
    core = [s for s in cfg["systems"] if not s.get("optional")]  # == cfg["systems"] without the optional stage

    from faster_whisper import BatchedInferencePipeline, WhisperModel

    health: Counter = Counter()
    decode_errors: Counter = Counter()  # exception CLASS per stage only, never messages
    stage_t: dict[str, float] = {}
    budget_s = float(cfg.get("time_budget_s", 6000))
    outputs: list[dict[str, str]] = []
    loaded: dict[str, BatchedInferencePipeline] = {}
    rtf_est = None  # seconds of compute per second of audio, measured on the first system
    post = cfg.get("post", [])
    t_core0 = time.time()
    for si, sysc in enumerate(core):
        elapsed = time.time() - T0
        if si > 0 and rtf_est is not None and elapsed + rtf_est * total_audio * 1.3 > budget_s:
            log(f"time guard: systems {si}..{len(core) - 1} skipped (budget)")
            break
        mdir = str(SRC_DIR / sysc["model"])
        if mdir not in loaded:
            loaded.clear()  # keep at most one model in memory
            t_load = time.time()
            loaded[mdir] = BatchedInferencePipeline(WhisperModel(mdir, device=cfg.get("device", "cuda"),
                                                                 compute_type=cfg.get("compute_type", "float16")))
            stage_t["load"] = stage_t.get("load", 0.0) + time.time() - t_load
            log(f"system {si}: loaded {sysc['model']} in {time.time() - t_load:.0f}s")
        pipe = loaded[mdir]
        opts = {"beam_size": 5, "task": "transcribe", "batch_size": int(cfg.get("batch_size", 8))} | sysc.get("options", {})
        t_sys = time.time()
        preds: dict[str, str] = {}
        step = max(1, len(rows) // int(cfg.get("progress_parts", 10)))
        for k, r in enumerate(rows):
            if time.time() - T0 > budget_s:  # hard bound for every system, the first one included
                log(f"time guard: system {si} stopped at {k}/{len(rows)} (budget)")
                break
            path = str(DATA_DIR / "clips" / r["audio_filename"])
            try:
                segs, _ = pipe.transcribe(path, **opts)
                text = " ".join(s.text.strip() for s in segs).strip()
            except Exception as e:
                decode_errors[f"batched:{type(e).__name__}"] += 1
                text = ""
            if not text:  # VAD found no speech (very short/quiet clip): one plain 30 s-window decode without VAD
                health["vad_empty_redecodes"] += 1
                try:
                    seq_opts = {kk: v for kk, v in opts.items() if kk != "batch_size"}
                    segs, _ = pipe.model.transcribe(path, vad_filter=False, condition_on_previous_text=False, **seq_opts)
                    text = " ".join(s.text.strip() for s in segs).strip()
                except Exception as e:
                    decode_errors[f"novad:{type(e).__name__}"] += 1
                    text = ""
                if not text:
                    health["empty_after_redecode"] += 1
            preds[r["audio_filename"]] = text
            if k % step == 0:
                log(f"system {si} progress {k}/{len(rows)} ({time.time() - t_sys:.0f}s)")
                if si == 0:  # partial results of the first system survive a timeout
                    write_submission(rows, {a: postproc.apply(h, post) for a, h in preds.items()})
        stage_t[f"system{si}"] = time.time() - t_sys
        if si > 0 and len(preds) < len(rows):  # an unfinished later system would bias ROVER: drop it
            log(f"system {si} incomplete, not used")
            break
        outputs.append(preds)
        if si == 0:
            rtf_est = (time.time() - t_sys) / max(total_audio, 1.0)
            write_submission(rows, {a: postproc.apply(h, post) for a, h in preds.items()})
        log(f"system {si} done in {time.time() - t_sys:.0f}s")

    t_comb = time.time()
    weights = [float(s.get("weight", 1.0)) for s in core[: len(outputs)]]
    pivot_raw: dict[str, str] = {}  # pre-post ROVER text per clip (the CN-fusion pivot)
    final: dict[str, str] = {}
    for r in rows:
        a = r["audio_filename"]
        pairs = [(o[a], w) for o, w in zip(outputs, weights) if o.get(a, "").strip()]
        if not pairs:
            final[a] = FALLBACK
            pivot_raw[a] = ""
            health["filler_used"] += 1
            continue
        try:
            text = rover.rover([h for h, _ in pairs], [w for _, w in pairs]) if len(pairs) > 1 else pairs[0][0]
        except Exception as e:
            decode_errors[f"rover:{type(e).__name__}"] += 1
            text = pairs[0][0]
        if not text.strip():
            health["rover_empty_fallbacks"] += 1
            text = pairs[0][0]  # best-ranked system with a non-empty output
        pivot_raw[a] = text
        final[a] = postproc.apply(text, post)
    stage_t["rover+post"] = time.time() - t_comb
    if plan is not None:  # optional CN-fusion stage; `final` stays the ROVER result unless everything completes
        loaded.clear()
        pipe = None  # noqa: F841  (release the last ROVER model before the optional GPU members)
        write_submission(rows, final)  # the ROVER result is on disk before any optional member runs
        core_out = {s["name"]: o for s, o in zip(core, outputs)}
        final = plan.run(final, pivot_raw, core_out, len(outputs) == len(core), time.time() - t_core0, post,
                         stage_t, health, decode_errors)
    t_w = time.time()
    write_submission(rows, final)
    stage_t["write"] = time.time() - t_w
    with open(SUBMISSION_PATH, encoding="utf-8", newline="") as f:
        written = list(csv.DictReader(f))
    n_empty = sum(1 for w in written if not w["transcript"].strip())
    rowset_ok = [w["audio_filename"] for w in written] == expected_ids(rows)
    log("stage times: " + ", ".join(f"{k} {v:.0f}s" for k, v in stage_t.items()))
    log(f"health: {dict(health)}; decode_errors: {dict(decode_errors)}")
    log(f"{'OK' if (rowset_ok and n_empty == 0) else 'CHECK FAILED'} {len(written)}/{len(rows)} rows, {n_empty} empty, "
        f"rowset==submission_format {rowset_ok}, systems used {len(outputs)}, total {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
