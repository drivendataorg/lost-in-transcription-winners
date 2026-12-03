"""ASR backend: ensemble of fine-tuned omniASR CTC models (HF Wav2Vec2ForCTC exports), each
decoded with KenLM + pyctcdecode, combined by word-level ROVER.

Runtime compatibility (competition image: torch 2.11+cu130, transformers<5 (4.57.6),
pyctcdecode 0.5.0, kenlm 0.3.0, numpy>=2.3, NO fairseq2 / omnilingual_asr):
  * models are plain `transformers.Wav2Vec2ForCTC` (exported by MODAL/export_hf_ctc.py,
    logits verified identical to fairseq2); nothing here imports fairseq2.
  * decoding uses only pyctcdecode + kenlm (both pinned in the runtime).

assets/
  ensemble.json   {"members": [{"name": "3b", "dir": "m_3b", "alpha": 0.5, "beta": 0.0}, ...],
                   "pivot": "3b", "beam": 64, "keep_ids": [...],
                   "combine": "rover" | "mbr_rover",
                   "lm_by_variety": {"azz": "azz_o4.arpa", "nhi": "nhi_o4.arpa",
                                     "nhw": "all_o4.arpa", "default": "all_o4.arpa"}}
  m_<name>/       config.json, model.safetensors (fp16), labels.json
  kenlm/*.arpa

Why ROVER and not frame averaging: separately trained CTC models spike on different frames;
averaging posteriors produced mass deletions (0.48-0.91 WER on dev-val), while ROVER over
the LM-decoded hypotheses gave 0.3238 vs 0.3388 for the best single model.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("LIT_ASSETS") or HERE / "assets")
SAMPLE_RATE = 16_000
MAX_WINDOW_S = 45.0
UNK = "\u2047"

# The runtime also ships tensorflow; without these, `import transformers` initialises TF
# (measured locally: ~50 s before the model even loads), which alone would blow the
# 1-minute smoke-test limit. We only use the PyTorch classes.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


# ------------------------------------------------------------------------------ audio
def load_audio(path: Path):
    import numpy as np

    try:
        import librosa

        audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    except Exception:  # noqa: BLE001 - soundfile + scipy polyphase fallback
        from math import gcd

        import soundfile as sf
        from scipy.signal import resample_poly

        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            g = gcd(sr, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // g, sr // g)
    return np.asarray(audio, dtype="float32")


def normalize(audio):
    import numpy as np

    return (audio - audio.mean()) / np.sqrt(audio.var() + 1e-5)


# ------------------------------------------------------------------------------ text
_ACUTE = str.maketrans("áéíóú", "aeiou")


def clean(text: str) -> str:
    text = re.sub("\ufffe<[^>]*>", "", text).replace(UNK, " ")
    return re.sub(r"\s+", " ", text).strip()


# Verbatim copy of the competition scorer's normaliser (runtime score.py, mirrored in
# MODAL/pipeline_lib.normalize_text). Used ONLY to bring Whisper's punctuated, cased output
# into the same token space as the CTC members before voting.
def _lower_initial(match: re.Match) -> str:
    delimiter, first, second = match.group(1), match.group(2), match.group(3)
    if first.isupper() and not (second and second.isupper()):
        first = first.lower()
    return delimiter + first + second


def score_normalize(text: str) -> str:
    text = text.replace("~", "")
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"\(\?+\)", " ", text)
    text = re.sub(r"\(([^()]*)\)", r"\1", text)
    text = text.replace("#x27;", "'")
    text = re.sub('[¿¡";:]+', " ", text)
    text = re.sub(r"(^\s*|[.!?—]\s*)([^\W\d_])([^\W\d_]?)", _lower_initial, text)
    text = text.replace("—", ", ")
    text = re.sub(",+", " ", text)
    text = re.sub("[!?]+", " ", text)
    text = text.replace("...", "!ELLIPSIS!").replace(".", " ").replace("!ELLIPSIS!", "...")
    while " ... " in text:
        text = text.replace(" ... ", " ")
    return re.sub(r"\s+", " ", text).strip()


def nhi_postprocess(text: str) -> str:
    """nhi refs write Nahuatl words without stress accents (ojkon); Zacatlán training text
    keeps Amith's (ojkón). Strip acute accents on Nahuatl-looking words only."""
    out = []
    for w in text.split():
        lw = w.lower()
        nahuatl = re.search(r"(k|tl|ts|x|j[aeiou]?$|uj|ku)", lw) and not re.search(
            r"(qu|c[aeiou]|ll|ñ|g|v|z|h)", lw)
        out.append(w.translate(_ACUTE) if nahuatl else w)
    return " ".join(out)


def rover(hypotheses: list[str], pivot_index: int = 0) -> str:
    """Word-level majority vote aligned to a pivot (ties -> pivot's word; insertions
    relative to the pivot are dropped). Same function as EDA/analyze_ensemble.rover."""
    pivot = hypotheses[pivot_index].split()
    if not pivot:
        others = [h for h in hypotheses if h.strip()]
        return others[0] if len(others) > len(hypotheses) // 2 else ""
    votes: list[list[str]] = [[w] for w in pivot]
    for index, hyp in enumerate(hypotheses):
        if index == pivot_index:
            continue
        other = hyp.split()
        for tag, i1, i2, j1, j2 in SequenceMatcher(a=pivot, b=other, autojunk=False).get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    votes[i1 + k].append(other[j1 + k])
            elif tag == "replace":
                for k in range(i2 - i1):
                    votes[i1 + k].append(other[j1 + k] if j1 + k < j2 else "")
            elif tag == "delete":
                for k in range(i2 - i1):
                    votes[i1 + k].append("")
    out = []
    for slot, slot_votes in enumerate(votes):
        counts = Counter(slot_votes)
        best = max(counts.values())
        winners = [w for w, c in counts.items() if c == best]
        choice = pivot[slot] if pivot[slot] in winners else winners[0]
        if choice:
            out.append(choice)
    return " ".join(out)


_VARIETY_HINTS = (
    ("azz", ("azz", "highland puebla", "tetela", "cuetzalan")),
    ("nhi", ("nhi", "zacatl", "tenango")),
    ("nhw", ("nhw", "huasteca", "western huasteca")),
)


def variety_of(language: str) -> str:
    """Map the manifest `language` value to azz / nhi / nhw, or "" (-> default LM, no strip).

    S05/S06 logs show `language[:3]` never matched on the platform (only all_o4.arpa was
    ever loaded, even on dev-derived smoke clips that are azz/nhi), so the value is not a
    bare ISO code there. Match the code anywhere in the string (e.g. "nah-azz",
    "azz_MX"), then dialect names."""
    s = (language or "").strip().lower()
    if not s:
        return ""
    for code, hints in _VARIETY_HINTS:
        if re.search(rf"(^|[^a-z]){code}([^a-z]|$)", s):
            return code
    for code, hints in _VARIETY_HINTS:
        if any(h in s for h in hints[1:]):
            return code
    return ""


def word_edit_distance(a: str, b: str) -> int:
    """Levenshtein distance over whitespace tokens (= S+D+I, same as jiwer's word count)."""
    x, y = a.split(), b.split()
    if not x or not y:
        return max(len(x), len(y))
    prev = list(range(len(y) + 1))
    for i, wx in enumerate(x, 1):
        cur = [i] + [0] * len(y)
        for j, wy in enumerate(y, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wx != wy))
        prev = cur
    return prev[-1]


def mbr(candidates: list[str]) -> str:
    """Minimum-Bayes-risk selection: the candidate with the smallest summed word edit
    distance to all other candidates (ties -> earliest, i.e. the pivot)."""
    costs = [sum(word_edit_distance(c, o) for k, o in enumerate(candidates) if k != j)
             for j, c in enumerate(candidates)]
    return candidates[costs.index(min(costs))]


def combine(hyps: list[str], pivot: int, method: str) -> str:
    """"rover": pivot-aligned word vote (S06). "mbr_rover": MBR over the member outputs
    plus the ROVER output as an extra candidate (held-out dev 0.3184 vs 0.3238 for ROVER-4,
    P(better)=0.98 by paired bootstrap; EDA/combine_study.py)."""
    if len(hyps) == 1:
        return hyps[0]
    voted = rover(hyps, pivot)
    if method == "mbr_rover":
        ordered = [hyps[pivot]] + [h for k, h in enumerate(hyps) if k != pivot]
        return mbr(ordered + [voted])
    return voted


# ------------------------------------------------------------------------------ model
class EnsembleTranscriber:
    name = "omniasr-ctc-ensemble"

    def __init__(self, assets: Path = ASSETS) -> None:
        import numpy as np
        import torch

        self.np, self.torch = np, torch
        cfg = json.loads((assets / "ensemble.json").read_text(encoding="utf-8"))
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.dtype = dtype
        self.members = []
        for m in cfg["members"]:
            try:
                self.members.append(self._load_member(assets, m, dtype))
            except Exception as exc:  # noqa: BLE001 - a broken member must not kill the run
                print(f"[asr] member {m['name']} failed to load: {type(exc).__name__}", flush=True)
        if not self.members:
            raise RuntimeError("no ensemble member loaded")
        names = [m["name"] for m in self.members]
        self.pivot = names.index(cfg["pivot"]) if cfg["pivot"] in names else 0
        self.lm_dir = assets / "kenlm"
        self.decoders: dict = {}
        self._lid_models = None
        # text voters (Whisper via faster-whisper): their normalised transcript is inserted
        # into the vote at `position` (held-out: right after the pivot is best, by CV)
        self.text_voters = []
        for tv in cfg.get("text_voters", []):
            try:
                self.text_voters.append({**tv, "model": self._load_whisper(assets / tv["dir"])})
            except Exception as exc:  # noqa: BLE001 - a broken voter must not kill the run
                print(f"[asr] text voter {tv.get('name')} failed to load: {type(exc).__name__}", flush=True)
        self.name += f"[{len(self.members)}:{','.join(names)}"
        self.name += "".join(f"+{tv['name']}" for tv in self.text_voters) + "]"

    @staticmethod
    def _load_whisper(model_dir: Path):
        """faster-whisper (CTranslate2) with a real 1 s encode as cuBLAS probe (cuBLAS loads
        lazily on the first encode, not at construction); CPU int8 fallback."""
        import numpy as np
        import torch
        from faster_whisper import WhisperModel

        attempts = ([("cuda", "float16")] if torch.cuda.is_available() else []) + [("cpu", "int8")]
        last = None
        for device, compute in attempts:
            try:
                model = WhisperModel(str(model_dir), device=device, compute_type=compute,
                                     local_files_only=True)
                list(model.transcribe(np.zeros(16_000, dtype=np.float32), language="es",
                                      beam_size=1)[0])
                print(f"[asr] whisper voter on {device}/{compute}", flush=True)
                return model
            except Exception as exc:  # noqa: BLE001
                last = exc
                print(f"[asr] whisper {device} failed ({type(exc).__name__})", flush=True)
        raise RuntimeError(f"whisper voter could not load: {type(last).__name__}")

    def _voter_texts(self, audio) -> list[tuple[int, str]]:
        import time

        # Runtime guard: voters marked "optional" are skipped once the process has been
        # transcribing for longer than cfg["optional_voter_cutoff_s"] (default 4500 s of the
        # 6600 s budget). Worst measured case (Modal, 4.1 s/clip with them) still finishes the
        # remaining clips at the S09 rate (~1.4 s/clip) well inside the limit.
        if not hasattr(self, "_t0"):
            self._t0 = time.monotonic()
        cutoff = float(self.cfg.get("optional_voter_cutoff_s", 4500))
        late = time.monotonic() - self._t0 > cutoff
        if late and not getattr(self, "_late_logged", False):
            print("[asr] optional voters disabled (time guard)", flush=True)
            self._late_logged = True
        out = []
        for tv in self.text_voters:
            if late and tv.get("optional"):
                continue
            try:
                segs, _ = tv["model"].transcribe(audio, language="es", beam_size=5,
                                                 condition_on_previous_text=False)
                text = score_normalize(" ".join(s.text.strip() for s in segs))
            except Exception:  # noqa: BLE001 - skip this voter for this clip
                continue
            if text:
                out.append((int(tv.get("position", len(self.members))), text))
        return out

    def _load_member(self, assets: Path, m: dict, dtype) -> dict:
        """kind "omni" (default): omniASR CTC exported to Wav2Vec2ForCTC, raw layer-normed
        waveform input. kind "w2vbert": Wav2Vec2BertForCTC + its SeamlessM4TFeatureExtractor
        (bundled preprocessor_config.json). Each member has its own labels.json and kept
        symbol ids (`keep_ids`, falling back to the global list)."""
        np, torch = self.np, self.torch
        mdir = assets / m["dir"]
        kind = m.get("kind", "omni")
        fe = None
        if kind == "w2vbert":
            from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC

            model = Wav2Vec2BertForCTC.from_pretrained(str(mdir), dtype=dtype)
            fe = SeamlessM4TFeatureExtractor.from_pretrained(str(mdir))
        else:
            from transformers import Wav2Vec2ForCTC

            model = Wav2Vec2ForCTC.from_pretrained(str(mdir), dtype=dtype)
        model.to(self.device).eval()
        labels = json.loads((mdir / "labels.json").read_text(encoding="utf-8"))
        keep_ids = m.get("keep_ids") or self.cfg["keep_ids"]
        return {**m, "kind": kind, "model": model, "fe": fe,
                "keep": torch.tensor(keep_ids, dtype=torch.long, device=self.device),
                "labels": self._pyctc_labels([labels[i] for i in keep_ids])}

    @staticmethod
    def _pyctc_labels(labels: list[str]) -> list[str]:
        out = list(labels)
        out[0] = ""
        for i in (1, 2, 3):
            out[i] = f"\ufffe<{i}>"
        out[4] = " "
        seen = set()
        for i, lab in enumerate(out):
            if lab in seen and i > 4:
                out[i] = f"\ufffe<dup{i}>"
            seen.add(out[i])
        return out

    def _decoder(self, member: dict, variety: str):
        lm_map = self.cfg["lm_by_variety"]
        lm_name = lm_map.get(variety) or lm_map["default"]
        key = (tuple(member["labels"]), lm_name, member["alpha"], member["beta"])
        if key not in self.decoders:
            from pyctcdecode import build_ctcdecoder

            path = self.lm_dir / lm_name
            self.decoders[key] = build_ctcdecoder(
                member["labels"], kenlm_model_path=str(path) if path.exists() else None,
                alpha=member["alpha"], beta=member["beta"])
        return self.decoders[key]

    def _segments(self, audio) -> list:
        """Split long audio at the quietest 200 ms between 60 % and 100 % of the max window
        (recursively). Held-out S08 deletions concentrate in 30-47 s clips (corr(D, dur)
        0.59) while training clips are mostly <= 30 s."""
        np = self.np
        max_s = float(os.environ.get("LIT_MAX_WINDOW_S") or self.cfg.get("max_window_s", MAX_WINDOW_S))
        window = int(max_s * SAMPLE_RATE)
        if len(audio) <= window:
            return [audio]
        hop = SAMPLE_RATE // 100  # 10 ms frames
        n = len(audio) // hop
        energy = np.square(audio[: n * hop].reshape(n, hop)).mean(1)
        smooth = np.convolve(energy, np.ones(20) / 20, mode="same")  # 200 ms
        out, start = [], 0
        while len(audio) - start > window:
            lo, hi = (start + int(0.6 * window)) // hop, (start + window) // hop
            cut = (lo + int(np.argmin(smooth[lo:hi]))) * hop if hi > lo else start + window
            out.append(audio[start:cut])
            start = cut
        out.append(audio[start:])
        return out

    def _piece_logprobs(self, member: dict, piece):
        torch = self.torch
        model = member["model"]
        with torch.inference_mode():
            if member["kind"] == "w2vbert":
                feats = member["fe"](piece, sampling_rate=SAMPLE_RATE, return_tensors="pt")
                x = feats["input_features"].to(self.device, self.dtype)
                logits = model(x).logits[0].float()
            else:
                x = torch.from_numpy(normalize(piece))[None].to(self.device, self.dtype)
                logits = model(x).logits[0].float()
            logits = logits[:, member["keep"]]
            return torch.log_softmax(logits, dim=-1).cpu().numpy()

    def _logprobs(self, member: dict, audio):
        pieces = self._segments(audio)
        # ctx_s > 0 (cfg or LIT_CTX_S): each long-clip window is run with ctx_s seconds of
        # audio context on both sides, only the frames of its own core span are kept, and the
        # stitched frames are decoded once (no LM reset, no blank-prone window edges).
        ctx = float(os.environ.get("LIT_CTX_S") or self.cfg.get("ctx_s", 0) or 0)
        if ctx > 0 and len(pieces) > 1:
            c = int(ctx * SAMPLE_RATE)
            frames, start = [], 0
            for piece in pieces:
                s, e = start, start + len(piece)
                start = e
                a, b = max(0, s - c), min(len(audio), e + c)
                lp = self._piece_logprobs(member, audio[a:b])
                r = lp.shape[0] / (b - a)
                frames.append(lp[int(round((s - a) * r)): int(round((e - a) * r))])
            return [self.np.concatenate(frames)]
        return [self._piece_logprobs(member, p) for p in pieces if len(p) >= SAMPLE_RATE // 10]

    @staticmethod
    def _greedy(lp, labels) -> str:
        ids = lp.argmax(-1).tolist()
        out, prev = [], None
        for t in ids:
            if t != prev and t > 3:
                out.append(labels[t])
            prev = t
        return "".join(out)

    def _decode_combine(self, logprobs: list, variety: str, voters=()) -> str:
        beam = int(self.cfg.get("beam", 64))
        hyps = []
        for m, lps in zip(self.members, logprobs):
            texts = []
            for lp in lps:
                try:
                    texts.append(self._decoder(m, variety).decode(lp, beam_width=beam))
                except Exception:  # noqa: BLE001 - fall back to greedy for this window
                    texts.append(self._greedy(lp, m["labels"]))
            hyps.append(clean(" ".join(texts)))
        pivot = self.pivot
        # insert text voters: non-negative positions index the final list (ascending), a
        # negative position appends at the end (in config order)
        for pos, text in sorted(v for v in voters if v[0] >= 0):
            pos = min(pos, len(hyps))
            hyps.insert(pos, text)
            if pos <= pivot:
                pivot += 1
        hyps.extend(text for pos, text in voters if pos < 0)
        return combine(hyps, pivot, str(self.cfg.get("combine", "rover")))

    def _lm_name(self, variety: str) -> str:
        lm_map = self.cfg["lm_by_variety"]
        return lm_map.get(variety) or lm_map["default"]

    def _text_lid(self, text: str) -> str:
        """Guess azz/nhi/nhw from decoded text: per-word KenLM log10 prob under each
        per-variety LM + offset, argmax. Held-out dev: 84 % raw, 91 % 2-fold CV with the
        offsets (MODAL/variety_id_study.py). Returns "" on any problem (-> default path)."""
        lid = self.cfg.get("text_lid") or {}
        if not lid or not text.strip():
            return ""
        try:
            if self._lid_models is None:
                import kenlm

                self._lid_models = {v: kenlm.Model(str(self.lm_dir / f))
                                    for v, f in lid["lms"].items() if (self.lm_dir / f).exists()}
            if len(self._lid_models) < 2:
                return ""
            n = len(text.split()) + 1
            offsets = lid.get("offsets", {})
            scores = {v: m.score(text, bos=True, eos=True) / n + float(offsets.get(v, 0.0))
                      for v, m in self._lid_models.items()}
            return max(scores, key=scores.get)
        except Exception:  # noqa: BLE001 - LID is an optimisation, never a failure
            self._lid_models = self._lid_models or {}
            return ""

    def transcribe(self, audio_path: Path, language: str = "") -> str:
        audio = load_audio(audio_path)
        variety = variety_of(language)
        logprobs = [self._logprobs(m, audio) for m in self.members]
        voters = self._voter_texts(audio) if self.text_voters else []
        text = self._decode_combine(logprobs, variety, voters)
        if not variety:
            # manifest `language` unusable -> infer the variety from the first-pass text,
            # re-decode only if that changes the LM (nhw shares the default all-LM)
            variety = self._text_lid(text)
            if variety and self._lm_name(variety) != self._lm_name(""):
                text = self._decode_combine(logprobs, variety, voters)
        return nhi_postprocess(text) if variety == "nhi" else text


def load_transcriber():
    return EnsembleTranscriber()
