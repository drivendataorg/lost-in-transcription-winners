"""ASR engines used both by the competition entrypoint (main.py) and the
local dev-set evaluator. Must only depend on packages present in the
competition runtime (transformers 4.57.6, qwen-asr 0.0.6, torch,
librosa/soundfile).

Engine selection: a model whose config.json has model_type "qwen3_asr"
(or an id containing "qwen3-asr") uses the qwen-asr toolkit; everything
else uses the transformers Whisper pipeline. Override with LIT_ENGINE
(whisper|qwen).

Each engine owns the mapping from the manifest's per-clip language tag
(`ind` / `jav` / `javind`) to its model-specific language argument.

This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this file,
You can obtain one at https://mozilla.org/MPL/2.0/.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

# The competition runtime ships TensorFlow + Keras 3. If transformers can
# see TF it probes TFWhisper classes and crashes on the Keras-3
# incompatibility (2026-08-28 submission failure). Force the torch-only
# path BEFORE transformers is ever imported.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")


class WhisperEngine:
    """Batched Whisper inference via the transformers ASR pipeline.

    Handles clips longer than Whisper's 30 s window via chunked decoding.
    Env knobs: LIT_BATCH_SIZE (16), LIT_NUM_BEAMS (5), LIT_CS_LANGUAGE
    (indonesian; 'auto' disables forcing), LIT_LANGUAGE_ROUTING (on|off).
    """

    def __init__(self, model: str | Path, overrides: dict | None = None):
        import torch
        from transformers import pipeline

        overrides = overrides or {}
        self.batch_size = int(overrides.get(
            "batch_size", os.environ.get("LIT_BATCH_SIZE", "16")))
        # Per-member decode settings are PINNED in ensemble.json (D19): the
        # env default is only a fallback for single-model runs.
        self.num_beams = int(overrides.get(
            "num_beams", os.environ.get("LIT_NUM_BEAMS", "5")))
        self.cs_language = overrides.get("cs_language")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=str(model),
            framework="pt",
            torch_dtype=dtype,
            device=device,
            chunk_length_s=30,
        )

    def route(self, tag: str | None) -> str | None:
        """Manifest tag -> Whisper language name (None = auto-detect)."""
        if os.environ.get("LIT_LANGUAGE_ROUTING", "on") == "off":
            return None
        cs_value = (self.cs_language
                    or os.environ.get("LIT_CS_LANGUAGE", "javanese")).strip().lower()
        cs_language = None if cs_value in {"auto", "none", ""} else cs_value
        return {"ind": "indonesian", "jav": "javanese"}.get(
            (tag or "").strip().lower(), cs_language
        )

    def transcribe(self, paths: list[Path], language: str | None) -> list[str]:
        if not paths:
            return []
        generate_kwargs: dict = {"task": "transcribe", "num_beams": self.num_beams}
        if language:
            generate_kwargs["language"] = language
        # Tier 2-I decode guards (PLAN.md D50-a / v20 Part 1c). All OFF unless
        # the env knob is set, so shipped behaviour is unchanged by default:
        #   LIT_NO_REPEAT_NGRAM=3              blocks exact n-gram loops
        #   LIT_COMPRESSION_RATIO_THRESHOLD=2.4 per-clip temperature fallback
        #       when the output compresses like a repetition (needs the
        #       temperature tuple; D50-3: this DOES run on short-form in
        #       transformers 4.57). no_speech_threshold is never set (D50-5).
        nr = os.environ.get("LIT_NO_REPEAT_NGRAM", "").strip()
        if nr:
            generate_kwargs["no_repeat_ngram_size"] = int(nr)
        crt = os.environ.get("LIT_COMPRESSION_RATIO_THRESHOLD", "").strip()
        if crt:
            generate_kwargs["compression_ratio_threshold"] = float(crt)
            generate_kwargs["temperature"] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
            lpt = os.environ.get("LIT_LOGPROB_THRESHOLD", "").strip()
            if lpt:
                generate_kwargs["logprob_threshold"] = float(lpt)
        outputs = self.pipe(
            [str(p) for p in paths],
            batch_size=self.batch_size,
            generate_kwargs=generate_kwargs,
        )
        return [(out["text"] or "").strip() for out in outputs]


class DualWhisperEngine:
    """Per-tag model routing: `ind` clips go to a dedicated (zero-shot)
    Whisper, everything else to the code-switch fine-tune.

    Motivation (P1 + FT-v0a evidence, 2026-08-28): fine-tuning on the v0
    mix improved javind (0.2526→0.2457) but regressed ind (0.1231→0.2172),
    so selecting the model per clip using the manifest's provided language
    tag wins (~0.238 est. on dev). Each clip is still processed
    independently — the tag is per-clip metadata supplied by the
    organizers.

    Bundle layout that auto-enables this: `model/` (CS fine-tune) plus
    sibling `model_ind/` (zero-shot). Or set LIT_IND_MODEL explicitly.
    """

    _IND_KEY = "__ind_model__"

    def __init__(self, cs_model: str | Path, ind_model: str | Path):
        self.cs = WhisperEngine(cs_model)
        self.ind = WhisperEngine(ind_model)

    def route(self, tag: str | None) -> str | None:
        if os.environ.get("LIT_LANGUAGE_ROUTING", "on") == "off":
            return self.cs.route(tag)
        if (tag or "").strip().lower() == "ind":
            return self._IND_KEY
        return self.cs.route(tag)

    def transcribe(self, paths: list[Path], key: str | None) -> list[str]:
        if key == self._IND_KEY:
            return self.ind.transcribe(paths, "indonesian")
        return self.cs.transcribe(paths, key)


class QwenEngine:
    """Qwen3-ASR via the qwen-asr toolkit (transformers backend).

    Javanese is NOT a supported language argument (raises ValueError), so
    all tags route to Indonesian by default; LIT_QWEN_LANGUAGE=auto
    switches to model language auto-detection. LIT_QWEN_CONTEXT passes a
    context-biasing string (system prompt). LIT_BATCH_SIZE caps the
    toolkit's internal inference batch; calls are additionally chunked to
    LIT_QWEN_CHUNK (64) clips to bound host memory.
    """

    def __init__(self, model: str | Path):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.chunk = int(os.environ.get("LIT_QWEN_CHUNK", "64"))
        self.context = os.environ.get("LIT_QWEN_CONTEXT", "")
        kwargs = {}
        if torch.cuda.is_available():
            kwargs = {"dtype": torch.bfloat16, "device_map": "cuda:0"}
        self.model = Qwen3ASRModel.from_pretrained(
            str(model),
            max_inference_batch_size=int(os.environ.get("LIT_BATCH_SIZE", "32")),
            max_new_tokens=256,
            **kwargs,
        )

    def route(self, tag: str | None) -> str | None:
        value = os.environ.get("LIT_QWEN_LANGUAGE", "Indonesian").strip()
        return None if value.lower() in {"auto", "none", ""} else value

    def transcribe(self, paths: list[Path], language: str | None) -> list[str]:
        texts: list[str] = []
        for start in range(0, len(paths), self.chunk):
            batch = [str(p) for p in paths[start : start + self.chunk]]
            results = self.model.transcribe(
                batch, context=self.context, language=language
            )
            texts.extend((r.text or "").strip() for r in results)
        return texts


_DISTANCE_PUNCT = str.maketrans("", "", ",.?!;:\"()[]")


def _distance_tokens(text: str) -> list[str]:
    """Tokens used for MBR distance only (not for output)."""
    return text.lower().translate(_DISTANCE_PUNCT).split()


def word_edit_distance(a: list[str], b: list[str]) -> int:
    """Levenshtein distance over word tokens (jiwer is not in the runtime)."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, 1):
        current = [i]
        for j, tok_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,            # deletion
                current[j - 1] + 1,         # insertion
                previous[j - 1] + (tok_a != tok_b),  # substitution
            ))
        previous = current
    return previous[-1]


def mbr_select(hypotheses: list[str]) -> int:
    """Index of the minimum-Bayes-risk consensus hypothesis.

    Picks argmin_i sum_j WER(h_i, h_j) — the hypothesis closest to all the
    others, i.e. the consensus. Ties (including the all-identical case)
    resolve to the earliest index, so member order encodes priority: put
    the strongest standalone model first.
    """
    tokenized = [_distance_tokens(h) for h in hypotheses]
    best_index, best_risk = 0, None
    for i, tokens_i in enumerate(tokenized):
        risk = 0.0
        for j, tokens_j in enumerate(tokenized):
            if i == j:
                continue
            denominator = max(len(tokens_j), 1)
            risk += word_edit_distance(tokens_i, tokens_j) / denominator
        if best_risk is None or risk < best_risk - 1e-12:
            best_index, best_risk = i, risk
    return best_index


_ROVER_NULL = "\x00"          # deletion candidate in a vote
_ROVER_PUNCT = re.compile(r"[^\w\s'-]", re.UNICODE)


def _rover_norm(token: str) -> str:
    return _ROVER_PUNCT.sub("", token.lower())


def _rover_align(skeleton: list[str], other: list[str]
                 ) -> tuple[list[list[str]], list[list[str]]]:
    """Word-level Levenshtein alignment of `other` onto `skeleton`."""
    n, m = len(skeleton), len(other)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = cost[i - 1][j - 1] + (
                _rover_norm(skeleton[i - 1]) != _rover_norm(other[j - 1]))
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1, sub)
    slots: list[list[str]] = [[] for _ in range(n)]
    inserts: list[list[str]] = [[] for _ in range(n + 1)]
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (
                _rover_norm(skeleton[i - 1]) != _rover_norm(other[j - 1])):
            slots[i - 1].append(other[j - 1])
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            slots[i - 1].append(_ROVER_NULL)
            i -= 1
        else:
            inserts[i].append(other[j - 1])
            j -= 1
    for slot in slots:
        slot.reverse()
    for slot in inserts:
        slot.reverse()
    return slots, inserts


def _rover_vote(candidates: list[tuple[str, float]],
                skeleton_token: str | None) -> str:
    """Majority vote over one slot; the skeleton wins ties it is part of."""
    tally: dict[str, float] = {}
    display: dict[str, str] = {}
    for token, weight in candidates:
        key = _ROVER_NULL if token == _ROVER_NULL else _rover_norm(token)
        tally[key] = tally.get(key, 0.0) + weight
        display.setdefault(key, token)
    if not tally:
        return ""
    best = max(tally.values())
    winners = [k for k, v in tally.items() if abs(v - best) < 1e-9]
    skeleton_key = (_ROVER_NULL if skeleton_token is None
                    else _rover_norm(skeleton_token))
    chosen = skeleton_key if (len(winners) > 1 and skeleton_key in winners) \
        else winners[0]
    if chosen == _ROVER_NULL:
        return ""
    if skeleton_token is not None and _rover_norm(skeleton_token) == chosen:
        return skeleton_token
    return display[chosen]


def rover_fuse(hypotheses: list[str]) -> str:
    """ROVER token-level fusion (PLAN.md D23).

    Uses the MBR winner as the alignment skeleton, aligns every other
    member to it, and votes per word slot (NULL = deletion is a candidate,
    so words can be dropped or inserted). Unlike MBR this can emit a
    transcript no single member produced, which is where the measured
    MBR-vs-oracle gap lives. Dev: javind 0.2003 (MBR) -> 0.1910 (ROVER).

    Per-clip independent: only this clip's hypotheses are used.
    """
    if not hypotheses:
        return ""
    if not any(h.strip() for h in hypotheses):
        return ""
    base_index = mbr_select(hypotheses)
    skeleton = hypotheses[base_index].split()
    if not skeleton:
        return hypotheses[base_index]
    weights = [1.0] * len(hypotheses)
    slot_votes: list[list[tuple[str, float]]] = [
        [(token, weights[base_index])] for token in skeleton]
    insert_votes: list[list[tuple[str, float]]] = [
        [] for _ in range(len(skeleton) + 1)]
    for index, hypothesis in enumerate(hypotheses):
        if index == base_index:
            continue
        tokens = hypothesis.split()
        if not tokens:
            for slot in slot_votes:
                slot.append((_ROVER_NULL, weights[index]))
            continue
        slots, inserts = _rover_align(skeleton, tokens)
        for i, contributed in enumerate(slots):
            slot_votes[i].append(
                (contributed[0] if contributed else _ROVER_NULL, weights[index]))
            for extra in contributed[1:]:
                insert_votes[i + 1].append((extra, weights[index]))
        for i, extras in enumerate(inserts):
            for extra in extras:
                insert_votes[i].append((extra, weights[index]))
    total = sum(weights)
    output: list[str] = []
    for i in range(len(skeleton) + 1):
        if insert_votes[i]:
            present = sum(w for _, w in insert_votes[i])
            token = _rover_vote(insert_votes[i] + [(_ROVER_NULL, total - present)],
                                None)
            if token:
                output.append(token)
        if i < len(skeleton):
            token = _rover_vote(slot_votes[i], skeleton[i])
            if token:
                output.append(token)
    return " ".join(output)


class MBREnsembleEngine:
    """Minimum-Bayes-risk consensus over several ASR models.

    Configured by an `ensemble.json` next to main.py:
        {"members": [{"dir": "model", "engine": "whisper"},
                     {"dir": "model_lv3_1ep", "engine": "whisper"},
                     {"dir": "model_qwen", "engine": "qwen"}]}
    `dir` is relative to the submission root; `engine` is optional
    (auto-detected from config.json). The FIRST member is the priority
    model: it breaks ties and is the fallback if the time budget runs out.

    Members run SEQUENTIALLY (load → transcribe every clip → free), which
    keeps peak VRAM at one model and lets each member batch efficiently.
    Per-clip independence is preserved: every prediction depends only on
    that clip's audio and the hypotheses produced for that same clip.

    Time safety for the 2 h container cap: after each member finishes,
    remaining members are skipped if the elapsed time exceeds
    LIT_TIME_BUDGET_S (default 5400 s), and MBR proceeds over whatever
    members completed. A single member always completes.
    """

    def __init__(self, members: list[tuple[Path, str | None, dict]], log=print,
                 fusion: str = "mbr"):
        self.members = members
        self.log = log
        self.fusion = fusion if fusion in {"mbr", "rover"} else "mbr"
        self.budget_s = float(os.environ.get("LIT_TIME_BUDGET_S", "5400"))

    def route(self, tag: str | None) -> str | None:
        # One group: members apply their own language routing internally.
        return None

    def transcribe(self, paths: list[Path], _language: str | None) -> list[str]:
        import time

        import torch

        start = time.time()
        columns: list[list[str]] = []
        for index, (model_dir, engine_kind, overrides) in enumerate(self.members):
            if index and (time.time() - start) > self.budget_s:
                self.log(f"Time budget reached; skipping member {index} "
                         f"and any after it")
                break
            engine = (QwenEngine(model_dir) if engine_kind == "qwen"
                      else WhisperEngine(model_dir, overrides))
            language = engine.route("javind")
            self.log(f"Member {index}: {model_dir.name} engine={engine_kind} "
                     f"beams={getattr(engine, 'num_beams', 'n/a')} "
                     f"lang={language}; transcribing {len(paths)} clips")
            columns.append(engine.transcribe(paths, language))
            del engine
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.log(f"Member {index} done at {time.time() - start:.0f}s")

        if len(columns) == 1:
            return columns[0]
        selected = []
        for row in zip(*columns):
            hypotheses = list(row)
            if self.fusion == "rover":
                selected.append(rover_fuse(hypotheses))
            else:
                selected.append(hypotheses[mbr_select(hypotheses)])
        self.log(f"{self.fusion.upper()} fusion over {len(columns)} "
                 f"members complete")
        return selected


_MEMBER_OVERRIDE_KEYS = ("num_beams", "batch_size", "cs_language")


def _find_ensemble_config(model: str | Path) -> Path | None:
    """Locate ensemble.json. Checked in order: LIT_ENSEMBLE_CONFIG, the
    model dir's UNRESOLVED parent, then its resolved parent (D19: the
    resolved-only lookup followed a symlink and silently disabled the
    ensemble)."""
    explicit = os.environ.get("LIT_ENSEMBLE_CONFIG", "").strip()
    if explicit:
        return Path(explicit)
    candidates = []
    try:
        candidates.append(Path(model).parent / "ensemble.json")
        candidates.append(Path(model).resolve().parent / "ensemble.json")
    except OSError:
        pass
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_ensemble_fusion(config_path: Path) -> str:
    """Fusion mode from ensemble.json ("mbr" default, "rover" opt-in)."""
    try:
        return json.loads(config_path.read_text()).get("fusion", "mbr")
    except (OSError, json.JSONDecodeError):
        return "mbr"


def _load_ensemble_members(config_path: Path) -> list[tuple[Path, str | None, dict]]:
    """Parse ensemble.json. Raises on any problem — see D19: a config
    error must crash rather than silently degrade to one model, because
    failed jobs are free and a wrong-but-plausible score is not."""
    config = json.loads(config_path.read_text())
    root = config_path.parent
    entries = config.get("members", [])
    if len(entries) < 2:
        raise ValueError(
            f"{config_path}: ensemble needs >= 2 members, found {len(entries)}")
    members: list[tuple[Path, str | None, dict]] = []
    for entry in entries:
        member_dir = root / entry["dir"]
        if not member_dir.is_dir():
            raise FileNotFoundError(
                f"{config_path}: member dir missing: {member_dir}")
        overrides = {k: entry[k] for k in _MEMBER_OVERRIDE_KEYS if k in entry}
        members.append((member_dir, entry.get("engine"), overrides))
    return members


def _is_qwen_model(model: str | Path) -> bool:
    forced = os.environ.get("LIT_ENGINE", "").strip().lower()
    if forced in {"whisper", "qwen"}:
        return forced == "qwen"
    config_path = Path(model) / "config.json"
    if config_path.exists():
        try:
            return json.loads(config_path.read_text()).get("model_type", "") == "qwen3_asr"
        except (OSError, json.JSONDecodeError):
            return False
    return "qwen3-asr" in str(model).lower()


def load_engine(model: str | Path, log=print):
    """Single construction point so main.py and eval_dev.py stay in sync.

    Precedence: MBR ensemble (ensemble.json beside the model dir, or
    LIT_ENSEMBLE_CONFIG) > qwen > dual-model routing > single whisper.
    LIT_ENSEMBLE=off forces the non-ensemble path (for A/B evaluation).
    """
    if os.environ.get("LIT_ENSEMBLE", "on") != "off":
        config_path = _find_ensemble_config(model)
        if config_path is not None:
            # D19: present config => hard requirement. Any failure raises.
            members = _load_ensemble_members(config_path)
            fusion = _load_ensemble_fusion(config_path)
            log(f"ENGINE=MBREnsembleEngine fusion={fusion} config={config_path} "
                f"members={len(members)} "
                f"dirs={[d.name for d, _, _ in members]}")
            return MBREnsembleEngine(members, log=log, fusion=fusion)
        log("ENGINE: no ensemble.json found; single-model path")
    else:
        log("ENGINE: LIT_ENSEMBLE=off; single-model path")
    if _is_qwen_model(model):
        log(f"ENGINE=QwenEngine model={model}")
        return QwenEngine(model)
    ind_model = os.environ.get("LIT_IND_MODEL", "").strip()
    if not ind_model and Path(model).is_dir():
        sibling = Path(model).with_name(Path(model).name + "_ind")
        if sibling.is_dir():
            ind_model = str(sibling)
    if ind_model:
        log(f"ENGINE=DualWhisperEngine cs={model} ind={ind_model}")
        return DualWhisperEngine(model, ind_model)
    log(f"ENGINE=WhisperEngine model={model}")
    return WhisperEngine(model)


def transcribe_manifest(engine, clips: list[tuple[str, Path, str | None]],
                        log=print) -> dict[str, str]:
    """Transcribe (filename, path, language_tag) rows, grouped by the
    engine's routed language for efficient batching. Returns
    {filename: transcript}.

    Each clip is still processed independently by the model — grouping only
    batches compute, no cross-clip information flows into any prediction.
    """
    groups: dict[str | None, list[tuple[str, Path]]] = {}
    for filename, path, tag in clips:
        groups.setdefault(engine.route(tag), []).append((filename, path))

    results: dict[str, str] = {}
    done = 0
    for language, members in groups.items():
        log(f"Transcribing {len(members)} clips (language={language or 'auto'})")
        names = [m[0] for m in members]
        texts = engine.transcribe([m[1] for m in members], language)
        results.update(zip(names, texts))
        done += len(members)
        log(f"Progress: {done}/{len(clips)} clips")
    return results
