# coding=utf-8
"""30_sft_qwen.py — SFT Qwen3-ASR-1.7B (turunan skrip resmi qwen3_asr_sft.py, Apache-2.0) + tambahan v2:
(1) KL distillation ke model dasar BEKU (α cosine α0→α_end; ide Pasketti/DeHaven) agar Indonesia tak rusak; (2) checkpoint BERBASIS WAKTU (≤ save_minutes) +
marker .complete + resume otomatis dari checkpoint utuh terakhir (preempt ≤5 mnt); (3) augmentasi: varian Opus (dari d1_prep), speed 0.9/1.1, noise berwarna SNR 8–25 dB,
gain, band-limit, SpecAugment pada input_features; (4) bucketing durasi (group_by_length); (5) DENYUT tiap log_steps. Tanpa fallback senyap.
DOKCEK: format target asli Qwen3-ASR = 'language X<asr_text>TEKS' (qwen_asr/inference/qwen3_asr.py _build_text_prompt); prompt sistem = context (kosong)."""
import argparse, json, math, os, re, shutil, time, random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np, soundfile as sf, torch, torch.nn.functional as F
from datasets import load_dataset
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig, Trainer, TrainerCallback, TrainingArguments

def patch_outer_forward(model):
    cls = model.__class__
    if getattr(cls, "_forward_patched", False): return
    assert hasattr(model, "thinker") and hasattr(model.thinker, "forward"), "model tanpa .thinker.forward"
    def forward(self, input_ids=None, attention_mask=None, input_features=None, feature_attention_mask=None, labels=None, **kw):
        return self.thinker.forward(input_ids=input_ids, attention_mask=attention_mask, input_features=input_features, feature_attention_mask=feature_attention_mask, labels=labels, **kw)
    cls.forward = forward; cls._forward_patched = True

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
def _ckpt_utuh(p):
    """BUKA isinya, jangan percaya marker (1 Sep: ckpt-875 ber-.complete tapi optimizer.pt terpotong host reboot).
    Buka zip (baca central directory, tanpa muat data) + parse trainer_state — murah, menangkap file terpotong."""
    import zipfile, json as _json
    try:
        for fn in ("optimizer.pt", "scheduler.pt"):
            f = os.path.join(p, fn)
            if os.path.exists(f): zipfile.ZipFile(f).namelist()
        with open(os.path.join(p, "trainer_state.json")) as fh: _json.load(fh)
        return True
    except Exception as e:
        print(f"[resume] checkpoint KORUP ({e.__class__.__name__}): {p}", flush=True); return False

def find_latest_complete_checkpoint(output_dir):
    """Hanya checkpoint ber-.complete DAN lolos buka-isi; yang gagal DIHAPUS, fallback ke yang lebih tua."""
    if not os.path.isdir(output_dir): return None
    kand = []
    for name in os.listdir(output_dir):
        m = _CKPT_RE.match(name); p = os.path.join(output_dir, name)
        if not m or not os.path.isdir(p): continue
        if not os.path.exists(os.path.join(p, ".complete")):
            print(f"[resume] checkpoint tak utuh dibuang: {p}", flush=True); shutil.rmtree(p, ignore_errors=True); continue
        kand.append((int(m.group(1)), p))
    for _, p in sorted(kand, reverse=True):
        if _ckpt_utuh(p): return p
        shutil.rmtree(p, ignore_errors=True)
    return None

REQ = ["config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "chat_template.json", "merges.txt", "vocab.json"]
def copy_required(src, dst):
    os.makedirs(dst, exist_ok=True)
    for fn in REQ:
        s = os.path.join(src, fn)
        if os.path.exists(s): shutil.copy2(s, os.path.join(dst, fn))

# ---------------- augmentasi gelombang ----------------
def colored_noise(n, rng, kind):
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "white": return w
    spec = np.fft.rfft(w); f = np.fft.rfftfreq(n, 1 / 16000); f[0] = f[1]
    spec = spec / (f ** (0.5 if kind == "pink" else 1.0)); x = np.fft.irfft(spec, n).astype(np.float32)
    return x / (np.abs(x).max() + 1e-8)
def augment(y, rng, p):
    import librosa
    if rng.random() < p["speed"]:
        r = rng.choice([0.9, 1.1]); y = librosa.resample(y, orig_sr=16000, target_sr=int(round(16000 / r)))
    if rng.random() < p["band"]:
        y = librosa.resample(librosa.resample(y, orig_sr=16000, target_sr=8000), orig_sr=8000, target_sr=16000)
    if rng.random() < p["noise"]:
        snr = rng.uniform(8, 25); nz = colored_noise(len(y), rng, rng.choice(["white", "pink", "brown"]))
        ps = np.mean(y ** 2) + 1e-8; pn = np.mean(nz ** 2) + 1e-8; y = y + nz * np.sqrt(ps / (pn * 10 ** (snr / 10)))
    if rng.random() < p["gain"]: y = y * (10 ** (rng.uniform(-6, 6) / 20))
    m = np.abs(y).max(); 
    if m > 0.99: y = y / m * 0.99
    return y.astype(np.float32)
def spec_augment(feats, rng, n_time=2, max_time_frac=0.05, n_freq=2, max_freq=12):
    """feats: (B, n_mel, T) atau (B, T, n_mel) — deteksi lewat ukuran mel (80/128)."""
    mel_first = feats.shape[1] in (80, 128)
    B = feats.shape[0]; T = feats.shape[2] if mel_first else feats.shape[1]; M = feats.shape[1] if mel_first else feats.shape[2]
    for b in range(B):
        for _ in range(n_time):
            w = int(rng.integers(0, max(1, int(T * max_time_frac)))); t0 = int(rng.integers(0, max(1, T - w)))
            if mel_first: feats[b, :, t0:t0 + w] = 0
            else: feats[b, t0:t0 + w, :] = 0
        for _ in range(n_freq):
            w = int(rng.integers(0, max_freq)); f0 = int(rng.integers(0, max(1, M - w)))
            if mel_first: feats[b, f0:f0 + w, :] = 0
            else: feats[b, :, f0:f0 + w] = 0
    return feats

def build_prefix(processor, prompt):
    msgs = [{"role": "system", "content": prompt or ""}, {"role": "user", "content": [{"type": "audio", "audio": None}]}]
    return processor.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0]

def kelas_kata(w, lex_id, lex_jv):
    w = re.sub(r"[^\w']", "", w.lower())
    if not w: return "id"
    a, b = w in lex_id, w in lex_jv
    return "both" if (a and b) else ("id" if a else ("jv" if b else "unk"))

def bobot_token(tok, ids_target, teks, bobot, lex_id, lex_jv):
    """Bobot per token target (urutan = token label). Tag 'language X<asr_text>' & EOS = 1,0; kata transkrip = bobot kelasnya.
    Kata baru dimulai pada token berawalan 'Ġ' (spasi BPE Qwen); token pertama sesudah <asr_text> = kata pertama."""
    kata = (teks.split("<asr_text>", 1)[1] if "<asr_text>" in teks else teks).split()
    pieces = tok.convert_ids_to_tokens(ids_target); w = []; mulai = "<asr_text>" not in teks; k = -1
    for pc in pieces:
        if not mulai:
            w.append(1.0); mulai = (pc == "<asr_text>"); continue
        if k < 0 or pc.startswith("Ġ"): k += 1
        kk = kata[k] if k < len(kata) else ""
        w.append(bobot.get(kelas_kata(kk, lex_id, lex_jv), 1.0) if kk else 1.0)
    return w

LID_TAG_RE = re.compile(r"\[(?:jv|id)\]")
def tagify_lid(teks, lex_id, lex_jv):
    """Tuas #4 (15 Sep 2026; survei arXiv 2507.07741: LID eksplisit sbg tugas bantu): sisipkan penanda segmen bahasa '[jv]'/'[id]' di depan kata
    saat bahasa BERGANTI (kelas 'both'/'unk' mengikuti segmen berjalan). Tag ikut jadi target CE (model belajar memutuskan bahasa sebelum menulis kata);
    saat dekode/eval tag DIBUANG (eval_dev.py, main.py). Prefix 'language X<asr_text>' tidak disentuh."""
    if "<asr_text>" in teks: pre, body = teks.split("<asr_text>", 1); pre += "<asr_text>"
    else: pre, body = "", teks
    out = []; cur = None
    for w in body.split():
        k = kelas_kata(w, lex_id, lex_jv)
        if k in ("id", "jv") and k != cur: out.append(f"[{k}]"); cur = k
        out.append(w)
    return pre + " ".join(out)

@dataclass
class Collator:
    processor: Any; aug: bool; p: dict; seed: int = 0; bobot: dict = None; lex_id: set = None; lex_jv: set = None; lid_tag: str = ""
    def __call__(self, feats: List[Dict[str, Any]]):
        rng = np.random.default_rng((self.seed + int(time.time() * 1000) + os.getpid()) % (2 ** 32))
        audios, full, pref = [], [], []
        for f in feats:
            path = f["audio"]
            if self.aug and f.get("audio_aug") and rng.random() < self.p["opus"]: path = f["audio_aug"]
            y, sr = sf.read(path, dtype="float32"); assert sr == 16000, f"sr {sr} != 16000: {path}"
            if y.ndim > 1: y = y.mean(axis=1)
            if self.aug: y = augment(y, rng, self.p)
            teks = tagify_lid(f["text"], self.lex_id, self.lex_jv) if self.lid_tag else f["text"]
            audios.append(y); pref.append(f["prefix_text"]); full.append(f["prefix_text"] + teks + (self.processor.tokenizer.eos_token or ""))
        fi = self.processor(text=full, audio=audios, return_tensors="pt", padding=True, truncation=False)
        pi = self.processor(text=pref, audio=audios, return_tensors="pt", padding=True, truncation=False)
        fi["labels"] = mask_labels(fi, pi, self.processor.tokenizer)
        if self.bobot:   # bobot CE per token (tuas #3); posisi = posisi label target, selain itu 0 (diabaikan oleh mask)
            W = torch.zeros_like(fi["labels"], dtype=torch.float32)
            for i, f in enumerate(feats):
                pos = (fi["labels"][i] != -100).nonzero(as_tuple=True)[0]
                bw = bobot_token(self.processor.tokenizer, fi["labels"][i][pos].tolist(), f["text"], self.bobot, self.lex_id, self.lex_jv)
                W[i, pos] = torch.tensor(bw, dtype=torch.float32)
            fi["bobot_ce"] = W
        if self.aug and rng.random() < self.p["specaug"] and "input_features" in fi and fi["input_features"].dim() == 3:
            fi["input_features"] = spec_augment(fi["input_features"], rng)
        return fi

def mask_labels(fi, pi, tok):
    """Label = token target saja. Processor Qwen3-ASR memakai padding KIRI → prefix ditutup lewat POSISI token non-pad ke-1..pl (bukan labels[:, :pl] seperti skrip resmi,
    yang membocorkan ujung prefix/token audio sebagai target pada baris yang lebih pendek → CE awal ≈12)."""
    labels = fi["input_ids"].clone(); am = fi["attention_mask"]; plen = pi["attention_mask"].sum(dim=1).tolist()
    for i, pl in enumerate(plen):
        idx = am[i].nonzero(as_tuple=True)[0]; labels[i, idx[:pl]] = -100
    labels[am == 0] = -100
    if tok.pad_token_id is not None: labels[labels == tok.pad_token_id] = -100
    return labels

class KLTrainer(Trainer):
    def __init__(self, teacher=None, kl_alpha0=0.5, kl_alpha_end=0.0, kl_temp=1.0, **kw):
        super().__init__(**kw); self.teacher = teacher; self.a0, self.a1, self.T = kl_alpha0, kl_alpha_end, kl_temp; self.last = {}
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs); dt = getattr(self.model, "dtype", None)
        if dt is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point(): inputs[k] = v.to(dtype=dt)
        return inputs
    def alpha(self):
        tot = max(1, self.state.max_steps); s = min(self.state.global_step, tot)
        return self.a1 + (self.a0 - self.a1) * 0.5 * (1 + math.cos(math.pi * s / tot))
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]; bobot_ce = inputs.get("bobot_ce"); tin = {k: v for k, v in inputs.items() if k not in ("labels", "bobot_ce")}; out = model(**tin)
        mask = labels[:, 1:] != -100                                       # posisi target (logit t memprediksi token t+1)
        tgt = labels[:, 1:][mask]; s_log = out.logits[:, :-1][mask].float(); n_tok = mask.sum().clamp(min=1)
        if bobot_ce is not None:   # weighted CE (tuas #3): rerata bobot dinormalkan ke 1 agar skala loss/lr tidak berubah
            wv = bobot_ce[:, 1:][mask].float(); nll = F.cross_entropy(s_log, tgt, reduction="none")
            ce_sum = (wv * nll).sum() * (n_tok / wv.sum().clamp(min=1e-6))
        else: ce_sum = F.cross_entropy(s_log, tgt, reduction="sum")
        a = self.alpha(); kl_sum = torch.zeros((), device=ce_sum.device)
        if self.teacher is not None and a > 0:
            with torch.no_grad(): t_log = self.teacher(**tin).logits[:, :-1][mask].float() / self.T
            kl_sum = F.kl_div(F.log_softmax(s_log / self.T, -1), F.log_softmax(t_log, -1), log_target=True, reduction="sum") * (self.T ** 2)
        # normalisasi: bila Trainer memberi num_items_in_batch (model menerima loss kwargs → Trainer TIDAK membagi grad_acc), bagi dengannya; kalau tidak, rata-rata per token
        denom = num_items_in_batch if num_items_in_batch is not None else n_tok
        loss = (ce_sum + a * kl_sum) / denom
        # 14 Sep 2026 (1320wc: NaN sesudah resume berjalan 40 mnt tanpa alarm) → gagal-nyaring seperti 70_sft_omni
        if not torch.isfinite(loss): raise RuntimeError(f"LOSS TIDAK BERHINGGA di step {self.state.global_step} (ce={float(ce_sum)}, kl={float(kl_sum)}, n_tok={int(n_tok)}) → hentikan run")
        self.last = {"ce": float(ce_sum.detach() / n_tok), "kl": float(kl_sum.detach() / n_tok), "alpha": round(a, 4)}
        st = self.state.global_step
        if st % max(1, self.args.logging_steps) == 0 and st != getattr(self, "_p", -1):
            self._p = st; print(f"DENYUT-KL step {st} ce {self.last['ce']:.4f} kl {self.last['kl']:.4f} alpha {a:.3f}", flush=True)
        return (loss, out) if return_outputs else loss

    # 19 Sep (s2 lipat 1535q2 H100 FA2: sehat s/d step 25, forward NaN step 27 = bobot teracuni gradien NaN langkah sebelumnya; pelatih ini TAK punya pagar
    # backward) → salin PERSIS pagar 70_sft_omni.py (13 Sep 1910s5/1920s5): step bergradien tak berhingga DILEWATI (grad dinolkan → optimizer no-op),
    # dicetak & dihitung; >2 % step (min 20) → gagal-nyaring. Bukan fallback senyap.
    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        bad = sum(1 for p in model.parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
        if bad:
            self._nan_skip = getattr(self, "_nan_skip", 0) + 1
            for p in model.parameters(): p.grad = None
            print(f"SKIP-NAN step {self.state.global_step}: {bad} tensor gradien tak berhingga → step dilewati (total skip {self._nan_skip})", flush=True)
            if self._nan_skip > max(20, int(0.02 * max(self.state.max_steps, 1))): raise RuntimeError(f"terlalu banyak step NaN dilewati: {self._nan_skip} dari {self.state.global_step}")
        return loss

class TimeSave(TrainerCallback):
    def __init__(self, base, minutes, t_start): self.base, self.sec, self.t_last, self.t_start = base, minutes * 60, time.time(), t_start
    def on_step_end(self, args, state, control, **kw):
        if time.time() - self.t_last >= self.sec: control.should_save = True
        return control
    def on_save(self, args, state, control, **kw):
        if args.process_index == 0:
            d = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if os.path.isdir(d): copy_required(self.base, d); os.sync(); open(os.path.join(d, ".complete"), "w").write(str(time.time()))   # 1 Sep: sync SEBELUM .complete — host reboot pernah memotong optimizer.pt padahal .complete selamat (ckpt-875 korup)
        self.t_last = time.time(); return control
    def on_log(self, args, state, control, logs=None, **kw):
        if args.process_index == 0 and logs:
            print(f"DENYUT step {state.global_step}/{state.max_steps} epoch {logs.get('epoch', 0):.2f} loss {logs.get('loss', float('nan')):.4f} lr {logs.get('learning_rate', 0):.2e} jam {(time.time()-self.t_start)/3600:.2f}", flush=True)
        return control

def main():
    p = argparse.ArgumentParser("Qwen3-ASR SFT v2 (KL + resume waktu + augmentasi)")
    p.add_argument("--model_path", required=True); p.add_argument("--teacher_path", default=""); p.add_argument("--train_file", required=True); p.add_argument("--output_dir", required=True)
    p.add_argument("--attn", default="flash_attention_2", help="attn_implementation (aturan user: flash_attention_2; sdpa hanya dgn izin)")
    p.add_argument("--lr", type=float, default=2e-5); p.add_argument("--epochs", type=float, default=2); p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--batch_size", type=int, default=8); p.add_argument("--grad_acc", type=int, default=4); p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--lr_scheduler_type", default="cosine"); p.add_argument("--log_steps", type=int, default=10); p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--kl_alpha0", type=float, default=0.5); p.add_argument("--kl_alpha_end", type=float, default=0.0); p.add_argument("--kl_temp", type=float, default=1.0)
    # 14 Sep 2026 (tuas #3 paper, arXiv 2409.16954 weighted CE bahasa minoritas): bobot CE per token menurut kelas kata (id/jv/both/unk dari leksikon korpus);
    # kosong = perilaku lama PERSIS. Contoh: --bobot_kelas "jv=2.0,unk=2.0,both=1.5" --leksikon_id cv_id.jsonl --leksikon_jv slr35.jsonl,slr41.jsonl,cv_jv.jsonl
    p.add_argument("--bobot_kelas", default=""); p.add_argument("--leksikon_id", default=""); p.add_argument("--leksikon_jv", default="")
    # 15 Sep 2026 (tuas #4 LID inline): --lid_tag segmen → target = teks + penanda '[jv]'/'[id]' saat bahasa berganti (tagify_lid); butuh leksikon; kosong = perilaku lama PERSIS
    p.add_argument("--lid_tag", default="", choices=["", "segmen"])
    p.add_argument("--save_minutes", type=float, default=4.5); p.add_argument("--save_total_limit", type=int, default=2); p.add_argument("--seed", type=int, default=20260827)
    p.add_argument("--aug", type=int, default=1); p.add_argument("--p_opus", type=float, default=0.5); p.add_argument("--p_speed", type=float, default=0.3); p.add_argument("--p_noise", type=float, default=0.4)
    p.add_argument("--p_gain", type=float, default=0.5); p.add_argument("--p_band", type=float, default=0.15); p.add_argument("--p_specaug", type=float, default=0.5)
    p.add_argument("--group_by_length", type=int, default=1); p.add_argument("--resume", type=int, default=1); p.add_argument("--grad_ckpt", type=int, default=1)
    a = p.parse_args(); t_start = time.time(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8, "butuh GPU bf16 (Ampere+)"
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False   # 19 Sep: = 70_sft_omni (NaN 1910s5/1920s5); s2 H100 NaN
    print(f"ATTN {a.attn}", flush=True)   # 19 Sep (ATURAN USER: selalu flash-attn 2 wheel prebuilt, sdpa dihindari; s2 H100 sdpa → NaN)
    wrap = Qwen3ASRModel.from_pretrained(a.model_path, dtype=torch.bfloat16, device_map=None, attn_implementation=a.attn); model = wrap.model; processor = wrap.processor
    patch_outer_forward(model); model.generation_config = GenerationConfig.from_model_config(model.config)
    if a.grad_ckpt:
        tgt = model if hasattr(model, "gradient_checkpointing_enable") else model.thinker
        tgt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.thinker.config.use_cache = False; print("gradient checkpointing aktif", flush=True)
    teacher = None
    if a.kl_alpha0 > 0:
        tw = Qwen3ASRModel.from_pretrained(a.teacher_path or a.model_path, dtype=torch.bfloat16, device_map=None, attn_implementation=a.attn); teacher = tw.model; patch_outer_forward(teacher)
        teacher.eval().cuda(); [q.requires_grad_(False) for q in teacher.parameters()]; print(f"teacher beku dimuat: {a.teacher_path or a.model_path}", flush=True)
    ds = load_dataset("json", data_files={"train": a.train_file})["train"]
    pref = build_prefix(processor, "")
    ds = ds.map(lambda ex: {"prefix_text": build_prefix(processor, ex.get("prompt", "") or ""), "length": int(ex["duration"])}, num_proc=1)
    keep = {"audio", "audio_aug", "text", "prefix_text", "length"}; ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
    print(f"data latih: {len(ds)} baris; prefix contoh: {pref[-80:]!r}", flush=True)
    bobot = {}; lex_id = set(); lex_jv = set()
    if a.bobot_kelas or a.lid_tag:   # tuas #3 / #4: leksikon dari manifest korpus (medan 'text'); kelas kata = ada di leksikon mana
        bobot = {k: float(v) for k, v in (x.split("=") for x in a.bobot_kelas.split(","))} if a.bobot_kelas else {}
        def _lex(paths):
            s = set()
            for pth in [q for q in paths.split(",") if q]:
                for l in open(pth, encoding="utf-8"):
                    if not l.strip(): continue
                    t = json.loads(l).get("text", ""); t = t.split("<asr_text>", 1)[1] if "<asr_text>" in t else t
                    s |= {re.sub(r"[^\w']", "", w.lower()) for w in t.split()}
            s.discard(""); return s
        lex_id, lex_jv = _lex(a.leksikon_id), _lex(a.leksikon_jv)
        assert lex_id and lex_jv, "leksikon kosong"
        c0 = ds[0]["text"].split("<asr_text>", 1)[-1].split()[:12]
        print(f"BOBOT-CE {bobot} · leksikon id {len(lex_id)} kata · jv {len(lex_jv)} kata · contoh: " + " ".join(f"{w}/{kelas_kata(w, lex_id, lex_jv)}" for w in c0), flush=True)
        if a.lid_tag: print(f"LID-TAG {a.lid_tag} · contoh target: {tagify_lid(ds[0]['text'], lex_id, lex_jv)[-160:]!r}", flush=True)
    coll = Collator(processor=processor, aug=bool(a.aug), p={"opus": a.p_opus, "speed": a.p_speed, "noise": a.p_noise, "gain": a.p_gain, "band": a.p_band, "specaug": a.p_specaug}, seed=a.seed,
                    bobot=bobot or None, lex_id=lex_id, lex_jv=lex_jv, lid_tag=a.lid_tag)
    targs = TrainingArguments(output_dir=a.output_dir, per_device_train_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_acc, learning_rate=a.lr, num_train_epochs=a.epochs,
        max_steps=a.max_steps, logging_steps=a.log_steps, lr_scheduler_type=a.lr_scheduler_type, warmup_ratio=a.warmup_ratio, dataloader_num_workers=a.num_workers, dataloader_pin_memory=True,
        dataloader_persistent_workers=a.num_workers > 0, dataloader_prefetch_factor=2 if a.num_workers > 0 else None, save_strategy="steps", save_steps=10 ** 9, save_total_limit=a.save_total_limit,
        save_safetensors=True, eval_strategy="no", bf16=True, fp16=False, ddp_find_unused_parameters=False, remove_unused_columns=False, report_to="none", group_by_length=bool(a.group_by_length),
        length_column_name="length", seed=a.seed, data_seed=a.seed, save_only_model=False, logging_first_step=True, disable_tqdm=True)
    cb = TimeSave(a.model_path, a.save_minutes, t_start)
    trainer = KLTrainer(teacher=teacher, kl_alpha0=a.kl_alpha0, kl_alpha_end=a.kl_alpha_end, kl_temp=a.kl_temp, model=model, args=targs, train_dataset=ds, data_collator=coll, processing_class=processor.tokenizer, callbacks=[cb])
    resume = find_latest_complete_checkpoint(a.output_dir) if a.resume else None
    print(f"[resume] {resume or 'dari awal'}", flush=True)
    trainer.train(resume_from_checkpoint=resume)
    final = os.path.join(a.output_dir, "final"); trainer.save_model(final); copy_required(a.model_path, final); open(os.path.join(final, ".complete"), "w").write(str(time.time()))
    json.dump({"steps": trainer.state.global_step, "jam": round((time.time() - t_start) / 3600, 3), "last": trainer.last, "log": trainer.state.log_history[-5:]}, open(os.path.join(a.output_dir, "train_info.json"), "w"), indent=1)
    print(f"SELESAI latih step {trainer.state.global_step} → {final}", flush=True)

if __name__ == "__main__": main()
