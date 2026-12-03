# coding=utf-8
"""70_sft_omni.py — SFT (LoRA) Qwen3-Omni-30B-A3B-Instruct THINKER untuk ASR jv-id (13 Sep 2026, lead 30B; probe zero-shot dev 0,2404).
Turunan 30_sft_qwen.py (checkpoint berbasis waktu + .complete + resume buka-isi; DENYUT; tanpa fallback senyap), tanpa KL, tanpa augmentasi
(gerbang pertama = kenop sesedikit mungkin). Model dimuat sebagai Qwen3OmniMoeForConditionalGeneration(enable_audio_output=False) → .thinker
dilatih; LoRA (peft) pada proyeksi atensi LLM saja (regex model.layers.N.self_attn.{q,k,v,o}_proj) — audio tower & experts BEKU di gerbang 1.
Target = ref (transkrip polos) sebagai balasan asisten atas [audio + instruksi kartu model]; label hanya token balasan (prefix ditutup lewat
posisi token non-pad ke-1..pl, sah utk padding kiri maupun kanan). Keluaran: adapter peft di output_dir/final (+ .complete).
DOKCEK (13 Sep): kartu HF Qwen3-Omni (processor(text=,audio=) audio = array 16 kHz; chat template audio item {"type":"audio"}); docs HF
qwen3_omni_moe (enable_audio_output=False); peft LoraConfig(target_modules=<regex str>) — string dianggap regex full-match nama modul."""
import argparse, json, os, re, shutil, time, random
from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np, soundfile as sf, torch
from datasets import load_dataset
from transformers import Trainer, TrainerCallback, TrainingArguments, Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

# 13 Sep 12:15: probe selesai — varian 'jvid' (instruksi campur kode) zero-shot 0,2182 vs 'resmi' 0,2404 → SFT memakai prompt jvid
# (prior terbaik; eval memakai prompt yang SAMA). Harus identik dgn VARIAN['jvid'] di uji_omni30.py.
SYSMSG = 'You are a speech recognition system.'
INSTR = ('Transcribe this speech exactly as spoken. The speakers mix Indonesian and Javanese; keep every word in the '
         'language it was spoken and do not translate. Output only the transcript, nothing else.')
_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def _ckpt_utuh(p):
    import zipfile
    try:
        for fn in ("optimizer.pt", "scheduler.pt"):
            f = os.path.join(p, fn)
            if os.path.exists(f): zipfile.ZipFile(f).namelist()
        with open(os.path.join(p, "trainer_state.json")) as fh: json.load(fh)
        # 24 Sep (celah audit): bobot adapter ikut DIBUKA — header safetensors dibaca & ukuran berkas == 8 + panjang header + akhir tensor terjauh
        for fn in ("adapter_model.safetensors",):
            f = os.path.join(p, fn)
            if not os.path.exists(f): raise FileNotFoundError(fn)
            with open(f, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little"); hdr = json.loads(fh.read(n))
            akhir = max((v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__"), default=0)
            if os.path.getsize(f) != 8 + n + akhir: raise ValueError(f"{fn} terpotong: {os.path.getsize(f)} != {8 + n + akhir}")
        return True
    except Exception as e:
        print(f"[resume] checkpoint KORUP ({e.__class__.__name__}): {p}", flush=True); return False


def find_latest_complete_checkpoint(output_dir):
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


def conv_of(ref=None, instr=None):   # 19 Sep (tuas #1 GER): instruksi per contoh (kolom 'instr' manifest); kosong → INSTR ASR (perilaku lama identik)
    c = [{"role": "system", "content": [{"type": "text", "text": SYSMSG}]},
         {"role": "user", "content": [{"type": "audio", "audio": "x.wav"}, {"type": "text", "text": instr or INSTR}]}]
    if ref is not None: c.append({"role": "assistant", "content": [{"type": "text", "text": ref}]})
    return c


# ---------------- augmentasi (20 Sep 2026; perilaku = 30_sft_qwen.py, TANPA librosa: resample linier numpy) ----------------
# Alasan ada: header 13 Sep "tanpa augmentasi (gerbang pertama = kenop sesedikit mungkin)" tak pernah ditinjau ulang setelah Omni jadi INTI.
# s2 melatih di 372 klip dev dari 4 penutur yang TIDAK ada di test → risiko hafal suara, bukan konvensi. Default --aug 0 = perilaku lama PERSIS.
def _laju(y, r):   # r>1 = lebih cepat; interpolasi linier (cukup utk augmentasi, tanpa dependensi baru)
    n = max(2, int(round(len(y) / r)))
    return np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)


def _derau(n, rng, kind):
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "white": return w
    spec = np.fft.rfft(w); f = np.fft.rfftfreq(n, 1 / 16000); f[0] = f[1]
    spec = spec / (f ** (0.5 if kind == "pink" else 1.0)); x = np.fft.irfft(spec, n).astype(np.float32)
    return x / (np.abs(x).max() + 1e-8)


def augment(y, rng, p):
    if rng.random() < p["speed"]: y = _laju(y, float(rng.choice([0.9, 1.1])))
    if rng.random() < p["noise"]:
        snr = rng.uniform(8, 25); nz = _derau(len(y), rng, rng.choice(["white", "pink", "brown"]))
        ps = float(np.mean(y ** 2)) + 1e-8; pn = float(np.mean(nz ** 2)) + 1e-8
        y = y + nz * np.sqrt(ps / (pn * 10 ** (snr / 10)))
    if rng.random() < p["gain"]: y = y * (10 ** (rng.uniform(-6, 6) / 20))
    m = float(np.abs(y).max())
    if m > 0.99: y = y / m * 0.99
    return y.astype(np.float32)


def spec_augment(feats, rng, n_time=2, max_time_frac=0.05, n_freq=2, max_freq=12):
    """feats: (B, n_mel, T) atau (B, T, n_mel) — deteksi lewat ukuran mel (80/128). Perilaku = 30_sft_qwen.spec_augment."""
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


@dataclass
class Collator:
    processor: Any
    aug: int = 0
    p: Any = None
    seed: int = 0
    def __call__(self, feats: List[Dict[str, Any]]):
        audios, full, pref = [], [], []
        rng = np.random.default_rng([self.seed, os.getpid(), int(time.time() * 1e6) & 0xFFFFF]) if self.aug else None
        for f in feats:
            try: y, sr = sf.read(f["audio"], dtype="float32")
            except Exception as e: raise RuntimeError(f"audio rusak {f['audio']}: {type(e).__name__} {e}") from e   # 14 Sep: LibsndfileError tanpa nama berkas (run-3 2240s5)
            assert sr == 16000, f"sr {sr} != 16000: {f['audio']}"
            if y.ndim > 1: y = y.mean(axis=1)
            if self.aug: y = augment(y, rng, self.p)
            audios.append(y); full.append(f["full_text"]); pref.append(f["prefix_text"])
        fi = self.processor(text=full, audio=audios, return_tensors="pt", padding=True, use_audio_in_video=False)
        if self.aug and self.p["specaug"] > 0 and rng.random() < self.p["specaug"]:   # tanpa fallback senyap: kunci tak ada = gagal nyaring
            if "input_features" not in fi: raise RuntimeError(f"specaug diminta tapi 'input_features' tak ada (kunci: {list(fi.keys())})")
            if fi["input_features"].dim() != 3: raise RuntimeError(f"specaug: input_features dim {fi['input_features'].dim()} != 3 {tuple(fi['input_features'].shape)}")
            fi["input_features"] = spec_augment(fi["input_features"], rng)
        pi = self.processor(text=pref, audio=audios, return_tensors="pt", padding=True, use_audio_in_video=False)
        fi["labels"] = mask_labels(fi, pi, self.processor.tokenizer)
        return dict(fi)


def mask_labels(fi, pi, tok):
    labels = fi["input_ids"].clone(); am = fi["attention_mask"]; plen = pi["attention_mask"].sum(dim=1).tolist()
    for i, pl in enumerate(plen):
        idx = am[i].nonzero(as_tuple=True)[0]; labels[i, idx[:pl]] = -100
    labels[am == 0] = -100
    if tok.pad_token_id is not None: labels[labels == tok.pad_token_id] = -100
    return labels


class OmniTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        for k, v in list(inputs.items()):
            if torch.is_tensor(v) and v.is_floating_point(): inputs[k] = v.to(dtype=torch.bfloat16)
        return inputs
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = model(**inputs); loss = out.loss
        st = self.state.global_step
        if st % max(1, self.args.logging_steps) == 0 and st != getattr(self, "_p", -1):
            self._p = st; ntok = int((inputs["labels"] != -100).sum()); print(f"DENYUT-CE step {st} loss {float(loss):.4f} tok_target {ntok}", flush=True)
        # 13 Sep 19:15 (run 1910s5, H200, transformers 5.8 grouped_mm, LoRA teks+audio, lr 1e-4): loss NaN sejak step ~65 (grad_norm nan) dan
        # Trainer terus jalan 110 step dgn bobot rusak → PAGAR: loss tak berhingga = gagal-nyaring saat itu juga (bukan dibiarkan sampai selesai).
        if not torch.isfinite(loss):
            ntok = int((inputs["labels"] != -100).sum()); raise RuntimeError(f"LOSS TIDAK BERHINGGA di step {st} (loss={float(loss)}, tok_target={ntok}) → hentikan; lihat memori/jurnal 1910s5")
        return (loss, out) if return_outputs else loss


    # 13 Sep 19:45 (gradcheck 1935gc): gradien grouped_mm ≈ eager (cos 0,97–0,99, 8 batch, tanpa non-finite) → kernel bukan salah sistematis;
    # NaN di 1910s5/1920s5 lahir di backward pada batch tertentu (loss berhingga, gnorm nan). Tuas: LEWATI step bergradien tak berhingga
    # (gradien dinolkan → optimizer no-op), hitung; >2 % step (min 20) → gagal-nyaring. Ini bukan fallback senyap: tiap skip dicetak + total di train_info.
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
    def __init__(self, minutes, t_start): self.sec, self.t_last, self.t_start = minutes * 60, time.time(), t_start
    def on_step_end(self, args, state, control, **kw):
        want = time.time() - self.t_last >= self.sec
        if torch.distributed.is_available() and torch.distributed.is_initialized():   # 2 Okt 18:1x DDP: keputusan simpan rank 0 DISIARKAN (jam dinding beda per rank → simpan tak serempak)
            t = torch.tensor([int(want)], device="cuda"); torch.distributed.broadcast(t, 0); want = bool(t.item())
        if want: control.should_save = True
        return control
    def on_save(self, args, state, control, **kw):
        d = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if torch.distributed.is_available() and torch.distributed.is_initialized(): torch.distributed.barrier()   # 2 Okt DDP: semua rank selesai menulis sebelum .complete
        if state.is_world_process_zero and os.path.isdir(d): os.sync(); open(os.path.join(d, ".complete"), "w").write(str(time.time()))
        self.t_last = time.time(); return control
    def on_log(self, args, state, control, logs=None, **kw):
        if logs: print(f"DENYUT step {state.global_step}/{state.max_steps} epoch {logs.get('epoch', 0):.2f} loss {logs.get('loss', float('nan')):.4f} gnorm {float(logs.get('grad_norm', float('nan'))):.3f} lr {logs.get('learning_rate', 0):.2e} jam {(time.time()-self.t_start)/3600:.2f}", flush=True)
        return control


def main():
    p = argparse.ArgumentParser("Qwen3-Omni thinker LoRA SFT")
    p.add_argument("--model_path", required=True); p.add_argument("--train_file", required=True); p.add_argument("--output_dir", required=True)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--epochs", type=float, default=1); p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--batch_size", type=int, default=2); p.add_argument("--grad_acc", type=int, default=4); p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--log_steps", type=int, default=10); p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=32); p.add_argument("--lora_alpha", type=int, default=64); p.add_argument("--lora_dropout", type=float, default=0.05)
    # 13 Sep 05:41Z (smoke FAIL 1200sf): nama modul di dalam thinker TIDAK berawalan titik ("model.layers.0.self_attn.q_proj") → regex lama
    # `.*\.model\.layers…` tak cocok satu pun. Kini: apa pun yang berakhir layers.N.self_attn.{q,k,v,o}_proj KECUALI audio_tower/visual.
    p.add_argument("--lora_target", default=r"^(?!.*audio_tower)(?!.*visual).*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$")
    p.add_argument("--save_minutes", type=float, default=5); p.add_argument("--save_total_limit", type=int, default=2); p.add_argument("--seed", type=int, default=20260913)
    p.add_argument("--max_rows", type=int, default=0); p.add_argument("--resume", type=int, default=1); p.add_argument("--grad_ckpt", type=int, default=1)
    # 13 Sep 18:45 (run 1840nm): transformers ≥5 punya implementasi expert MoE (integrations/moe.py: eager|batched_mm|grouped_mm), dipilih lewat kwarg
    # experts_implementation di from_pretrained (terbukti diterima 5.8.1) → grouped_mm: fwd+bwd batch 8 = 0,87 dtk vs eager 6,9 dtk (8×), keluaran
    # zero-shot identik-benar. Di transformers 4.57 (venv_omni) kwarg ini tidak ada → kosongkan.
    p.add_argument("--experts", default="", help="experts_implementation transformers≥5 (grouped_mm); kosong = eager/bawaan")
    # 13 Sep 20:35 (user: "pakai flash attn, wheel jadi"): repo resmi Qwen3-Omni memakai attn_implementation=flash_attention_2; wheel prebuilt
    # mjun0812/flash-attention-prebuild-wheels v0.9.4: flash_attn-2.8.3+cu128torch2.11-cp312 (venv kita) & +cu130torch2.11-cp312 (runtime juri).
    p.add_argument("--attn", default="flash_attention_2", help="attn_implementation (ATURAN USER 19 Sep: sdpa haram; flash_attention_2 wheel prebuilt)")
    # 14 Sep (v11 s2): lanjut latih dari adapter yang ADA (PeftModel.from_pretrained is_trainable=True) — tahap dev_all di atas run 2; kosong = LoRA baru
    p.add_argument("--init_adapter", default="")
    # 22 Sep (audit Opus, "LoRA Without Regret"): LoRA juga di experts MoE (tensor fused 3D gate_up_proj/down_proj) lewat peft target_parameters.
    #   Rank per expert = --lora_r_experts (resep sumber: rank total / 8 expert aktif). Default 0 = perilaku lama persis (atensi saja).
    p.add_argument("--lora_experts", type=int, default=0); p.add_argument("--lora_r_experts", type=int, default=8)
    # 20 Sep: augmentasi (default 0 = perilaku 13 Sep–19 Sep persis). Probabilitas mengikuti 30_sft_qwen (speed 0,3 · noise 0,4 · gain 0,5 · specaug 0,5).
    p.add_argument("--aug", type=int, default=0); p.add_argument("--p_speed", type=float, default=0.3); p.add_argument("--p_noise", type=float, default=0.4)
    p.add_argument("--p_gain", type=float, default=0.5); p.add_argument("--p_specaug", type=float, default=0.5)
    a = p.parse_args(); t_start = time.time(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    LRANK = int(os.environ.get("LOCAL_RANK", "-1"))   # 2 Okt 18:1x DDP (torchrun): tiap proses dipasang ke GPU-nya SEBELUM model dimuat; -1 = 1 GPU (perilaku lama persis)
    if LRANK >= 0: torch.cuda.set_device(LRANK); print(f"DDP rank lokal {LRANK} · world {os.environ.get('WORLD_SIZE')}", flush=True)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8, "butuh GPU bf16 (Ampere+)"
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False   # 13 Sep: reduksi presisi rendah dimatikan (NaN 1910s5/1920s5)
    from peft import LoraConfig, get_peft_model
    processor = Qwen3OmniMoeProcessor.from_pretrained(a.model_path)
    kw_model = dict(dtype=torch.bfloat16, device_map=({"": LRANK} if LRANK >= 0 else "cuda"), enable_audio_output=False, attn_implementation=a.attn)
    if a.attn == "flash_attention_2": import flash_attn; print("flash_attn", flash_attn.__version__, flush=True)
    if a.experts: kw_model["experts_implementation"] = a.experts
    full = Qwen3OmniMoeForConditionalGeneration.from_pretrained(a.model_path, **kw_model)
    thinker = full.thinker; thinker.config.use_cache = False
    if a.experts:
        cfg_txt = thinker.config.text_config if hasattr(thinker.config, "text_config") else thinker.config
        n_exp = sum(1 for m in thinker.modules() if type(m).__name__.endswith("Experts"))
        impl = getattr(cfg_txt, "_experts_implementation", None); print(f"experts_implementation diminta={a.experts} config={impl} modul Experts={n_exp}", flush=True)
        assert impl == a.experts and n_exp > 0, f"experts_implementation tidak terpasang (config={impl}, modul={n_exp})"
    if a.grad_ckpt:
        thinker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); thinker.enable_input_require_grads(); print("gradient checkpointing aktif", flush=True)
    contoh = [n for n, _ in thinker.named_modules() if n.endswith("q_proj")]
    print(f"modul q_proj di thinker: {len(contoh)}; contoh: {contoh[:2]} … {contoh[-2:]}", flush=True)
    kw_lora = {}
    if a.lora_experts:
        kx = r"experts(\.gate_up_proj|\.down_proj)?"
        kw_lora = dict(target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"], rank_pattern={kx: a.lora_r_experts}, alpha_pattern={kx: 2 * a.lora_r_experts})
        print(f"LoRA EXPERTS AKTIF: target_parameters={kw_lora['target_parameters']} r_expert={a.lora_r_experts}", flush=True)
        # 22 Sep 17:36 (smoke 1110c1): peft ParamWrapper "does not work with lora_dropout != 0" → dropout 0 utk SELURUH adapter lengan B (dicatat).
        if a.lora_dropout != 0: print(f"LoRA experts: lora_dropout {a.lora_dropout} → 0 (syarat peft ParamWrapper)", flush=True); a.lora_dropout = 0.0
    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, target_modules=a.lora_target, bias="none", task_type="CAUSAL_LM", **kw_lora)
    if a.init_adapter:
        from peft import PeftModel
        assert os.path.exists(os.path.join(a.init_adapter, "adapter_config.json")), a.init_adapter
        model = PeftModel.from_pretrained(thinker, a.init_adapter, is_trainable=True); print(f"LoRA dilanjutkan dari adapter {a.init_adapter}", flush=True)
    else: model = get_peft_model(thinker, cfg)
    n_tr = sum(q.numel() for q in model.parameters() if q.requires_grad); n_all = sum(q.numel() for q in model.parameters())
    assert n_tr > 0, "LoRA tidak menempel pada modul mana pun (regex target salah)"
    if a.lora_experts:
        nx = sum(q.numel() for n_, q in model.named_parameters() if q.requires_grad and "experts" in n_)
        print(f"LoRA experts: {nx/1e6:.1f} M param latih di experts", flush=True); assert nx > 0, "LoRA experts tidak menempel"
    print(f"LoRA r={a.lora_r} target={a.lora_target!r}: {n_tr/1e6:.1f} M param latih dari {n_all/1e9:.1f} B · VRAM {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
    ds = load_dataset("json", data_files={"train": a.train_file})["train"]
    if a.max_rows and len(ds) > a.max_rows: ds = ds.shuffle(seed=a.seed).select(range(a.max_rows))
    pref = processor.apply_chat_template(conv_of(), add_generation_prompt=True, tokenize=False)
    def _prep(ex):
        ref = (ex.get("ref") or "").strip(); assert ref, "ref kosong"; ins = (ex.get("instr") or "").strip() or None
        p_ = pref if ins is None else processor.apply_chat_template(conv_of(instr=ins), add_generation_prompt=True, tokenize=False)
        return {"prefix_text": p_, "full_text": processor.apply_chat_template(conv_of(ref, ins), add_generation_prompt=False, tokenize=False), "length": int(ex["duration"])}
    ds = ds.map(_prep, num_proc=1)
    keep = {"audio", "prefix_text", "full_text", "length"}; ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
    print(f"data latih: {len(ds)} baris; prefix contoh: {pref[-120:]!r}", flush=True)
    coll = Collator(processor=processor, aug=a.aug, seed=a.seed,
                    p=dict(speed=a.p_speed, noise=a.p_noise, gain=a.p_gain, specaug=a.p_specaug))
    print(f"AUG {'AKTIF' if a.aug else 'mati'}" + (f" speed {a.p_speed} noise {a.p_noise} gain {a.p_gain} specaug {a.p_specaug}" if a.aug else ""), flush=True)
    # 13 Sep 18:55 (run 1900s5, transformers 5.8.1): `save_safetensors` DIHAPUS (safetensors = bawaan) dan `group_by_length` diganti
    # `train_sampling_strategy="group_by_length"` (DOKCEK training_args.py v5.8.1). Dipilih menurut field yang ADA agar 4.57 (venv_omni) tetap jalan.
    fields = set(getattr(TrainingArguments, "__dataclass_fields__", {}).keys())
    kw_args = dict(output_dir=a.output_dir, per_device_train_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_acc, learning_rate=a.lr, num_train_epochs=a.epochs,
        max_steps=a.max_steps, logging_steps=a.log_steps, lr_scheduler_type="cosine", warmup_ratio=a.warmup_ratio, dataloader_num_workers=a.num_workers, dataloader_pin_memory=True,
        save_strategy="steps", save_steps=10 ** 9, save_total_limit=a.save_total_limit, eval_strategy="no", bf16=True, fp16=False,
        remove_unused_columns=False, report_to="none", length_column_name="length", seed=a.seed, data_seed=a.seed, save_only_model=False,
        logging_first_step=True, disable_tqdm=True, gradient_checkpointing=False)
    if "save_safetensors" in fields: kw_args["save_safetensors"] = True
    if "group_by_length" in fields: kw_args["group_by_length"] = True
    elif "train_sampling_strategy" in fields: kw_args["train_sampling_strategy"] = "group_by_length"
    else: raise RuntimeError("TrainingArguments tanpa group_by_length maupun train_sampling_strategy")
    print(f"TrainingArguments (transformers {__import__('transformers').__version__}): sampling={'group_by_length' if 'group_by_length' in fields else kw_args.get('train_sampling_strategy')}", flush=True)
    targs = TrainingArguments(**kw_args)
    trainer = OmniTrainer(model=model, args=targs, train_dataset=ds, data_collator=coll, processing_class=processor.tokenizer, callbacks=[TimeSave(a.save_minutes, t_start)])
    resume = find_latest_complete_checkpoint(a.output_dir) if a.resume else None
    print(f"[resume] {resume or 'dari awal'}", flush=True)
    trainer.train(resume_from_checkpoint=resume)
    final = os.path.join(a.output_dir, "final"); trainer.save_model(final)
    if torch.distributed.is_available() and torch.distributed.is_initialized(): torch.distributed.barrier()   # 2 Okt DDP: .complete & ringkasan hanya rank 0, sesudah semua selesai
    if not trainer.is_world_process_zero(): return
    os.sync(); open(os.path.join(final, ".complete"), "w").write(str(time.time()))
    json.dump({"steps": trainer.state.global_step, "jam": round((time.time() - t_start) / 3600, 3), "log": trainer.state.log_history[-5:], "lora": vars(a), "nan_skip": getattr(trainer, "_nan_skip", 0)}, open(os.path.join(a.output_dir, "train_info.json"), "w"), indent=1)
    print(f"step NaN dilewati: {getattr(trainer, '_nan_skip', 0)}", flush=True)
    print(f"SELESAI latih step {trainer.state.global_step} → {final}", flush=True)


if __name__ == "__main__": main()
