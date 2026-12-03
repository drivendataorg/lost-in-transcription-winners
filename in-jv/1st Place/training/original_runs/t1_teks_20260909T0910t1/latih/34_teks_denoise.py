# coding=utf-8
"""34_teks_denoise.py — ADAPTASI TEKS-SAJA decoder Qwen3-ASR (§K1.3, 2601.20900) di atas model varian 0: batch HOMOGEN bergantian
(a) teks: input = teks yang DIRUSAK (huruf 15 % kata × 30 % huruf, duplikasi huruf 10 %, buang kata 5 %, dan INDONESIANISASI kata Jawa p=0,3 — meniru kesalahan
"terjemah alih-alih transkripsi") sebagai konten user → target 'language TAG<asr_text>TEKS BERSIH'; (b) audio: pasangan audio-teks (CE + KL ke guru) agar
pengondisian audio tidak luntur. Encoder audio dibekukan. Implementasi: dataset = daftar batch pra-kelompok (per_device_batch=1) → collator membongkar.
Hipotesis (sebelum jalan): kata Jawa/dialek turun ≥5 poin vs varian 0, Indonesia tidak naik >1 poin. Tanpa fallback."""
import argparse, json, math, os, random, sys, time
from typing import Any, Dict, List
import numpy as np, soundfile as sf, torch, torch.nn.functional as F
from datasets import Dataset
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig, Trainer, TrainingArguments
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
m30 = import_module("30_sft_qwen") if False else None
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "30_sft_qwen.py"), encoding="utf-8").read().split("def main():")[0])   # pakai util 30_ (patch, ckpt, augment, KLTrainer, TimeSave)

_PETA = os.environ.get("PETA_KORUPSI", "ind_map.json")   # 31 Agu (T2-jv): varian_map.json = korupsi varian dua-arah kolam transkriber; default tetap ind_map
IND = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), _PETA), encoding="utf-8"))
print(f"peta korupsi: {_PETA} ({len(IND)} entri)", flush=True)
ALF = "abcdefghijklmnopqrstuvwxyz"
def rusak(t, rng):
    ws = t.split(); out = []
    for w in ws:
        if rng.random() < 0.05: continue                                   # buang kata
        lw = w.lower(); core = lw.strip(".,?!")
        if core in IND and IND[core] != core and rng.random() < 0.3: w = IND[core]   # Indonesianisasi (kesalahan #1 base)
        elif rng.random() < 0.15 and len(w) > 2:                          # rusak huruf: 30 % huruf
            ch = list(w); k = max(1, int(round(len(ch) * 0.3)))
            for _ in range(k):
                i = rng.randrange(len(ch)); op = rng.random()
                if op < 0.5: ch[i] = rng.choice(ALF)
                elif op < 0.75: del ch[i]
                else: ch.insert(i, rng.choice(ALF))
                if not ch: ch = [rng.choice(ALF)]
            w = "".join(ch)
        if rng.random() < 0.10: i = rng.randrange(len(w)); w = w[:i] + w[i] * rng.randint(1, 3) + w[i:]   # duplikasi huruf
        out.append(w)
    return " ".join(out) if out else t

def build_text_prefix(processor, noised):
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "text", "text": noised}]}]
    return processor.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0]

class MixCollator:
    def __init__(self, processor, aug, p, seed): self.processor, self.aug, self.p, self.seed = processor, aug, p, seed
    def __call__(self, items):
        b = items[0]; rng = np.random.default_rng((self.seed + int(time.time() * 1000) + os.getpid()) % (2 ** 32)); tok = self.processor.tokenizer; eos = tok.eos_token or ""
        if b["jenis"] == "teks":
            pr = [build_text_prefix(self.processor, x) for x in b["masukan"]]; full = [p + t + eos for p, t in zip(pr, b["target"])]
            fi = tok(full, return_tensors="pt", padding=True); pi = tok(pr, return_tensors="pt", padding=True)
        else:
            audios = []
            for path, alt in zip(b["audio"], b["audio_aug"]):
                pth = alt if (self.aug and alt and rng.random() < self.p["opus"]) else path
                y, sr = sf.read(pth, dtype="float32"); assert sr == 16000
                if y.ndim > 1: y = y.mean(axis=1)
                if self.aug: y = augment(y, rng, self.p)
                audios.append(y)
            pr = b["prefix"]; full = [p + t + eos for p, t in zip(pr, b["target"])]
            fi = self.processor(text=full, audio=audios, return_tensors="pt", padding=True, truncation=False); pi = self.processor(text=pr, audio=audios, return_tensors="pt", padding=True, truncation=False)
            if self.aug and rng.random() < self.p["specaug"] and "input_features" in fi and fi["input_features"].dim() == 3: fi["input_features"] = spec_augment(fi["input_features"], rng)
        fi["labels"] = mask_labels(fi, pi, tok); fi["is_text"] = torch.tensor(1 if b["jenis"] == "teks" else 0); return fi

class MixTrainer(KLTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        is_text = bool(inputs.pop("is_text").item()) if "is_text" in inputs else False
        if is_text:
            labels = inputs["labels"]; out = model(**{k: v for k, v in inputs.items() if k != "labels"}); mask = labels[:, 1:] != -100
            ce_sum = F.cross_entropy(out.logits[:, :-1][mask].float(), labels[:, 1:][mask], reduction="sum"); n_tok = mask.sum().clamp(min=1)
            loss = ce_sum / (num_items_in_batch if num_items_in_batch is not None else n_tok); self.last = {"ce_teks": float(ce_sum.detach() / n_tok)}
            st = self.state.global_step
            if st % max(1, self.args.logging_steps) == 0 and st != getattr(self, "_pt", -1): self._pt = st; print(f"DENYUT-TEKS step {st} ce {self.last['ce_teks']:.4f}", flush=True)
            return (loss, out) if return_outputs else loss
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

def main():
    p = argparse.ArgumentParser("adaptasi teks-saja decoder Qwen3-ASR")
    p.add_argument("--model_path", required=True, help="model varian 0 (final)"); p.add_argument("--base_path", required=True, help="model dasar (guru KL + berkas processor)")
    p.add_argument("--text_file", required=True); p.add_argument("--audio_file", required=True); p.add_argument("--output_dir", required=True)
    p.add_argument("--n_text", type=int, default=60000); p.add_argument("--rasio_audio", type=float, default=0.5, help="porsi batch audio (0,5 = bergantian)")
    p.add_argument("--bs_text", type=int, default=32); p.add_argument("--bs_audio", type=int, default=8); p.add_argument("--grad_acc", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-6); p.add_argument("--epochs", type=float, default=1); p.add_argument("--max_steps", type=int, default=-1); p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--kl_alpha0", type=float, default=0.3); p.add_argument("--kl_alpha_end", type=float, default=0.0); p.add_argument("--save_minutes", type=float, default=4.5); p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--freeze_encoder", type=int, default=1); p.add_argument("--log_steps", type=int, default=20); p.add_argument("--num_workers", type=int, default=4); p.add_argument("--seed", type=int, default=20260827); p.add_argument("--resume", type=int, default=1)
    a = p.parse_args(); t_start = time.time(); rng = random.Random(a.seed); torch.manual_seed(a.seed)
    wrap = Qwen3ASRModel.from_pretrained(a.model_path, dtype=torch.bfloat16, device_map=None); model = wrap.model; processor = wrap.processor
    patch_outer_forward(model); model.generation_config = GenerationConfig.from_model_config(model.config)
    tgt = model if hasattr(model, "gradient_checkpointing_enable") else model.thinker; tgt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.thinker.config.use_cache = False
    if a.freeze_encoder:
        n = 0
        for nm, q in model.named_parameters():
            if "audio" in nm.lower() and "tower" in nm.lower() or "audio_encoder" in nm.lower(): q.requires_grad_(False); n += 1
        print(f"encoder audio dibekukan: {n} tensor", flush=True)
    tw = Qwen3ASRModel.from_pretrained(a.base_path, dtype=torch.bfloat16, device_map=None); teacher = tw.model; patch_outer_forward(teacher); teacher.eval().cuda(); [q.requires_grad_(False) for q in teacher.parameters()]
    # --- batch teks ---
    teks = [json.loads(l) for l in open(a.text_file, encoding="utf-8")]; rng.shuffle(teks); teks = teks[:a.n_text]
    tb = []
    for i in range(0, len(teks), a.bs_text):
        ch = teks[i:i + a.bs_text]; tb.append({"jenis": "teks", "masukan": [rusak(x["text"], rng) for x in ch], "target": [f"language {x['tag']}<asr_text>{x['text']}" for x in ch], "audio": [], "audio_aug": [], "prefix": []})
    # --- batch audio ---
    aud = [json.loads(l) for l in open(a.audio_file, encoding="utf-8")]; rng.shuffle(aud); pref = build_prefix(processor, "")
    n_ab = int(len(tb) * a.rasio_audio / max(1e-9, 1 - a.rasio_audio)); ab = []
    for i in range(0, min(len(aud), n_ab * a.bs_audio), a.bs_audio):
        ch = aud[i:i + a.bs_audio]; ab.append({"jenis": "audio", "masukan": [], "target": [x["text"] for x in ch], "audio": [x["audio"] for x in ch], "audio_aug": [x.get("audio_aug") for x in ch], "prefix": [pref] * len(ch)})
    allb = tb + ab; rng.shuffle(allb); ds = Dataset.from_list(allb)
    print(f"batch teks {len(tb)} (x{a.bs_text}) + batch audio {len(ab)} (x{a.bs_audio}); contoh rusak: {tb[0]['masukan'][0][:90]!r} → {tb[0]['target'][0][:90]!r}", flush=True)
    coll = MixCollator(processor, True, {"opus": 0.5, "speed": 0.3, "noise": 0.4, "gain": 0.5, "band": 0.15, "specaug": 0.5}, a.seed)
    targs = TrainingArguments(output_dir=a.output_dir, per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_acc, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        logging_steps=a.log_steps, lr_scheduler_type="cosine", warmup_ratio=a.warmup_ratio, dataloader_num_workers=a.num_workers, dataloader_pin_memory=True, save_strategy="steps", save_steps=10 ** 9,
        save_total_limit=a.save_total_limit, save_safetensors=True, eval_strategy="no", bf16=True, remove_unused_columns=False, report_to="none", seed=a.seed, data_seed=a.seed, logging_first_step=True, disable_tqdm=True)
    cb = TimeSave(a.base_path, a.save_minutes, t_start)
    tr = MixTrainer(teacher=teacher, kl_alpha0=a.kl_alpha0, kl_alpha_end=a.kl_alpha_end, model=model, args=targs, train_dataset=ds, data_collator=coll, processing_class=processor.tokenizer, callbacks=[cb])
    resume = find_latest_complete_checkpoint(a.output_dir) if a.resume else None; print(f"[resume] {resume or 'dari awal'}", flush=True)
    tr.train(resume_from_checkpoint=resume)
    final = os.path.join(a.output_dir, "final"); tr.save_model(final); copy_required(a.base_path, final); open(os.path.join(final, ".complete"), "w").write(str(time.time()))
    json.dump({"steps": tr.state.global_step, "jam": round((time.time() - t_start) / 3600, 3), "log": tr.state.log_history[-5:]}, open(os.path.join(a.output_dir, "train_info.json"), "w"), indent=1)
    print(f"SELESAI teks-denoise step {tr.state.global_step} → {final}", flush=True)

if __name__ == "__main__": main()
