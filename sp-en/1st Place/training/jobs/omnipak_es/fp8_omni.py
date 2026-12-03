#!/usr/bin/env python3
"""fp8_omni.py — kuantisasi bobot thinker Qwen3-Omni (bf16 → FP8 W8A8 dinamis) supaya paket submisi muat dikirim.

SEBAB (16 Sep 2026): paket 71,6 GB GAGAL DUA KALI di platform — entrypoint panitia berhenti di `zip -sf` dengan
`zip I/O error: Input/output error` / `File not found`, main.py tak pernah dijalankan. Paket 9,66 GB (v10) dan 19 GB
(track Nahuatl) berhasil; peserta lain di forum gagal 5× pada 22,4 GB sampai staf menaikkan batas waktu unggah.
Ukuran + durasi unggah adalah satu-satunya variabel yang masih di tangan kita → turunkan keduanya.

TARGET: assets/model 59,1 GB → ±31 GB (paket ±40 GB, unggah ±60 mnt dari ±115 mnt).

SAH DI RUNTIME JURI (diverifikasi dari uv.lock resmi, 16 Sep): vllm 0.23.0 + compressed-tensors 0.17.0 sudah ada,
jadi checkpoint FP8 format compressed-tensors dimuat tanpa paket tambahan. Dokumentasi vLLM-Omni: kuantisasi
di-scope ke thinker language model; audio encoder + embedding + gate MoE TETAP BF16 — itulah daftar `ignore` di bawah.

FP8_DYNAMIC dipilih (bukan FP8 statik): skala bobot per-channel dihitung langsung dari bobot, aktivasi dikuantisasi
saat jalan → TANPA data kalibrasi, jadi tidak ada risiko kalibrasi bocor dari data uji dan tidak ada langkah forward.

WAJIB: mutu diukur SESUDAH ini (eval dev 372 lewat vLLM) sebelum dikemas. Kuantisasi TIDAK otomatis aman.
Pakai: fp8_omni.py <dir model bf16> <dir keluaran>
"""
import json, os, shutil, sys, time
from pathlib import Path

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

assert (SRC / "config.json").exists(), f"config.json tak ada di {SRC}"
sz_awal = sum(f.stat().st_size for f in SRC.rglob("*") if f.is_file())
log(f"sumber {SRC} = {sz_awal/2**30:.1f} GB")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

cfg = AutoConfig.from_pretrained(str(SRC), trust_remote_code=True)
log(f"arsitektur: {getattr(cfg, 'architectures', None)}")

# Muat di CPU (bf16, 60 GB) — mesin CPU 128 GB RAM cukup; tanpa GPU sama sekali supaya murah.
# MoE: llmcompressor menawarkan load_quantizable_moe, TAPI tanda tangannya menolak dtype/device_map kita
# (TypeError 16 Sep, insiden 1145fp) — dan celah smoke-ku tak menangkapnya karena smoke membangun model dari config,
# bukan dari checkpoint. Keputusan: pakai jalur biasa + LINEARISASI PASCA-MUAT, yang SUDAH TERBUKTI di smoke
# (expert benar-benar terkuantisasi, 24 tensor). Bukti mengalahkan jalur yang lebih "resmi" tapi gagal dipanggil.
# Gerbang expert di bawah tetap yang memutuskan: kalau expert tak ber-FP8, hasil ditolak apa pun jalurnya.
# KELAS DIBACA DARI CHECKPOINT, bukan ditebak: AutoModel/AutoModelForCausalLM TIDAK mengenali Qwen3OmniMoeConfig
# (ValueError 16 Sep, insiden 1230fp — dua percobaan terbuang karena aku menebak kelas). config.json menyebut
# arsitekturnya sendiri; pakai itu. Gagal-nyaring bila kelasnya tak ada di transformers versi ini.
import transformers as _tf
_arch = (getattr(cfg, "architectures", None) or [None])[0]
assert _arch, "config.json tanpa 'architectures' → tak bisa menentukan kelas model"
_kelas = getattr(_tf, _arch, None)
if _kelas is None:
    _kandidat = sorted(n for n in dir(_tf) if "Omni" in n and ("ForConditional" in n or "Model" in n))
    raise AssertionError(f"kelas {_arch} tidak ada di transformers {_tf.__version__}; kandidat yang ADA: {_kandidat}")
log(f"kelas model dari checkpoint: {_arch}")
model = _kelas.from_pretrained(str(SRC), dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
log(f"model dimuat ({type(model).__name__})")

# BUANG TALKER (16 Sep, insiden 1245fp): checkpoint kita thinker-saja — log pemuatan menunjukkan SELURUH `talker.*`
# MISSING, artinya kelas penuh membuatkannya dengan bobot ACAK. Kalau ikut tersimpan: paket MEMBENGKAK (20 lapisan MoE)
# berisi bobot sampah, justru kebalikan dari tujuan. Menghapusnya = mengembalikan checkpoint ke bentuk aslinya, yang
# memang itulah yang lulus uji A100 dan dimuat vLLM. Gerbang di bawah menolak keluaran yang masih punya kunci talker.
for _atr in ("talker", "code2wav", "token2wav"):
    if getattr(model, _atr, None) is not None:
        setattr(model, _atr, None); log(f"buang submodul {_atr} (tak dipakai ASR, bobotnya acak di checkpoint ini)")
for _k in ("talker_config", "code2wav_config", "token2wav_config"):
    if hasattr(model.config, _k):
        try: delattr(model.config, _k); log(f"buang {_k} dari config")
        except Exception as _e: log(f"(config {_k} tak bisa dibuang: {type(_e).__name__})")
nama = [n for n, _ in model.named_modules()]
punya = lambda pola: sum(1 for n in nama if pola in n)
log(f"modul: audio_tower={punya('audio_tower')} visual={punya('visual')} experts={punya('experts')} lm_head={punya('lm_head')}")

# Yang TIDAK dikuantisasi (ikut anjuran vLLM-Omni): encoder audio/visual, kepala bahasa, gate MoE (router).
# Router 8-bit merusak pemilihan expert; encoder audio 8-bit merusak masukan akustik — dua-duanya jalur kritis ASR.
IGNORE = ["lm_head", "re:.*lm_head.*", "re:.*audio_tower.*", "re:.*visual.*", "re:.*mlp\\.gate$", "re:.*mlp\\.gate\\..*"]
SKEMA = os.environ.get("SKEMA", "FP8_DYNAMIC")   # 1 Okt: W4A16 = int4 grup 128 RTN (tanpa kalibrasi, sama spt FP8_DYNAMIC: tak ada data uji yang bisa bocor)
W4 = SKEMA == "W4A16"; qd = lambda k, d: k.endswith("weight_packed") if W4 else ("F8" in d or "FLOAT8" in d)
recipe = QuantizationModifier(targets="Linear", scheme=SKEMA, ignore=IGNORE)
log(f"resep {SKEMA}, ignore={IGNORE}")

OUT.mkdir(parents=True, exist_ok=True)
oneshot(model=model, recipe=recipe, output_dir=str(OUT), tie_word_embeddings=getattr(cfg, "tie_word_embeddings", False))
log("oneshot selesai")

# processor/tokenizer WAJIB ikut — vLLM memuatnya dari direktori yang sama
for pola in ("*.json", "*.txt", "*.model", "*.jinja"):
    for f in SRC.glob(pola):
        t = OUT / f.name
        if f.name == "model.safetensors.index.json": continue   # 1 Okt (1125w4a): indeks SUMBER menunjuk shard bf16 yang tak ada di keluaran ⇒ vLLM "Cannot find any model weights"
        if not t.exists(): shutil.copy2(f, t); log(f"salin pendamping {f.name}")

sz = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
log(f"keluaran {OUT} = {sz/2**30:.1f} GB (dari {sz_awal/2**30:.1f} GB, hemat {100*(1-sz/sz_awal):.0f}%)")

# GERBANG: config harus menyatakan quantization_config, dan bobot FP8 harus benar-benar ada.
c = json.load(open(OUT / "config.json", encoding="utf-8"))
qc = c.get("quantization_config") or (c.get("text_config", {}) or {}).get("quantization_config")
assert qc, "config.json keluaran TIDAK punya quantization_config → vLLM akan memuatnya sebagai bf16 biasa"
log(f"quantization_config: {json.dumps(qc)[:200]}")
from safetensors import safe_open
n_fp8 = n_lain = 0
for f in sorted(OUT.glob("*.safetensors"))[:3]:
    with safe_open(str(f), framework="pt") as h:
        for k in h.keys():
            d = str(h.get_slice(k).get_dtype()).upper()
            if qd(k, d): n_fp8 += 1
            else: n_lain += 1
log(f"contoh 3 shard: tensor fp8={n_fp8} · non-fp8={n_lain}")
assert n_fp8 > 0, "tak ada tensor float8 di keluaran → kuantisasi tidak terjadi"
n_exp_fp8 = 0
for f in sorted(OUT.glob("*.safetensors")):
    with safe_open(str(f), framework="pt") as h:
        for k in h.keys():
            if "expert" in k and qd(k, str(h.get_slice(k).get_dtype()).upper()): n_exp_fp8 += 1
log(f"tensor expert ber-FP8: {n_exp_fp8}")
assert n_exp_fp8 > 0, "expert MoE TIDAK terkuantisasi (linearisasi gagal) → penghematan tak akan tercapai"
n_talker = 0
for f in sorted(OUT.glob("*.safetensors")):
    with safe_open(str(f), framework="pt") as h:
        n_talker += sum(1 for k in h.keys() if k.startswith("talker") or ".talker." in k)
log(f"kunci talker di keluaran: {n_talker} (harus 0)")
assert n_talker == 0, f"{n_talker} kunci talker ikut tersimpan → paket membengkak dgn bobot acak"
assert sz < sz_awal * (0.45 if W4 else 0.75), f"keluaran {sz/2**30:.1f} GB tidak cukup kecil vs {sz_awal/2**30:.1f} GB"
log("FP8-OK")
