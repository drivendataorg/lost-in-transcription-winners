#!/usr/bin/env python3
"""Suarakan TEKS sintetis (teks_syn.jsonl) jadi KLIP SATU-PENUTUR yang meniru bentuk devset. HANYA statistik dicetak.
RANCANGAN INI HASIL KOREKSI OTOPSI 23 Sep — versi sebelumnya (dialog dua persona dalam satu jendela 15–40 dtk) SALAH:
  otopsi devset menunjukkan **1 klip = 1 giliran 1 penutur** (nota suara), durasi median 12,9 dtk (p10 7,2 · p90 22,1),
  24 kata median, 2,0 kata/dtk; dialog terjadi ANTAR klip, bukan di dalamnya.
  Jadi di sini tiap GILIRAN teks → satu klip audio. Tidak ada penyambungan.
PERSONA: tiap (percakapan, penutur A/B) dipetakan ke satu persona tetap sehingga satu pembicara terdengar konsisten
  sepanjang percakapan, dan percakapan berbeda memakai pasangan suara berbeda (bank 16 persona).
KONFIGURASI DARI ANGKA PROBE (ttsprobe_es 1357tp & 1438tp2), bukan selera:
  jalur **klon** (13,40 vs VoiceDesign langsung 18,76) · instruksi **cs** (14,95 vs polos 18,09) ·
  `language="English"` (15,27 vs Auto 16,90) · **inferensi batch** (laju batch-1 17 dtk/klip padahal bf16+FA2 aktif).
GERBANG QC (pra-daftar, meniru "putar-balik" jv yang memberi 99,0 % lolos / CER 0,058): job ini hanya MEMBUAT audio;
  kelayakannya diputuskan job QC berikutnya yang mendekode audio sintetis dgn ASR kita dan membandingkan dgn teks yang
  diminta. Ambang: klip dgn WER > 50 DIBUANG dari manifest latih (racun), dan bila >20 % klip dibuang → seluruh batch ditolak.
DOKCEK (README resmi QwenLM/Qwen3-TTS): `generate_voice_design(text, language, instruct)` ·
  `create_voice_clone_prompt(ref_audio, ref_text, x_vector_only_mode=False)` · `generate_voice_clone(text=[...],
  language=[...], voice_clone_prompt=...)` · ref_audio boleh tuple (numpy, sr) · keluaran (wavs, sr).
RESUME: wav per giliran dilewati bila sudah ada. DENYUT tiap batch.
Pakai: bangun_audio.py --model_vd <dir> --model_base <dir> --teks <teks_syn.jsonl> --out <dir> [--batch 8] [--maks_jam 0]
"""
import argparse
import collections
import json
import os
import sys
import time
import zlib

ap = argparse.ArgumentParser()
ap.add_argument('--model_vd', required=True)
ap.add_argument('--model_base', required=True)
ap.add_argument('--teks', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--maks_jam', type=float, default=0)
ap.add_argument('--prompts', default='', help='24 Sep: prompts.jsonl teksg (v2.x) → aksen persona per percakapan dari asal di prompt; kosong = persona lama')
a = ap.parse_args()

CS = (' The speaker code-switches naturally between English and Spanish within the same sentence. Pronounce Spanish '
      'words with native Spanish pronunciation and English words with native English pronunciation, switching smoothly '
      'mid-sentence.')
VN = (' The audio sounds like a casual WhatsApp voice note recorded on a phone held close to the mouth, in a home room '
      'with faint background noise.')
DASAR = [
    'A middle-aged bilingual Latino man from Miami, warm relaxed timbre, casual and fast conversational speech.',
    'A young bilingual Latina woman from Miami, bright lively timbre, informal fast conversational speech.',
    'An older Latino man speaking slowly and calmly at home, soft low voice.',
    'An older Latina woman with a gentle warm voice, unhurried, storytelling tone.',
    'A bilingual teenage girl speaking energetically to a friend, expressive and quick.',
    'A bilingual teenage boy, slightly shy, medium pace, soft voice.',
    'A bilingual woman in her thirties from Miami, confident clear voice, medium-fast pace.',
    'A bilingual man in his thirties from Miami, deep steady voice, medium pace.',
]
PERSONA = [(f'p{i}{s}', d + CS + (VN if s == 'b' else '')) for i, d in enumerate(DASAR) for s in ('a', 'b')]
# 24 Sep (dialek devset MEKSIKO, Bangor Kuba/Karibia): bank persona PER KELOMPOK AKSEN; aksen dibawa ke jalur klon lewat klip acuan VoiceDesign
#   (instruksi aksen + kalimat benih berkosakata daerah). Kunci persona diberi awalan kelompok agar tak bentrok dgn persona lama.
USIA = [('A middle-aged bilingual {g} man', 'warm relaxed timbre, casual fast conversational speech'),
        ('A young bilingual {g} woman', 'bright lively timbre, informal fast conversational speech'),
        ('An older bilingual {g} man', 'slow calm speech at home, soft low voice'),
        ('An older bilingual {g} woman', 'gentle warm voice, unhurried storytelling tone'),
        ('A bilingual {g} teenage girl', 'energetic, expressive and quick'),
        ('A bilingual {g} teenage boy', 'slightly shy, medium pace, soft voice'),
        ('A bilingual {g} woman in her thirties', 'confident clear voice, medium-fast pace'),
        ('A bilingual {g} man in his thirties', 'deep steady voice, medium pace')]
AKSEN = {'meksiko': ('Mexican-American', ' from Texas or California', 'Speaks Spanish with a natural Mexican accent and English with a light Mexican-American accent.',
                     "Bueno ahorita te digo, o sea we were talking about it ayer and my mom said que está bien, órale."),
         'karibia': ('Caribbean Latino', ' from Miami or New York', 'Speaks Spanish with a natural Caribbean (Cuban, Puerto Rican or Dominican) accent and English with a light Caribbean accent.',
                     "Bueno mira, o sea we were talking about it ayer and my mom said que todo está chévere."),
         'tengah': ('Central American', ' from Los Angeles', 'Speaks Spanish with a natural Salvadoran or Honduran accent and English with a light accent.',
                    "Bueno fíjate que we were talking about it ayer and my mom said que está bien pues."),
         'selatan': ('South American', ' from Houston or Miami', 'Speaks Spanish with a natural Colombian or Venezuelan accent and English with a light accent.',
                     "Bueno mira pues we were talking about it ayer and my mom said que todo bien, chévere.")}
PERSONA_AKSEN = {g: [(f'{g}{i}{s}', f'{usia.format(g=nm)}{lok}, {sifat}. {aks}' + CS + (VN if s == 'b' else ''))
                     for i, (usia, sifat) in enumerate(USIA) for s in ('a', 'b')] for g, (nm, lok, aks, _b) in AKSEN.items()}
BENIH_AKSEN = {g: v[3] for g, v in AKSEN.items()}
BENIH = "Bueno, you know what I mean, o sea, we were talking about it yesterday and my mom said that's fine."

import numpy as np                          # noqa: E402
import soundfile as sf                      # noqa: E402
import torch                                # noqa: E402
from qwen_tts import Qwen3TTSModel          # noqa: E402


def log(*x):
    print(f'[{time.strftime("%H:%M:%S")}]', *x, flush=True)


def muat(dirmodel, tag):
    m = Qwen3TTSModel.from_pretrained(dirmodel, device_map='cuda:0', torch_dtype=torch.bfloat16,
                                      attn_implementation='flash_attention_2')
    inti = getattr(m, 'model', m)
    dt = sorted({str(p.dtype) for p in getattr(inti, 'parameters', lambda: [])()})[:2]
    log(f'{tag} dimuat · dtype {dt} · atensi {getattr(getattr(inti, "config", None), "_attn_implementation", "?")}')
    return m


def ke_np(w):
    if hasattr(w, 'detach'):
        w = w.detach().float().cpu().numpy()
    return np.asarray(w).squeeze()


os.makedirs(os.path.join(a.out, 'wav'), exist_ok=True)
ACU = os.path.join(a.out, 'acuan')
os.makedirs(ACU, exist_ok=True)
rows = [json.loads(l) for l in open(a.teks, encoding='utf-8') if l.strip()]
if not rows:
    print('GAGAL: teks kosong')
    sys.exit(2)
import re as _re
AKSEN_KONVO = {}
if a.prompts:
    for l in open(a.prompts, encoding='utf-8'):
        if not l.strip(): continue
        q = json.loads(l); m = _re.search(r'\(([^()]+)\) about:', q['prompt']); asal = m.group(1) if m else ''
        g = next((gg for kk, gg in (('Mexican', 'meksiko'), ('Cuban', 'karibia'), ('Puerto Rican', 'karibia'), ('Dominican', 'karibia'),
                                    ('Salvadoran', 'tengah'), ('Honduran', 'tengah'), ('Guatemalan', 'tengah'), ('Colombian', 'selatan'),
                                    ('Venezuelan', 'selatan')) if asal.startswith(kk)), None)
        if g: AKSEN_KONVO[int(q['id'][1:])] = g
SEMUA_PERSONA = PERSONA + [x for v in PERSONA_AKSEN.values() for x in v]
BENIH_PID = {pid: BENIH for pid, _ in PERSONA}
for g, v in PERSONA_AKSEN.items():
    for pid, _ in v: BENIH_PID[pid] = BENIH_AKSEN[g]
peta = {}
for r in rows:
    k = (r['convo'], r['spk'])
    if k not in peta:
        bank = PERSONA_AKSEN[AKSEN_KONVO[k[0]]] if k[0] in AKSEN_KONVO else PERSONA
        peta[k] = bank[zlib.crc32(f'{k[0]}|{k[1]}'.encode()) % len(bank)][0]
import collections as _c
log('aksen percakapan: ' + str(dict(_c.Counter(AKSEN_KONVO.get(c, 'lama') for c in {r['convo'] for r in rows}))))
pakai = sorted(set(peta.values()))
log(f'giliran {len(rows)} · percakapan {len({r["convo"] for r in rows})} · pasangan penutur {len(peta)} · '
    f'persona dipakai {len(pakai)} dari {len(SEMUA_PERSONA)}')

vd = muat(a.model_vd, 'VoiceDesign')
acuan = {}
for pid, instr in SEMUA_PERSONA:
    if pid not in pakai:
        continue
    p = os.path.join(ACU, f'{pid}.wav')
    if not (os.path.exists(p) and os.path.getsize(p) > 0):
        wavs, sr = vd.generate_voice_design(text=BENIH_PID[pid], language='Auto', instruct=instr)
        sf.write(p, ke_np(wavs[0] if isinstance(wavs, (list, tuple)) else wavs), sr)
    y, sr = sf.read(p, dtype='float32')
    acuan[pid] = (y, sr)
log(f'klip acuan persona siap: {len(acuan)}')
del vd
torch.cuda.empty_cache()

base = muat(a.model_base, 'Base(klon)')
prompt = {pid: base.create_voice_clone_prompt(ref_audio=v, ref_text=BENIH_PID[pid], x_vector_only_mode=False)
          for pid, v in acuan.items()}
tugas = collections.defaultdict(list)
for r in rows:
    pid = peta[(r['convo'], r['spk'])]
    dst = os.path.join(a.out, 'wav', f'syn_{r["convo"]:04d}_{r["giliran"]:02d}_{pid}.wav')
    tugas[pid].append((dst, r['teks'], r))
sisa = sum(1 for pid in tugas for d, _t, _r in tugas[pid] if not (os.path.exists(d) and os.path.getsize(d) > 0))
log(f'perlu disintesis {sisa} dari {len(rows)} giliran')
t0 = time.time()
n_buat = 0
for pid in sorted(tugas):
    item = [(d, t, r) for d, t, r in tugas[pid] if not (os.path.exists(d) and os.path.getsize(d) > 0)]
    for b in range(0, len(item), a.batch):
        blok = item[b:b + a.batch]
        wavs, sr = base.generate_voice_clone(text=[t for _d, t, _r in blok],
                                             language=['English'] * len(blok),
                                             voice_clone_prompt=prompt[pid])
        if not isinstance(wavs, (list, tuple)):
            wavs = [wavs]
        if len(wavs) != len(blok):
            print(f'GAGAL: keluaran {len(wavs)} != permintaan {len(blok)} (persona {pid})')
            sys.exit(3)
        for (d, _t, _r), w in zip(blok, wavs):
            sf.write(d, ke_np(w), sr)
        n_buat += len(blok)
        if (b // max(a.batch, 1)) % 5 == 0:
            log(f'  DENYUT {n_buat}/{sisa} · {(time.time()-t0)/max(n_buat,1):.2f} dtk/giliran · persona {pid}')
log(f'sintesis selesai: {n_buat} baru · {(time.time()-t0)/max(n_buat,1):.2f} dtk/giliran')

SR = 16000
jl = os.path.join(a.out, 'train_synaudio.jsonl')
tmp = jl + '.tmp'
n = 0
jam = 0.0
durs = []
with open(tmp, 'w', encoding='utf-8') as fo:
    for r in rows:
        pid = peta[(r['convo'], r['spk'])]
        src = os.path.join(a.out, 'wav', f'syn_{r["convo"]:04d}_{r["giliran"]:02d}_{pid}.wav')
        if not (os.path.exists(src) and os.path.getsize(src) > 0):
            continue
        dst = src.replace('.wav', '_16k.wav')
        if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            y, sr = sf.read(src, dtype='float32')
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SR:
                y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * SR / sr)), np.arange(len(y)), y).astype('float32')
            m = float(np.max(np.abs(y)) or 1.0)
            sf.write(dst, (y / m * 0.95).astype('float32'), SR)
        d = sf.info(dst).frames / SR
        durs.append(d)
        fo.write(json.dumps({'audio': dst, 'text': 'language English<asr_text>' + r['teks'], 'prompt': '',
                             'ref': r['teks'], 'tag': 'syn_llm', 'duration': round(d, 2),
                             'convo': r['convo'], 'spk': r['spk'], 'persona': pid}, ensure_ascii=False) + '\n')
        n += 1
        jam += d / 3600
        if a.maks_jam and jam >= a.maks_jam:
            log(f'batas --maks_jam {a.maks_jam} tercapai pada {n} klip')
            break
os.replace(tmp, jl)
durs.sort()
qd = lambda p: durs[min(int(p * len(durs)), len(durs) - 1)] if durs else 0
log(f'SELESAI: klip {n} · {jam:.2f} jam · durasi median {qd(0.5):.1f} dtk (p10 {qd(0.10):.1f} · p90 {qd(0.90):.1f}) '
    f'[sasaran devset: median 12,9 · p10 7,2 · p90 22,1] · persona {len(acuan)} → {jl}')
