"""Tahap Omni (v9, 24 Sep) — Qwen3-Omni-30B-A3B thinker + LoRA lengan B (atensi r64 + experts r8; adapter DIGABUNG lalu FP8_DYNAMIC)
didekode GREEDY lewat vLLM 0.23 (versi runtime juri). Dijalankan inferensi.py sebagai SUBPROSES tersendiri: proses induk sudah menyentuh CUDA →
vLLM di proses yang sama kena "Cannot re-initialize CUDA in forked subprocess" (pelajaran jv K2 28 Agu / 14 Sep 1800k1).
Jalur API = jv v2/jobs/kemas/main_omni.py (v13, papan 0,2225; uji runtime resmi lulus): LLM(..., limit_mm_per_prompt={'audio':1},
skip_mm_profiling=True) (bug cu_seqlens vLLM 0.23); prompt = chat template HF processor + multi_modal_data {'audio': [(y,16000)]}.
Prompt = PERSIS jobs/omni_es/dekode_omni.py (dipakai saat latih & saat mengukur dev 9,11 dan gerbang kolam 1820bt).
Masukan: spec JSON {model, keluar, units:[wav...], maxseq, gpu_util, maxlen, maxnew, chunk}. Keluaran = JSON daftar teks MENTAH per unit
(penjaga loop diterapkan induk, identik harness), ditulis ATOMIK tiap chunk (hasil parsial tetap terpakai bila induk menghentikan subproses di
tenggat; unit tanpa hasil = ''). Tidak mencetak apa pun tentang data (log induk dibisukan di platform)."""
import json, os, sys, time
os.environ.setdefault('MAX_JOBS', '4'); os.environ.setdefault('FLASHINFER_NVCC_THREADS', '1'); os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
# 24 Sep (omnipak 1920pk GAGAL smoke: FlashInfer meng-JIT modul SAMPLING → 'ninja' tak ada). Dekode kita GREEDY (temperature 0) ⇒ sampler
#   FlashInfer tak diperlukan; sampler PyTorch vLLM memberi argmax yang sama. Sekaligus menghindari JIT ±751 dtk di runtime juri (catatan jv 13 Sep).
os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')
spec = json.load(open(sys.argv[1], encoding='utf-8'))
import soundfile as sf
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
SYSMSG = 'You are a speech recognition system.'
INSTR = ('Transcribe this speech exactly as spoken. The speakers mix Spanish and English within the same sentence; '
         'keep every word in the language it was spoken and do not translate. Output only the transcript, nothing else.')
t0 = time.time()
proc = AutoProcessor.from_pretrained(spec['model'])
conv = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSMSG}]},
        {'role': 'user', 'content': [{'type': 'audio', 'audio': 'x.wav'}, {'type': 'text', 'text': INSTR}]}]
PROMPT = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
llm = LLM(model=spec['model'], dtype='bfloat16', max_model_len=int(spec.get('maxlen', 8192)), max_num_seqs=int(spec.get('maxseq', 8)),
          limit_mm_per_prompt={'audio': 1}, gpu_memory_utilization=float(spec.get('gpu_util', 0.85)), seed=0, skip_mm_profiling=True)
print(f'[omni] siap ({time.time()-t0:.0f}s)', flush=True)
sp = SamplingParams(temperature=0.0, max_tokens=int(spec.get('maxnew', 448)))
# 25 Sep (tuas multi-sampel, pola jv v13: greedy + 16 sampel T 0,7 seed 14): spec 'n_sampel' > 0 ⇒ lintasan KEDUA ber-sampel, keluaran daftar-teks per unit
#   ke spec['keluar_sampel']. Greedy di atas TIDAK berubah (n_sampel absen/0 = perilaku v9/v10 persis).
NS = int(spec.get('n_sampel', 0))
sps = SamplingParams(n=NS, temperature=float(spec.get('temp', 0.7)), seed=int(spec.get('seed_sampel', 14)), max_tokens=int(spec.get('maxnew', 448))) if NS else None
units = spec['units']; hasil = [''] * len(units); CH = int(spec.get('chunk', 64)); sampel = [[] for _ in units]
# RESUME/skip-done: keluaran lama dgn panjang sama dibaca ulang; chunk yang semua unitnya sudah berisi dilewati (eviksi spot saat uji dev)
if os.path.exists(spec['keluar']):
    _lama = json.load(open(spec['keluar'], encoding='utf-8'))
    if isinstance(_lama, list) and len(_lama) == len(units): hasil = _lama
if NS and os.path.exists(spec['keluar_sampel']):
    _ls = json.load(open(spec['keluar_sampel'], encoding='utf-8'))
    if isinstance(_ls, list) and len(_ls) == len(units): sampel = _ls
def tulis():
    tmp = spec['keluar'] + '.tmp'
    json.dump(hasil, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False); os.replace(tmp, spec['keluar'])
    if NS:
        tmp = spec['keluar_sampel'] + '.tmp'
        json.dump(sampel, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False); os.replace(tmp, spec['keluar_sampel'])
for i0 in range(0, len(units), CH):
    if all(hasil[i0:i0 + CH]) and (not NS or all(sampel[i0:i0 + CH])): continue
    blok = []
    for p in units[i0:i0 + CH]:
        y, sr = sf.read(p, dtype='float32'); assert sr == 16000, p
        blok.append(y.mean(axis=1) if y.ndim > 1 else y)
    outs = llm.generate([{'prompt': PROMPT, 'multi_modal_data': {'audio': [(y, 16000)]}} for y in blok], sampling_params=sp, use_tqdm=False)
    for k, o in enumerate(outs):
        hasil[i0 + k] = ' '.join(o.outputs[0].text.replace('\n', ' ').replace('\t', ' ').split())
    if NS:
        outs = llm.generate([{'prompt': PROMPT, 'multi_modal_data': {'audio': [(y, 16000)]}} for y in blok], sampling_params=sps, use_tqdm=False)
        for k, o in enumerate(outs):
            sampel[i0 + k] = [' '.join(c.text.replace('\n', ' ').replace('\t', ' ').split()) for c in o.outputs]
    tulis()
    print(f'[omni] DENYUT {100 * min(i0 + CH, len(units)) // max(1, len(units))}% ({time.time()-t0:.0f}s)', flush=True)   # persen saja: log tak boleh memuat jumlah unit/klip uji (commit d8c0ac4)
tulis(); print(f'[omni] selesai ({time.time()-t0:.0f}s)', flush=True)
# 24 Sep (omnipak 1945pk): setelah 'selesai' proses TIDAK keluar — EngineCore vLLM menggantung saat shutdown. Di paket itu berarti induk
#   menunggu sampai tenggat lalu EngineCore YATIM tetap memegang ±68 GB GPU (Whisper/VibeVoice sesudahnya OOM). Maka: hasil sudah ditulis
#   atomik → matikan engine eksplisit, bunuh SEMUA proses turunan, lalu keluar paksa.
try:
    llm.llm_engine.engine_core.shutdown()
except Exception as e:
    print(f'[omni] shutdown engine: {type(e).__name__}', flush=True)
try:
    import psutil
    for c in psutil.Process().children(recursive=True):
        try: c.kill()
        except Exception: continue
except Exception as e:
    print(f'[omni] bunuh anak: {type(e).__name__}', flush=True)
sys.stdout.flush(); os._exit(0)
