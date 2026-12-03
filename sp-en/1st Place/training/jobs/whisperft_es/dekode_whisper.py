"""Dekode folder wav 16k dgn faster-whisper (CTranslate2) → TSV (nama\tteks). RESUME per baris (skip-done), DENYUT tiap 16 klip.
DOKCEK: faster-whisper 1.2.1 + ctranslate2 4.8.2 = versi yang DIPIN di runtime resmi (PR #5 Sproochtek, masuk main 9 Sep).
API: WhisperModel(path_or_repo, device='cuda', compute_type=...); .transcribe(audio, language=None|'es'|'en', beam_size, condition_on_previous_text=False,
vad_filter=False) → (segments_generator, info). Teks = gabungan segment.text. Tanpa fallback senyap: gagal = exception."""
import argparse, os, time
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--wav', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lang', default='auto'); ap.add_argument('--beam', type=int, default=5); ap.add_argument('--compute', default='float16'); ap.add_argument('--limit', type=int, default=0)
# 24 Sep: --prompt_file = initial_prompt TULISAN TANGAN (bukan teks dev/tes; titipan jv-id §8.3). Kosong = perilaku lama persis.
ap.add_argument('--prompt_file', default='')
a = ap.parse_args(); lang = None if a.lang == 'auto' else a.lang
PROMPT = open(a.prompt_file, encoding='utf-8').read().strip() if a.prompt_file else None
def log(*x): print(f'[{time.strftime("%H:%M:%S")}]', *x, flush=True)
files = sorted(f for f in os.listdir(a.wav) if f.endswith('.wav'))
if a.limit: files = files[:a.limit]
have = {l.split('\t')[0] for l in open(a.out, encoding='utf-8')} if os.path.exists(a.out) else set()
todo = [f for f in files if f not in have]
log(f'model={a.model} lang={lang} beam={a.beam} compute={a.compute} prompt={len(PROMPT or "")} huruf klip={len(files)} sudah={len(have)} sisa={len(todo)}')
if not todo: log('SELESAI (tak ada sisa)'); raise SystemExit(0)
from faster_whisper import WhisperModel
t0 = time.time(); m = WhisperModel(a.model, device='cuda', compute_type=a.compute); log(f'model dimuat ({time.time()-t0:.0f}s)')
with open(a.out, 'a', encoding='utf-8') as o:
    for i, f in enumerate(todo, 1):
        seg, info = m.transcribe(os.path.join(a.wav, f), language=lang, beam_size=a.beam, condition_on_previous_text=False, vad_filter=False, initial_prompt=PROMPT)
        teks = ' '.join(s.text.strip() for s in seg).replace('\t', ' ').replace('\n', ' ').strip()
        o.write(f'{f}\t{teks}\n')
        if i % 16 == 0: o.flush(); log(f'DENYUT {os.path.basename(a.out)} {i}/{len(todo)}')
n = sum(1 for _ in open(a.out, encoding='utf-8')); assert n == len(files), f'baris {n} != klip {len(files)}'; log(f'SELESAI n={n} → {a.out}')
