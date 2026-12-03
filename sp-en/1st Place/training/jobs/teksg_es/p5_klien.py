#!/usr/bin/env python3
"""Klien pabrik teks v2: kirim prompt ke llama-server (OpenAI-compatible /v1/chat/completions) secara PARALEL.
Ganti llama-cli satu-per-satu (run-4: 19 dtk/prompt) → slot paralel server (continuous batching).
Resume: keluaran/<pid>.txt yang sudah ada dilewati (skip-done). DENYUT tiap 10 prompt + laju prompt/mnt.
Keluaran per prompt = isi jawaban akhir (tanpa reasoning) → format sama dgn llama-cli run-4 (baris bernomor).
Pakai: p5_klien.py --prompts prompts.jsonl --keluar DIR [--url http://127.0.0.1:8080] [--paralel 8] [--max-tokens 3000] [--limit N]"""
import argparse, json, os, re, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

ap = argparse.ArgumentParser()
ap.add_argument('--prompts', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--url', default='http://127.0.0.1:8080'); ap.add_argument('--paralel', type=int, default=8)
ap.add_argument('--max-tokens', type=int, default=-1, help='-1 = TAK TERBATAS (user 5 Sep: biarkan reasoning penuh); Gemma berhenti sendiri di EOS'); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--temp', type=float, default=0.9); ap.add_argument('--top-p', type=float, default=0.95)
ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1, help='pecah daftar prompt ke N GPU (stride)')
a = ap.parse_args()
os.makedirs(a.keluar, exist_ok=True)
rows = [json.loads(l) for l in open(a.prompts, encoding='utf-8') if l.strip()]
rows = [r for i, r in enumerate(rows) if i % a.nshard == a.shard]
if a.limit: rows = rows[: a.limit]
sisa = [r for r in rows if not (os.path.isfile(f"{a.keluar}/{r['id']}.txt") and os.path.getsize(f"{a.keluar}/{r['id']}.txt") > 0)]
print(f'prompt total {len(rows)}, sudah ada {len(rows)-len(sisa)} (resume), dikerjakan {len(sisa)}, paralel {a.paralel}', flush=True)

def kirim(body):
    req = urllib.request.Request(a.url + '/v1/chat/completions', data=json.dumps(body).encode(), method='POST',
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1200) as resp:
        return json.loads(resp.read().decode())

def satu(r):
    """Kebijakan ulang (insiden RUNID 104855): (1) server 500 'output does not match peg-gemma4 format' → ulangi dgn
    reasoning_format=none (teks mentah; penyaring mengambil baris bernomor seperti run-4 llama-cli); (2) content kosong
    dgn finish=length (berpikir menghabiskan anggaran) → ulangi sekali dgn max_tokens ×1,5; (3) galat jaringan → 3× jeda."""
    body = {'messages': [{'role': 'user', 'content': r['prompt']}], 'temperature': a.temp, 'top_p': a.top_p,
            'max_tokens': a.max_tokens, 'seed': int(r.get('seed', 0)), 'stream': False}
    galat = ''; sudah_naik = False; sudah_mentah = False
    for percobaan in range(5):
        try:
            j = kirim(body)
            pesan = j['choices'][0]['message']; fin = j['choices'][0].get('finish_reason')
            isi = (pesan.get('content') or '').strip()
            if isi and sudah_mentah:   # mode mentah (hanya cadangan saat server 500): content memuat isi berpikir → ambil dari baris "1." TERAKHIR (jawaban akhir)
                # 24 Sep (es-en, adu multi-model): format giliran A:/B: tak bernomor → potong di penanda akhir-berpikir
                #   (</think> Qwen/ALIA, kanal final harmony gpt-oss) bila ada; selain itu pola bernomor jv apa adanya.
                cut = max(isi.rfind('</think>') + len('</think>') if '</think>' in isi else -1,
                          isi.rfind('final<|message|>') + len('final<|message|>') if 'final<|message|>' in isi else -1)
                if cut > 0: isi = isi[cut:].strip()
                else:
                    m = list(re.finditer(r'(?m)^\s*1[.)]\s', isi))
                    # 24 Sep: tanpa penanda & tanpa baris bernomor → blok giliran A:/B: TERAKHIR yang masih memuat ≥6 giliran
                    #   sampai akhir teks (jawaban akhir berada di ujung; draf di dalam berpikir lebih awal dan terpotong)
                    ga = [x.start() for x in re.finditer(r'(?m)^[\s*\-]*A[\s*]*:', isi)]
                    blok = [p0 for p0 in ga if len(re.findall(r'(?m)^[\s*\-]*[AB][\s*]*:', isi[p0:])) >= 6]
                    if blok: isi = isi[blok[-1]:]
                    elif m: isi = isi[m[-1].start():]
                    else: return r['id'], '', 'mentah-tanpa-jawaban-bernomor'
                with open(f'{a.keluar}/CATAT_MENTAH', 'a') as cm: cm.write(r['id'] + '\n')   # dihitung: bila banyak → periksa, jangan diam
            if isi: return r['id'], isi, ''
            galat = f"kosong finish={fin} reasoning={len(pesan.get('reasoning_content') or '')} max_tokens={body['max_tokens']}"
            if fin == 'length' and not sudah_naik and body['max_tokens'] > 0: body['max_tokens'] = int(body['max_tokens'] * 1.5); sudah_naik = True; continue
            if not sudah_mentah: body['reasoning_format'] = 'none'; sudah_mentah = True; continue
            return r['id'], '', galat
        except urllib.error.HTTPError as e:
            galat = f'HTTP{e.code} {e.read().decode(errors="replace")[:100]}'
            if e.code == 500 and not sudah_mentah: body['reasoning_format'] = 'none'; sudah_mentah = True; continue
            time.sleep(3 * (percobaan + 1))
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            galat = f'{type(e).__name__} {str(e)[:120]}'; time.sleep(3 * (percobaan + 1))
    return r['id'], '', galat

t0 = time.time(); n_ok = n_kosong = n_galat = 0
gagal_log = open(f'{a.keluar}/CATAT_GAGAL', 'a')
with ThreadPoolExecutor(max_workers=a.paralel) as ex:
    fut = [ex.submit(satu, r) for r in sisa]
    for i, f in enumerate(as_completed(fut), 1):
        pid, isi, galat = f.result()
        if isi:
            with open(f'{a.keluar}/{pid}.txt', 'w', encoding='utf-8') as o: o.write(isi + '\n')
            n_ok += 1
        else:
            gagal_log.write(f'{pid} {galat}\n'); gagal_log.flush(); n_kosong += ('kosong' in galat); n_galat += ('kosong' not in galat)
        if i % 10 == 0 or i == len(sisa):
            laju = i / max((time.time() - t0) / 60, 1e-6)
            print(f'DENYUT teks {i}/{len(sisa)} ok={n_ok} kosong={n_kosong} galat={n_galat} laju={laju:.1f} prompt/mnt {time.strftime("%H:%M:%S")}', flush=True)
gagal_log.close()
n_mentah = sum(1 for _ in open(f'{a.keluar}/CATAT_MENTAH')) if os.path.exists(f'{a.keluar}/CATAT_MENTAH') else 0
print(f'KLIEN-SELESAI ok={n_ok} kosong={n_kosong} galat={n_galat} mentah={n_mentah} menit={((time.time()-t0)/60):.1f}', flush=True)
sys.exit(0 if (n_ok > 0 or not sisa) else 2)   # resume penuh (tak ada sisa) = sukses, bukan gagal
