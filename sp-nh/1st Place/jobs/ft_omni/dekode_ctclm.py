"""29 Sep RENCANA-V29 amandemen 1: CTC-7B fold per PENUTUR (model 15 Sep, RUNID 20260914T181724) + KenLM n-gram via pyctcdecode.
Tujuan: CTC yang lebih kuat sebagai PEMILIH di ROVER LLM (uji $0 29 Sep: CTC polos w=1,5 → f1 −1,1…−1,35, f2 campur).
Teks LM per fold (TANPA klip fold uji): SLR92 (selaraskan) + WSP/tetelancingo + transkrip dev fold-latih ×dev_rep; semua lewat teks_target(terapkan) = ruang keluaran CTC.
Keluaran: <out>/<K>/hyp_greedy.tsv + hyp_lm_a<alpha>_b<beta>.tsv (format hyp_ep: '<id>.mp3\\t<teks>'), ringkasan.json (WER angka saja; teks hyp TIDAK dicetak).
Pakai: dekode_ctclm.py --hf $LIT_DATA/hf_ctc7b --ds <ds_campur> --dev $LIT_DATA/dev16k --dev-meta $LIT_DATA/dev_metadata.tsv --fold-root $LIT_DATA --lm-bin $LIT_DATA/lm/bin --out <dir> [--smoke 4]"""
import argparse, os, sys, csv, json, time, re, subprocess, collections, multiprocessing as mp
import numpy as np, torch
if not os.environ.get('LIT_DATA'): sys.exit('LIT_DATA is not set (the working folder; see README, Run training)')
LMD = os.path.join(os.environ['LIT_DATA'], 'lm')   # was /data/lm
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import latih_encoder as LE; from latih_encoder import pasang_lora, teks_target, dekode_audio, encoder_forward
from transformers import Wav2Vec2ForCTC
import sentencepiece as spm, soundfile as sf, pyarrow.dataset as pds, jiwer
from konvensi import terapkan; from konvensi_slr import selaraskan; from score_official import normalize_text
from safetensors.torch import load_file
from pyctcdecode import build_ctcdecoder
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
ap = argparse.ArgumentParser()
ap.add_argument('--hf', required=True); ap.add_argument('--ds', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--dev-meta', required=True)
ap.add_argument('--fold-root', required=True, help='berisi foldctc_1/ foldctc_2/ (lora_best, head_best, lora.json)'); ap.add_argument('--lm-bin', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--amith', type=int, default=0, help='1 Okt: 1 = teks Zacatlán & Hidalgo (Amith; ejaan → konvensi lomba spt latih AA, BUANG_EJ) ikut teks LM'); ap.add_argument('--order', type=int, default=4); ap.add_argument('--alphas', default='0.3,0.6,1.0'); ap.add_argument('--betas', default='0.5,1.5'); ap.add_argument('--beam', type=int, default=64)
ap.add_argument('--final-dir', default='', help='v29 paket: model CTC final (SEMUA dev) → LM dari SEMUA teks, dekode 337 in-sample (cek kewarasan), salin ARPA ke out'); ap.add_argument('--dev-rep', type=int, default=3); ap.add_argument('--smoke', type=int, default=0, help='SMOKE: hanya N klip fold 2, satu konfigurasi'); ap.add_argument('--pool', type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = 'cuda'
LE.ELIPSIS = False; LE.KAPITAL = False
sp = spm.SentencePieceProcessor(model_file=os.path.join(a.hf, 'omniASR_tokenizer_written_v2.model')); V = sp.get_piece_size(); assert V == 10288, V
# ---- label pyctcdecode: 0 = blank; bidak kontrol/unk/byte → penanda unik (dibuang sesudah dekode) ----
labels = []
for i in range(V):
    if i == 0: labels.append(''); continue
    labels.append(f'<x{i}>' if (sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i)) else sp.id_to_piece(i))
assert len(set(labels)) == V, 'GAGAL-NYARING: label pyctcdecode tidak unik'
XRE = re.compile(r'<x\d+>')
# ---- fold (identik latih_ctc: per penutur, N=2) ----
rows = list(csv.DictReader(open(a.dev_meta, encoding='utf-8'), delimiter='\t')); byk = {}
for lg in sorted(set(r['language'] for r in rows)):
    cv = sorted(set(r['speaker'] for r in rows if r['language'] == lg), key=lambda c: int(c) if c.isdigit() else c)
    for i, c in enumerate(cv): byk[(lg, c)] = 1 + i % 2
key = lambda r: os.path.splitext(r['audio_filename'])[0]
fold_of = {key(r): byk[(r['language'], r['speaker'])] for r in rows}
# ---- teks korpus (sekali) ----
dset = pds.dataset(os.path.join(a.ds, 'version=0'), format='parquet', partitioning='hive'); korpus = collections.defaultdict(list); semua = collections.Counter()
for bt in dset.to_batches(columns=['text', 'corpus'], batch_size=4096):
    for t, c in zip(bt.column('text').to_pylist(), bt.column('corpus').to_pylist()):
        semua[c] += 1
        if c == 'slr92': tt = selaraskan(teks_target(t, terapkan))
        elif c in ('tetelancingo', 'wsp'): tt = teks_target(t, terapkan)
        elif a.amith and c == 'zaca': tt = teks_target(LE.amith_ke_lomba(t), terapkan)
        elif a.amith and c == 'hidalgo': tt = teks_target(LE.hidalgo_ke_lomba(t), terapkan)
        else: continue
        if tt: korpus[c].append(tt)
log('korpus di parquet:', dict(semua)); log('teks korpus LM:', {c: (len(v), sum(len(x.split()) for x in v)) for c, v in korpus.items()})
assert korpus.get('slr92'), 'GAGAL-NYARING: teks slr92 kosong'
# ---- model ----
model = Wav2Vec2ForCTC.from_pretrained(a.hf, torch_dtype=torch.bfloat16); enc = model.wav2vec2; head = model.lm_head.float()
cfg = json.load(open(os.path.join(a.final_dir or os.path.join(a.fold_root, 'foldctc_1'), 'lora.json'))); pasang_lora(enc, cfg['r'], cfg['alpha'], cfg['sasaran']); enc.to(dev).eval(); head.to(dev).eval()
nab = sorted(k for k in enc.state_dict() if k.endswith('.A') or k.endswith('.B'))
alphas = [float(x) for x in a.alphas.split(',')]; betas = [float(x) for x in a.betas.split(',')]
if a.smoke: alphas, betas = alphas[:1], betas[:1]
ringkas = {}
for K in (('all',) if a.final_dir else (2,) if a.smoke else (1, 2)):
    t0 = time.time(); fd = a.final_dir or os.path.join(a.fold_root, f'foldctc_{K}')
    assert json.load(open(os.path.join(fd, 'lora.json'))) == cfg, f'GAGAL-NYARING: konfigurasi LoRA fold {K} beda'
    st = load_file(os.path.join(fd, 'lora_best.safetensors')); assert sorted(st) == nab, f'GAGAL-NYARING: kunci LoRA fold {K} {len(st)} vs {len(nab)}'
    enc.load_state_dict({k: v.to(dev) for k, v in st.items()}, strict=False)
    head.load_state_dict({k: v.to(dev) for k, v in load_file(os.path.join(fd, 'head_best.safetensors')).items()})
    ev = rows if K == 'all' else [r for r in rows if fold_of[key(r)] == K]; ev = ev[:a.smoke] if a.smoke else ev
    # teks LM fold K (klip fold uji dikecualikan); final = SEMUA dev
    lt = [teks_target(r['transcript'], terapkan) for r in rows if K == 'all' or fold_of[key(r)] != K]
    os.makedirs(LMD, exist_ok=True); ft = f'{LMD}/teks_f{K}.txt'; arpa = f'{LMD}/f{K}_{a.order}g.arpa'
    with open(ft, 'w', encoding='utf-8') as o:
        for v in korpus.values():
            for x in v: o.write(x + '\n')
        for _ in range(a.dev_rep):
            for x in lt:
                if x: o.write(x + '\n')
    if not (os.path.exists(arpa) and os.path.getsize(arpa) > 0):
        with open(ft, 'rb') as fi, open(arpa, 'wb') as fo:
            rc = subprocess.run([os.path.join(a.lm_bin, 'lmplz'), '-o', str(a.order), '--discount_fallback', '-S', '30%', '-T', LMD], stdin=fi, stdout=fo, stderr=subprocess.PIPE)
        assert rc.returncode == 0, 'GAGAL-NYARING: lmplz ' + rc.stderr.decode()[-400:]
    log(f'fold {K}: LM {arpa} {os.path.getsize(arpa) / 1e6:.1f} MB (dev-latih {len(lt)} baris ×{a.dev_rep})')
    # log-prob CTC klip fold uji
    lps, greedy = {}, {}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i, r in enumerate(ev):
            k = key(r); h = encoder_forward(enc, [dekode_audio(dict(src=('wav', os.path.join(a.dev, k + '.wav'))), sf)], dev, grad=False)[0]
            lp = torch.log_softmax(head(h.float()), -1).float().cpu().numpy(); lps[k] = lp
            ids = lp.argmax(-1).tolist(); out = []; prev = None
            for t in ids:
                if t != prev and t != 0: out.append(t)
                prev = t
            greedy[k] = terapkan(sp.decode(out)) if out else ''
    log(f'fold {K}: log-prob {len(lps)} klip {time.time() - t0:.0f} s')
    od = os.path.join(a.out, str(K)); os.makedirs(od, exist_ok=True)
    def tulis(nama, hyp):
        with open(os.path.join(od, nama), 'w', encoding='utf-8') as o:
            for r in ev: o.write(f"{key(r)}.mp3\t{hyp[key(r)]}\n")
    def wer(hyp): return round(100 * jiwer.wer([normalize_text(r['transcript']) or 'x' for r in ev], [normalize_text(hyp[key(r)]) or 'x' for r in ev]), 2)
    tulis('hyp_greedy.tsv', greedy); ringkas[f'f{K}_greedy'] = wer(greedy); log(f'fold {K}: greedy WER {ringkas[f"f{K}_greedy"]}')
    ks = [key(r) for r in ev]; L = [lps[k] for k in ks]
    dec = build_ctcdecoder(labels, kenlm_model_path=arpa, alpha=alphas[0], beta=betas[0])
    for al in alphas:
        for be in betas:
            t1 = time.time(); dec.reset_params(alpha=al, beta=be)
            with mp.get_context('fork').Pool(a.pool or max(2, os.cpu_count() - 2)) as pool: txt = dec.decode_batch(pool, L, beam_width=a.beam)
            hyp = {k: terapkan(re.sub(r'\s+', ' ', XRE.sub('', t)).strip()) for k, t in zip(ks, txt)}
            tag = f'a{al}_b{be}'; tulis(f'hyp_lm_{tag}.tsv', hyp); ringkas[f'f{K}_{tag}'] = wer(hyp)
            log(f'fold {K}: LM {tag} WER {ringkas[f"f{K}_{tag}"]} ({time.time() - t1:.0f} s)')
    json.dump(ringkas, open(os.path.join(a.out, 'ringkasan.json'), 'w'), indent=1)
    if K == 'all':
        import shutil; shutil.copy(arpa, os.path.join(a.out, f'lm_{a.order}g.arpa')); log('ARPA final disalin', os.path.getsize(arpa))
print(f"CTCLM-SELESAI n={a.smoke or len(rows)} {json.dumps(ringkas)}", flush=True)
