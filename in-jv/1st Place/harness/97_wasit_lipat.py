#!/usr/bin/env python3
"""97_wasit_lipat.py — WASIT-LIPAT (docs/RENCANA-021.md): rakit PERSIS kode paket (gabung_unit main_v14.py, diambil dari berkas, bukan disalin)
per unit ≤28 dtk, pada klip HELD-OUT lipatan percakapan, dgn inti yang dilatih tahap-2 TANPA percakapan itu. ($0, CPU)

Mode:
  ulang <dir_tahap> <submission.csv>      GERBANG A1: tahap_*.json dari k1 main_v14_diag → rakit → harus = CSV paket (string identik per klip).
  lipat <konfig.json>                      skor wasit per konfigurasi (v13 / v14-7B / v14-3B / …) per lipatan + gabungan.
konfig.json: {"lipat": {"2": {"omni": dump.jsonl, "qwen": [unit_s2l2.jsonl, unit_pod.jsonl], "held": dev_lipat_hanya2.jsonl}, "5": {...}},
              "whisper": {"tahap": k1_0545_tahap_whisper.json, "csv": k1_0545_submission.csv},
              "oa": {"model_omniasr7": dump7b.jsonl (baris {id,u:[…]}), "model_omniasr": {"tahap": …, "csv": …}},
              "varian": {"v13": {"P_W": 0, "OA": []}, "v14_7b": {"P_W": 0.15, "OA": [["model_omniasr7", 0.15]]}, …}}
"""
import collections, csv, json, os, re, sys
from pathlib import Path
REPO = Path(os.environ.get('LIT_DATA') or sys.exit('set LIT_DATA (README, "Run training"); our working tree is read from $LIT_DATA/lomba-transkripsi')) / 'lomba-transkripsi'
sys.path.insert(0, str(REPO / 'v2/jobs/latih'))
import lib_teks as T

SRC = (REPO / 'v2/jobs/kemas/main_v14.py').read_text(encoding='utf-8').split('\n')
i0 = next(i for i, l in enumerate(SRC) if l.startswith('def maxrun('))
i1 = next(i for i, l in enumerate(SRC) if l.startswith('def utama('))
POTONG = '\n'.join(SRC[i0:i1])   # maxrun … gabung_unit (+ k3/k4/kata/lev/sejajar/rover), apa adanya

def rakitan(P_W, OA_LIST, P_Q=0.31):
    ns = {'re': re, 'os': os, 'collections': collections, 'RUN': 6, 'CAP': 4.0, 'P_Q': P_Q, 'P_W': float(P_W), 'OA_LIST': [list(x) for x in OA_LIST]}
    exec(POTONG, ns)
    if os.environ.get('LIT_TANPA_K34') == '1':   # audit titik buta 22 Sep: aturan konvensi dev (K3 filler/angka, K4 elipsis) dimatikan; default = paket persis
        ns['k3'] = ns['k4'] = (lambda t: t)
    if os.environ.get('LIT_TANPA_K4') == '1':   # 27 Sep (unk/konvensi): K4 saja dimatikan (elipsis ekor & filler e... dipertahankan), K3 tetap; default = paket persis
        ns['k4'] = (lambda t: t)
    return ns

def wer(hyp, ref):
    E = N = 0; lev = rakitan(0, [])['lev']
    for k, r in ref.items():
        rr = T.normalize_text(r).split(); E += lev(T.normalize_text(hyp.get(k, '')).split(), rr); N += len(rr)
    return E / max(N, 1), N

def nama_k1(csvp):   # urutan klip k1 (indeks ci) → nama asli dev; SKALA: 's00012_<asli>' salinan bergilir → hanya kemunculan PERTAMA
    names = [r['audio_filename'] for r in csv.DictReader(open(csvp, encoding='utf-8'))]
    asli = [re.sub(r'^s\d{5}_', '', n) for n in names]; pertama = {}
    for ci, a in enumerate(asli): pertama.setdefault(a, ci)
    return names, asli, pertama

def per_unit_tahap(tahap, csvp):   # tahap json 'ci:ui' → {id_asli: [teks unit0, unit1, …]}
    D = json.load(open(tahap, encoding='utf-8')); _, asli, pertama = nama_k1(csvp); out = {}
    for a, ci in pertama.items():
        us = sorted((int(k.split(':')[1]), v) for k, v in D.items() if int(k.split(':')[0]) == ci)
        out[os.path.splitext(a)[0]] = [v for _, v in us]
    return out

def gabung(ns, units_omni, units_q, units_w, units_a):
    """units_*: list per unit. omni: [ [g, s1..sN] ], q: [[q0,q1]], w: [str|''], a: [[oa_m1, …]] — sama dgn tugas di main_v14.utama."""
    teks = []
    for u in range(len(units_omni)):
        o = units_omni[u]; bq = [t for t in units_q[u] if t]; bw = [units_w[u]] if units_w[u] else []; ba = [(x or '') for x in units_a[u]]
        toks, _, _ = ns['gabung_unit']((o, bq, bw, ba)); teks.append(' '.join(toks))
    return re.sub(r'\s+', ' ', ' '.join(t for t in teks if t)).strip()

def mode_ulang(d, subcsv):
    d = Path(d); names, asli, pertama = nama_k1(subcsv)
    sub = {r['audio_filename']: r['transcript'] for r in csv.DictReader(open(subcsv, encoding='utf-8'))}
    A = json.load(open(d / 'tahap_omni.json', encoding='utf-8'))
    Q = [json.load(open(f, encoding='utf-8')) for f in sorted(d.glob('tahap_qwen[0-9]*.json'))]
    Wd = json.load(open(d / 'tahap_whisper.json', encoding='utf-8')) if (d / 'tahap_whisper.json').exists() else {}
    Dd = [json.load(open(f, encoding='utf-8')) for f in sorted(d.glob('tahap_omniasr*.json'))]
    konf = json.load(open(sys.argv[4], encoding='utf-8')) if len(sys.argv) > 4 else {'P_W': 0.15, 'OA': [['model_omniasr', 0.15]]}
    ns = rakitan(konf['P_W'], konf['OA'])
    beda = sama = 0
    for a_, ci in pertama.items():
        ks = sorted((k for k in A if int(k.split(':')[0]) == ci), key=lambda k: int(k.split(':')[1]))
        uo = [([A[k]['g']] + A[k]['s']) if A.get(k) else [] for k in ks]
        uq = [[q.get(k) for q in Q if q.get(k)] for k in ks]
        uw = [Wd.get(k, '') for k in ks]; ua = [[dd.get(k) or '' for dd in Dd] for k in ks]
        h = gabung(ns, uo, uq, uw, ua)
        if h == sub[names[ci]]: sama += 1
        else:
            beda += 1
            if beda <= 3: print('BEDA', names[ci], '\n  rakit:', h[:160], '\n  paket:', sub[names[ci]][:160])
    print(f'GERBANG A1 reproduksi CSV paket: sama {sama} · beda {beda} dari {len(pertama)} klip → {"LULUS" if beda == 0 else "GAGAL"}')
    sys.exit(0 if beda == 0 else 1)

def mode_lipat(kp):
    K = json.load(open(kp, encoding='utf-8'))
    W = per_unit_tahap(K['whisper']['tahap'], K['whisper']['csv'])
    OA = {}
    for nm, s in K['oa'].items():
        OA[nm] = per_unit_tahap(s['tahap'], s['csv']) if isinstance(s, dict) else {json.loads(l)['id']: json.loads(l)['u'] for l in open(s, encoding='utf-8')}
    hasil = collections.defaultdict(dict); total = collections.defaultdict(lambda: [0.0, 0])
    for C, L in K['lipat'].items():
        held = [json.loads(l) for l in open(L['held'], encoding='utf-8')]; ref = {r['id']: r['ref'] for r in held}
        def muat_omni(p):
            OM = {}
            for l in open(p, encoding='utf-8'):
                d = json.loads(l); OM[d['id']] = [[g] + [s[u] for s in d.get('u_s', [])] for u, g in enumerate(d['u_g'])]
            return OM
        OM0 = muat_omni(L['omni'])
        QS = [{json.loads(l)['id']: json.loads(l)['u'] for l in open(f, encoding='utf-8')} for f in L['qwen']]
        for vn, v in K['varian'].items():
            OM = muat_omni(v['omni'][C]) if 'omni' in v else OM0   # varian resep inti: dump Omni lain per lipatan
            ns = rakitan(v['P_W'], v['OA'], v.get('P_Q', 0.31)); hyp = {}; tidak_cocok = 0
            for r in held:
                i = r['id']; nu = len(OM[i])
                srcs = [QS[m].get(i, []) for m in range(len(QS))] + [W.get(i, [])] + [OA[m_].get(i, []) for m_, _ in v['OA']]
                if any(len(s) != nu for s in srcs): tidak_cocok += 1
                uq = [[QS[m].get(i, [''] * nu)[u] if u < len(QS[m].get(i, [])) else '' for m in range(len(QS))] for u in range(nu)]
                uw = [(W.get(i, [])[u] if u < len(W.get(i, [])) else '') for u in range(nu)] if v['P_W'] > 0 else [''] * nu
                ua = [[(OA[m_].get(i, [])[u] if u < len(OA[m_].get(i, [])) else '') for m_, _ in v['OA']] for u in range(nu)]
                hyp[i] = gabung(ns, OM[i], uq, uw, ua)
            w, n = wer(hyp, ref); hasil[vn][C] = (round(w, 5), n, tidak_cocok); total[vn][0] += w * n; total[vn][1] += n
    base = min(total)   # dicetak relatif thd varian pertama di konfig
    v0 = next(iter(K['varian']))
    print(f'{"varian":14s} ' + ' '.join(f'lipat{C:>2s} (n kata, unit≠)' for C in K['lipat']) + '   GABUNGAN   Δ vs ' + v0)
    for vn in K['varian']:
        g = total[vn][0] / total[vn][1]; g0 = total[v0][0] / total[v0][1]
        print(f'{vn:14s} ' + ' '.join(f'{hasil[vn][C][0]:.5f} ({hasil[vn][C][1]}, {hasil[vn][C][2]})' for C in K['lipat']) + f'   {g:.5f}   {100*(g-g0):+.2f} poin')

def mode_kisi(kp):
    """Seleksi SILANG antar-lipatan: tiap titik kisi dinilai per lipatan; pilihan terbaik di lipatan X dilaporkan skornya di lipatan Y.
    Kisi (konfig 'kisi'): P_Q, N (jumlah sampel Omni dipakai, dari depan), MARGIN, T_INS, dasar varian (P_W/OA)."""
    import itertools
    K = json.load(open(kp, encoding='utf-8')); G = K['kisi']; base = K['varian'][G.get('dasar', next(iter(K['varian'])))]
    W = per_unit_tahap(K['whisper']['tahap'], K['whisper']['csv'])
    OA = {nm: (per_unit_tahap(s['tahap'], s['csv']) if isinstance(s, dict) else {json.loads(l)['id']: json.loads(l)['u'] for l in open(s, encoding='utf-8')}) for nm, s in K['oa'].items()}
    data = {}
    for C, L in K['lipat'].items():
        held = [json.loads(l) for l in open(L['held'], encoding='utf-8')]
        OM = {}
        for l in open(L['omni'], encoding='utf-8'):
            d = json.loads(l); OM[d['id']] = [[g] + [s[u] for s in d.get('u_s', [])] for u, g in enumerate(d['u_g'])]
        QS = [{json.loads(l)['id']: json.loads(l)['u'] for l in open(f, encoding='utf-8')} for f in L['qwen']]
        data[C] = (held, OM, QS)
    skor = {}
    for pq, n, mg, ti in itertools.product(G['P_Q'], G['N'], G['MARGIN'], G['T_INS']):
        for C, (held, OM, QS) in data.items():
            ns = rakitan(base['P_W'], base['OA'], pq); ns['MARGIN'] = mg; ns['T_INS'] = ti; hyp = {}
            for r in held:
                i = r['id']; nu = len(OM[i]); uo = [c[:1 + n] for c in OM[i]]
                uq = [[(QS[m].get(i, [])[u] if u < len(QS[m].get(i, [])) else '') for m in range(len(QS))] for u in range(nu)]
                uw = [(W.get(i, [])[u] if u < len(W.get(i, [])) else '') for u in range(nu)] if base['P_W'] > 0 else [''] * nu
                ua = [[(OA[m_].get(i, [])[u] if u < len(OA[m_].get(i, [])) else '') for m_, _ in base['OA']] for u in range(nu)]
                hyp[i] = gabung(ns, uo, uq, uw, ua)
            skor[(pq, n, mg, ti, C)] = wer(hyp, {r['id']: r['ref'] for r in held})
    Cs = list(data); titik = sorted({k[:4] for k in skor})
    for X in Cs:
        for Y in Cs:
            if X == Y: continue
            best = min(titik, key=lambda t: skor[t + (X,)][0])
            print(f'pilih di lipat{X}: {best} (lipat{X} {skor[best + (X,)][0]:.5f}) → lipat{Y} {skor[best + (Y,)][0]:.5f} · acuan kisi pertama lipat{Y} {skor[titik[0] + (Y,)][0]:.5f}')
    gab = lambda t: sum(skor[t + (C,)][0] * skor[t + (C,)][1] for C in Cs) / sum(skor[t + (C,)][1] for C in Cs)
    for t in sorted(titik, key=gab)[:8]: print(f'  gabungan {t}: {gab(t):.5f}')

if __name__ == '__main__':
    {'ulang': lambda: mode_ulang(sys.argv[2], sys.argv[3]), 'lipat': lambda: mode_lipat(sys.argv[2]), 'kisi': lambda: mode_kisi(sys.argv[2])}[sys.argv[1]]()
