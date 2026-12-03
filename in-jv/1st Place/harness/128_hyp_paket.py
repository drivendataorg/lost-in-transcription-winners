#!/usr/bin/env python3
# audit_py: izinkan rakitan
# audit_py: izinkan T
# audit_py: izinkan gabung
"""128_hyp_paket.py — TRANSKRIP PAKET PER KLIP (runtime-setia) UTK KIRIMAN ERA OMNI YANG MEMUAT ANGGOTA WHISPER/omniASR (v14)
(27 Sep 2026, user: "ukur lagi semua submisi menggunakan sonar").
= loop 109_per_bahasa.py (per fold, Qwen dari konfig, rakitan 97 = gabung_unit main_v14.py) + anggota Whisper & omniASR persis seperti
97 mode_lipat. Keluaran format HYP_OUT 109 ({id, lipat, ref, hyp}) → bahan 125_sonar.py & 127_dekomposisi_nonid.py.
Pakai: HYP_OUT=<keluaran.jsonl> [LIMIT=n] 128_hyp_paket.py <konfig.json> <varian di konfig['varian']> <pola_omni dgn {C} | ->
Validasi wajib sebelum dipakai: varian tanpa anggota (P_W 0, OA []) harus IDENTIK per klip dgn HYP_OUT 109 utk inti & konfig yang sama."""
import itertools, json, os, sys
kp, VAR, POLA = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = ['x']; exec(open(os.path.join(os.environ['LIT_DATA'], 'lomba-transkripsi/v2/analisis/97_wasit_lipat.py')).read().split("if __name__")[0])
K = json.load(open(kp, encoding='utf-8')); v = K['varian'][VAR]
PQ = float(os.environ.get('PQ', v.get('P_Q', 0.31)))
ns = rakitan(v['P_W'], [e[:2] for e in v['OA']], PQ)   # 28 Sep: entri OA boleh [nama, porsi, nsampel]
W = per_unit_tahap(K['whisper']['tahap'], K['whisper']['csv']) if v['P_W'] > 0 else {}
OA = {}
for e in v['OA']:
    nm, s, nsamp = e[0], K['oa'][e[0]], (int(e[2]) if len(e) > 2 else 0)   # nsamp > 0: kandidat per unit = [greedy] + sampel[:nsamp] (berkas dump_sampel.py)
    OA[nm] = per_unit_tahap(s['tahap'], s['csv']) if isinstance(s, dict) else {d['id']: ([[g] + d['samp'][u][:nsamp] for u, g in enumerate(d['u'])] if nsamp > 0 else d['u'])
                                                                             for d in (json.loads(l) for l in open(s, encoding='utf-8'))}
HYP = open(os.environ['HYP_OUT'], 'w', encoding='utf-8')
E = N = nklip = tak_cocok = tanpa_anggota = 0
for C, L in K['lipat'].items():
    path = L['omni'] if POLA == '-' else POLA.format(C=C)
    OM = {}
    for l in open(path, encoding='utf-8'):
        d = json.loads(l); OM[d['id']] = [[g] + [s[u] for s in d.get('u_s', [])] for u, g in enumerate(d['u_g'])]
    QS = [{json.loads(l)['id']: json.loads(l)['u'] for l in open(f, encoding='utf-8')} for f in L['qwen']]
    for l in itertools.islice(open(L['held'], encoding='utf-8'), int(os.environ.get('LIMIT', '0')) or None):
        r = json.loads(l); i = r['id']; nu = len(OM[i]); nklip += 1
        uq = [[(QS[m].get(i, [])[u] if u < len(QS[m].get(i, [])) else '') for m in range(len(QS))] for u in range(nu)]
        uw = [(W.get(i, [])[u] if u < len(W.get(i, [])) else '') for u in range(nu)] if v['P_W'] > 0 else [''] * nu
        ua = [[(OA[m_].get(i, [])[u] if u < len(OA[m_].get(i, [])) else '') for m_, *_ in v['OA']] for u in range(nu)]
        anggota = ([W.get(i)] if v['P_W'] > 0 else []) + [OA[m_].get(i) for m_, *_ in v['OA']]
        tanpa_anggota += any(a is None for a in anggota); tak_cocok += any(a is not None and len(a) != nu for a in anggota)
        pkg = T.normalize_text(gabung(ns, OM[i], uq, uw, ua)).split(); ref = T.normalize_text(r['ref']).split()
        E += ns['lev'](pkg, ref); N += len(ref)
        HYP.write(json.dumps({'id': i, 'lipat': C, 'ref': ref, 'hyp': pkg}, ensure_ascii=False) + '\n')
HYP.close()
print(f"HYP_PAKET {VAR} PQ={PQ} P_W={v['P_W']} OA={v['OA']}: klip {nklip} · WER penuh {E / max(N, 1):.5f} · "
      f"klip tanpa keluaran anggota {tanpa_anggota} · klip jumlah unit anggota ≠ Omni {tak_cocok}")
