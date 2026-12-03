#!/usr/bin/env python3
"""GANTI WHISPER ZS → WHISPER-FT (27 Sep) — kolam v11 (0,45/0,22/0,08/0,25), anggota Whisper [lv3_es, lv3_auto] ZS diganti [ft_es, ft_auto]
(whisperft_es: large-v3 + LoRA Bangor non-VAL + DS-3; dev TAK PERNAH dilihat ⇒ skala BERSIH). dev155 + lengan audio panjang k4/k8/k18. HANYA statistik.
Pilihan checkpoint TANPA mencemari: SILANG LIPATAN — utk klip lipatan A dipakai checkpoint terbaik di lipatan B, dan sebaliknya (kolam dev).
GERBANG PRA-DAFTAR (ditulis 27 Sep, SEBELUM Whisper-FT dilatih): GANTI (kandidat v12 = v11 dgn aset whisper_lv3 = FT; kode, zip & waktu tak berubah) bila
  Δ dev (silang) ≤ −0,15 DAN Δ lipatan A < 0 DAN Δ lipatan B < 0 DAN Δ k4, k8, k18 masing-masing ≤ +0,05 (checkpoint = pilihan silang terbanyak;
  seri → langkah terakhir). INFO: Whisper-FT sendiri (es/auto) · CI95 · kisi bobot Whisper 0,22/0,30 (hanya info, bukan pilihan).
TAMBAHAN PRA-DAFTAR (27 Sep ±10:00 WIB, SEBELUM dekode 'en' ada): FT membuat es = auto IDENTIK ⇒ 2 anggota Whisper = 1 suara. Bila berkas
  dev_ft<c>_en.tsv (+ lengan) ada: PASANGAN [es, en] dipakai (kode paket: lintasan kedua lang None → 'en') hanya bila Δ([es,en] − [es,auto]) dev ≤ −0,05
  DAN k4, k8, k18 masing-masing ≤ 0. Selain itu tetap [es, auto] (kode v11 tak berubah).
TAMBAHAN PRA-DAFTAR 2 (27 Sep, SEBELUM dinilai): env ALT="<dir>:<tag>" = Whisper-FT KEDUA (model lain, lang es) menggantikan anggota 'auto' (yang identik
  dgn es di FT). Pakai dua-model hanya bila Δ([es_utama, es_kedua] − [es, auto]) dev ≤ −0,05 DAN k4, k8, k18 masing-masing ≤ 0 (butuh aset +1,5 GB & kode).
PRA-DAFTAR 3 (27 Sep, SEBELUM tahap-2 dilatih): env BASIS=<c> ⇒ PEMBANDING = Whisper-FT langkah <c> (v12) menggantikan Whisper ZS (dev & lengan);
  kandidat CEK (mis. d2 = tahap-2 dev per lipatan). GANTI bila Δ dev ≤ −0,10 DAN A < 0 DAN B < 0 DAN k4, k8, k18 masing-masing ≤ +0,05.
PRA-DAFTAR 4 (27 Sep, SEBELUM dinilai): env BOBOT_CV=1 ⇒ bobot keluarga Whisper w ∈ {0,22 0,26 0,30 0,34 0,38} (selisih diambil proporsional dari
  Qwen & Omni; VV tetap 0,08) utk checkpoint terpilih, SILANG LIPATAN (w dipilih di lipatan lawan). Ubah bobot paket (kode) hanya bila Δ dev silang ≤ −0,05
  DAN A ≤ 0 DAN B ≤ 0 DAN lengan k4, k8, k18 (w median pilihan) masing-masing ≤ 0.
PRA-DAFTAR 5 (27 Sep, SEBELUM Omni TTA didekode): env OMNI_TTA="<dir>:<t>[,<t>]" (+ BASIS=450 = v12) ⇒ keluarga Omni [asli, tempo t…] berbobot tetap 0,25
  (menggantikan waktu lintasan Whisper 'auto' yang identik). PAKAI bila Δ dev (vs v12) ≤ −0,10 DAN A < 0 DAN B < 0 DAN k4, k8, k18 masing-masing ≤ 0.
PRA-DAFTAR 12 (28 Sep ±23:20 WIB, SEBELUM hyp ada; user: "cari tuasnya, bukan menolak tuas terbukti, bukan menerima serampangan") — KELUARGA KE-5 DI ATAS v13:
  env KELUARGA5=<dir>:<tag> (+ PARAKEET=<dir>:500 + PARAKEET_MAKS_DUR=60 = v13 = dasar baru) ⇒ 1 anggota (jsonl {id,text}: dev_<tag>.jsonl, k4/k8/k18_<tag>.jsonl;
  peringkas loop n=6 = penjaga Omni, lalu penjaga FRASA n-gram 2..8 berulang ≥4× → 1, ditambah 28 Sep ±23:40 SEBELUM hyp dinilai) berbobot wx, SEMUA keluarga v13 (termasuk Parakeet) ×(1−wx); keluarga baru di SEMUA klip (tanpa rute durasi).
  wx ∈ {0,06 0,10 0,14} dipilih SILANG LIPATAN (klip lipatan A memakai wx terbaik di B, dan sebaliknya; dev & lengan per lipatan klip). Identitas wx=0 ≡ v13 DITEGAKKAN.
  PAKAI bila Δ dev (vs v13) ≤ −0,08 (= 2× derau benih 0,04) DAN A < 0 DAN B < 0 DAN k4, k8, k18 masing-masing ≤ +0,02. Cetak juga Δ vs v12 (masukan proyeksi_v2).
PRA-DAFTAR 13 (29 Sep ±12:05 WIB, SEBELUM hyp ada; opsi A user "perkuat anggota berbobot besar") — GANTI Whisper-FT di atas v13:
  env WHFT2=<dir>:<c1,c2> (+ PARAKEET=<dir>:500 + PARAKEET_MAKS_DUR=60 = v13) ⇒ anggota keluarga Whisper [es, auto] v13 diganti Whisper-FT r2 langkah c*
  (dev_ft<c>_{es,auto}.tsv, k*_ft<c>_{es,auto}.tsv; bobot keluarga TETAP 0,22 ×0,88 di klip ≤60 dtk). c* = Whisper-FT r2 SENDIRI (es) terendah di dev (seri → terakhir).
  Identitas (Whisper lama ⇒ = v13) DITEGAKKAN. PAKAI bila Δ dev vs v13 ≤ −0,08 · A<0 · B<0 · k4/k8/k18 masing-masing ≤ +0,02 (gerbang v2). Cetak Δ vs v12 (proyeksi_v2).
AUDIT 29 Sep (docs/AUDIT-VONIS-TUAS-ES-20260929.md; gerbang ditulis SEBELUM hasil; dasar v13 = PARAKEET + PARAKEET_MAKS_DUR=60; derau benih 0,04):
  U1 env FTSEG5=<T> (mis. 45): di lengan, klip T < dur ≤ 60 memakai Qwen-ft POTONG 12 dtk (g/nb_ftseg) + Omni unit 28 (= paket LIT_FTSEG=T); Parakeet tetap ≤60;
     identitas T=60 ≡ v13 DITEGAKKAN. PAKAI bila k4 Δ ≤ −0,08 · A<0 · B<0 · k8/k18 identik (≤ +0,02). Dev (1 klip >45 dtk) TIDAK diukur (hyp potong dev tak ada) — dicatat.
  U2 env OTTA13=<dir>:<t1,t2>: keluarga Omni v13 = [asli, tempo t…] (bobot keluarga TETAP) — PAKAI bila dev ≤ −0,08 · A<0 · B<0 · k4/k8/k18 masing-masing ≤ +0,02.
  U4 (29 Sep ±18:45 WIB, SEBELUM hasil): env QTEMPO=<dir>:<t1,t2,t3> (+ OTTA13=… OTTA13_MAKS=60 ⇒ DASAR = v14t) ⇒ anggota Qwen r3ft-LIPAT greedy ber-tempo (hyp_<F>_<t>.tsv;
     = r2ft_tempo paket, TEMPO 0,90/0,95/1,05) disisipkan di keluarga Qwen (bobot keluarga TETAP 0,45; urutan paket: ft greedy+beam, tempo, r3 beam) HANYA klip ≤60 dtk.
     PAKAI bila dev (vs v14t) ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05. k8/k18 identik menurut konstruksi; k4 klip ≤60 dtk TAK terukur (hyp tempo lengan tak ada) — dicatat.
  U5 (29 Sep ±21:20 WIB, SEBELUM hyp ada; TTA keluarga tunggal): env TTA5=<dir> (+ OTTA13 + OTTA13_MAKS=60 ⇒ DASAR v14t) ⇒ klip ≤60 dtk:
     U5a Whisper [es, auto] + tempo 0,95/1,05 × [es, auto] (dev/k4 _wt<t>_<lg>.tsv) · U5b Parakeet [ft] + tempo 0,95/1,05 (_pkt<t>.jsonl) · U5ab keduanya.
     Tiap varian: PAKAI bila dev vs v14t ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4 ≤ +0,02 (k8/k18 identik menurut konstruksi). U5ab hanya dipakai bila
     U5a DAN U5b masing-masing lolos DAN U5ab lolos; bila hanya satu lolos ⇒ varian itu.
  U6 (29 Sep ±21:25 WIB, SEBELUM hasil): env FTSEG6=45 (+ OTTA13 + OTTA13_MAKS=60 = dasar v14t) ⇒ lengan: klip 45<dur≤60 memakai Qwen-ft potong 12 dtk + Omni unit 28
     (tempo Omni tetap klip utuh = inferensi_v14t). PAKAI bila k4 Δ ≤ −0,08 · A<0 · B<0 · k8/k18 identik. Dev (1 klip >45 dtk) tak terukur.
  U12 (30 Sep ±03:50 WIB, SEBELUM hyp): mode U7 dgn OTTA7=<dir>:1.00 dari omnitta_es PROMPT2=1 = Omni dgn INSTRUKSI KEDUA (tahap_omni instr_varian p2) sbg anggota
     Omni tambahan klip ≤60 dtk. Gerbang = U7.
  U7 (29 Sep ±21:25 WIB, SEBELUM hyp): env OTTA7=<dir>:<t…> (+ dasar v14t) ⇒ anggota tempo Omni TAMBAHAN (mis. 0,90/1,10) klip ≤60 dtk (Omni 5 suara).
     PAKAI bila dev vs v14t ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4 ≤ +0,02.
  U8 (30 Sep ±00:05 WIB, SEBELUM hasil): env BOBOT8=1 (+ dasar v14t) ⇒ kisi bobot keluarga Omni {0,25 0,30 0,35 0,40} × Whisper {0,18 0,22 0,26}, VibeVoice 0,08,
     Qwen = sisa (Parakeet 0,12 & ×0,88 di ≤60 dtk tetap). SILANG LIPATAN (lipatan A memakai kombinasi terbaik di B, dan sebaliknya; lengan per lipatan klip).
     Identitas (0,45/0,22/0,08/0,25) ≡ v14t DITEGAKKAN. PAKAI bila dev ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4/k8/k18 masing-masing ≤ +0,02.
  U11 (30 Sep ±00:20 WIB, SEBELUM hasil): env ROVER11=1 (+ dasar v14t) ⇒ kisi ROVER t_ins {0,40 0,45 0,50 0,55 0,60} × margin {0 0,05 0,10} (kode lit_es.rover;
     dasar 0,50/0) SILANG LIPATAN (lengan per lipatan klip). Uraian galat v11: sisipan 1,82 + hapusan 1,54 poin (t_ins/margin belum pernah disetel di kolam 5 keluarga).
     Identitas (0,50/0) ≡ v14t DITEGAKKAN. PAKAI bila dev ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4/k8/k18 masing-masing ≤ +0,02.
  U13 (30 Sep ±07:30 WIB, SEBELUM hasil): env GOMNI=<dir> (+ dasar v14t) ⇒ keluarga Omni v14t DIGANTI seluruhnya dgn hyp dari <dir> (omnitta_es TEMPOS=1.00,0.95,1.05:
     dev_omni_t1.00 = asli, t0.95/t1.05 = tempo ≤60 dtk; lengan omni_<ln>_t1.00 unit paket + tempo ≤60). Kontrol = <dir> dari Omni A lewat jalur yang sama.
     PAKAI bila dev ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4/k8/k18 masing-masing ≤ +0,02 (dan arah dev <0 di kedua benih — dinilai lintas run).
  U2b (29 Sep ±16:20 WIB, POST-HOC dari U2 — dicatat; ditulis SEBELUM hasil): env OTTA13_MAKS=60 ⇒ anggota tempo Omni HANYA klip ≤60 dtk (pola Parakeet v13);
     klip >60 dtk = v13 persis. PAKAI bila dev ≤ −0,08 · A<0 · B<0 · CI95 atas dev < +0,05 · k4 ≤ +0,02 · k8/k18 identik v13.
PRA-DAFTAR 11 (28 Sep ±18:30 WIB, SEBELUM dekode; temuan jv: pemotong ≤28 dtk utk semua anggota): env WH_POTONG=<dir>:<tag> (+ BASIS=450) ⇒ di lengan,
  Whisper-FT (es & auto) utk klip >60 dtk didekode per potongan 28 dtk (k*_<tag>p_{es,auto}.tsv); klip ≤60 dtk & dev TAK berubah (identik menurut konstruksi).
  PAKAI bila k4, k8, k18 masing-masing ≤ 0 DAN rerata ketiganya ≤ −0,05.
PRA-DAFTAR 10 (28 Sep ±18:15 WIB, SEBELUM dekode; analog jv v22 −0,58): env QWEN_LANG=<dir> (+ BASIS=450 = v12) ⇒ 2 anggota Qwen r3ft-LIPAT paksa bahasa
  (dev_qes/dev_qen + k*_qes/k*_qen .tsv; jalur paket: lengan >60 dtk FTSEG 12 dtk) DITAMBAH ke keluarga Qwen (bobot keluarga 0,45 tetap, kini 19 anggota).
  PAKAI bila Δ dev ≤ −0,10 · A<0 · B<0 · k4/k8/k18 masing-masing ≤ 0 · rerata lengan ≤ −0,10. INFO: sbg keluarga sendiri 0,10 (lainnya ×0,90); es saja; en saja.
PRA-DAFTAR 9 (28 Sep ±15:55 WIB, SEBELUM dijalankan; usul post-hoc dari pola 6/6b/8 — Parakeet membantu klip pendek, merusak klip ±4 mnt): env PARAKEET_MAKS_DUR=60
  ⇒ keluarga Parakeet hanya utk klip ≤60 dtk (ambang = FTSEG paket, bukan setelan baru); klip >60 dtk = keluaran v12 PERSIS. Kandidat: r1 langkah 500 jalur runtime
  potongan + abstain-hapus. PAKAI bila Δ dev ≤ −0,15 · A<0 · B<0 · CI95 atas < 0 · k4 ≤ −0,05 · k8 ≤ 0 · k18 ≤ 0 (k8/k18 ≈ identik v12 menurut konstruksi).
PRA-DAFTAR 8 (28 Sep, SEBELUM dijalankan; diagnosis 1310dg: Parakeet menambah HAPUSAN di kolam +0,04…+0,08 di semua alat, salah-dengar turun): env PARAKEET_AB=1 ⇒
  keluarga Parakeet ABSTAIN pada suara 'hapus' (lit_es.rover abstain; tanpa env = perilaku lama persis, uji 0/5000 beda). Gerbang = pra-daftar 6 persis.
PRA-DAFTAR 6 (28 Sep, ditulis SEBELUM Parakeet-FT selesai dilatih): env PARAKEET="<dir>:<c1,c2>" (+ BASIS=450 = v12) ⇒ keluarga ke-4 Parakeet-TDT-FT
  (1 anggota, jsonl {id,text}: dev_ft<c>.jsonl, k4/k8/k18_ft<c>.jsonl) berbobot 0,12, keluarga lain ×0,88. c* = WER Parakeet SENDIRI (pasca) terendah di dev
  (seri → langkah terakhir). PAKAI bila Δ dev (vs v12) ≤ −0,10 DAN A < 0 DAN B < 0 DAN k4, k8, k18 masing-masing ≤ 0 DAN rerata ketiga lengan ≤ −0,10.
  INFO (bukan pilihan): bobot 0,08/0,16 · Parakeet ZS (dev_zs.jsonl) sbg keluarga = kontrol (23 Sep: +0,04) · CI95 dev.
Pakai: python3 harness/ganti_whisperft.py <dir_omni_v10_dev> <dir_r3ft_out> <dir_zsbaru> <dir_ft_out> <cek,cek> <dir_k4> <dir_k8> <dir_k18> <dir_omni_panjang> [n_boot]"""
import collections, json, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kemas')]
import evaluator_lipat as E, evaluator_keluarga3 as K3, evaluator_omni as EO, grid_v6 as G, lit_es
from rover_keluarga import baca_hyp
from skor_resmi import bootstrap, wer
a = sys.argv[1:]; NB = int(a.pop()) if len(a) == 10 and a[-1].isdigit() else 10000   # 27 Sep (0700bw): CEK '450' berupa angka ⇒ jangan saring argumen digit
do, d3, dz, dft, cek = a[:5]; k4, k8, k18, dop = a[5:9]; CEK = cek.split(',')
st = lambda k: os.path.splitext(os.path.basename(k))[0]
def tsv(p, loop=False):
    return {st(q[0]): (EO.ringkas_loop(q[1]) if loop else q[1]) for q in (l.rstrip('\n').split('\t') for l in open(p, encoding='utf-8')) if len(q) >= 2}
B0 = (0.45, 0.22, 0.08, 0.25)
R, F = E.baca_ref(); D = E.durasi(R); P = E.kolam(R, F)
VV = K3.baca_jsonl(os.path.join(dz, 'hyp_vv_ctx.jsonl')); OM = tsv(os.path.join(do, 'hyp_dev_omni_lora.tsv'), loop=True)
g = {f: baca_hyp(os.path.join(d3, f'hyp_{f}_base.tsv')) for f in 'AB'}; nb = {f: E.baca_nbest(os.path.join(d3, f'nbest_{f}.tsv')) for f in 'AB'}
nb3 = E.baca_nbest(os.path.join(d3, 'nbest_r3_semua.tsv'))
FT = {c: {lg: tsv(os.path.join(dft, f'dev_ft{c}_{lg}.tsv')) for lg in ('es', 'auto')} for c in CEK}
for c in CEK: assert all(i in FT[c][lg] for i in R for lg in FT[c]), f'hyp FT {c} tak lengkap'
def kolam(wh, b=B0, ox=()):   # wh: {id: [teks Whisper...]} · ox: daftar {id: teks} anggota Omni tambahan (TTA)
    return {i: G.rover_n([(([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8], b[0]), (wh[i], b[1]), ([VV.get(i, '')], b[2]), ([OM[i]] + [x[i] for x in ox], b[3])], D[i]) for i in R}
L = {f: [i for i in R if F[i] == f] for f in 'AB'}
w = lambda H, ids, RR=R: wer({i: RR[i] for i in ids}, {i: H[i] for i in ids}) * 100
BASIS = os.environ.get('BASIS', ''); AMBANG = -0.10 if BASIS else -0.15
if BASIS:
    FB = {lg: tsv(os.path.join(dft, f'dev_ft{BASIS}_{lg}.tsv')) for lg in ('es', 'auto')}
    for i in R: P[i]['wh'] = [FB['es'][i], FB['auto'][i]]
    print(f'PEMBANDING = Whisper-FT langkah {BASIS} (v12), ambang dev {AMBANG}')
ZS = kolam({i: list(P[i]['wh']) for i in R})
PROY = os.environ.get('PROYEKSI') == '1'   # 27 Sep: ukur v8c (terkirim, papan 0,1123) di evaluator YANG SAMA dgn v11/v12 (dev + lengan) utk kalibrasi proyeksi
if PROY:
    V8 = {i: G.rover_n([(([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8], 0.65), (list(P[i]['wh']), 0.25), ([VV.get(i, '')], 0.10)], D[i]) for i in R}
    print(f'PROYEKSI dev155: v8c {w(V8, list(R)):.2f} (A {w(V8, L["A"]):.2f} · B {w(V8, L["B"]):.2f}) · v11 {w(ZS, list(R)):.2f}')
T = {c: kolam({i: [FT[c]['es'][i], FT[c]['auto'][i]] for i in R}) for c in CEK}
for c in CEK:
    print(f'INFO Whisper-FT langkah {c} SENDIRI: es {w({i: lit_es.pasca(FT[c]["es"][i]) for i in R}, list(R)):.2f} · auto {w({i: lit_es.pasca(FT[c]["auto"][i]) for i in R}, list(R)):.2f}'
          f' · kolam {w(T[c], list(R)):.2f} (A {w(T[c], L["A"]):.2f} · B {w(T[c], L["B"]):.2f})')
print(f'INFO Whisper ZS sendiri: es {w({i: lit_es.pasca(P[i]["wh"][0]) for i in R}, list(R)):.2f} · auto {w({i: lit_es.pasca(P[i]["wh"][1]) for i in R}, list(R)):.2f}')
# pilihan silang: lipatan A memakai checkpoint terbaik di B, dan sebaliknya (seri → langkah terakhir)
best = {f: min(CEK[::-1], key=lambda c: w(T[c], L[f])) for f in 'AB'}; pilih = {'A': best['B'], 'B': best['A']}
S = {i: T[pilih[F[i]]][i] for i in R}
dd = {'SEMUA': w(S, list(R)) - w(ZS, list(R)), 'A': w(S, L['A']) - w(ZS, L['A']), 'B': w(S, L['B']) - w(ZS, L['B'])}
b = bootstrap(dict(R), ZS, S, n_boot=NB)
print(f'dev155 (silang: A←{pilih["A"]} · B←{pilih["B"]}): v11 ZS {w(ZS, list(R)):.2f} · FT {w(S, list(R)):.2f} · Δ {dd["SEMUA"]:+.2f} (A {dd["A"]:+.2f} · B {dd["B"]:+.2f})'
      f' · CI95 [{b["ci95"][0]:+.2f}, {b["ci95"][1]:+.2f}] · P {b["p_B_lebih_baik"]:.3f}')
cf = pilih['A'] if pilih['A'] == pilih['B'] else CEK[-1] if CEK[-1] in pilih.values() else pilih['A']
print(f'checkpoint utk paket & lengan: {cf}')
SON = os.environ.get('SONAR') == '1' and PROY
if SON:
    import sonar_es as SN
    S8 = SN.sonar('v8c dev155', R, V8, D, F); S11 = SN.sonar('v11 dev155', R, ZS, D, F); S12 = SN.sonar('v12 dev155', R, T[cf], D, F)
    SN.banding('dev155 v8c→v11', S8, S11, F); SN.banding('dev155 v11→v12', S11, S12, F); SN.banding('dev155 v8c→v12', S8, S12, F)
for bw in (0.30,):
    Tb = kolam({i: [FT[cf]['es'][i], FT[cf]['auto'][i]] for i in R}, (0.45 - (bw - 0.22) / 2, bw, 0.08, 0.25 - (bw - 0.22) / 2))
    print(f'INFO bobot Whisper {bw:.2f} (sisanya dari Qwen/Omni rata): dev {w(Tb, list(R)):.2f} (Δ vs FT 0,22 {w(Tb, list(R)) - w(T[cf], list(R)):+.2f})')
ok = dd['SEMUA'] <= AMBANG and dd['A'] < 0 and dd['B'] < 0
def g2(d, f): return {st(p[0]): p[1] for p in (l.rstrip('\n').split('\t', 1) for l in open(os.path.join(d, f), encoding='utf-8')) if len(p) == 2}
def nb2(d, f):
    x = collections.defaultdict(dict)
    for l in open(os.path.join(d, f), encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) >= 2: x[st(p[0])][int(p[1])] = (p[2] if len(p) > 2 else '').split('<asr_text>')[-1].strip()
    return {k: [v[r] for r in sorted(v)] for k, v in x.items()}
PANJANG = {}; ARM = {}; ARMH = {}
for ln, d in (('k4', k4), ('k8', k8), ('k18', k18)):
    M = {m['id']: m for m in map(json.loads, open(os.path.join(d, 'manifest.jsonl'), encoding='utf-8'))}; H = {}
    for f in 'AB':
        H.setdefault('g_ft', {}).update(g2(d, f'g_r3ft_{f}.tsv')); H.setdefault('nb_ft', {}).update(nb2(d, f'nb_r3ft_{f}.tsv'))
        H.setdefault('g_ftseg', {}).update({i: t for i, t in g2(d, f'g_r3ftseg_{f}.tsv').items() if i in M and M[i]['fold'] == f})
        H.setdefault('nb_ftseg', {}).update({i: t for i, t in nb2(d, f'nb_r3ftseg_{f}.tsv').items() if i in M and M[i]['fold'] == f})
    H['nb_r3'] = nb2(d, 'nb_r3_seg.tsv'); H['wh_es'] = g2(d, 'wh_es.tsv'); H['wh_auto'] = g2(d, 'wh_auto.tsv')
    if BASIS: H['wh_es'] = tsv(os.path.join(dft, f'{ln}_ft{BASIS}_es.tsv')); H['wh_auto'] = tsv(os.path.join(dft, f'{ln}_ft{BASIS}_auto.tsv'))
    H['vv'] = {st(json.loads(l)['id']): json.loads(l)['text'] for l in open(os.path.join(d, 'vv_ctx.jsonl'), encoding='utf-8') if l.strip()}
    H['ft_es'] = tsv(os.path.join(dft, f'{ln}_ft{cf}_es.tsv')); H['ft_auto'] = tsv(os.path.join(dft, f'{ln}_ft{cf}_auto.tsv'))
    O = {v: tsv(os.path.join(dop, f'omni_{ln}_{v}.tsv'), loop=True) for v in ('28', 'utuh')}
    ids = [i for i in M if all(i in H[k] for k in H) and all(i in O[v] for v in O)]; assert len(ids) == len(M), (ln, len(ids), len(M))
    Rl = {i: M[i]['ref'] for i in ids}
    def pan(whk, H=H, M=M, O=O, ids=ids, B0=B0, ox=()):   # ikat nilai lengan INI (closure dipanggil lagi sesudah loop utk pasangan es+en)
        out = {}
        for i in ids:
            seg = M[i]['dur'] > 60; q = ([H['g_ftseg' if seg else 'g_ft'][i]] + H['nb_ftseg' if seg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
            out[i] = G.rover_n([(q, B0[0]), ([H[whk[0]][i], H[whk[1]][i]], B0[1]), ([H['vv'][i]], B0[2]), ([O['28' if seg else 'utuh'][i]] + [x[i] for x in ox], B0[3])], M[i]['dur'])
        return out
    Z, Fh = pan(('wh_es', 'wh_auto')), pan(('ft_es', 'ft_auto'))
    if PROY:
        V8l = {}
        for i in ids:
            seg = M[i]['dur'] > 60; q = ([H['g_ftseg' if seg else 'g_ft'][i]] + H['nb_ftseg' if seg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
            V8l[i] = G.rover_n([(q, 0.65), ([H['wh_es'][i], H['wh_auto'][i]], 0.25), ([H['vv'][i]], 0.10)], M[i]['dur'])
        s8 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        print(f'PROYEKSI {ln}: v8c {s8(V8l):.2f} · v11 {s8(Z):.2f} · v12 {s8(Fh):.2f}')
        if os.environ.get('SONAR') == '1':
            import sonar_es as SN
            Dl = {i: M[i]['dur'] for i in ids}; Fl = {i: M[i]['fold'] for i in ids}
            a8 = SN.sonar(f'v8c {ln}', Rl, V8l, Dl, Fl); a11 = SN.sonar(f'v11 {ln}', Rl, Z, Dl, Fl); a12 = SN.sonar(f'v12 {ln}', Rl, Fh, Dl, Fl)
            SN.banding(f'{ln} v8c→v11', a8, a11, Fl); SN.banding(f'{ln} v11→v12', a11, a12, Fl); SN.banding(f'{ln} v8c→v12', a8, a12, Fl)
    def _alt(pair, en, H=H, pan=pan, ids=ids, Rl=Rl, Fh=Fh):
        H['ft_en'] = en; assert all(i in en for i in ids), 'hyp en lengan tak lengkap'
        Ha = pan(pair); s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        return s2(Ha) - s2(Fh)
    PANJANG[ln] = _alt
    ARM[ln] = (pan, Rl, ids, M)
    ARMH[ln] = (H, O)
    sl = lambda Hh, f=None: wer({i: Rl[i] for i in ids if f is None or M[i]['fold'] == f}, {i: Hh[i] for i in ids if f is None or M[i]['fold'] == f}) * 100
    dd[ln] = sl(Fh) - sl(Z)
    print(f'{ln}: v11 ZS {sl(Z):.2f} · FT {sl(Fh):.2f} · Δ {dd[ln]:+.2f} (A {sl(Fh, "A") - sl(Z, "A"):+.2f} · B {sl(Fh, "B") - sl(Z, "B"):+.2f})'
          f' · FT sendiri es {sl({i: lit_es.pasca(H["ft_es"][i]) for i in ids}):.2f}')
ok = ok and all(dd[k] <= 0.05 for k in ('k4', 'k8', 'k18'))
# --- pasangan es+en (pra-daftar tambahan) ---
if os.path.exists(os.path.join(dft, f'dev_ft{cf}_en.tsv')):
    EN = tsv(os.path.join(dft, f'dev_ft{cf}_en.tsv')); assert all(i in EN for i in R), 'hyp en tak lengkap'
    print(f'INFO Whisper-FT {cf} en SENDIRI: {w({i: lit_es.pasca(EN[i]) for i in R}, list(R)):.2f} · identik dgn es {sum(EN[i] == FT[cf]["es"][i] for i in R)}/{len(R)}')
    Te = kolam({i: [FT[cf]['es'][i], EN[i]] for i in R}); de = {'dev': w(Te, list(R)) - w(T[cf], list(R))}
    for ln, d in (('k4', k4), ('k8', k8), ('k18', k18)):
        fe = os.path.join(dft, f'{ln}_ft{cf}_en.tsv')
        if not os.path.exists(fe): de[ln] = None; continue
        de[ln] = PANJANG[ln](('ft_es', 'ft_en'), tsv(fe))
    print('PASANGAN es+en vs es+auto: ' + ' · '.join(f'{k} {v:+.2f}' if v is not None else f'{k} (tak ada)' for k, v in de.items()))
    oke = de['dev'] <= -0.05 and all(de[k] is not None and de[k] <= 0 for k in ('k4', 'k8', 'k18'))
    print('VONIS pasangan es+en (pra-daftar tambahan): ' + ('PAKAI es+en' if oke else 'TETAP es+auto'))
if os.environ.get('ALT'):
    da, tg = os.environ['ALT'].split(':'); E2 = tsv(os.path.join(da, f'dev_{tg}_es.tsv')); assert all(i in E2 for i in R), 'hyp ALT tak lengkap'
    print(f'INFO Whisper-FT kedua {tg} SENDIRI: {w({i: lit_es.pasca(E2[i]) for i in R}, list(R)):.2f} · identik dgn utama {sum(E2[i] == FT[cf]["es"][i] for i in R)}/{len(R)}')
    T2 = kolam({i: [FT[cf]['es'][i], E2[i]] for i in R}); d2 = {'dev': w(T2, list(R)) - w(T[cf], list(R))}
    d2.update({f: w(T2, L[f]) - w(T[cf], L[f]) for f in 'AB'})
    for ln in ('k4', 'k8', 'k18'): d2[ln] = PANJANG[ln](('ft_es', 'ft_en'), tsv(os.path.join(da, f'{ln}_{tg}_es.tsv')))
    print('DUA-MODEL vs es+auto: ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d2.items()))
    ok2 = d2['dev'] <= -0.05 and all(d2[k] <= 0 for k in ('k4', 'k8', 'k18'))
    print('VONIS dua-model Whisper-FT (pra-daftar 2): ' + ('PAKAI dua-model' if ok2 else 'TETAP es+auto'))
print(f'VONIS Whisper-FT (pra-daftar): ' + (f'GANTI (checkpoint {cf})' if ok else 'TETAP v11'))

if os.environ.get('BOBOT_CV'):
    WS = (0.22, 0.26, 0.30, 0.34, 0.38)
    def bb(wv): k = (wv - 0.22) / 0.70; return (0.45 - 0.45 * k, wv, 0.08, 0.25 - 0.25 * k)
    TW = {wv: kolam({i: [FT[cf]['es'][i], FT[cf]['auto'][i]] for i in R}, bb(wv)) for wv in WS}
    for wv in WS: print(f'INFO bobot W {wv:.2f}: dev {w(TW[wv], list(R)):.2f} (A {w(TW[wv], L["A"]):.2f} · B {w(TW[wv], L["B"]):.2f})')
    pw = {f: min(WS, key=lambda wv: (w(TW[wv], L[f]), wv)) for f in 'AB'}; pk = {'A': pw['B'], 'B': pw['A']}
    SC = {i: TW[pk[F[i]]][i] for i in R}; base = TW[0.22]
    d3 = {'dev': w(SC, list(R)) - w(base, list(R)), 'A': w(SC, L['A']) - w(base, L['A']), 'B': w(SC, L['B']) - w(base, L['B'])}
    wm = sorted(pk.values())[0] if pk['A'] == pk['B'] else round((pk['A'] + pk['B']) / 2, 2); wm = min(WS, key=lambda x: abs(x - wm))
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        d3[ln] = s2(pan(('ft_es', 'ft_auto'), B0=bb(wm))) - s2(pan(('ft_es', 'ft_auto'), B0=bb(0.22)))
    print(f'BOBOT silang (A←{pk["A"]} · B←{pk["B"]}; lengan w={wm}): ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d3.items()))
    ok4 = d3['dev'] <= -0.05 and d3['A'] <= 0 and d3['B'] <= 0 and all(d3[k] <= 0 for k in ('k4', 'k8', 'k18'))
    print('VONIS bobot Whisper (pra-daftar 4): ' + (f'UBAH ke {wm}' if ok4 else 'TETAP 0,22'))

if os.environ.get('OMNI_TTA'):
    dtt, ts = os.environ['OMNI_TTA'].split(':'); TS = ts.split(',')
    OD = [tsv(os.path.join(dtt, f'dev_omni_t{t}.tsv'), loop=True) for t in TS]; assert all(i in x for x in OD for i in R), 'hyp TTA dev tak lengkap'
    for t, x in zip(TS, OD): print(f'INFO Omni tempo {t} SENDIRI dev: {w({i: lit_es.pasca(x[i]) for i in R}, list(R)):.2f} (Omni asli {w({i: lit_es.pasca(OM[i]) for i in R}, list(R)):.2f})')
    WH = {i: [FT[cf]['es'][i], FT[cf]['auto'][i]] for i in R}; T0, T5 = kolam(WH), kolam(WH, ox=OD)
    d5 = {'dev': w(T5, list(R)) - w(T0, list(R))}; d5.update({f: w(T5, L[f]) - w(T0, L[f]) for f in 'AB'})
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; OL = [tsv(os.path.join(dtt, f'omni_{ln}_t{t}.tsv'), loop=True) for t in TS]
        assert all(i in x for x in OL for i in ids), f'hyp TTA {ln} tak lengkap'
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        d5[ln] = s2(pan(('ft_es', 'ft_auto'), ox=OL)) - s2(pan(('ft_es', 'ft_auto')))
    b5 = bootstrap(dict(R), T0, T5, n_boot=NB)
    print(f'OMNI TTA {TS} vs v12: ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d5.items()) + f' · CI95 dev [{b5["ci95"][0]:+.2f}, {b5["ci95"][1]:+.2f}]')
    ok5 = d5['dev'] <= -0.10 and d5['A'] < 0 and d5['B'] < 0 and all(d5[k] <= 0 for k in ('k4', 'k8', 'k18'))
    print('VONIS Omni TTA (pra-daftar 5): ' + ('PAKAI' if ok5 else 'TETAP v12'))

if os.environ.get('PARAKEET'):
    assert BASIS, 'PARAKEET butuh BASIS=450 (pembanding v12)'
    dpk, cs = os.environ['PARAKEET'].split(':'); PC = cs.split(',')
    jl = lambda p: {st(json.loads(l)['id']): json.loads(l)['text'] for l in open(p, encoding='utf-8') if l.strip()}
    PK = {c: jl(os.path.join(dpk, f'dev_ft{c}.jsonl')) for c in PC}
    for c in PC: assert all(i in PK[c] for i in R), f'hyp Parakeet {c} dev tak lengkap ({sum(i in PK[c] for i in R)}/{len(R)})'
    solo = {c: w({i: lit_es.pasca(PK[c][i]) for i in R}, list(R)) for c in PC}
    for c in PC: print(f'INFO Parakeet-FT langkah {c} SENDIRI dev: {solo[c]:.2f} (A {w({i: lit_es.pasca(PK[c][i]) for i in L["A"]}, L["A"]):.2f} · B {w({i: lit_es.pasca(PK[c][i]) for i in L["B"]}, L["B"]):.2f}) · kosong {sum(not PK[c][i].strip() for i in R)}')
    cp = min(PC[::-1], key=lambda c: solo[c]); print(f'c* (Parakeet sendiri terendah di dev) = {cp}')
    AB6 = ('tanpa_hapus',) if os.environ.get('PARAKEET_AB') == '1' else ()   # 28 Sep pra-daftar 8: Parakeet abstain pada suara 'hapus'
    print(f'mode keluarga Parakeet: {"TANPA-HAPUS (abstain, pra-daftar 8)" if AB6 else "biasa"}')
    WH = {i: list(P[i]['wh']) for i in R}; V12 = kolam(WH)
    def kolam6(pk, wp):
        k = 1 - wp; b = tuple(x * k for x in B0)
        return {i: G.rover_n([(([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8], b[0]), (WH[i], b[1]), ([VV.get(i, '')], b[2]), ([OM[i]], b[3]), ([pk[i]], wp) + AB6], D[i]) for i in R}
    MAKS9 = float(os.environ.get('PARAKEET_MAKS_DUR', '0') or 0)   # 28 Sep pra-daftar 9: Parakeet hanya utk klip ≤ MAKS9 dtk; di atasnya keluaran v12 PERSIS
    rute = (lambda H6, H12, dur: {i: (H12[i] if MAKS9 and dur[i] > MAKS9 else H6[i]) for i in H12})
    _k6 = kolam6; kolam6 = lambda pk, wp: rute(_k6(pk, wp), V12, D)
    if MAKS9: print(f'RUTE DURASI (pra-daftar 9): Parakeet hanya klip ≤ {MAKS9:g} dtk · dev klip > ambang: {sum(D[i] > MAKS9 for i in R)}')
    T6 = kolam6(PK[cp], 0.12)
    d6 = {'dev': w(T6, list(R)) - w(V12, list(R))}; d6.update({f: w(T6, L[f]) - w(V12, L[f]) for f in 'AB'})
    def pan6(ln, pk, wp):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; k = 1 - wp; b = tuple(x * k for x in B0); out = {}
        for i in ids:
            seg = M[i]['dur'] > 60; q = ([H['g_ftseg' if seg else 'g_ft'][i]] + H['nb_ftseg' if seg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
            out[i] = G.rover_n([(q, b[0]), ([H['wh_es'][i], H['wh_auto'][i]], b[1]), ([H['vv'][i]], b[2]), ([O['28' if seg else 'utuh'][i]], b[3]), ([pk[i]], wp) + AB6], M[i]['dur'])
        return out
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl')); assert all(i in pk for i in ids), f'hyp Parakeet {ln} tak lengkap'
        s2 = lambda Hh, f=None: wer({i: Rl[i] for i in ids if f is None or M[i]['fold'] == f}, {i: Hh[i] for i in ids if f is None or M[i]['fold'] == f}) * 100
        Z12 = pan(('wh_es', 'wh_auto')); DL = {i: M[i]['dur'] for i in ids}
        _p6 = pan6; pan6 = (lambda ln_, pk_, wp_, _p6=_p6, Z12=Z12, DL=DL: rute(_p6(ln_, pk_, wp_), Z12, DL))
        Z6 = pan6(ln, pk, 0.12); d6[ln] = s2(Z6) - s2(Z12)
        if MAKS9: print(f'   {ln}: klip > {MAKS9:g} dtk = {sum(DL[i] > MAKS9 for i in ids)}/{len(ids)} (= v12 persis) · identik v12 {sum(Z6[i] == Z12[i] for i in ids)}/{len(ids)}')
        print(f'{ln}: v12 {s2(Z12):.2f} · +Parakeet {s2(Z6):.2f} · Δ {d6[ln]:+.2f} (A {s2(Z6, "A") - s2(Z12, "A"):+.2f} · B {s2(Z6, "B") - s2(Z12, "B"):+.2f})'
              f' · Parakeet sendiri {s2({i: lit_es.pasca(pk[i]) for i in ids}):.2f}')
        for wp in (0.08, 0.16): print(f'   INFO bobot {wp:.2f}: Δ {s2(pan6(ln, pk, wp)) - s2(Z12):+.2f}')
        pan6 = _p6
        if os.environ.get('SONAR_PK') == '1':   # 28 Sep: INFO jenis galat (bukan pilihan) — akustik S/D/I vs konvensi
            import sonar_es as SN
            Dl = {i: M[i]['dur'] for i in ids}; Fl = {i: M[i]['fold'] for i in ids}; H, O = ARMH[ln]
            SN.banding(f'{ln} v12→+Parakeet', SN.per_klip(Rl, Z12), SN.per_klip(Rl, Z6), Fl)
            SN.sonar(f'{ln} Parakeet sendiri', Rl, {i: pk[i] for i in ids}, Dl, Fl); SN.sonar(f'{ln} Whisper-FT sendiri', Rl, {i: H['wh_es'][i] for i in ids}, Dl, Fl)
        if os.environ.get('NEMOTRON'):   # 28 Sep: INFO Nemotron 3.5 ZS sbg keluarga ke-5 (0,08) di atas +Parakeet
            NT = jl(os.path.join(os.environ['NEMOTRON'], f'{ln}_nt_auto.jsonl')); assert all(i in NT for i in ids)
            pan, Rl_, ids_, M_ = ARM[ln]; H, O = ARMH[ln]; out = {}
            for i in ids:
                seg = M[i]['dur'] > 60; q = ([H['g_ftseg' if seg else 'g_ft'][i]] + H['nb_ftseg' if seg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]; b = tuple(x * 0.80 for x in B0)
                out[i] = G.rover_n([(q, b[0]), ([H['wh_es'][i], H['wh_auto'][i]], b[1]), ([H['vv'][i]], b[2]), ([O['28' if seg else 'utuh'][i]], b[3]), ([pk[i]], 0.12), ([NT[i]], 0.08)], M[i]['dur'])
            print(f'   INFO +Nemotron ZS (0,08): Δ vs v12 {s2(out) - s2(Z12):+.2f} · vs +Parakeet {s2(out) - s2(Z6):+.2f} · Nemotron sendiri {s2({i: lit_es.pasca(NT[i]) for i in ids}):.2f}')
    b6 = bootstrap(dict(R), V12, T6, n_boot=NB)
    print(f'dev155: v12 {w(V12, list(R)):.2f} · +Parakeet-FT {cp} {w(T6, list(R)):.2f} · Δ {d6["dev"]:+.2f} (A {d6["A"]:+.2f} · B {d6["B"]:+.2f}) · CI95 [{b6["ci95"][0]:+.2f}, {b6["ci95"][1]:+.2f}] · P {b6["p_B_lebih_baik"]:.3f}')
    for wp in (0.08, 0.16): print(f'   INFO bobot {wp:.2f} dev: Δ {w(kolam6(PK[cp], wp), list(R)) - w(V12, list(R)):+.2f}')
    if os.environ.get('SONAR_PK') == '1':
        import sonar_es as SN
        SN.banding('dev v12→+Parakeet', SN.per_klip(R, V12), SN.per_klip(R, T6), F); SN.sonar('dev Parakeet sendiri', R, {i: PK[cp][i] for i in R}, D, F)
    if os.environ.get('NEMOTRON'):
        NT = jl(os.path.join(os.environ['NEMOTRON'], 'dev_nt_auto.jsonl')); k8_ = 0.80; b = tuple(x * k8_ for x in B0)
        T7 = {i: G.rover_n([(([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8], b[0]), (WH[i], b[1]), ([VV.get(i, '')], b[2]), ([OM[i]], b[3]), ([PK[cp][i]], 0.12), ([NT[i]], 0.08)], D[i]) for i in R}
        print(f'   INFO dev +Nemotron ZS (0,08): Δ vs v12 {w(T7, list(R)) - w(V12, list(R)):+.2f} · vs +Parakeet {w(T7, list(R)) - w(T6, list(R)):+.2f}')
    fz = os.path.join(dpk, 'dev_zs.jsonl')
    if os.path.exists(fz):
        ZK = jl(fz); print(f'   INFO kontrol Parakeet ZS sbg keluarga dev: Δ {w(kolam6(ZK, 0.12), list(R)) - w(V12, list(R)):+.2f} (ZS sendiri {w({i: lit_es.pasca(ZK[i]) for i in R}, list(R)):.2f})')
    rl = sum(d6[k] for k in ('k4', 'k8', 'k18')) / 3
    print(f'PARAKEET vs v12: ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d6.items()) + f' · rerata lengan {rl:+.2f}')
    ok6 = d6['dev'] <= -0.10 and d6['A'] < 0 and d6['B'] < 0 and all(d6[k] <= 0 for k in ('k4', 'k8', 'k18')) and rl <= -0.10
    if MAKS9:   # gerbang pra-daftar 9 (ditulis 28 Sep ±15:55 WIB SEBELUM dijalankan; disetujui user "ok gas pra-daftar 9")
        ok9 = d6['dev'] <= -0.15 and d6['A'] < 0 and d6['B'] < 0 and b6['ci95'][1] < 0 and d6['k4'] <= -0.05 and d6['k8'] <= 0 and d6['k18'] <= 0
        print('VONIS PRA-DAFTAR 9 (Parakeet ≤60 dtk): ' + (f'PAKAI (checkpoint {cp})' if ok9 else 'TETAP v12'))
    print('VONIS Parakeet-FT keluarga ke-4 (pra-daftar 6): ' + (f'PAKAI (checkpoint {cp}, bobot 0,12)' if ok6 else 'TETAP v12'))

if os.environ.get('KELUARGA5'):   # PRA-DAFTAR 12 (docstring) — keluarga ke-5 di atas v13
    assert os.environ.get('PARAKEET') and MAKS9 == 60 and not AB6, 'KELUARGA5 = di atas v13: butuh PARAKEET=<dir>:500 + PARAKEET_MAKS_DUR=60, tanpa PARAKEET_AB'
    dx, tg = os.environ['KELUARGA5'].split(':')
    def frasa(t, rmin=4, nmax=8):   # 28 Sep ±23:40 (pra-daftar, SEBELUM hyp dibaca/dinilai): Phi-4 smoke/k4 = potongan 28 dtk berisi ±433 kata (loop FRASA sampai batas token);
        w_ = t.split(); i = 0; o = []   # ringkas_loop hanya kata tunggal ⇒ n-gram 2..8 yang berulang berturut ≥4× diringkas jadi 1 kemunculan
        while i < len(w_):
            for n in range(2, nmax + 1):
                g_ = [x.lower() for x in w_[i:i + n]]; r = 1
                while len(g_) == n and [x.lower() for x in w_[i + r * n:i + (r + 1) * n]] == g_: r += 1
                if r >= rmin: o += w_[i:i + n]; i += r * n; break
            else: o.append(w_[i]); i += 1
        return ' '.join(o)
    jx = lambda p: {st(json.loads(l)['id']): frasa(EO.ringkas_loop(json.loads(l)['text'])) for l in open(p, encoding='utf-8') if l.strip()}
    X = jx(os.path.join(dx, f'dev_{tg}.jsonl')); assert all(i in X for i in R), f'hyp {tg} dev tak lengkap ({sum(i in X for i in R)}/{len(R)})'
    print(f'INFO {tg} SENDIRI dev: {w({i: lit_es.pasca(X[i]) for i in R}, list(R)):.2f} (A {w({i: lit_es.pasca(X[i]) for i in L["A"]}, L["A"]):.2f} · B {w({i: lit_es.pasca(X[i]) for i in L["B"]}, L["B"]):.2f}) · kosong {sum(not X[i].strip() for i in R)}')
    WS5 = (0.06, 0.10, 0.14)
    def v13x(q, wh, vv, om, pk, dur, x, wx):
        k = 1 - wx; pk_on = dur <= MAKS9; kb = (1 - 0.12) if pk_on else 1.0
        fam = [(q, B0[0] * kb * k), (wh, B0[1] * kb * k), (vv, B0[2] * kb * k), (om, B0[3] * kb * k)]
        if pk_on: fam.append((pk, 0.12 * k))
        if wx > 0: fam.append((x, wx))
        return G.rover_n(fam, dur)
    DX = {wx: {i: v13x(([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8], WH[i], [VV.get(i, '')], [OM[i]], [PK[cp][i]], D[i], [X[i]], wx) for i in R} for wx in (0.0,) + WS5}
    assert all(DX[0.0][i] == T6[i] for i in R), f'identitas wx=0 ≠ v13 di dev ({sum(DX[0.0][i] != T6[i] for i in R)} klip)'
    for wx in WS5: print(f'   INFO {tg} bobot {wx:.2f} dev: Δ vs v13 {w(DX[wx], list(R)) - w(T6, list(R)):+.2f} (A {w(DX[wx], L["A"]) - w(T6, L["A"]):+.2f} · B {w(DX[wx], L["B"]) - w(T6, L["B"]):+.2f})')
    bw = {f: min(WS5, key=lambda x: (w(DX[x], L[f]), x)) for f in 'AB'}; p5 = {'A': bw['B'], 'B': bw['A']}
    X5 = {i: DX[p5[F[i]]][i] for i in R}
    d5 = {'dev': w(X5, list(R)) - w(T6, list(R)), 'A': w(X5, L['A']) - w(T6, L['A']), 'B': w(X5, L['B']) - w(T6, L['B'])}
    v5 = {'dev': w(X5, list(R)) - w(V12, list(R))}
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl')); XL = jx(os.path.join(dx, f'{ln}_{tg}.jsonl'))
        assert all(i in XL for i in ids), f'hyp {tg} {ln} tak lengkap'
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        Z12 = pan(('wh_es', 'wh_auto')); DL = {i: M[i]['dur'] for i in ids}; Z13 = rute(pan6(ln, pk, 0.12), Z12, DL)
        def lx(wf):
            out = {}
            for i in ids:
                seg = M[i]['dur'] > 60; q = ([H['g_ftseg' if seg else 'g_ft'][i]] + H['nb_ftseg' if seg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
                out[i] = v13x(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], [O['28' if seg else 'utuh'][i]], [pk[i]], M[i]['dur'], [XL[i]], wf(i))
            return out
        Y0 = lx(lambda i: 0.0); assert all(Y0[i] == Z13[i] for i in ids), f'identitas wx=0 ≠ v13 di {ln} ({sum(Y0[i] != Z13[i] for i in ids)} klip)'
        Y5 = lx(lambda i: p5[M[i]['fold']]); d5[ln] = s2(Y5) - s2(Z13); v5[ln] = s2(Y5) - s2(Z12)
        print(f'{ln}: v13 {s2(Z13):.2f} · +{tg} {s2(Y5):.2f} · Δ vs v13 {d5[ln]:+.2f} · vs v12 {v5[ln]:+.2f} · {tg} sendiri {s2({i: lit_es.pasca(XL[i]) for i in ids}):.2f}'
              f' · INFO bobot 0,10 tetap Δ {s2(lx(lambda i: 0.10)) - s2(Z13):+.2f}')
    b5 = bootstrap(dict(R), T6, X5, n_boot=NB)
    print(f'dev155 (silang A←{p5["A"]} · B←{p5["B"]}): v13 {w(T6, list(R)):.2f} · +{tg} {w(X5, list(R)):.2f} · Δ {d5["dev"]:+.2f} (A {d5["A"]:+.2f} · B {d5["B"]:+.2f}) · CI95 [{b5["ci95"][0]:+.2f}, {b5["ci95"][1]:+.2f}] · P {b5["p_B_lebih_baik"]:.3f}')
    print(f'KELUARGA5 {tg} vs v13: ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d5.items()))
    print(f'KELUARGA5 {tg} vs v12 (proyeksi_v2): ' + ' · '.join(f'{k} {v:+.2f}' for k, v in v5.items()))
    ok12 = d5['dev'] <= -0.08 and d5['A'] < 0 and d5['B'] < 0 and all(d5[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    print(f'VONIS PRA-DAFTAR 12 ({tg} keluarga ke-5 di atas v13): ' + (f'PAKAI (wx silang A←{p5["A"]} · B←{p5["B"]})' if ok12 else 'TETAP v13'))

if os.environ.get('WHFT2'):   # PRA-DAFTAR 13 (docstring) — Whisper-FT r2 menggantikan Whisper-FT v12 di v13
    assert os.environ.get('PARAKEET') and MAKS9 == 60 and not AB6, 'WHFT2 = di atas v13: butuh PARAKEET=<dir>:500 + PARAKEET_MAKS_DUR=60'
    dw, cs2 = os.environ['WHFT2'].split(':'); C2 = cs2.split(',')
    W2 = {c: {lg: tsv(os.path.join(dw, f'dev_ft{c}_{lg}.tsv')) for lg in ('es', 'auto')} for c in C2}
    for c in C2: assert all(i in W2[c][lg] for i in R for lg in W2[c]), f'hyp Whisper-FT r2 {c} dev tak lengkap'
    solo2 = {c: w({i: lit_es.pasca(W2[c]['es'][i]) for i in R}, list(R)) for c in C2}
    for c in C2: print(f'INFO Whisper-FT r2 langkah {c} SENDIRI dev: es {solo2[c]:.2f} · auto {w({i: lit_es.pasca(W2[c]["auto"][i]) for i in R}, list(R)):.2f} (v12 450: es {w({i: lit_es.pasca(P[i]["wh"][0]) for i in R}, list(R)):.2f})')
    c2 = min(C2[::-1], key=lambda c: solo2[c]); print(f'c* (Whisper-FT r2 sendiri terendah di dev) = {c2}')
    def v13b(q, wh, vv, om, pk, dur):
        pk_on = dur <= MAKS9; kb = 0.88 if pk_on else 1.0
        return G.rover_n([(q, B0[0] * kb), (wh, B0[1] * kb), (vv, B0[2] * kb), (om, B0[3] * kb)] + ([(pk, 0.12)] if pk_on else []), dur)
    qd = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    B13 = {i: v13b(qd(i), WH[i], [VV.get(i, '')], [OM[i]], [PK[cp][i]], D[i]) for i in R}
    assert all(B13[i] == T6[i] for i in R), f'identitas Whisper lama ≠ v13 di dev ({sum(B13[i] != T6[i] for i in R)} klip)'
    N13 = {i: v13b(qd(i), [W2[c2]['es'][i], W2[c2]['auto'][i]], [VV.get(i, '')], [OM[i]], [PK[cp][i]], D[i]) for i in R}
    d13 = {'dev': w(N13, list(R)) - w(T6, list(R)), 'A': w(N13, L['A']) - w(T6, L['A']), 'B': w(N13, L['B']) - w(T6, L['B'])}; v13 = {'dev': w(N13, list(R)) - w(V12, list(R))}
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        We = tsv(os.path.join(dw, f'{ln}_ft{c2}_es.tsv')); Wa = tsv(os.path.join(dw, f'{ln}_ft{c2}_auto.tsv')); assert all(i in We and i in Wa for i in ids), f'hyp Whisper-FT r2 {ln} tak lengkap'
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        qa = lambda i: ([H['g_ftseg' if M[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
        oa = lambda i: [O['28' if M[i]['dur'] > 60 else 'utuh'][i]]
        Z12 = pan(('wh_es', 'wh_auto')); Z13 = rute(pan6(ln, pk, 0.12), Z12, {i: M[i]['dur'] for i in ids})
        Y0 = {i: v13b(qa(i), [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], oa(i), [pk[i]], M[i]['dur']) for i in ids}
        assert all(Y0[i] == Z13[i] for i in ids), f'identitas Whisper lama ≠ v13 di {ln} ({sum(Y0[i] != Z13[i] for i in ids)} klip)'
        Y2 = {i: v13b(qa(i), [We[i], Wa[i]], [H['vv'][i]], oa(i), [pk[i]], M[i]['dur']) for i in ids}
        d13[ln] = s2(Y2) - s2(Z13); v13[ln] = s2(Y2) - s2(Z12)
        print(f'{ln}: v13 {s2(Z13):.2f} · +Whisper-FT r2 {s2(Y2):.2f} · Δ vs v13 {d13[ln]:+.2f} · vs v12 {v13[ln]:+.2f} · r2 sendiri es {s2({i: lit_es.pasca(We[i]) for i in ids}):.2f} (v12 {s2({i: lit_es.pasca(H["wh_es"][i]) for i in ids}):.2f})')
    b13 = bootstrap(dict(R), T6, N13, n_boot=NB)
    print(f'dev155: v13 {w(T6, list(R)):.2f} · Whisper-FT r2 {c2} {w(N13, list(R)):.2f} · Δ {d13["dev"]:+.2f} (A {d13["A"]:+.2f} · B {d13["B"]:+.2f}) · CI95 [{b13["ci95"][0]:+.2f}, {b13["ci95"][1]:+.2f}] · P {b13["p_B_lebih_baik"]:.3f}')
    print('WHFT2 vs v13: ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d13.items()))
    print('WHFT2 vs v12 (proyeksi_v2): ' + ' · '.join(f'{k} {v:+.2f}' for k, v in v13.items()))
    ok13 = d13['dev'] <= -0.08 and d13['A'] < 0 and d13['B'] < 0 and all(d13[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    print(f'VONIS PRA-DAFTAR 13 (Whisper-FT r2 ganti di v13): ' + (f'PAKAI (langkah {c2})' if ok13 else 'TETAP v13'))

def _v13g(q, wh, vv, oms, pk, dur):   # AUDIT 29 Sep: susunan v13 umum (oms = daftar anggota Omni)
    pk_on = dur <= MAKS9; kb = 0.88 if pk_on else 1.0
    return G.rover_n([(q, B0[0] * kb), (wh, B0[1] * kb), (vv, B0[2] * kb), (oms, B0[3] * kb)] + ([(pk, 0.12)] if pk_on else []), dur)

if os.environ.get('FTSEG5'):   # U1 (docstring AUDIT 29 Sep)
    assert os.environ.get('PARAKEET') and MAKS9 == 60 and not AB6, 'FTSEG5 = di atas v13'
    TS = float(os.environ['FTSEG5']); du = {}
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        s2 = lambda Hh, f=None: wer({i: Rl[i] for i in ids if f is None or M[i]['fold'] == f}, {i: Hh[i] for i in ids if f is None or M[i]['fold'] == f}) * 100
        Z12 = pan(('wh_es', 'wh_auto')); Z13 = rute(pan6(ln, pk, 0.12), Z12, {i: M[i]['dur'] for i in ids})
        def yt(T):
            out = {}
            for i in ids:
                sg = M[i]['dur'] > T; q = ([H['g_ftseg' if sg else 'g_ft'][i]] + H['nb_ftseg' if sg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
                out[i] = _v13g(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], [O['28' if sg else 'utuh'][i]], [pk[i]], M[i]['dur'])
            return out
        Y60 = yt(60.0); assert all(Y60[i] == Z13[i] for i in ids), f'identitas FTSEG 60 ≠ v13 di {ln} ({sum(Y60[i] != Z13[i] for i in ids)})'
        YT = yt(TS); n = sum(TS < M[i]['dur'] <= 60 for i in ids); du[ln] = (s2(YT) - s2(Z13), s2(YT, 'A') - s2(Z13, 'A'), s2(YT, 'B') - s2(Z13, 'B'))
        print(f'U1 {ln}: klip {TS:g}<dur≤60 = {n}/{len(ids)} · v13 {s2(Z13):.2f} · FTSEG{TS:g} {s2(YT):.2f} · Δ {du[ln][0]:+.2f} (A {du[ln][1]:+.2f} · B {du[ln][2]:+.2f}) · identik {sum(YT[i] == Z13[i] for i in ids)}/{len(ids)}')
    ok1 = du['k4'][0] <= -0.08 and du['k4'][1] < 0 and du['k4'][2] < 0 and du['k8'][0] <= 0.02 and du['k18'][0] <= 0.02
    print(f'VONIS AUDIT U1 (FTSEG {TS:g} di v13): ' + ('PAKAI' if ok1 else 'TETAP v13') + ' · dev (1 klip >45 dtk) TIDAK diukur')

if os.environ.get('OTTA13'):   # U2 (docstring AUDIT 29 Sep)
    assert os.environ.get('PARAKEET') and MAKS9 == 60 and not AB6, 'OTTA13 = di atas v13'
    dt3, ts3 = os.environ['OTTA13'].split(':'); T3 = ts3.split(',')
    OD3 = [tsv(os.path.join(dt3, f'dev_omni_t{t}.tsv'), loop=True) for t in T3]; assert all(i in x for x in OD3 for i in R), 'hyp TTA dev tak lengkap'
    MK3 = float(os.environ.get('OTTA13_MAKS', '0') or 0); ok_d = (lambda dur: not MK3 or dur <= MK3)   # U2b: rute durasi (0 = semua klip = U2)
    if MK3: print(f'U2b: tempo Omni hanya klip ≤ {MK3:g} dtk (POST-HOC dari U2)')
    qd = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    B0d = {i: _v13g(qd(i), WH[i], [VV.get(i, '')], [OM[i]], [PK[cp][i]], D[i]) for i in R}; assert all(B0d[i] == T6[i] for i in R), 'identitas dev ≠ v13'
    N2 = {i: _v13g(qd(i), WH[i], [VV.get(i, '')], [OM[i]] + ([x[i] for x in OD3] if ok_d(D[i]) else []), [PK[cp][i]], D[i]) for i in R}
    d2 = {'dev': w(N2, list(R)) - w(T6, list(R)), 'A': w(N2, L['A']) - w(T6, L['A']), 'B': w(N2, L['B']) - w(T6, L['B'])}
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OL3 = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]; assert all(i in x for x in OL3 for i in ids), f'hyp TTA {ln} tak lengkap'
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        qa = lambda i: ([H['g_ftseg' if M[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
        Z12 = pan(('wh_es', 'wh_auto')); Z13 = rute(pan6(ln, pk, 0.12), Z12, {i: M[i]['dur'] for i in ids})
        Y = {i: _v13g(qa(i), [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], [O['28' if M[i]['dur'] > 60 else 'utuh'][i]] + ([x[i] for x in OL3] if ok_d(M[i]['dur']) else []), [pk[i]], M[i]['dur']) for i in ids}
        d2[ln] = s2(Y) - s2(Z13); print(f'U2 {ln}: v13 {s2(Z13):.2f} · +Omni TTA {s2(Y):.2f} · Δ {d2[ln]:+.2f} · identik v13 {sum(Y[i] == Z13[i] for i in ids)}/{len(ids)}')
    b2_ = bootstrap(dict(R), T6, N2, n_boot=NB)
    print(f'U2 dev155: v13 {w(T6, list(R)):.2f} · +Omni TTA {w(N2, list(R)):.2f} · Δ {d2["dev"]:+.2f} (A {d2["A"]:+.2f} · B {d2["B"]:+.2f}) · CI95 [{b2_["ci95"][0]:+.2f}, {b2_["ci95"][1]:+.2f}]')
    ok2 = d2['dev'] <= -0.08 and d2['A'] < 0 and d2['B'] < 0 and all(d2[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    if MK3: ok2 = ok2 and b2_['ci95'][1] < 0.05 and d2['k8'] == 0 and d2['k18'] == 0; print(f"VONIS AUDIT U2b (Omni TTA ≤{MK3:g} dtk di v13): " + ('PAKAI' if ok2 else 'TETAP v13'))
    print('VONIS AUDIT U2 (Omni TTA di v13): ' + ('PAKAI' if ok2 else 'TETAP v13') + ' · ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d2.items()))

if os.environ.get('FTSEG6') or os.environ.get('OTTA7'):   # U6/U7 (docstring AUDIT 29 Sep) — dasar v14t (butuh OTTA13 + OTTA13_MAKS=60)
    assert os.environ.get('OTTA13') and MK3 == 60, 'U6/U7: dasar = v14t'
    if os.environ.get('OTTA7'):
        d7, t7 = os.environ['OTTA7'].split(':'); T7 = t7.split(',')
        OD7 = [tsv(os.path.join(d7, f'dev_omni_t{t}.tsv'), loop=True) for t in T7]; assert all(i in x for x in OD7 for i in R), 'hyp U7 dev tak lengkap'
        qd7 = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
        X7 = {i: _v13g(qd7(i), WH[i], [VV.get(i, '')], [OM[i]] + ([x[i] for x in OD3] + [x[i] for x in OD7] if D[i] <= 60 else []), [PK[cp][i]], D[i]) for i in R}
        dd7 = {'dev': w(X7, list(R)) - w(N2, list(R)), 'A': w(X7, L['A']) - w(N2, L['A']), 'B': w(X7, L['B']) - w(N2, L['B'])}; b7 = bootstrap(dict(R), N2, X7, n_boot=NB)
    for ln in ('k4',):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OLb = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        OLx = [tsv(os.path.join(d7, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T7] if os.environ.get('OTTA7') else []
        s2 = lambda Hh, f=None: wer({i: Rl[i] for i in ids if f is None or M[i]['fold'] == f}, {i: Hh[i] for i in ids if f is None or M[i]['fold'] == f}) * 100
        def l6(T, extra):
            out = {}
            for i in ids:
                du_ = M[i]['dur']; sg = du_ > T; sh = du_ <= 60
                q = ([H['g_ftseg' if sg else 'g_ft'][i]] + H['nb_ftseg' if sg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
                oms = [O['28' if sg else 'utuh'][i]] + ([x[i] for x in OLb] + ([x[i] for x in OLx] if extra else []) if sh else [])
                out[i] = _v13g(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], oms, [pk[i]], du_)
            return out
        B6 = l6(60.0, False)
        if os.environ.get('FTSEG6'):
            T6s = float(os.environ['FTSEG6']); Y6 = l6(T6s, False); dk = (s2(Y6) - s2(B6), s2(Y6, 'A') - s2(B6, 'A'), s2(Y6, 'B') - s2(B6, 'B'))
            ok6 = dk[0] <= -0.08 and dk[1] < 0 and dk[2] < 0
            print(f'U6 k4 (FTSEG {T6s:g} di atas v14t): v14t {s2(B6):.2f} → {s2(Y6):.2f} · Δ {dk[0]:+.2f} (A {dk[1]:+.2f} · B {dk[2]:+.2f}) · k8/k18 identik (konstruksi)')
            print('VONIS AUDIT U6: ' + ('PAKAI' if ok6 else 'TETAP v14t') + ' · dev (1 klip >45 dtk) tak terukur')
        if os.environ.get('OTTA7'):
            dd7['k4'] = s2(l6(60.0, True)) - s2(B6)
            ok7 = dd7['dev'] <= -0.08 and dd7['A'] < 0 and dd7['B'] < 0 and b7['ci95'][1] < 0.05 and dd7['k4'] <= 0.02
            print(f'U7 (Omni + tempo {T7}): dev v14t {w(N2, list(R)):.2f} → {w(X7, list(R)):.2f} · Δ {dd7["dev"]:+.2f} (A {dd7["A"]:+.2f} · B {dd7["B"]:+.2f}) · CI95 [{b7["ci95"][0]:+.2f}, {b7["ci95"][1]:+.2f}] · k4 {dd7["k4"]:+.2f}')
            print('VONIS AUDIT U7: ' + ('PAKAI' if ok7 else 'TETAP v14t'))

def _v13w(q, wh, vv, oms, pk, dur, b):   # U8: susunan v13 dgn bobot keluarga b (Qwen, Whisper, VV, Omni)
    pk_on = dur <= MAKS9; kb = 0.88 if pk_on else 1.0
    return G.rover_n([(q, b[0] * kb), (wh, b[1] * kb), (vv, b[2] * kb), (oms, b[3] * kb)] + ([(pk, 0.12)] if pk_on else []), dur)

if os.environ.get('BOBOT8'):   # U8 (docstring AUDIT 30 Sep)
    assert os.environ.get('OTTA13') and MK3 == 60, 'U8: dasar = v14t'
    KISI = [(round(1 - wo - ww - 0.08, 4), ww, 0.08, wo) for wo in (0.25, 0.30, 0.35, 0.40) for ww in (0.18, 0.22, 0.26)]
    assert B0 in KISI, 'bobot dasar harus di kisi'
    qd8 = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    om8 = lambda i: [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else [])
    DV = {b: {i: _v13w(qd8(i), WH[i], [VV.get(i, '')], om8(i), [PK[cp][i]], D[i], b) for i in R} for b in KISI}
    assert all(DV[B0][i] == N2[i] for i in R), 'identitas U8 ≠ v14t'
    for b in KISI: print(f'   INFO U8 Q{b[0]:.2f}/W{b[1]:.2f}/V{b[2]:.2f}/O{b[3]:.2f}: dev {w(DV[b], list(R)):.2f} (A {w(DV[b], L["A"]):.2f} · B {w(DV[b], L["B"]):.2f})')
    best8 = {f: min(KISI, key=lambda b: (w(DV[b], L[f]), b != B0)) for f in 'AB'}; p8 = {'A': best8['B'], 'B': best8['A']}
    X8 = {i: DV[p8[F[i]]][i] for i in R}
    d8 = {'dev': w(X8, list(R)) - w(N2, list(R)), 'A': w(X8, L['A']) - w(N2, L['A']), 'B': w(X8, L['B']) - w(N2, L['B'])}; b8 = bootstrap(dict(R), N2, X8, n_boot=NB)
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OL8 = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        def l8(bf):
            out = {}
            for i in ids:
                sg = M[i]['dur'] > 60; q = ([H['g_ftseg' if sg else 'g_ft'][i]] + H['nb_ftseg' if sg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
                oms = [O['28' if sg else 'utuh'][i]] + ([x[i] for x in OL8] if not sg else [])
                out[i] = _v13w(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], oms, [pk[i]], M[i]['dur'], bf(i))
            return out
        d8[ln] = s2(l8(lambda i: p8[M[i]['fold']])) - s2(l8(lambda i: B0))
    print(f'U8 bobot silang (A←{p8["A"]} · B←{p8["B"]}): dev v14t {w(N2, list(R)):.2f} → {w(X8, list(R)):.2f} · Δ {d8["dev"]:+.2f} (A {d8["A"]:+.2f} · B {d8["B"]:+.2f}) · CI95 [{b8["ci95"][0]:+.2f}, {b8["ci95"][1]:+.2f}] · k4 {d8["k4"]:+.2f} · k8 {d8["k8"]:+.2f} · k18 {d8["k18"]:+.2f}')
    ok8 = d8['dev'] <= -0.08 and d8['A'] < 0 and d8['B'] < 0 and b8['ci95'][1] < 0.05 and all(d8[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    print('VONIS AUDIT U8: ' + ('PAKAI' if ok8 else 'TETAP v14t'))

def _rover_np(fams, dur, ti, mg):   # U11: SALINAN grid_v6.rover_n dgn t_ins/margin sebagai parameter (0,5/0 ⇒ persis)
    batas = max(E.JAGA_MIN, E.JAGA_AMBANG * dur); pool, wt = [], []
    for k, fam in enumerate(fams):
        teks, pp = fam[0], fam[1]
        if pp <= 0: continue
        if k == 0:
            qp = [lit_es.pasca(x) for x in teks if x]; f = [lit_es.kata(x) for x in ([x for x in qp if len(x.split()) <= batas] or teks)]
        else:
            f = [lit_es.kata(x) for x in teks if x and len(lit_es.pasca(x).split()) <= batas]
        f = [x for x in f if x]; pool += f; wt += [pp / max(1, len(f))] * len(f)
    if not pool: return ''
    return ' '.join(pool[0]) if len(pool) == 1 else ' '.join(lit_es.rover(pool, wt, mg, ti))
def _v13p(q, wh, vv, oms, pk, dur, ti, mg):
    pk_on = dur <= MAKS9; kb = 0.88 if pk_on else 1.0
    return _rover_np([(q, B0[0] * kb), (wh, B0[1] * kb), (vv, B0[2] * kb), (oms, B0[3] * kb)] + ([(pk, 0.12)] if pk_on else []), dur, ti, mg)

if os.environ.get('ROVER11'):   # U11 (docstring AUDIT 30 Sep)
    assert os.environ.get('OTTA13') and MK3 == 60, 'U11: dasar = v14t'
    K11 = [(ti, mg) for ti in (0.40, 0.45, 0.50, 0.55, 0.60) for mg in (0.0, 0.05, 0.10)]; D11 = (0.50, 0.0)
    qd11 = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    om11 = lambda i: [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else [])
    DV11 = {k: {i: _v13p(qd11(i), WH[i], [VV.get(i, '')], om11(i), [PK[cp][i]], D[i], *k) for i in R} for k in K11}
    assert all(DV11[D11][i] == N2[i] for i in R), 'identitas U11 ≠ v14t'
    for k in K11: print(f'   INFO U11 t_ins {k[0]:.2f} margin {k[1]:.2f}: dev {w(DV11[k], list(R)):.2f} (A {w(DV11[k], L["A"]):.2f} · B {w(DV11[k], L["B"]):.2f})')
    b11 = {f: min(K11, key=lambda k: (w(DV11[k], L[f]), k != D11)) for f in 'AB'}; p11 = {'A': b11['B'], 'B': b11['A']}
    X11 = {i: DV11[p11[F[i]]][i] for i in R}
    d11 = {'dev': w(X11, list(R)) - w(N2, list(R)), 'A': w(X11, L['A']) - w(N2, L['A']), 'B': w(X11, L['B']) - w(N2, L['B'])}; bb11 = bootstrap(dict(R), N2, X11, n_boot=NB)
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OL11 = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        def l11(kf):
            out = {}
            for i in ids:
                sg = M[i]['dur'] > 60; q = ([H['g_ftseg' if sg else 'g_ft'][i]] + H['nb_ftseg' if sg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
                oms = [O['28' if sg else 'utuh'][i]] + ([x[i] for x in OL11] if not sg else [])
                out[i] = _v13p(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], oms, [pk[i]], M[i]['dur'], *kf(i))
            return out
        d11[ln] = s2(l11(lambda i: p11[M[i]['fold']])) - s2(l11(lambda i: D11))
    print(f'U11 ROVER silang (A←{p11["A"]} · B←{p11["B"]}): dev v14t {w(N2, list(R)):.2f} → {w(X11, list(R)):.2f} · Δ {d11["dev"]:+.2f} (A {d11["A"]:+.2f} · B {d11["B"]:+.2f}) · CI95 [{bb11["ci95"][0]:+.2f}, {bb11["ci95"][1]:+.2f}] · k4 {d11["k4"]:+.2f} · k8 {d11["k8"]:+.2f} · k18 {d11["k18"]:+.2f}')
    ok11 = d11['dev'] <= -0.08 and d11['A'] < 0 and d11['B'] < 0 and bb11['ci95'][1] < 0.05 and all(d11[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    print('VONIS AUDIT U11: ' + ('PAKAI' if ok11 else 'TETAP v14t'))

if os.environ.get('GOMNI'):   # U13 (docstring AUDIT 30 Sep) — ganti keluarga Omni v14t
    # 30 Sep 10:40 (klarifikasi JURNAL 10:00, SEBELUM hyp kodek dinilai): env GOMNI_ACUAN=<dir> ⇒ pembanding = kolam v14t dgn keluarga Omni dari <dir>
    #   (kontrol Omni A jalur SAMA = A100), dirakit IDENTIK dgn GOMNI; ambang tak berubah. Tanpa GOMNI_ACUAN = pembanding v14t (perilaku lama PERSIS).
    assert os.environ.get('OTTA13') and MK3 == 60, 'U13: dasar = v14t'
    dg = os.environ['GOMNI']; da = os.environ.get('GOMNI_ACUAN', ''); TG = ('0.95', '1.05')
    qdg = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    # 30 Sep 13:00 (U14, pra-daftar JURNAL): spek = item '+' item, item = dir[@t,t,..] (bawaan @1.00,0.95,1.05); anggota per klip = untuk tiap item,
    #   t1.00 selalu, tempo lain hanya klip ≤60 dtk (unit utuh). Satu dir tanpa '@' = [t1.00, t0.95, t1.05] = perilaku U13 PERSIS.
    def spek(sp):
        out = []
        for it in sp.split('+'):
            d, _, ts = it.partition('@'); out.append((d, ts.split(',') if ts else ['1.00'] + list(TG)))
        return out
    NOVV = os.environ.get('GOMNI_NOVV') == '1'   # 1 Okt (U21): kandidat TANPA VibeVoice (susunan paket tanpa-VV 0,50/0,25/0/0,25); acuan tetap dgn VV
    BNV = (0.50, 0.25, 0.0, 0.25)
    def gdev(sp, nv=False):
        its = [(d, [(t, tsv(os.path.join(d, f'dev_omni_t{t}.tsv'), loop=True)) for t in ts]) for d, ts in spek(sp)]
        assert all(i in x for _, tl in its for _, x in tl for i in R), f'hyp GOMNI dev tak lengkap {sp}'
        om = lambda i: [x[i] for _, tl in its for t, x in tl if t == '1.00' or D[i] <= 60]
        return dict(its[0][1])['1.00'], {i: (_v13w(qdg(i), WH[i], [VV.get(i, '')], om(i), [PK[cp][i]], D[i], BNV) if nv else _v13g(qdg(i), WH[i], [VV.get(i, '')], om(i), [PK[cp][i]], D[i])) for i in R}
    OMg, Xg = gdev(dg, NOVV)
    if da: OMa, Nb = gdev(da)
    else: OMa, Nb = OM, N2
    nama_b = f'acuan {os.path.basename(da.rstrip("/"))}' if da else 'v14t'
    print(f'INFO Omni GOMNI SENDIRI dev: {w({i: lit_es.pasca(OMg[i]) for i in R}, list(R)):.2f} ({nama_b} {w({i: lit_es.pasca(OMa[i]) for i in R}, list(R)):.2f})')
    dg13 = {'dev': w(Xg, list(R)) - w(Nb, list(R)), 'A': w(Xg, L['A']) - w(Nb, L['A']), 'B': w(Xg, L['B']) - w(Nb, L['B'])}; bg = bootstrap(dict(R), Nb, Xg, n_boot=NB)
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OLb = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        def lengan_dir(sp):
            its = [(t, tsv(os.path.join(d, f'omni_{ln}_t{t}.tsv'), loop=True)) for d, ts in spek(sp) for t in ts]
            assert all(i in x for _, x in its for i in ids), f'hyp GOMNI {ln} tak lengkap {sp}'
            return its
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        def lg(d, nv=False):
            its = lengan_dir(d) if d else None; out = {}
            for i in ids:
                sg = M[i]['dur'] > 60; q = ([H['g_ftseg' if sg else 'g_ft'][i]] + H['nb_ftseg' if sg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
                oms = [x[i] for t, x in its if t == '1.00' or not sg] if d else ([O['28' if sg else 'utuh'][i]] + ([x[i] for x in OLb] if not sg else []))
                out[i] = (_v13w(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], oms, [pk[i]], M[i]['dur'], BNV) if nv else _v13g(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], oms, [pk[i]], M[i]['dur']))
            return out
        dg13[ln] = s2(lg(dg, NOVV)) - s2(lg(da or None))
    print(f'U13 GOMNI {dg}: dev {nama_b} {w(Nb, list(R)):.2f} → {w(Xg, list(R)):.2f} · Δ {dg13["dev"]:+.2f} (A {dg13["A"]:+.2f} · B {dg13["B"]:+.2f}) · CI95 [{bg["ci95"][0]:+.2f}, {bg["ci95"][1]:+.2f}] · k4 {dg13["k4"]:+.2f} · k8 {dg13["k8"]:+.2f} · k18 {dg13["k18"]:+.2f}')
    okg = dg13['dev'] <= -0.08 and dg13['A'] < 0 and dg13['B'] < 0 and bg['ci95'][1] < 0.05 and all(dg13[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    print('VONIS AUDIT U13 (run ini): ' + ('LOLOS' if okg else 'TIDAK') + ' · (PAKAI butuh arah dev <0 juga di benih lain)')

if os.environ.get('GQWEN'):   # 1 Okt (GRPO fase 2, pra-daftar grpoft_es.sh) — ganti keluarga Qwen v14t (g+nb r3ft-lipat) dgn hasil GRPO
    # env GQWEN=<dir grpoft_es/<R>> ⇒ kandidat = hyp_{F}_base.tsv + nbest_{F}.tsv (SESUDAH GRPO); acuan = *_pra (SFT yang SAMA, sebelum GRPO) — nb3 r3, Whisper,
    #   VV, Omni+TTA ≤60, Parakeet = v14t persis. Dev saja (lengan butuh dekode r3ft-full-GRPO). Gerbang = gerbang kolam biasa (dev ≤ −0,08 · A<0 · B<0 · CI atas < +0,05).
    assert os.environ.get('OTTA13') and MK3 == 60, 'GQWEN: dasar = v14t'
    dq = os.environ['GQWEN']
    def gq(suf):
        gg = {f: baca_hyp(os.path.join(dq, f'hyp_{f}_base{suf}.tsv')) for f in 'AB'}; nn = {f: E.baca_nbest(os.path.join(dq, f'nbest_{f}{suf}.tsv')) for f in 'AB'}
        assert all(i in gg[F[i]] and i in nn[F[i]] for i in R), f'hyp GQWEN tak lengkap {suf}'
        om = lambda i: [OM[i]] + ([x[i] for x in OD3] if ok_d(D[i]) else [])
        X = {i: _v13g(([gg[F[i]][i]] + nn[F[i]][i])[:9] + nb3[i][:8], WH[i], [VV.get(i, '')], om(i), [PK[cp][i]], D[i]) for i in R}
        return {i: gg[F[i]][i] for i in R}, X
    Gs, Xq = gq(''); Ga, Na = gq('_pra')
    sw = lambda H: w({i: lit_es.pasca(H[i]) for i in R}, list(R))
    print(f'INFO Qwen greedy SENDIRI (+pasca) dev: pra {sw(Ga):.2f} → GRPO {sw(Gs):.2f} · v14t asli kolam {w(N2, list(R)):.2f} · acuan _pra kolam {w(Na, list(R)):.2f}')
    dq1 = {'dev': w(Xq, list(R)) - w(Na, list(R)), 'A': w(Xq, L['A']) - w(Na, L['A']), 'B': w(Xq, L['B']) - w(Na, L['B'])}; bq = bootstrap(dict(R), Na, Xq, n_boot=NB)
    print(f'GQWEN {dq}: dev acuan _pra {w(Na, list(R)):.2f} → GRPO {w(Xq, list(R)):.2f} · Δ {dq1["dev"]:+.2f} (A {dq1["A"]:+.2f} · B {dq1["B"]:+.2f}) · CI95 [{bq["ci95"][0]:+.2f}, {bq["ci95"][1]:+.2f}]')
    okq = dq1['dev'] <= -0.08 and dq1['A'] < 0 and dq1['B'] < 0 and bq['ci95'][1] < 0.05
    print('VONIS GQWEN dev (GRPO keluarga Qwen): ' + ('LOLOS dev → dekode lengan' if okq else 'TIDAK'))
if os.environ.get('QSEED'):   # 1 Okt ±09:30 WIB — PRA-DAFTAR (SEBELUM dijalankan): benih kedua r3ft-lipat (SFT ulang resep sama = *_pra grpoft_es 0910gf) sbg anggota Qwen
    # HIPOTESIS: derau benih SFT ±0,08 (kolam _pra 7,49 vs v14t 7,41) = keragaman yang bisa diserap ROVER. UTAMA = varian c: q = (g+nb)[:5] + (g2+nb2)[:5] + nb3[:8]
    #   (jumlah anggota r3ft 9→10, imbang dua benih). INFO saja: a = (g+nb)[:9] + (g2+nb2)[:9] + nb3[:8] · b = (g+nb)[:9] + [g2] + nb3[:8].
    # LANJUT (latih benih-2 lipatan + dekode lengan) bila c vs v14t: dev ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05. Selain itu DITUTUP.
    assert os.environ.get('OTTA13') and MK3 == 60, 'QSEED: dasar = v14t'
    dq = os.environ['QSEED']
    g2 = {f: baca_hyp(os.path.join(dq, f'hyp_{f}_base_pra.tsv')) for f in 'AB'}; n2 = {f: E.baca_nbest(os.path.join(dq, f'nbest_{f}_pra.tsv')) for f in 'AB'}
    assert all(i in g2[F[i]] and i in n2[F[i]] for i in R), 'hyp QSEED tak lengkap'
    om = lambda i: [OM[i]] + ([x[i] for x in OD3] if ok_d(D[i]) else [])
    s1 = lambda i: [g[F[i]][i]] + nb[F[i]][i]; s2_ = lambda i: [g2[F[i]][i]] + n2[F[i]][i]
    VAR = {'c': lambda i: s1(i)[:5] + s2_(i)[:5] + nb3[i][:8], 'a': lambda i: s1(i)[:9] + s2_(i)[:9] + nb3[i][:8], 'b': lambda i: s1(i)[:9] + [g2[F[i]][i]] + nb3[i][:8]}
    for k, fq in VAR.items():
        X = {i: _v13g(fq(i), WH[i], [VV.get(i, '')], om(i), [PK[cp][i]], D[i]) for i in R}
        dk = {'dev': w(X, list(R)) - w(N2, list(R)), 'A': w(X, L['A']) - w(N2, L['A']), 'B': w(X, L['B']) - w(N2, L['B'])}; bk = bootstrap(dict(R), N2, X, n_boot=NB)
        print(f'QSEED {k}{" (UTAMA)" if k == "c" else " (INFO)"}: dev v14t {w(N2, list(R)):.2f} → {w(X, list(R)):.2f} · Δ {dk["dev"]:+.2f} (A {dk["A"]:+.2f} · B {dk["B"]:+.2f}) · CI95 [{bk["ci95"][0]:+.2f}, {bk["ci95"][1]:+.2f}]')
        if k == 'c': oks = dk['dev'] <= -0.08 and dk['A'] < 0 and dk['B'] < 0 and bk['ci95'][1] < 0.05
    print('VONIS QSEED dev (benih kedua r3ft): ' + ('LOLOS dev → latih benih-2 & dekode lengan' if oks else 'TIDAK'))
if os.environ.get('QTEMPO'):   # U4 (docstring AUDIT 29 Sep)
    assert os.environ.get('OTTA13') and float(os.environ.get('OTTA13_MAKS', '0') or 0) == 60, 'U4: dasar = v14t (OTTA13 + OTTA13_MAKS=60)'
    dq4, tq4 = os.environ['QTEMPO'].split(':'); TQ = tq4.split(',')
    QT = {f: [tsv(os.path.join(dq4, f'hyp_{f}_{t}.tsv')) for t in TQ] for f in 'AB'}
    for f in 'AB': assert all(i in x for x in QT[f] for i in R if F[i] == f), f'hyp tempo lipat {f} tak lengkap'
    for t, k in zip(TQ, range(len(TQ))): print(f'INFO Qwen r3ft-lipat tempo {t} SENDIRI dev: {w({i: lit_es.pasca(QT[F[i]][k][i]) for i in R}, list(R)):.2f}')
    qd4 = lambda i, tempo: ([g[F[i]][i]] + nb[F[i]][i])[:9] + ([x[i] for x in QT[F[i]]] if tempo and D[i] <= 60 else []) + nb3[i][:8]
    omd = lambda i: [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else [])
    V14 = {i: _v13g(qd4(i, False), WH[i], [VV.get(i, '')], omd(i), [PK[cp][i]], D[i]) for i in R}
    assert all(V14[i] == N2[i] for i in R), 'identitas dasar U4 ≠ v14t (U2b)'
    Q4 = {i: _v13g(qd4(i, True), WH[i], [VV.get(i, '')], omd(i), [PK[cp][i]], D[i]) for i in R}
    d4 = {'dev': w(Q4, list(R)) - w(V14, list(R)), 'A': w(Q4, L['A']) - w(V14, L['A']), 'B': w(Q4, L['B']) - w(V14, L['B'])}
    b4 = bootstrap(dict(R), V14, Q4, n_boot=NB)
    print(f'U4 dev155: v14t {w(V14, list(R)):.2f} · +Qwen tempo {TQ} {w(Q4, list(R)):.2f} · Δ {d4["dev"]:+.2f} (A {d4["A"]:+.2f} · B {d4["B"]:+.2f}) · CI95 [{b4["ci95"][0]:+.2f}, {b4["ci95"][1]:+.2f}] · vs v13 {w(Q4, list(R)) - w(T6, list(R)):+.2f}')
    ok4 = d4['dev'] <= -0.08 and d4['A'] < 0 and d4['B'] < 0 and b4['ci95'][1] < 0.05
    print('VONIS AUDIT U4 (Qwen tempo ≤60 dtk di atas v14t): ' + ('PAKAI' if ok4 else 'TETAP v14t') + ' · k4 klip ≤60 dtk TAK terukur')

if os.environ.get('TTA5'):   # U5 (docstring AUDIT 29 Sep)
    assert os.environ.get('OTTA13') and float(os.environ.get('OTTA13_MAKS', '0') or 0) == 60, 'U5: dasar = v14t'
    d5 = os.environ['TTA5']; T5 = ('0.95', '1.05')
    WT = {t: {lg: tsv(os.path.join(d5, f'dev_wt{t}_{lg}.tsv')) for lg in ('es', 'auto')} for t in T5}
    PT = {t: jl(os.path.join(d5, f'dev_pkt{t}.jsonl')) for t in T5}
    for t in T5: assert all(i in WT[t][lg] for i in R for lg in WT[t]) and all(i in PT[t] for i in R), f'hyp TTA dev {t} tak lengkap'
    for t in T5: print(f'INFO tempo {t} SENDIRI dev: Whisper es {w({i: lit_es.pasca(WT[t]["es"][i]) for i in R}, list(R)):.2f} · Parakeet {w({i: lit_es.pasca(PT[t][i]) for i in R}, list(R)):.2f}')
    omd5 = lambda i: [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else [])
    qd5 = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    def dev5(wt, pt):
        return {i: _v13g(qd5(i), WH[i] + ([WT[t][lg][i] for t in T5 for lg in ('es', 'auto')] if wt and D[i] <= 60 else []), [VV.get(i, '')], omd5(i),
                         [PK[cp][i]] + ([PT[t][i] for t in T5] if pt and D[i] <= 60 else []), D[i]) for i in R}
    V14 = dev5(False, False); assert all(V14[i] == N2[i] for i in R), 'identitas dasar U5 ≠ v14t'
    L5 = {}
    for ln in ('k4',):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OL5 = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        WL = {t: {lg: tsv(os.path.join(d5, f'{ln}_wt{t}_{lg}.tsv')) for lg in ('es', 'auto')} for t in T5}; PL = {t: jl(os.path.join(d5, f'{ln}_pkt{t}.jsonl')) for t in T5}
        pend = [i for i in ids if M[i]['dur'] <= 60]; assert all(i in WL[t][lg] and i in PL[t] for i in pend for t in T5 for lg in ('es', 'auto')), 'hyp TTA k4 tak lengkap'
        qa = lambda i: ([H['g_ftseg' if M[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
        def lk(wt, pt):
            out = {}
            for i in ids:
                sh = M[i]['dur'] <= 60
                out[i] = _v13g(qa(i), [H['wh_es'][i], H['wh_auto'][i]] + ([WL[t][lg][i] for t in T5 for lg in ('es', 'auto')] if wt and sh else []), [H['vv'][i]],
                               [O['28' if not sh else 'utuh'][i]] + ([x[i] for x in OL5] if sh else []), [pk[i]] + ([PL[t][i] for t in T5] if pt and sh else []), M[i]['dur'])
            return out
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        L5 = {'base': s2(lk(False, False)), 'a': s2(lk(True, False)), 'b': s2(lk(False, True)), 'ab': s2(lk(True, True))}
    hasil5 = {}
    for nm, (wt, pt) in (('U5a', (True, False)), ('U5b', (False, True)), ('U5ab', (True, True))):
        X = dev5(wt, pt); bb = bootstrap(dict(R), V14, X, n_boot=NB)
        dd = {'dev': w(X, list(R)) - w(V14, list(R)), 'A': w(X, L['A']) - w(V14, L['A']), 'B': w(X, L['B']) - w(V14, L['B']), 'k4': L5[nm[2:]] - L5['base']}
        ok5 = dd['dev'] <= -0.08 and dd['A'] < 0 and dd['B'] < 0 and bb['ci95'][1] < 0.05 and dd['k4'] <= 0.02; hasil5[nm] = ok5
        print(f'{nm}: dev v14t {w(V14, list(R)):.2f} → {w(X, list(R)):.2f} · Δ {dd["dev"]:+.2f} (A {dd["A"]:+.2f} · B {dd["B"]:+.2f}) · CI95 [{bb["ci95"][0]:+.2f}, {bb["ci95"][1]:+.2f}] · k4 {dd["k4"]:+.2f} · gerbang ' + ('LOLOS' if ok5 else 'tidak'))
    pilih = 'U5ab' if all(hasil5.values()) else 'U5a' if hasil5['U5a'] and not hasil5['U5b'] else 'U5b' if hasil5['U5b'] and not hasil5['U5a'] else ('U5a/U5b (U5ab tak lolos: pilih Δ dev terbaik)' if hasil5['U5a'] and hasil5['U5b'] else None)
    print('VONIS AUDIT U5 (TTA keluarga tunggal di atas v14t): ' + (f'PAKAI {pilih}' if pilih else 'TETAP v14t'))

if os.environ.get('EMAS'):   # 1 Okt ±12:40 WIB — PRA-DAFTAR "konfigurasi emas" (perintah user "cek lagi semuanya mungkin ada konfigurasi emas"), ditulis SEBELUM dijalankan.
    # Ruang = kombinasi tuas NOL-ZIP yang dulu diuji SENDIRI-sendiri di atas v14t (hyp sudah ada): o7 Omni tempo 0,90/1,10 (U7, omnitta2) · p2 Omni instruksi kedua t1,00 (U12, omnip2)
    #   · pt Parakeet TTA 0,95/1,05 (U5b) · fs ambang FTSEG 45 (U6; hanya k4) — semua hanya klip ≤60 dtk (k8/k18 IDENTIK menurut konstruksi, tak dihitung).
    #   wt Whisper TTA (U5a) = INFO saja (±4 lintasan Whisper ⇒ melewati anggaran waktu 120 mnt). Qwen tempo (U4) DIKECUALIKAN (kerugian terbukti +0,16).
    # Seleksi SILANG LIPATAN: konfigurasi utk klip lipatan f dipilih di lipatan lawan f' dgn skor = rerata (Δdev_f', Δk4_f') vs v14t (seri ⇒ lebih sedikit tuas, v14t menang).
    # EMAS bila silang-lipat: Δdev ≤ −0,08 · dev A<0 · B<0 · CI95 atas < +0,05 · Δk4 ≤ 0 · DAN kedua lipatan memilih konfigurasi SAMA (= kandidat paket). Selain itu: tak ada konfigurasi emas.
    assert os.environ.get('OTTA13') and MK3 == 60, 'EMAS: dasar = v14t'
    import itertools
    de7, dp2, de5 = os.environ['EMAS'].split(':'); T7 = ('0.90', '1.10'); T5 = ('0.95', '1.05')
    OD7 = [tsv(os.path.join(de7, f'dev_omni_t{t}.tsv'), loop=True) for t in T7]; OP2 = tsv(os.path.join(dp2, 'dev_omni_t1.00.tsv'), loop=True)
    WT = {t: {lg: tsv(os.path.join(de5, f'dev_wt{t}_{lg}.tsv')) for lg in ('es', 'auto')} for t in T5}; PT = {t: jl(os.path.join(de5, f'dev_pkt{t}.jsonl')) for t in T5}
    assert all(i in x for x in OD7 + [OP2] for i in R) and all(i in PT[t] and i in WT[t][lg] for t in T5 for lg in ('es', 'auto') for i in R), 'hyp EMAS dev tak lengkap'
    qde = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    def dev_c(o7, p2, pt, wt):
        out = {}
        for i in R:
            sh = D[i] <= 60
            oms = [OM[i]] + ([x[i] for x in OD3] + ([x[i] for x in OD7] if o7 else []) + ([OP2[i]] if p2 else []) if sh else [])
            out[i] = _v13g(qde(i), WH[i] + ([WT[t][lg][i] for t in T5 for lg in ('es', 'auto')] if wt and sh else []), [VV.get(i, '')], oms,
                           [PK[cp][i]] + ([PT[t][i] for t in T5] if pt and sh else []), D[i])
        return out
    assert all(dev_c(0, 0, 0, 0)[i] == N2[i] for i in R), 'identitas EMAS dev ≠ v14t'
    pan, Rl, ids4, M4 = ARM['k4']; H, O = ARMH['k4']; pk4 = jl(os.path.join(dpk, f'k4_ft{cp}.jsonl'))
    OL3e = [tsv(os.path.join(dt3, f'omni_k4_t{t}.tsv'), loop=True) for t in T3]; OL7 = [tsv(os.path.join(de7, f'omni_k4_t{t}.tsv'), loop=True) for t in T7]
    OLP = tsv(os.path.join(dp2, 'omni_k4_t1.00.tsv'), loop=True)
    WL = {t: {lg: tsv(os.path.join(de5, f'k4_wt{t}_{lg}.tsv')) for lg in ('es', 'auto')} for t in T5}; PL = {t: jl(os.path.join(de5, f'k4_pkt{t}.jsonl')) for t in T5}
    pend = [i for i in ids4 if M4[i]['dur'] <= 60]
    assert all(i in x for x in OL7 + [OLP] for i in pend) and all(i in PL[t] and i in WL[t][lg] for t in T5 for lg in ('es', 'auto') for i in pend), 'hyp EMAS k4 tak lengkap'
    def k4_c(o7, p2, pt, wt, fs):
        T_ = 45.0 if fs else 60.0; out = {}
        for i in ids4:
            du_ = M4[i]['dur']; sg = du_ > T_; sh = du_ <= 60
            q = ([H['g_ftseg' if sg else 'g_ft'][i]] + H['nb_ftseg' if sg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
            oms = [O['28' if sg else 'utuh'][i]] + ([x[i] for x in OL3e] + ([x[i] for x in OL7] if o7 else []) + ([OLP[i]] if p2 else []) if sh else [])
            out[i] = _v13g(q, [H['wh_es'][i], H['wh_auto'][i]] + ([WL[t][lg][i] for t in T5 for lg in ('es', 'auto')] if wt and sh else []), [H['vv'][i]], oms,
                           [pk4[i]] + ([PL[t][i] for t in T5] if pt and sh else []), du_)
        return out
    Y4 = {i: _v13g(([H['g_ftseg' if M4[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M4[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8], [H['wh_es'][i], H['wh_auto'][i]],
                   [H['vv'][i]], [O['28' if M4[i]['dur'] > 60 else 'utuh'][i]] + ([x[i] for x in OL3e] if M4[i]['dur'] <= 60 else []), [pk4[i]], M4[i]['dur']) for i in ids4}
    K40 = k4_c(0, 0, 0, 0, 0); assert all(K40[i] == Y4[i] for i in ids4), 'identitas EMAS k4 ≠ v14t'
    wl = lambda Hh, f=None: wer({i: Rl[i] for i in ids4 if f is None or M4[i]['fold'] == f}, {i: Hh[i] for i in ids4 if f is None or M4[i]['fold'] == f}) * 100
    NAMA = ('o7', 'p2', 'pt', 'wt', 'fs'); TAB = {}; DEVO = {}; K4O = {}
    for c in itertools.product((0, 1), repeat=5):
        o7, p2, pt, wt, fs = c
        if c[:4] not in DEVO: DEVO[c[:4]] = dev_c(o7, p2, pt, wt)
        K4O[c] = k4_c(o7, p2, pt, wt, fs); X = DEVO[c[:4]]
        TAB[c] = {f: (w(X, L[f]) - w(N2, L[f]), wl(K4O[c], f) - wl(K40, f)) for f in 'AB'}
        TAB[c]['semua'] = (w(X, list(R)) - w(N2, list(R)), wl(K4O[c]) - wl(K40))
    nm = lambda c: '+'.join(n for n, b in zip(NAMA, c) if b) or 'v14t'
    print('EMAS TABEL (Δ vs v14t; dev A/B · k4 A/B · dev semua · k4 semua):')
    for c in sorted(TAB, key=lambda c: TAB[c]['semua'][0] + TAB[c]['semua'][1]):
        t = TAB[c]; print(f'  {nm(c):<16} dev A {t["A"][0]:+.2f} B {t["B"][0]:+.2f} · k4 A {t["A"][1]:+.2f} B {t["B"][1]:+.2f} · dev {t["semua"][0]:+.2f} · k4 {t["semua"][1]:+.2f}' + ('  (INFO: wt melewati anggaran waktu)' if c[3] else ''))
    LAYAK = [c for c in TAB if not c[3]]
    pil = {f: min(LAYAK, key=lambda c: ((TAB[c][f2][0] + TAB[c][f2][1]) / 2, sum(c))) for f, f2 in (('A', 'B'), ('B', 'A'))}
    Xs = {i: DEVO[pil[F[i]][:4]][i] for i in R}; Ks = {i: K4O[pil[M4[i]['fold']]][i] for i in ids4}
    ds = {'dev': w(Xs, list(R)) - w(N2, list(R)), 'A': w(Xs, L['A']) - w(N2, L['A']), 'B': w(Xs, L['B']) - w(N2, L['B']), 'k4': wl(Ks) - wl(K40)}; bs = bootstrap(dict(R), N2, Xs, n_boot=NB)
    print(f'EMAS SILANG: A←{nm(pil["A"])} (dipilih di B) · B←{nm(pil["B"])} (dipilih di A) · dev v14t {w(N2, list(R)):.2f} → {w(Xs, list(R)):.2f} · Δ {ds["dev"]:+.2f} (A {ds["A"]:+.2f} · B {ds["B"]:+.2f})'
          f' · CI95 [{bs["ci95"][0]:+.2f}, {bs["ci95"][1]:+.2f}] · k4 Δ {ds["k4"]:+.2f} · k8/k18 identik (konstruksi)')
    oke = ds['dev'] <= -0.08 and ds['A'] < 0 and ds['B'] < 0 and bs['ci95'][1] < 0.05 and ds['k4'] <= 0 and pil['A'] == pil['B']
    print('VONIS EMAS: ' + (f'ADA — konfigurasi {nm(pil["A"])}' if oke else 'TIDAK ADA konfigurasi emas (v14t tetap)'))

if os.environ.get('K6'):   # 1 Okt — PRA-DAFTAR (JURNAL ±14:50, SEBELUM hyp ada): keluarga ke-6 ZS (zsbaru3_es) DI ATAS v14t
    # env K6=<dir>:<tag> ⇒ hyp {dev,k4,k8,k18}_<tag>.jsonl ({id,text}; ringkas_loop). Susunan = v14t (Parakeet ≤60 dtk persis) dgn semua bobot ×(1−w) + keluarga X bobot w.
    # w ∈ {0,06 · 0,10 · 0,14} dipilih SILANG lipatan (Δdev lipatan lawan; seri ⇒ w lebih kecil). LOLOS bila silang: dev ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4/k8/k18 ≤ +0,02.
    assert os.environ.get('OTTA13') and MK3 == 60, 'K6: dasar = v14t'
    dx6, tg6 = os.environ['K6'].split(':'); W6 = (0.06, 0.10, 0.14)
    rl6 = lambda p: {st(d['id']): EO.ringkas_loop(d.get('text', '') or '') for d in map(json.loads, open(p, encoding='utf-8')) if d.get('id')}
    X6 = rl6(os.path.join(dx6, f'dev_{tg6}.jsonl')); assert all(i in X6 for i in R), 'hyp K6 dev tak lengkap'
    def _v14x(q, wh, vv, oms, pk, xx, dur, w6):
        pk_on = dur <= MAKS9; kb = 0.88 if pk_on else 1.0
        fams = [(q, B0[0] * kb), (wh, B0[1] * kb), (vv, B0[2] * kb), (oms, B0[3] * kb)] + ([(pk, 0.12)] if pk_on else [])
        return G.rover_n([(t, p * (1 - w6)) for t, p in fams] + [([xx], w6)], dur)
    q6 = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    om6 = lambda i: [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else [])
    print(f'INFO K6 {tg6} SENDIRI (+pasca) dev: {w({i: lit_es.pasca(X6[i]) for i in R}, list(R)):.2f} (A {w({i: lit_es.pasca(X6[i]) for i in R}, L["A"]):.2f} · B {w({i: lit_es.pasca(X6[i]) for i in R}, L["B"]):.2f})')
    DX = {w6: {i: _v14x(q6(i), WH[i], [VV.get(i, '')], om6(i), [PK[cp][i]], X6[i], D[i], w6) for i in R} for w6 in W6}
    for w6 in W6: print(f'  K6 w={w6:.2f}: dev Δ {w(DX[w6], list(R)) - w(N2, list(R)):+.2f} (A {w(DX[w6], L["A"]) - w(N2, L["A"]):+.2f} · B {w(DX[w6], L["B"]) - w(N2, L["B"]):+.2f})')
    pw6 = {f: min(W6, key=lambda w6: (w(DX[w6], L[f2]) - w(N2, L[f2]), w6)) for f, f2 in (('A', 'B'), ('B', 'A'))}
    Xs6 = {i: DX[pw6[F[i]]][i] for i in R}; b6 = bootstrap(dict(R), N2, Xs6, n_boot=NB)
    d6 = {'dev': w(Xs6, list(R)) - w(N2, list(R)), 'A': w(Xs6, L['A']) - w(N2, L['A']), 'B': w(Xs6, L['B']) - w(N2, L['B'])}
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl')); XL = rl6(os.path.join(dx6, f'{ln}_{tg6}.jsonl'))
        assert all(i in XL for i in ids), f'hyp K6 {ln} tak lengkap'
        OLk = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        def y6(w6):
            out = {}
            for i in ids:
                du_ = M[i]['dur']; sg = du_ > 60
                q = ([H['g_ftseg' if sg else 'g_ft'][i]] + H['nb_ftseg' if sg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
                oms = [O['28' if sg else 'utuh'][i]] + ([x[i] for x in OLk] if not sg else [])
                out[i] = _v13g(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], oms, [pk[i]], du_) if w6 is None else _v14x(q, [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], oms, [pk[i]], XL[i], du_, w6)
            return out
        s6 = lambda Hh, f=None: wer({i: Rl[i] for i in ids if f is None or M[i]['fold'] == f}, {i: Hh[i] for i in ids if f is None or M[i]['fold'] == f}) * 100
        Yb = y6(None); Yw = {w6: y6(w6) for w6 in set(pw6.values())}; Ys = {i: Yw[pw6[M[i]['fold']]][i] for i in ids}
        d6[ln] = s6(Ys) - s6(Yb); print(f'  K6 {ln}: v14t {s6(Yb):.2f} → {s6(Ys):.2f} · Δ {d6[ln]:+.2f} · X sendiri {s6({i: lit_es.pasca(XL[i]) for i in ids}):.2f}')
    print(f'K6 {tg6} SILANG (A←w{pw6["A"]:.2f} · B←w{pw6["B"]:.2f}): dev v14t {w(N2, list(R)):.2f} → {w(Xs6, list(R)):.2f} · Δ {d6["dev"]:+.2f} (A {d6["A"]:+.2f} · B {d6["B"]:+.2f})'
          f' · CI95 [{b6["ci95"][0]:+.2f}, {b6["ci95"][1]:+.2f}] · k4 {d6["k4"]:+.2f} · k8 {d6["k8"]:+.2f} · k18 {d6["k18"]:+.2f}')
    ok6 = d6['dev'] <= -0.08 and d6['A'] < 0 and d6['B'] < 0 and b6['ci95'][1] < 0.05 and all(d6[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    print(f'VONIS K6 {tg6} (keluarga ke-6 di atas v14t): ' + ('LOLOS' if ok6 else 'TIDAK'))

if os.environ.get('QWEN_LANG'):
    assert BASIS, 'QWEN_LANG butuh BASIS=450 (pembanding v12)'
    dq = os.environ['QWEN_LANG']; QD = {t: tsv(os.path.join(dq, f'dev_q{t}.tsv')) for t in ('es', 'en')}
    for t in QD: assert all(i in QD[t] for i in R), f'dev_q{t} tak lengkap'
    for t in QD: print(f'INFO Qwen r3ft-LIPAT paksa {t} SENDIRI dev: {w({i: lit_es.pasca(QD[t][i]) for i in R}, list(R)):.2f}')
    WHq = {i: list(P[i]['wh']) for i in R}
    def kq(i, ex, sendiri=0.0):
        q = ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]; b = B0
        if sendiri: k = 1 - sendiri; b = tuple(x * k for x in B0); return G.rover_n([(q, b[0]), (WHq[i], b[1]), ([VV.get(i, '')], b[2]), ([OM[i]], b[3]), (ex, sendiri)], D[i])
        return G.rover_n([(q + ex, b[0]), (WHq[i], b[1]), ([VV.get(i, '')], b[2]), ([OM[i]], b[3])], D[i])
    V12q = {i: kq(i, []) for i in R}; T10 = {i: kq(i, [QD['es'][i], QD['en'][i]]) for i in R}
    d10 = {'dev': w(T10, list(R)) - w(V12q, list(R))}; d10.update({f: w(T10, L[f]) - w(V12q, L[f]) for f in 'AB'})
    for nm, ex, sd in (('es saja', ['es'], 0), ('en saja', ['en'], 0), ('keluarga sendiri 0,10', ['es', 'en'], 0.10)):
        Tx = {i: kq(i, [QD[t][i] for t in ex], sd) for i in R}; print(f'   INFO dev {nm}: Δ {w(Tx, list(R)) - w(V12q, list(R)):+.2f}')
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]
        QL = {t: tsv(os.path.join(dq, f'{ln}_q{t}.tsv')) for t in ('es', 'en')}; assert all(i in QL[t] for t in QL for i in ids), f'{ln} q tak lengkap'
        def pq(ex_fn, sendiri=0.0, H=H, O=O, M=M, ids=ids):
            out = {}
            for i in ids:
                seg = M[i]['dur'] > 60; q = ([H['g_ftseg' if seg else 'g_ft'][i]] + H['nb_ftseg' if seg else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]; ex = ex_fn(i)
                if sendiri:
                    k = 1 - sendiri; b = tuple(x * k for x in B0)
                    out[i] = G.rover_n([(q, b[0]), ([H['wh_es'][i], H['wh_auto'][i]], b[1]), ([H['vv'][i]], b[2]), ([O['28' if seg else 'utuh'][i]], b[3]), (ex, sendiri)], M[i]['dur'])
                else:
                    out[i] = G.rover_n([(q + ex, B0[0]), ([H['wh_es'][i], H['wh_auto'][i]], B0[1]), ([H['vv'][i]], B0[2]), ([O['28' if seg else 'utuh'][i]], B0[3])], M[i]['dur'])
            return out
        s2 = lambda Hh, f=None: wer({i: Rl[i] for i in ids if f is None or M[i]['fold'] == f}, {i: Hh[i] for i in ids if f is None or M[i]['fold'] == f}) * 100
        Z = pan(('wh_es', 'wh_auto')); Zb = pq(lambda i: []); assert all(Zb[i] == Z[i] for i in ids), f'{ln}: rakit ulang v12 tak identik'
        Zq = pq(lambda i: [QL['es'][i], QL['en'][i]]); d10[ln] = s2(Zq) - s2(Z)
        print(f'{ln}: v12 {s2(Z):.2f} · +Qwen paksa es/en {s2(Zq):.2f} · Δ {d10[ln]:+.2f} (A {s2(Zq, "A") - s2(Z, "A"):+.2f} · B {s2(Zq, "B") - s2(Z, "B"):+.2f})'
              f' · sendiri es {s2({i: lit_es.pasca(QL["es"][i]) for i in ids}):.2f} · en {s2({i: lit_es.pasca(QL["en"][i]) for i in ids}):.2f}')
        print(f'   INFO {ln} keluarga sendiri 0,10: Δ {s2(pq(lambda i: [QL["es"][i], QL["en"][i]], 0.10)) - s2(Z):+.2f}')
    b10 = bootstrap(dict(R), V12q, T10, n_boot=NB)
    print(f'dev155: v12 {w(V12q, list(R)):.2f} · +Qwen paksa es/en {w(T10, list(R)):.2f} · Δ {d10["dev"]:+.2f} (A {d10["A"]:+.2f} · B {d10["B"]:+.2f}) · CI95 [{b10["ci95"][0]:+.2f}, {b10["ci95"][1]:+.2f}]')
    rl = sum(d10[k] for k in ('k4', 'k8', 'k18')) / 3
    ok10 = d10['dev'] <= -0.10 and d10['A'] < 0 and d10['B'] < 0 and all(d10[k] <= 0 for k in ('k4', 'k8', 'k18')) and rl <= -0.10
    print('QWEN PAKSA BAHASA vs v12: ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d10.items()) + f' · rerata lengan {rl:+.2f}')
    print('VONIS PRA-DAFTAR 10 (Qwen paksa bahasa es/en): ' + ('PAKAI' if ok10 else 'TETAP v12'))

if os.environ.get('WH_POTONG'):
    assert BASIS, 'WH_POTONG butuh BASIS=450'
    dwp, tgp = os.environ['WH_POTONG'].split(':'); d11 = {}
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]
        s2 = lambda Hh, f=None: wer({i: Rl[i] for i in ids if f is None or M[i]['fold'] == f}, {i: Hh[i] for i in ids if f is None or M[i]['fold'] == f}) * 100
        Z = pan(('wh_es', 'wh_auto'))
        WP = {lg: tsv(os.path.join(dwp, f'{ln}_{tgp}p_{lg}.tsv')) for lg in ('es', 'auto')}; assert all(i in WP[lg] for lg in WP for i in ids), f'{ln} potong tak lengkap'
        H['wh_es_p'] = {i: (WP['es'][i] if M[i]['dur'] > 60 else H['wh_es'][i]) for i in ids}; H['wh_auto_p'] = {i: (WP['auto'][i] if M[i]['dur'] > 60 else H['wh_auto'][i]) for i in ids}
        Zp = pan(('wh_es_p', 'wh_auto_p')); d11[ln] = s2(Zp) - s2(Z)
        n60 = sum(M[i]['dur'] > 60 for i in ids)
        print(f'{ln}: v12 {s2(Z):.2f} · Whisper potong 28 dtk (>60 dtk: {n60}/{len(ids)} klip) {s2(Zp):.2f} · Δ {d11[ln]:+.2f} (A {s2(Zp, "A") - s2(Z, "A"):+.2f} · B {s2(Zp, "B") - s2(Z, "B"):+.2f})'
              f' · Whisper es sendiri utuh {s2({i: lit_es.pasca(H["wh_es"][i]) for i in ids}):.2f} → potong {s2({i: lit_es.pasca(H["wh_es_p"][i]) for i in ids}):.2f}')
    rl = sum(d11.values()) / 3; ok11 = all(v <= 0 for v in d11.values()) and rl <= -0.05
    print('WHISPER POTONG vs v12: ' + ' · '.join(f'{k} {v:+.2f}' for k, v in d11.items()) + f' · rerata {rl:+.2f}')
    print('VONIS PRA-DAFTAR 11 (Whisper-FT potong 28 dtk utk klip >60 dtk): ' + ('PAKAI' if ok11 else 'TETAP v12'))

if os.environ.get('U15'):   # U15 (pra-daftar JURNAL 30 Sep ±16:15; dari analisis galat v14t 1520ag) — dasar v14t
    # a = ROVER huruf-bebas: suara/penjajaran/poros pada bentuk huruf-kecil; bentuk huruf tiap kata keluaran = bentuk berbobot terbanyak
    #     di kolam klip itu (bobot anggota ROVER). c = buang token pengisi (daftar tetap analisis_galat_v14t.PENGISI) dari keluaran akhir.
    # PAKAI bila dev ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4/k8/k18 masing-masing ≤ +0,02. Identitas: ROVER asli = v14t (assert).
    assert os.environ.get('OTTA13') and MK3 == 60, 'U15: dasar = v14t'
    import analisis_galat_v14t as AG
    rover_asli = lit_es.rover
    def rover_ci(pool, wt, margin=0.0, t_ins=0.5, abstain=None):
        bentuk = collections.defaultdict(collections.Counter)
        for p, w_ in zip(pool, wt):
            for x in p: bentuk[x.lower()][x] += w_
        out = rover_asli([[x.lower() for x in p] for p in pool], wt, margin, t_ins, abstain)
        return [max(bentuk[x].items(), key=lambda kv: (kv[1], kv[0] == x))[0] if bentuk.get(x) else x for x in out]
    buang = lambda t: ' '.join(x for x in t.split() if x.lower().strip('.,?!') not in AG.PENGISI)
    qd15 = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    def dev15(ci):
        lit_es.rover = rover_ci if ci else rover_asli
        try: return {i: _v13g(qd15(i), WH[i], [VV.get(i, '')], [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else []), [PK[cp][i]], D[i]) for i in R}
        finally: lit_es.rover = rover_asli
    V0 = dev15(False); assert all(V0[i] == N2[i] for i in R), 'identitas U15 ≠ v14t'
    V15 = {'a': dev15(True)}; V15['c'] = {i: buang(V0[i]) for i in R}; V15['ac'] = {i: buang(V15['a'][i]) for i in R}
    L15 = {}
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OL15 = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        qa15 = lambda i: ([H['g_ftseg' if M[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
        def lg15(ci):
            lit_es.rover = rover_ci if ci else rover_asli
            try: return {i: _v13g(qa15(i), [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], [O['28' if M[i]['dur'] > 60 else 'utuh'][i]] + ([x[i] for x in OL15] if M[i]['dur'] <= 60 else []), [pk[i]], M[i]['dur']) for i in ids}
            finally: lit_es.rover = rover_asli
        Y0 = lg15(False); Ya = lg15(True); s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        L15[ln] = {'a': s2(Ya) - s2(Y0), 'c': s2({i: buang(Y0[i]) for i in ids}) - s2(Y0), 'ac': s2({i: buang(Ya[i]) for i in ids}) - s2(Y0)}
    for v in ('a', 'c', 'ac'):
        X = V15[v]; dd = {'dev': w(X, list(R)) - w(N2, list(R)), 'A': w(X, L['A']) - w(N2, L['A']), 'B': w(X, L['B']) - w(N2, L['B'])}; bb = bootstrap(dict(R), N2, X, n_boot=NB)
        ok = dd['dev'] <= -0.08 and dd['A'] < 0 and dd['B'] < 0 and bb['ci95'][1] < 0.05 and all(L15[ln][v] <= 0.02 for ln in ('k4', 'k8', 'k18'))
        print(f'U15{v}: dev v14t {w(N2, list(R)):.2f} → {w(X, list(R)):.2f} · Δ {dd["dev"]:+.2f} (A {dd["A"]:+.2f} · B {dd["B"]:+.2f}) · CI95 [{bb["ci95"][0]:+.2f}, {bb["ci95"][1]:+.2f}] · '
              + ' · '.join(f'{ln} {L15[ln][v]:+.2f}' for ln in ('k4', 'k8', 'k18')) + f' · berubah {sum(X[i] != N2[i] for i in R)}/155 · huruf-kecil dev {100 * wer(dict(R), X, True):.2f}')
        print(f'VONIS U15{v}: ' + ('PAKAI' if ok else 'TETAP v14t'))

def _v13s(q, wh, vv, oms, pk, dur, sk):   # U17: di pita 20<dur≤60 bobot Qwen ×sk, sisanya dibagi rata ke Whisper & Parakeet; di luar pita = _v13g PERSIS
    if not (20 < dur <= MAKS9) or sk == 1.0: return _v13g(q, wh, vv, oms, pk, dur)
    kb = 0.88; ex = B0[0] * kb * (1 - sk)
    return G.rover_n([(q, B0[0] * kb * sk), (wh, B0[1] * kb + ex / 2), (vv, B0[2] * kb), (oms, B0[3] * kb), (pk, 0.12 + ex / 2)], dur)

if os.environ.get('U17'):   # U17 (pra-daftar JURNAL 30 Sep ±20:05; dari DUMP v14t: pita 20–60 dtk Qwen 13,11 · Parakeet 9,37 · Whisper 10,09 · v14t 9,17)
    # Kisi sk ∈ {1, 0,75, 0,5, 0,25}; pemilihan SILANG-LIPAT (sk terbaik di klip pita lipatan A dipakai utk B & sebaliknya); lengan k4 (unit utuh ≤60)
    # memakai sk terbaik di seluruh dev (k8/k18 = unit >60 ⇒ identik). PAKAI bila dev ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4 ≤ +0,02 (k8/k18 identik).
    assert os.environ.get('OTTA13') and MK3 == 60 and MAKS9 == 60, 'U17: dasar = v14t'
    K17 = (1.0, 0.75, 0.5, 0.25)
    qd17 = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    om17 = lambda i: [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else [])
    DV17 = {k: {i: _v13s(qd17(i), WH[i], [VV.get(i, '')], om17(i), [PK[cp][i]], D[i], k) for i in R} for k in K17}
    assert all(DV17[1.0][i] == N2[i] for i in R), 'identitas U17 ≠ v14t'
    pita = [i for i in R if 20 < D[i] <= 60]
    for k in K17: print(f'   INFO U17 sk {k:.2f}: dev {w(DV17[k], list(R)):.2f} · pita20–60 {w(DV17[k], pita):.2f} (A {w(DV17[k], [i for i in pita if F[i] == "A"]):.2f} · B {w(DV17[k], [i for i in pita if F[i] == "B"]):.2f})')
    b17 = {f: min(K17, key=lambda k: (w(DV17[k], [i for i in pita if F[i] == f]), k != 1.0)) for f in 'AB'}; p17 = {'A': b17['B'], 'B': b17['A']}
    X17 = {i: DV17[p17[F[i]]][i] for i in R}; kd = min(K17, key=lambda k: (w(DV17[k], pita), k != 1.0))
    d17 = {'dev': w(X17, list(R)) - w(N2, list(R)), 'A': w(X17, L['A']) - w(N2, L['A']), 'B': w(X17, L['B']) - w(N2, L['B'])}; bb17 = bootstrap(dict(R), N2, X17, n_boot=NB)
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OL17 = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        qa17 = lambda i: ([H['g_ftseg' if M[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
        yy = lambda k: {i: _v13s(qa17(i), [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], [O['28' if M[i]['dur'] > 60 else 'utuh'][i]] + ([x[i] for x in OL17] if M[i]['dur'] <= 60 else []), [pk[i]], M[i]['dur'], k) for i in ids}
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        Y0, Yk = yy(1.0), yy(kd); d17[ln] = s2(Yk) - s2(Y0)
        print(f'   U17 {ln}: unit pita 20–60 {sum(1 for i in ids if 20 < M[i]["dur"] <= 60)}/{len(ids)} · sk {kd} Δ {d17[ln]:+.2f}')
    ok17 = d17['dev'] <= -0.08 and d17['A'] < 0 and d17['B'] < 0 and bb17['ci95'][1] < 0.05 and all(d17[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    print(f'U17 silang (A←{p17["A"]} · B←{p17["B"]}; lengan sk {kd}): dev v14t {w(N2, list(R)):.2f} → {w(X17, list(R)):.2f} · Δ {d17["dev"]:+.2f} (A {d17["A"]:+.2f} · B {d17["B"]:+.2f}) · CI95 [{bb17["ci95"][0]:+.2f}, {bb17["ci95"][1]:+.2f}] · k4 {d17["k4"]:+.2f} · k8 {d17["k8"]:+.2f} · k18 {d17["k18"]:+.2f}')
    print('VONIS U17: ' + ('PAKAI' if ok17 else 'TETAP v14t'))

if os.environ.get('WHDUP'):   # U19 (pra-daftar JURNAL 30 Sep ±23:10): lintasan whisper_auto = duplikat whisper_es? ⇒ v14t TANPA whisper_auto harus IDENTIK
    assert os.environ.get('OTTA13') and MK3 == 60, 'WHDUP: dasar = v14t'
    qdw = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    Xw = {i: _v13g(qdw(i), WH[i][:1], [VV.get(i, '')], [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else []), [PK[cp][i]], D[i]) for i in R}
    print(f'WHDUP dev: teks es==auto {sum(WH[i][0] == WH[i][1] for i in R)}/155 · keluaran identik tanpa auto {sum(Xw[i] == N2[i] for i in R)}/155 · dev {w(N2, list(R)):.2f} → {w(Xw, list(R)):.2f}')
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OLw = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        qaw = lambda i: ([H['g_ftseg' if M[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
        yw = lambda whs: {i: _v13g(qaw(i), whs(i), [H['vv'][i]], [O['28' if M[i]['dur'] > 60 else 'utuh'][i]] + ([x[i] for x in OLw] if M[i]['dur'] <= 60 else []), [pk[i]], M[i]['dur']) for i in ids}
        A2, A1 = yw(lambda i: [H['wh_es'][i], H['wh_auto'][i]]), yw(lambda i: [H['wh_es'][i]])
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        print(f'WHDUP {ln}: teks es==auto {sum(H["wh_es"][i] == H["wh_auto"][i] for i in ids)}/{len(ids)} · identik {sum(A1[i] == A2[i] for i in ids)}/{len(ids)} · Δ {s2(A1) - s2(A2):+.2f}')
    print('VONIS WHDUP: selesai')

if os.environ.get('PK2'):   # U20 (pra-daftar JURNAL 1 Okt ±03:15): Parakeet-FT BENIH 2 (parakeetft_es 2000s2, jalur runtime rtp500) sbg suara KEDUA keluarga Parakeet
    # (klip ≤60 dtk; bobot keluarga 0,12 tetap, dibagi 2). Dasar v14t. PAKAI bila dev ≤ −0,08 · A<0 · B<0 · CI95 atas < +0,05 · k4/k8/k18 ≤ +0,02 (k8/k18 >60 ⇒ identik).
    assert os.environ.get('OTTA13') and MK3 == 60 and MAKS9 == 60, 'U20: dasar = v14t'
    d20 = os.environ['PK2']; P2 = jl(os.path.join(d20, 'dev_ft500.jsonl')); assert all(i in P2 for i in R), 'hyp PK2 dev tak lengkap'
    print(f'INFO Parakeet benih 2 SENDIRI dev: {w({i: P2[i] for i in R}, list(R)):.2f} (benih 1 {w({i: PK[cp][i] for i in R}, list(R)):.2f}) · identik {sum(P2[i] == PK[cp][i] for i in R)}/155')
    q20 = lambda i: ([g[F[i]][i]] + nb[F[i]][i])[:9] + nb3[i][:8]
    X20 = {i: _v13g(q20(i), WH[i], [VV.get(i, '')], [OM[i]] + ([x[i] for x in OD3] if D[i] <= 60 else []), [PK[cp][i], P2[i]], D[i]) for i in R}
    dd20 = {'dev': w(X20, list(R)) - w(N2, list(R)), 'A': w(X20, L['A']) - w(N2, L['A']), 'B': w(X20, L['B']) - w(N2, L['B'])}; b20 = bootstrap(dict(R), N2, X20, n_boot=NB)
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl')); p2 = jl(os.path.join(d20, f'{ln}_ft500.jsonl'))
        OL20 = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        qa20 = lambda i: ([H['g_ftseg' if M[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
        yy20 = lambda two: {i: _v13g(qa20(i), [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], [O['28' if M[i]['dur'] > 60 else 'utuh'][i]] + ([x[i] for x in OL20] if M[i]['dur'] <= 60 else []), [pk[i], p2[i]] if two else [pk[i]], M[i]['dur']) for i in ids}
        s2 = lambda Hh: wer({i: Rl[i] for i in ids}, {i: Hh[i] for i in ids}) * 100
        dd20[ln] = s2(yy20(True)) - s2(yy20(False))
    ok20 = dd20['dev'] <= -0.08 and dd20['A'] < 0 and dd20['B'] < 0 and b20['ci95'][1] < 0.05 and all(dd20[k] <= 0.02 for k in ('k4', 'k8', 'k18'))
    print(f'U20 Parakeet 2 benih: dev v14t {w(N2, list(R)):.2f} → {w(X20, list(R)):.2f} · Δ {dd20["dev"]:+.2f} (A {dd20["A"]:+.2f} · B {dd20["B"]:+.2f}) · CI95 [{b20["ci95"][0]:+.2f}, {b20["ci95"][1]:+.2f}] · k4 {dd20["k4"]:+.2f} · k8 {dd20["k8"]:+.2f} · k18 {dd20["k18"]:+.2f}')
    print('VONIS U20: ' + ('PAKAI' if ok20 else 'TETAP v14t'))

if os.environ.get('DUMP'):   # 30 Sep: simpan keluaran v14t (dev + lengan) + anggota dev + rujukan + meta ⇒ analisis statistik lokal cepat (berkas TIDAK dibuka manusia/asisten)
    assert os.environ.get('OTTA13') and MK3 == 60, 'DUMP: dasar = v14t'
    dd_ = os.environ['DUMP']; os.makedirs(dd_, exist_ok=True); ps = lit_es.pasca
    def tulis(nama, Hh, ids):
        with open(os.path.join(dd_, nama), 'w', encoding='utf-8') as f:
            for i in ids: f.write(f"{i}\t{Hh.get(i, '')}\n")
    tulis('dev_v14t.tsv', N2, list(R)); tulis('dev_ref.tsv', R, list(R))
    for nm, Hh in {'qwen_g': {i: g[F[i]][i] for i in R}, 'whisper_es': {i: WH[i][0] for i in R}, 'whisper_auto': {i: WH[i][1] for i in R}, 'vibevoice': {i: VV.get(i, '') for i in R},
                   'omni': OM, 'parakeet': PK[cp]}.items():
        tulis(f'dev_{nm}.tsv', {i: ps(Hh[i]) for i in R}, list(R))
    meta = {'dev': {i: {'fold': F[i], 'dur': D[i]} for i in R}}
    for ln in ('k4', 'k8', 'k18'):
        pan, Rl, ids, M = ARM[ln]; H, O = ARMH[ln]; pk = jl(os.path.join(dpk, f'{ln}_ft{cp}.jsonl'))
        OLd = [tsv(os.path.join(dt3, f'omni_{ln}_t{t}.tsv'), loop=True) for t in T3]
        qad = lambda i: ([H['g_ftseg' if M[i]['dur'] > 60 else 'g_ft'][i]] + H['nb_ftseg' if M[i]['dur'] > 60 else 'nb_ft'][i])[:9] + H['nb_r3'][i][:8]
        Yd = {i: _v13g(qad(i), [H['wh_es'][i], H['wh_auto'][i]], [H['vv'][i]], [O['28' if M[i]['dur'] > 60 else 'utuh'][i]] + ([x[i] for x in OLd] if M[i]['dur'] <= 60 else []), [pk[i]], M[i]['dur']) for i in ids}
        tulis(f'{ln}_v14t.tsv', Yd, ids); tulis(f'{ln}_ref.tsv', Rl, ids); meta[ln] = {i: {'fold': M[i]['fold'], 'dur': M[i]['dur']} for i in ids}
        print(f'DUMP {ln}: {len(ids)} unit · v14t {100 * wer({i: Rl[i] for i in ids}, Yd) :.2f}')
    json.dump(meta, open(os.path.join(dd_, 'meta.json'), 'w'))
    print(f'DUMP dev: 155 klip · v14t {w(N2, list(R)):.2f} (harus 7,41) · berkas {len(os.listdir(dd_))}')
    print('VONIS DUMP: selesai')

if os.environ.get('ANALISIS'):   # 30 Sep: analisis galat v14t (HANYA statistik; harness/analisis_galat_v14t.py) — tak mengubah vonis apa pun
    assert os.environ.get('OTTA13') and MK3 == 60, 'ANALISIS: dasar = v14t'
    import analisis_galat_v14t as AG
    ps = lit_es.pasca
    AG.jalan(R, N2, D, F, {'Qwen-g': {i: ps(g[F[i]][i]) for i in R}, 'Whisper-FT': {i: ps(WH[i][0]) for i in R}, 'VibeVoice': {i: ps(VV.get(i, '')) for i in R},
                            'Omni': {i: ps(OM[i]) for i in R}, 'Parakeet': {i: ps(PK[cp][i]) for i in R}}, os.environ['ANALISIS'])
