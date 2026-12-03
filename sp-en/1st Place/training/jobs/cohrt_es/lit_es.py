"""lit_es — pustaka mandiri (stdlib saja) untuk paket submisi es-en: normalisasi resmi (salinan verbatim score.py runtime, md5 ec90c1e9),
ensemble wasit-blok, TTA-vote, pasca-proses ejaan. Semua operasi pada token normalize_text (kapital dipertahankan) → keluaran = teks
ternormalisasi (loss-free untuk juri). Diukur 5 Sep 2026 di devset 155 klip: r2 12,37 → 10,09 (harness/rakit_es.py + pasca_es.py)."""
import difflib, re
from collections import Counter


def _lowercase_sentence_initial(match):
    delimiter, first, second = match.group(1), match.group(2), match.group(3)
    if first.isupper() and not (second and second.isupper()):
        first = first.lower()
    return delimiter + first + second


def normalize_text(text):
    BRACKETED = re.compile(r"\[[^\]]+\]")
    UNINTELLIGIBLE_PAREN = re.compile(r"\(\?+\)")
    WORD_PAREN = re.compile(r"\(([^()]*)\)")
    PUNCTUATION_OTHER = re.compile('[¿¡";:]+')
    COMMA = re.compile(",+")
    SENTENCE_INITIAL = re.compile(r"(^\s*|[.!?—]\s*)([^\W\d_])([^\W\d_]?)")
    SENTENCE_END = re.compile("[!?]+")
    MULTISPACE = re.compile("  +")
    text = text.replace("~", "")
    text = re.sub(BRACKETED, " ", text)
    text = re.sub(UNINTELLIGIBLE_PAREN, " ", text)
    text = re.sub(WORD_PAREN, r"\1", text)
    text = text.replace("#x27;", "'")
    text = re.sub(PUNCTUATION_OTHER, " ", text)
    text = re.sub(SENTENCE_INITIAL, _lowercase_sentence_initial, text)
    text = text.replace("—", ", ")
    text = re.sub(COMMA, " ", text)
    text = re.sub(SENTENCE_END, " ", text)
    text = text.replace("...", "!ELLIPSIS!").replace(".", " ").replace("!ELLIPSIS!", "...")
    while " ... " in text:
        text = text.replace(" ... ", " ")
    text = re.sub(MULTISPACE, " ", text)
    return text


def tok(t): return normalize_text(t).split()
def low(ws): return [w.lower() for w in ws]


def edit(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)]


def wasit_blok_1(tb, ta, hakim_teks):
    """satu klip: base tb, alternatif ta, hakim = daftar teks. Blok beda (difflib, lowercase) diganti bila total jarak ke hakim turun (greedy dari belakang)."""
    hb, ha = tok(tb), tok(ta); hj = [low(tok(j)) for j in hakim_teks]; kal = list(hb)
    if ha and low(hb) != low(ha):
        sm = difflib.SequenceMatcher(a=low(hb), b=low(ha), autojunk=False)
        for tag, i1, i2, j1, j2 in reversed([op for op in sm.get_opcodes() if op[0] != 'equal']):
            kini = sum(edit(x, low(kal)) for x in hj); uji = kal[:i1] + ha[j1:j2] + kal[i2:]
            if sum(edit(x, low(uji)) for x in hj) < kini: kal = uji
    return ' '.join(kal)


def tta_vote_1(tb, varian_teks, min_suara=3):
    """satu klip: blok base diganti bila >= min_suara varian mengusulkan pengganti yang SAMA (ketat)."""
    hb = tok(tb); usul = Counter()
    for v in varian_teks:
        hv = tok(v); sm = difflib.SequenceMatcher(a=low(hb), b=low(hv), autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != 'equal': usul[((i1, i2), ' '.join(hv[j1:j2]))] += 1
    lolos = {}
    for (span, t), c in usul.items():
        if c >= min_suara and (span not in lolos or c > lolos[span][1]): lolos[span] = (t, c)
    kal = list(hb)
    for (i1, i2), (t, _) in sorted(lolos.items(), reverse=True): kal[i1:i2] = t.split()
    return ' '.join(kal)


_PETA = {'gonna': 'going to', 'wanna': 'want to', 'kinda': 'kind of', 'gotta': 'got to', 'o_k': 'okay', 'o_kay': 'okay', 'ok': 'okay',
         'ah': 'uh', 'hmm': 'mm', 'er': 'eh'}   # ATURAN_AKTIF pasca_es.py 5 Sep (gonna,wanna,o_k,ok,filler); garis_bawah & super DITOLAK terukur


def pasca(t):
    out = []
    for w in t.split():
        m = re.match(r"^([^\w]*)(.+?)([^\w]*)$", w, re.U)
        if not m: out.append(w); continue
        pre, inti, suf = m.groups(); g = _PETA.get(inti.lower())
        if g is None: out.append(w); continue
        if inti[0].isupper(): g = g[0].upper() + g[1:]
        out.append(pre + g + suf)
    return ' '.join(out)


def rakit_1(r2, r1, hakim, tempos, min_suara=3):
    """resep juara 5 Sep: wasit-blok(r2, r1, hakim ZS) → TTA-vote (tempo r2, ≥3 suara) → pasca ejaan. tempos boleh kosong (TTA dilewati)."""
    e = wasit_blok_1(r2, r1, hakim)
    if len(tempos) >= min_suara: e = tta_vote_1(e, tempos, min_suara)
    return re.sub(r'\s+', ' ', pasca(e)).strip()

def mbr_pilih_1(kandidat_teks, min_kand=3):
    """MBR/konsensus per ujaran: pilih kandidat dengan jarak edit ternormalisasi TERKECIL ke semua kandidat lain (bebas referensi).
    Diukur 11 Sep di fold bersih 155 klip: 15 kandidat (r2ft, r2, r1, ZS none/es, 4 tempo r2ft, 4 tempo r2, ens v1, ens v2, semuanya sesudah pasca)
    → 9,61 vs ensemble v1 10,09 (delta -0,48, CI95 [-0,91,-0,04], p 98,0%). Pembobotan anggota & ROVER blok DIUJI dan MEMBURUK (9,77 / 9,71-10,69)."""
    kand = [t for t in kandidat_teks if t and t.strip()]
    if len(kand) < min_kand:
        return kand[0] if kand else ''
    toks = [low(tok(t)) for t in kand]
    skor = [sum(edit(a, b) / max(1, len(b)) for j, b in enumerate(toks) if i != j) for i, a in enumerate(toks)]
    return kand[min(range(len(kand)), key=lambda i: skor[i])]


def rakit_mbr_1(r2ft, r2, r1, zs_none, zs_es, tempo_r2ft, tempo_r2, ens_v1=None, ens_v2=None):
    """Resep kandidat v3 (MBR): semua anggota di-pasca dulu, lalu dipilih lewat konsensus. Rakitan v1/v2 ikut sebagai kandidat bila diberikan."""
    kand = [r2ft, r2, r1, zs_none, zs_es] + list(tempo_r2ft) + list(tempo_r2)
    if ens_v1: kand.append(ens_v1)
    if ens_v2: kand.append(ens_v2)
    return mbr_pilih_1([pasca(t) for t in kand if t])


# ==== v5 (21 Sep): ROVER kata berbobot KELUARGA (Qwen 1-P_W / Whisper P_W) ====
# Salinan algoritma harness/rover_keluarga.py (lev/sejajar/rover) + rakitan evaluator_lipat.rover_kel — terukur di evaluator lipat
# setara paket 21 Sep: v4b 9,39 -> 8,87 (P_W 0,25, Whisper lv3_es+lv3_auto). Dua percepatan yang TIDAK mengubah hasil:
# (1) jarak Levenshtein simetris & di-cache per pasangan teks (duplikat kandidat tak dihitung ulang; urutan penjumlahan sama);
# (2) penyejajaran ke poros di-cache per teks kandidat. Kesetaraan diuji: harness/cek_rover_paket.py.
import collections


def kata(t):
    return normalize_text(pasca(t or "")).split()


def _lev(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _sejajar(a, b):
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, out = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out.append((i - 1, b[j - 1])); i -= 1; j -= 1
        elif j > 0 and D[i][j] == D[i][j - 1] + 1:
            out.append((None, b[j - 1], i)); j -= 1
        else:
            out.append((i - 1, None)); i -= 1
    return out[::-1]


def rover(pool, wt, margin=0.0, t_ins=0.5, abstain=None):
    # 28 Sep (pra-daftar 8): abstain[i]=True ⇒ anggota i TIDAK memberi suara 'hapus' (None) pada slot pivot (bobotnya tetap di W ⇒ abstain);
    #   suara kata & sisipan tak berubah. abstain=None ⇒ perilaku lama PERSIS.
    n = len(pool); W = sum(wt); kk = [tuple(p) for p in pool]; cache = {}

    def d(a, b):
        k = (kk[a], kk[b]) if kk[a] <= kk[b] else (kk[b], kk[a])
        v = cache.get(k)
        if v is None:
            v = cache[k] = _lev(pool[a], pool[b])
        return v
    best = min(range(n), key=lambda a: sum(wt[b] * d(a, b) for b in range(n) if b != a))
    piv = pool[best]
    vs = [collections.Counter() for _ in piv]; vi = [collections.Counter() for _ in range(len(piv) + 1)]
    sj = {}
    for ix, (c, w) in enumerate(zip(pool, wt)):
        k = tuple(c); e_all = sj.get(k)
        if e_all is None:
            e_all = sj[k] = _sejajar(piv, c)
        ss = [None] * len(piv); si = [None] * (len(piv) + 1)
        for e in e_all:
            if e[0] is not None:
                ss[e[0]] = e[1]
            elif len(e) == 3:
                q = min(e[2], len(piv)); si[q] = e[1] if si[q] is None else si[q] + " " + e[1]
        ab = abstain is not None and abstain[ix]
        for q, o in enumerate(ss):
            if o is None and ab:
                continue
            vs[q][o] += w / W
        for q, o in enumerate(si):
            if o:
                vi[q][o] += w / W
    out = []
    for q in range(len(piv) + 1):
        if vi[q]:
            o, v = vi[q].most_common(1)[0]
            if v >= t_ins + margin:
                out.extend(o.split())
        if q < len(piv):
            o, v = vs[q].most_common(1)[0]
            pick = o if (o != piv[q] and v > vs[q][piv[q]] + margin) else piv[q]
            if pick is not None:
                out.append(pick)
    return out


def rover_keluarga_1(qwen, whisper, dur, p_w=0.25, margin=0.0, t_ins=0.5, jaga_ambang=4.0, jaga_min=12):
    """= evaluator_lipat.rover_kel: Qwen di-pasca lalu dijaga durasi (<= max(jaga_min, jaga_ambang*dur) kata; bila semua gugur pakai semua),
    bobot (1-p_w) dibagi rata antar anggota Qwen dan p_w antar anggota Whisper. Penjaga durasi juga dikenakan ke Whisper (paket saja;
    di dev tak membuang apa pun — dibuktikan cek_rover_paket.py) sebagai pagar halusinasi klip uji panjang."""
    batas = max(jaga_min, jaga_ambang * dur)
    qp = [pasca(x) for x in qwen if x]
    qs = [kata(x) for x in ([x for x in qp if len(x.split()) <= batas] or qwen)]
    ws = [kata(x) for x in whisper if x and len(pasca(x).split()) <= batas] if p_w > 0 else []
    qs = [x for x in qs if x]; ws = [x for x in ws if x]
    pool = qs + ws
    if not pool:
        return ''
    if len(pool) == 1:
        return ' '.join(pool[0])
    wt = [(1 - p_w) / max(1, len(qs))] * len(qs) + [p_w / max(1, len(ws))] * len(ws)
    return ' '.join(rover(pool, wt, margin, t_ins))


def rover_kel_args(a):
    """pembungkus satu-argumen utk multiprocessing (fungsi harus hidup di modul yang dapat di-import, bukan di __main__ runpy)."""
    qwen, whisper, dur, p_w = a
    return rover_keluarga_1(qwen, whisper, dur, p_w)


# ==== v6 (21 Sep): keluarga KETIGA (VibeVoice-ASR ZS dgn context_info) — setara harness/evaluator_keluarga3.rover3 ====
# Terukur (lengan panjang k=8, harness/lengan_panjang.py): v5 9,37 → +VibeVoice 0,10 8,97; evaluator biasa 8,87 → 8,51.
def rover_keluarga3_1(qwen, whisper, baru, dur, pq=0.65, pw=0.25, pn=0.10, jaga_ambang=4.0, jaga_min=12):
    batas = max(jaga_min, jaga_ambang * dur)
    qp = [pasca(x) for x in qwen if x]
    fam = [[kata(x) for x in ([x for x in qp if len(x.split()) <= batas] or qwen)],
           [kata(x) for x in whisper if x and len(pasca(x).split()) <= batas],
           [kata(x) for x in baru if x and len(pasca(x).split()) <= batas]]
    fam = [[x for x in f if x] for f in fam]
    pool, wt = [], []
    for f, p in zip(fam, (pq, pw, pn)):
        if p > 0:
            pool += f; wt += [p / max(1, len(f))] * len(f)
    if not pool:
        return ''
    if len(pool) == 1:
        return ' '.join(pool[0])
    return ' '.join(rover(pool, wt, 0.0, 0.5))


def rover_keluarga_n_1(fams, dur, jaga_ambang=4.0, jaga_min=12):
    """v9 (24 Sep): ROVER N keluarga = salinan PERSIS harness/grid_v6.rover_n — fungsi yang dipakai gerbang kolam Omni (cpu_es 1820bt:
    Δk8 −0,48 · bootstrap Δ −0,76 CI [−1,23, −0,31]). fams = [(daftar teks, bobot), ...]; keluarga pertama = Qwen (poros; disaring setelah pasca)."""
    batas = max(jaga_min, jaga_ambang * dur); pool, wt = [], []
    for k, (teks, p) in enumerate(fams):
        if p <= 0: continue
        if k == 0:
            qp = [pasca(x) for x in teks if x]; f = [kata(x) for x in ([x for x in qp if len(x.split()) <= batas] or teks)]
        else:
            f = [kata(x) for x in teks if x and len(pasca(x).split()) <= batas]
        f = [x for x in f if x]; pool += f; wt += [p / max(1, len(f))] * len(f)
    if not pool: return ''
    return ' '.join(pool[0]) if len(pool) == 1 else ' '.join(rover(pool, wt, 0.0, 0.5))


def rover_kel_n_args(a):
    fams, dur = a
    return rover_keluarga_n_1(fams, dur)


def ringkas_loop(t, n=6):
    """v9: peringkas loop identik harness/evaluator_omni.ringkas_loop (run >= n kata identik berturut → 1). WAJIB utk Omni (dev mentah 31,22 → 11,17 di ronde-1)."""
    w = t.split(); o = []; i = 0
    while i < len(w):
        j = i
        while j < len(w) and w[j].lower() == w[i].lower(): j += 1
        o += w[i:j] if j - i < n else [w[i]]
        i = j
    return ' '.join(o)


def rover_kel3_args(a):
    qwen, whisper, baru, dur, pq, pw, pn = a
    return rover_keluarga3_1(qwen, whisper, baru, dur, pq, pw, pn)


# ==== v12 (26 Sep, CALON; dinilai harness/gabung_yakin.py — gerbang pra-daftar): ROVER BERBOBOT KEYAKINAN ====
# Bobot kata = bobot keluarga v11 × keyakinan: Qwen beam r → (0,45/17)·8·softmax_r(β·skor_r); Omni kata → 0,25·(αo + (1−αo)·exp(rerata logprob token));
#   Whisper kata → 0,11·(αw + (1−αw)·prob kata); Qwen greedy & VibeVoice tetap. (αo, αw, β) = (1, 1, 0) ⇒ IDENTIK ROVER v11 (diuji: 0/155 beda).
import math as _math


def pindah_skor(kata_skor, teks):
    """[(kata_mentah, c)] → [(token kata(teks), c)] disejajarkan huruf-kecil; token tanpa pasangan = rerata c."""
    tgt = kata(teks)
    if not tgt: return []
    src = [(t, c) for w, c in kata_skor for t in kata(w)]
    rata = sum(c for _, c in kata_skor) / len(kata_skor) if kata_skor else 1.0
    if not src: return [(t, rata) for t in tgt]
    out = [rata] * len(tgt); jb = 0
    for e in _sejajar([t.lower() for t in tgt], [t.lower() for t, _ in src]):
        if e[1] is not None:
            c = src[jb][1]; jb += 1
            if e[0] is not None: out[e[0]] = c
    return list(zip(tgt, out))


def omni_kata_skor(token_lp, teks_ringkas, n=6):
    """token Omni [(teks_token, logprob)] → kata mentah + keyakinan exp(rerata logprob) → ringkas_loop (run ≥n → 1) → pindah_skor ke kata(teks_ringkas)."""
    kk, buf, lp = [], '', []
    for t, l in token_lp:
        if t.startswith(' ') and buf.strip():
            kk.append((buf.strip(), _math.exp(sum(lp) / len(lp)))); buf, lp = '', []
        buf += t; lp.append(l)
    if buf.strip(): kk.append((buf.strip(), _math.exp(sum(lp) / len(lp)) if lp else 1.0))
    o, a = [], 0
    while a < len(kk):
        b = a
        while b < len(kk) and kk[b][0].lower() == kk[a][0].lower(): b += 1
        o += kk[a:b] if b - a < n else [kk[a]]; a = b
    return pindah_skor(o, teks_ringkas)


def rover_bobot(pool, wtok, wm, t_ins=0.5):
    n = len(pool); W = sum(wm)
    best = min(range(n), key=lambda a: sum(wm[b] * _lev(pool[a], pool[b]) for b in range(n) if b != a))
    piv = pool[best]; vs = [collections.Counter() for _ in piv]; vi = [collections.Counter() for _ in range(len(piv) + 1)]
    for c, wt, m in zip(pool, wtok, wm):
        ss = [None] * len(piv); sw = [m] * len(piv); si = [None] * (len(piv) + 1); siw = [[] for _ in range(len(piv) + 1)]; jb = 0
        for e in _sejajar(piv, c):
            if e[1] is not None:
                w = wt[jb]; jb += 1
            if e[0] is not None:
                ss[e[0]] = e[1]
                if e[1] is not None: sw[e[0]] = w
            elif len(e) == 3:
                q = min(e[2], len(piv)); si[q] = e[1] if si[q] is None else si[q] + ' ' + e[1]; siw[q].append(w)
        for q, o in enumerate(ss): vs[q][o] += sw[q] / W
        for q, o in enumerate(si):
            if o: vi[q][o] += (sum(siw[q]) / len(siw[q])) / W
    out = []
    for q in range(len(piv) + 1):
        if vi[q]:
            o, v = vi[q].most_common(1)[0]
            if v >= t_ins: out.extend(o.split())
        if q < len(piv):
            o, v = vs[q].most_common(1)[0]
            pick = o if (o != piv[q] and v > vs[q][piv[q]]) else piv[q]
            if pick is not None: out.append(pick)
    return ' '.join(out)


def rover_yakin(ft_g, ft_b, r3_b, wh, vv, omni_teks, omni_skor, dur, ao=1.0, aw=1.0, beta=0.0, jaga_ambang=4.0, jaga_min=12):
    """ft_b/r3_b = [(teks, skor)] × 8 · wh = [(teks, [(tok, prob)])] · omni_skor = [(tok, c)] (omni_kata_skor) · teks Omni sudah ringkas_loop."""
    batas = max(jaga_min, jaga_ambang * dur)
    lolos = lambda t: bool(t) and len(pasca(t).split()) <= batas
    def post(lst):
        if not lst: return []
        s = [x[1] for x in lst]; mx = max(s); e = [_math.exp(beta * (v - mx)) for v in s]; z = sum(e); return [v / z for v in e]
    q = [(ft_g, 1.0 / 17)] + [(t, 8.0 / 17 * p) for (t, _), p in zip(ft_b, post(ft_b))] + [(t, 8.0 / 17 * p) for (t, _), p in zip(r3_b, post(r3_b))]
    qq = [(t, w) for t, w in q if lolos(t)] or [(t, w) for t, w in q if t]
    pool, wtok, wm = [], [], []; sk = sum(w for _, w in qq)
    for t, w in qq:
        k = kata(t)
        if k: pool.append(k); wm.append(0.45 * w / sk); wtok.append([0.45 * w / sk] * len(k))
    whs = [(t, s) for t, s in wh if lolos(t) and s]
    for t, s in whs:
        m = 0.22 / len(whs); pool.append([x for x, _ in s]); wm.append(m); wtok.append([m * (aw + (1 - aw) * c) for _, c in s])
    if lolos(vv):
        k = kata(vv)
        if k: pool.append(k); wm.append(0.08); wtok.append([0.08] * len(k))
    if lolos(omni_teks) and omni_skor:
        pool.append([x for x, _ in omni_skor]); wm.append(0.25); wtok.append([0.25 * (ao + (1 - ao) * c) for _, c in omni_skor])
    if not pool: return ''
    return ' '.join(pool[0]) if len(pool) == 1 else rover_bobot(pool, wtok, wm)


def rover_yakin_args(a):
    return rover_yakin(*a)
