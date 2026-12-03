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
