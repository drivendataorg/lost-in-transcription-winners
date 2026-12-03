"""Pustaka bersama analisis v2: normalizer resmi (salinan verbatim score.py), pemuat korpus teks, tokenisasi, penjajaran kata.
Semua path relatif ke root repo. Tidak ada fallback: sumber yang hilang → exception."""
import csv, re, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

def normalize_text(text):  # DOKCEK: salinan verbatim devset/score_official.py (runtime resmi)
    BRACKETED = re.compile(r"\[[^\]]+\]"); UNINTELLIGIBLE_PAREN = re.compile(r"\(\?+\)"); WORD_PAREN = re.compile(r"\(([^()]*)\)")
    PUNCTUATION_OTHER = re.compile('[¿¡";:]+'); COMMA = re.compile(",+")
    SENTENCE_INITIAL = re.compile(r"(^\s*|[.!?—]\s*)([^\W\d_])([^\W\d_]?)"); SENTENCE_END = re.compile("[!?]+"); MULTISPACE = re.compile("  +")
    def _low(m):
        d, f, s = m.group(1), m.group(2), m.group(3)
        if f.isupper() and not (s and s.isupper()): f = f.lower()
        return d + f + s
    text = text.replace("~", ""); text = re.sub(BRACKETED, " ", text); text = re.sub(UNINTELLIGIBLE_PAREN, " ", text); text = re.sub(WORD_PAREN, r"\1", text)
    text = text.replace("#x27;", "'"); text = re.sub(PUNCTUATION_OTHER, " ", text); text = re.sub(SENTENCE_INITIAL, _low, text)
    text = text.replace("—", ", "); text = re.sub(COMMA, " ", text); text = re.sub(SENTENCE_END, " ", text)
    text = text.replace("...", "!ELLIPSIS!").replace(".", " ").replace("!ELLIPSIS!", "...")
    while " ... " in text: text = text.replace(" ... ", " ")
    return re.sub(MULTISPACE, " ", text)

def toks(text):  # token persis seperti WER resmi (pecah spasi setelah normalize_text)
    return normalize_text(text).split()

def low(ws):  # bentuk kata untuk statistik: lowercase, tanpa tanda baca sisa
    return [w.lower() for w in ws]

# ---------- korpus ----------
def dev_rows():
    return list(csv.DictReader(open(ROOT / 'devset/indonesian_dev/metadata.tsv', encoding='utf-8'), delimiter='\t'))

def hyp_tsv(path):
    d = {}
    for l in open(path, encoding='utf-8'):
        if '\t' in l: k, v = l.rstrip('\n').split('\t', 1); d[k] = v
    return d

def corpus_texts(name):
    """Kembalikan daftar kalimat mentah (str) untuk korpus bernama."""
    if name == 'dev': return [r['transcript'] for r in dev_rows()]
    if name == 'jember': return [l.rstrip('\n').split('\t', 1)[1] for l in open(ROOT / 'data/latih_ref.tsv', encoding='utf-8') if '\t' in l]
    if name == 'slr35': return [l.rstrip('\n').split('\t')[2] for l in open(ROOT / 'data_slr35/utt_spk_text.tsv', encoding='utf-8') if l.count('\t') >= 2]
    if name == 'slr41':
        out = []
        for p in sorted(Path(ROOT / 'data_slr41').rglob('line_index.tsv')):
            out += [l.rstrip('\n').split('\t')[-1] for l in open(p, encoding='utf-8') if '\t' in l]
        return out
    if name == 'cv_jv':
        p = next(Path(ROOT / 'v2/data/raw').rglob('ss-corpus-jv.tsv'))
        return [r['transcription'] for r in csv.DictReader(open(p, encoding='utf-8'), delimiter='\t') if r['transcription'].strip()]
    if name == 'cv_id':
        p = next(Path(ROOT / 'v2/data/raw').rglob('id/validated.tsv'))
        return [r['sentence'] for r in csv.DictReader(open(p, encoding='utf-8'), delimiter='\t') if r['sentence'].strip()]
    raise KeyError(name)

# ---------- penjajaran kata (Levenshtein dgn backtrace) ----------
def align(hyp, ref):
    """hyp, ref: list token. Kembalikan (S, D, I): S=[(hyp,ref)], D=[ref hilang], I=[hyp tambahan], plus daftar op berurutan."""
    n, m = len(hyp), len(ref); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        hi = hyp[i - 1]
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (hi != ref[j - 1]))
    i, j = n, m; ops = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]):
            ops.append(('=' if hyp[i - 1] == ref[j - 1] else 'S', hyp[i - 1], ref[j - 1])); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1: ops.append(('I', hyp[i - 1], None)); i -= 1
        else: ops.append(('D', None, ref[j - 1])); j -= 1
    ops.reverse(); return ops
