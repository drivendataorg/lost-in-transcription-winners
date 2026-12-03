#!/usr/bin/env python3
"""Harness skor RESMI track es-en: normalize_text disalin APA ADANYA dari score_official.py panitia
(lomba-transkripsi/devset/score_official.py, runtime drivendataorg/lost-in-transcription-runtime), tanpa jiwer/pandas
supaya jalan di VPS polos. WER korpus = total(S+D+I) / total kata ref (identik jiwer.wer atas daftar kalimat).
Pakai:  skor_resmi.py <ref> <hyp1> [hyp2 ...]           → WER resmi per hyp (+ varian lower utk diagnosis)
        skor_resmi.py --ci <ref> <hypA> <hypB> [n_boot] → bootstrap berpasangan: delta B-A, CI95, p(B lebih baik)
Format berkas: TSV (kunci\tteks) atau CSV (audio_filename,transcript). Kunci dicocokkan apa adanya."""
import csv, random, re, sys

# ==== SALINAN VERBATIM score_official.py (jangan diubah; audit ulang saat panitia merilis versi baru) ====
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
# ==== akhir salinan ====


def muat(p):
    d = {}
    if p.endswith('.csv'):
        for r in csv.DictReader(open(p, encoding='utf-8', newline='')):
            d[r['audio_filename']] = r.get('transcript') or ''
        return d
    for line in open(p, encoding='utf-8'):
        if '\t' in line:
            k, v = line.rstrip('\n').split('\t', 1); d[k] = v
    return d


def edit(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)]


def tok(t, lower=False):
    w = normalize_text(t).split()
    return [x.lower() for x in w] if lower else w


def per_ujaran(ref, hyp, lower=False):
    """(kunci, err, n_ref) utk setiap kunci ref; hyp hilang = string kosong (= semua kata ref terhapus, sama dgn skor resmi)."""
    return [(k, edit(tok(r, lower), tok(hyp.get(k, ''), lower)), len(tok(r, lower))) for k, r in ref.items()]


def wer(ref, hyp, lower=False):
    per = per_ujaran(ref, hyp, lower)
    return sum(e for _, e, _ in per) / max(1, sum(n for _, _, n in per))


def bootstrap(ref, ha, hb, n_boot=10000, seed=42):
    pa = {k: (e, n) for k, e, n in per_ujaran(ref, ha)}; pb = {k: (e, n) for k, e, n in per_ujaran(ref, hb)}
    per = [(pa[k][0], pb[k][0], pa[k][1]) for k in ref]
    rnd = random.Random(seed); m = len(per); deltas = []
    for _ in range(n_boot):
        sa = sb = sn = 0
        for _ in range(m):
            ea, eb, n = per[rnd.randrange(m)]; sa += ea; sb += eb; sn += n
        deltas.append((sb - sa) / sn * 100)
    deltas.sort()
    return {'delta': (sum(pb[k][0] for k in ref) - sum(pa[k][0] for k in ref)) / sum(pa[k][1] for k in ref) * 100,
            'ci95': (deltas[int(0.025 * n_boot)], deltas[int(0.975 * n_boot) - 1]),
            'p_B_lebih_baik': sum(1 for d in deltas if d < 0) / n_boot, 'n': m}


if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == '--ci':
        ref, ha, hb = muat(a[1]), muat(a[2]), muat(a[3]); nb = int(a[4]) if len(a) > 4 else 10000
        ref = {k: v for k, v in ref.items() if k in ha or k in hb}
        r = bootstrap(ref, ha, hb, nb)
        print(f"A={a[2].split('/')[-1]} WER {wer(ref, ha)*100:.2f} | B={a[3].split('/')[-1]} WER {wer(ref, hb)*100:.2f} | "
              f"delta B-A {r['delta']:+.2f} CI95 [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] p(B lebih baik)={r['p_B_lebih_baik']*100:.1f}% n={r['n']}")
    else:
        ref = muat(a[0])
        for p in a[1:]:
            h = muat(p); sub = {k: v for k, v in ref.items() if k in h}
            print(f"{p.split('/')[-1]}: WER RESMI {wer(sub, h)*100:.2f}% | (lower {wer(sub, h, True)*100:.2f}%) | "
                  f"cakupan {len(sub)}/{len(ref)}" + ("  <<< HYP TIDAK LENGKAP" if len(sub) < len(ref) else ""))
