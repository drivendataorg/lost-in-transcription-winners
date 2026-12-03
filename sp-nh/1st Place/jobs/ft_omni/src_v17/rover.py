"""ROVER kata-per-kata (voting) antar beberapa hipotesis — per sampel, deterministik, tanpa referensi (sah aturan lomba)."""
import difflib, collections
def rover(hyps, bobot=None, pivot=0):
    """hyps: list[str] (hipotesis sistem berbeda utk SATU klip). Kembalikan teks konsensus."""
    if len(hyps) == 1: return hyps[0]
    bobot = bobot or [1.0] * len(hyps)
    P = hyps[pivot].split(); n = len(P)
    slot = [collections.Counter() for _ in range(n)]        # kata pada slot pivot ('' = hapus)
    sisip = [collections.Counter() for _ in range(n + 1)]   # sisipan sebelum slot i
    for s, h in enumerate(hyps):
        w = h.split(); b = bobot[s]
        if s == pivot:
            for i, x in enumerate(P): slot[i][x] += b
            continue
        sm = difflib.SequenceMatcher(a=P, b=w, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == 'equal':
                for d in range(i2 - i1): slot[i1 + d][w[j1 + d]] += b
            elif tag == 'replace':
                m = min(i2 - i1, j2 - j1)
                for d in range(m): slot[i1 + d][w[j1 + d]] += b
                for i in range(i1 + m, i2): slot[i][''] += b                     # pivot punya kata, sistem ini tidak
                if j2 - j1 > m: sisip[i2][' '.join(w[j1 + m:j2])] += b
            elif tag == 'delete':
                for i in range(i1, i2): slot[i][''] += b
            elif tag == 'insert':
                sisip[i1][' '.join(w[j1:j2])] += b
    tot = sum(bobot); out = []
    for i in range(n + 1):
        if sisip[i]:
            kata, v = sisip[i].most_common(1)[0]
            if v > tot / 2: out.append(kata)                                     # sisipan hanya bila MAYORITAS setuju
        if i < n:
            kata, v = max(slot[i].items(), key=lambda kv: (kv[1], kv[0] == P[i]))
            if kata: out.append(kata)
    return ' '.join(out)
