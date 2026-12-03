"""9 Sep: pasca-proses hipotesis di runtime (per sampel, deterministik, tanpa melihat tes lain — sah aturan):
(1) selaraskan konvensi (konvensi_slr.PETA: n'→in, pos→pues, ...) ; (2) pemulih kapital nama diri dari leksikon yang dipelajari dari transkrip LATIH (dev 337).
Leksikon dibangun sekali: pasca.bangun_leksikon(rows_dev) → dict lower→Kapital ; terapkan: pasca.rapikan(hyp, leks)."""
import re, collections
from konvensi_slr import selaraskan
from potong_ulang import potong_ulang
from score_official import normalize_text
_STRIP = ".,!?'\"()"
def bangun_leksikon(transkrip, ambang=0.5):
    cnt = collections.defaultdict(collections.Counter)
    for t in transkrip:
        for w in normalize_text(t).split():
            inti = w.strip(_STRIP)
            if inti: cnt[inti.lower()][inti] += 1
    leks = {}
    for lw, c in cnt.items():
        kap = sum(n for s, n in c.items() if s[:1].isupper()); tot = sum(c.values())
        if kap / tot >= ambang and kap >= 1: leks[lw] = max((s for s in c if s[:1].isupper()), key=lambda s: c[s])
    return leks
def rapikan(hyp, leks=None, selaras=True, dur=None, cap=4.0):
    h = potong_ulang(hyp)
    if dur and cap and len(h.split()) > int(cap * dur + 8): h = ' '.join(h.split()[:int(cap * dur + 8)])   # 14 Sep (resep jv): CAP kata/detik — jaring kedua utk klip meledak non-repetitif; ref dev maks 3,42 kata/dtk, hyp acuan maks 3,94 → CAP 4,0 nol efek pd acuan   # 10 Sep: pengaman loop dekode (fold v2: 1 klip 23→139 kata; acuan tak terpengaruh)
    h = selaraskan(h) if selaras else h
    if not leks: return h
    out = []
    for w in h.split():
        inti = w.strip(_STRIP); lw = inti.lower()
        out.append(w.replace(inti, leks[lw], 1) if (lw in leks and inti and not inti[:1].isupper()) else w)
    return ' '.join(out)
