"""SONAR es-en (27 Sep; adaptasi alat sonar sesi jv 125/127 atas permintaan user) — HANYA statistik, tak pernah mencetak teks/kata transkrip.
Memecah galat tiap versi (ROVER per klip, penggaris resmi: normalize_text + lit_es.pasca) menjadi:
  AKUSTIK (salah dengar sungguhan) = substitusi yang bukan kapital/titik/aksen/apostrof/filler/angka + hapusan non-filler + sisipan non-filler
  KONVENSI = substitusi kapital-saja · titik-saja · aksen-saja · apostrof-saja · angka · semua galat yang melibatkan filler
  per bahasa kata rujukan (heuristik leksikon es/en/unk, sama dgn urai_galat.py) · per lipatan penutur · per pita durasi.
Dasar (temuan jv 27 Sep): papan ≈ 3,3 × Δ salah-dengar-sungguhan; varian ejaan/konvensi/sisipan TIDAK terbawa. Alat ini menjawab berapa bagian
Δ antar-versi kita yang AKUSTIK. Bootstrap per klip (berpasangan) utk Δ AKUSTIK & Δ KONVENSI.
Pemakaian: dari harness (lihat ganti_whisperft.py mode SONAR) — sonar(nama, R, H, D, F) & banding(nama, R, Ha, Hb, F)."""
import collections, random, re, unicodedata
import lit_es
from skor_resmi import normalize_text
FIL = {'uh', 'um', 'mm', 'eh', 'ah', 'hmm', 'mhm', 'oh', 'ay', 'huh', 'uhm', 'em', 'ehm', 'mm-hmm', 'uh-huh', 'ajá', 'aha'}
ES = set('de la que el en y a los se del las un por con no una su para es al lo como más pero sus le ya o este sí porque esta entre cuando muy sin sobre también me hasta hay donde quien desde todo nos durante todos uno les ni contra otros ese eso ante ellos e esto mí antes algunos qué unos yo otro otras otra él tanto esa estos mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros mi mis tú te ti tu tus ellas nosotras vosotros vosotras os mío mía míos mías tuyo tuya suyo suya nuestro nuestra vuestro pues bueno entonces tengo tiene eres era fue voy va vamos está están estoy estaba hace hacer dice dijo mira oye sabes verdad claro bien gracias hola'.split())
EN = set("the and to of a in is it you that he was for on are with as i his they be at one have this from or had by but not what all were we when your can said there use an each which she do how their if will up other about out many then them these so some her would make like him into time has look two more write go see number no way could people my than first been call who its now find long down day did get come made may part oh yeah okay know just really so gonna think want mean right well got because i'm it's don't that's yeah".split())
deacc = lambda s: ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')
fil = lambda w: w is not None and w.lower().strip('.') in FIL
def lang(w):
    x = re.sub(r"[^\w']", '', w.lower())
    if not x: return 'x'
    if re.search(r'[áéíóúñ¿¡]', x) or x in ES: return 'es'
    if x in EN or "'" in x: return 'en'
    return 'unk'
def al(r, h):
    n, m = len(r), len(h); Dm = [[0] * (m + 1) for _ in range(n + 1)]
    for a in range(n + 1): Dm[a][0] = a
    for b in range(m + 1): Dm[0][b] = b
    for a in range(1, n + 1):
        for b in range(1, m + 1): Dm[a][b] = min(Dm[a - 1][b] + 1, Dm[a][b - 1] + 1, Dm[a - 1][b - 1] + (r[a - 1] != h[b - 1]))
    a, b, ops = n, m, []
    while a > 0 or b > 0:
        if a > 0 and b > 0 and Dm[a][b] == Dm[a - 1][b - 1] + (r[a - 1] != h[b - 1]): ops.append(('S' if r[a - 1] != h[b - 1] else 'C', r[a - 1], h[b - 1])); a -= 1; b -= 1
        elif b > 0 and Dm[a][b] == Dm[a][b - 1] + 1: ops.append(('I', None, h[b - 1])); b -= 1
        else: ops.append(('D', r[a - 1], None)); a -= 1
    return ops[::-1]
def kelas(op, a, b):
    """→ ('AKUSTIK'|'KONVENSI', subkelas)"""
    if fil(a) or fil(b): return 'KONVENSI', f'{op}:filler'
    if op == 'S':
        if a.lower() == b.lower(): return 'KONVENSI', 'S:kapital'
        if a.lower().rstrip('.') == b.lower().rstrip('.'): return 'KONVENSI', 'S:titik'
        if deacc(a.lower()) == deacc(b.lower()): return 'KONVENSI', 'S:aksen'
        if a.replace("'", '').lower() == b.replace("'", '').lower(): return 'KONVENSI', 'S:apostrof'
        if re.search(r'\d', a + b): return 'KONVENSI', 'S:angka'
        return 'AKUSTIK', 'S:salah-dengar'
    return 'AKUSTIK', f'{op}:kata'
def per_klip(R, H):
    """{id: Counter} — jumlah kata rujukan ('N', 'N:es/en/unk') & galat per kelas/subkelas/bahasa. Tanpa teks."""
    out = {}
    for i in R:
        r = normalize_text(R[i]).split(); h = normalize_text(lit_es.pasca(H[i])).split(); c = collections.Counter(N=len(r))
        for w in r: c[f'N:{lang(w)}'] += 1
        for op, a, b in al(r, h):
            if op == 'C': continue
            k, sk = kelas(op, a, b); c[k] += 1; c[sk] += 1
            if k == 'AKUSTIK' and op in 'SD': c[f'AKUSTIK:{lang(a)}'] += 1
        out[i] = c
    return out
def pita(d): return '≤5' if d <= 5 else ('5-12' if d <= 12 else ('12-25' if d <= 25 else ('25-60' if d <= 60 else '>60')))
def sonar(nama, R, H, D, F=None):
    pk = per_klip(R, H); T = sum(pk.values(), collections.Counter()); N = T['N']; p = lambda x: 100 * x / max(1, N)
    print(f'SONAR {nama}: WER {p(T["AKUSTIK"] + T["KONVENSI"]):.2f} = AKUSTIK {p(T["AKUSTIK"]):.2f} + KONVENSI {p(T["KONVENSI"]):.2f} (kata {N})')
    print('   subkelas: ' + ' · '.join(f'{k} {p(T[k]):.2f}' for k in ('S:salah-dengar', 'D:kata', 'I:kata', 'S:kapital', 'S:titik', 'S:aksen', 'S:apostrof', 'S:angka', 'S:filler', 'D:filler', 'I:filler') if T[k]))
    print('   akustik per bahasa (S+D / kata ref bahasa itu): ' + ' · '.join(f'{b} {100*T[f"AKUSTIK:{b}"]/max(1,T[f"N:{b}"]):.1f}% ({T[f"N:{b}"]} kata)' for b in ('es', 'en', 'unk')))
    if F:
        for f in sorted(set(F[i] for i in R)):
            S = sum((pk[i] for i in R if F[i] == f), collections.Counter()); q = lambda x: 100 * x / max(1, S['N'])
            print(f'   lipatan {f}: akustik {q(S["AKUSTIK"]):.2f} · konvensi {q(S["KONVENSI"]):.2f}')
    if D:
        pb = collections.defaultdict(collections.Counter)
        for i in R: pb[pita(D[i])].update(pk[i])
        print('   akustik per durasi: ' + ' · '.join(f'{b} {100*pb[b]["AKUSTIK"]/max(1,pb[b]["N"]):.2f}' for b in ('≤5', '5-12', '12-25', '25-60', '>60') if b in pb))
    return pk
def banding(nama, pa, pb, F=None, nb=2000, seed=20260927):
    """Δ (b − a) poin per 100 kata rujukan utk AKUSTIK & KONVENSI + CI95 bootstrap berpasangan per klip."""
    ids = sorted(pa); N = sum(pa[i]['N'] for i in ids)
    d = {k: 100 * sum(pb[i][k] - pa[i][k] for i in ids) / N for k in ('AKUSTIK', 'KONVENSI', 'S:salah-dengar', 'D:kata', 'I:kata')}
    rnd = random.Random(seed); bs = {'AKUSTIK': [], 'KONVENSI': []}
    for _ in range(nb):
        s = [ids[rnd.randrange(len(ids))] for _ in ids]; n = sum(pa[i]['N'] for i in s)
        for k in bs: bs[k].append(100 * sum(pb[i][k] - pa[i][k] for i in s) / max(1, n))
    ci = {k: (sorted(v)[int(0.025 * nb)], sorted(v)[int(0.975 * nb)]) for k, v in bs.items()}
    tot = d['AKUSTIK'] + d['KONVENSI']
    print(f'BANDING {nama}: Δ WER {tot:+.2f} = AKUSTIK {d["AKUSTIK"]:+.2f} CI[{ci["AKUSTIK"][0]:+.2f},{ci["AKUSTIK"][1]:+.2f}] '
          f'(salah-dengar {d["S:salah-dengar"]:+.2f} · hapus {d["D:kata"]:+.2f} · sisip {d["I:kata"]:+.2f}) + KONVENSI {d["KONVENSI"]:+.2f} '
          f'CI[{ci["KONVENSI"][0]:+.2f},{ci["KONVENSI"][1]:+.2f}] · porsi akustik {100*d["AKUSTIK"]/tot if tot else 0:.0f}%')
    if F:
        for f in sorted(set(F[i] for i in ids)):
            s = [i for i in ids if F[i] == f]; n = sum(pa[i]['N'] for i in s)
            print(f'   lipatan {f}: Δ akustik {100*sum(pb[i]["AKUSTIK"]-pa[i]["AKUSTIK"] for i in s)/n:+.2f} · Δ konvensi {100*sum(pb[i]["KONVENSI"]-pa[i]["KONVENSI"] for i in s)/n:+.2f}')
    return d
