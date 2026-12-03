"""9 Sep: penyelaras konvensi SLR92 → konvensi lomba (di ATAS terapkan), dipelajari dari bukti dev (uji_konvensi_slr.py, kandidat_konvensi.py).
Hanya perbedaan KONVENSI (ejaan pinjaman Spanyol, kontraksi artikel n', markup, sampah tier Turns) — bukan varian dialek (yon/non, tein/in, nej/nejua dibiarkan: audio yang memutuskan).
Pakai: konvensi_slr.selaraskan(teks_target) → teks; konvensi_slr.tier_sampah(tier) → bool."""
import re
PETA = {"n'": 'in', 'pos': 'pues', 'komo': 'como', 'ke': 'que', 'porke': 'porque', 'entós': 'entonces', 'entos': 'entonces', 'sikiera': 'siquiera', 'sikera': 'siquiera', 'kiera': 'quiera', 'seko': 'seco',
        'kipia': 'kipiya', 'nikpia': 'nikpiya', 'tikpia': 'tikpiya', 'kipiaj': 'kipiyaj', 'tikpiaj': 'tikpiyaj', 'nikpiaya': 'nikpiyaya', 'kipiaya': 'kipiyaya', 'uei': 'ueyi', 'tei': 'teyi', 'tiaskej': 'tiyaskej', 'uejuein': 'uejueyin',   # glide y: dev azz konsisten (nikpiya 9:0, ueyi 5:0), SLR92 sebaliknya
        'etok': 'yetok', 'etokej': 'yetokej', 'eski': 'yeski', 'ekin': 'yekin', 'eua': 'yeua', 'nietok': 'niyetok', 'tietok': 'tiyetok', 'ueia': 'ueya', 'ueiat': 'ueyat'}
BUANG = {'+', 'mm', 'mmm'}
TAG = re.compile(r'</?[a-z]+>')
def tier_sampah(tier): return tier.strip().lower() == 'turns'
def selaraskan(t):
    t = TAG.sub('', t); out = []
    for w in t.split():
        if w in BUANG: continue
        out.append(PETA.get(w, w))
    return ' '.join(out)
