"""Parser CHAT Bangor Miami -> ujaran.tsv (sesi, penutur, mulai_ms, akhir_ms, teks).
Pembersihan: buang %tier, kode CHAT ((.) [- spa] [//] <..> &=.. +.. xxx www),
buang sufiks @s:.., pertahankan kata apa adanya."""
import glob
import re
import sys

BARIS = re.compile(r'^\*([A-Z]{2,3}):\t(.+)$')
STAMP = re.compile(r'(\d+)_(\d+)\s*$')


def bersih(t):
    t = STAMP.sub('', t).strip()
    t = re.sub(r'\x15\d+_\d+\x15', '', t)          # NAK-stamp tersembunyi
    t = re.sub(r'\[- [a-z]+\]', ' ', t)            # penanda bahasa ujaran
    t = re.sub(r'\[[^\]]*\]', ' ', t)              # [//] [?] [=! ..] dst
    t = re.sub(r'[<>]', ' ', t)                    # retracing <..>
    t = re.sub(r'&=?\S+', ' ', t)                  # &=laughs &uh
    t = re.sub(r'\+[<,./?"^]+', ' ', t)            # +< +, +... dst
    t = re.sub(r'\((\.{1,3})\)', ' ', t)           # jeda (.) (..)
    t = re.sub(r'@s:[a-z&+]+', '', t)              # sufiks bahasa per-kata
    t = re.sub(r'@[a-z:]+', '', t)                 # sufiks lain
    t = t.replace('xxx', ' ').replace('www', ' ')  # tak terdengar/di luar
    t = re.sub(r'\(([^)]*)\)', r'\1', t)           # (be)cause -> because
    t = re.sub(r'[“”"„‟]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip(' .!?,;:')
    return t.strip()


rows = []
for p in sorted(glob.glob('miami/chat/*.cha')):
    sesi = p.split('/')[-1][:-4]
    for line in open(p, encoding='utf-8', errors='replace'):
        m = BARIS.match(line.rstrip('\n'))
        if not m:
            continue
        spk, isi = m.groups()
        s = STAMP.search(isi) or re.search(r'\x15(\d+)_(\d+)\x15', isi)
        if not s:
            continue
        a, b = int(s.group(1)), int(s.group(2))
        t = bersih(isi)
        if not t or b <= a:
            continue
        rows.append((sesi, spk, a, b, t))

with open('ujaran.tsv', 'w', encoding='utf-8') as o:
    for r in rows:
        o.write('\t'.join(map(str, r)) + '\n')

jam = sum(b - a for _, _, a, b, _ in rows) / 3600000
sesi_n = len({r[0] for r in rows})
kata = sum(len(r[4].split()) for r in rows)
dur = [(b - a) / 1000 for _, _, a, b, _ in rows]
print(f'{len(rows)} ujaran | {sesi_n} sesi | {jam:.1f} jam bersuara | {kata} kata')
print(f'durasi: <2s {sum(d < 2 for d in dur)} | 2-15s {sum(2 <= d < 15 for d in dur)} | >=15s {sum(d >= 15 for d in dur)} | maks {max(dur):.0f}s')
for _, spk, a, b, t in rows[:3]:
    print(f'contoh [{spk} {a}-{b}]', t[:90])
