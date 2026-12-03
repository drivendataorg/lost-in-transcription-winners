"""Parser ELAN .eaf (OpenSLR-92 Puebla-Nahuatl) -> ujaran ber-stempel ms.
Keluaran tsv: path_eaf | tier | mulai_ms | akhir_ms | teks_bersih
Pembersihan: buang {komentar}, tanda bintang pinjaman, elipsis; opsi
--tanpa-titikdua menghapus penanda vokal panjang ':' (selaraskan ke gaya
Tetelancingo). Tier terjemahan/komentar dilewati.
Pakai: parse_eaf.py <dir-atau-file> <out.tsv> [--tanpa-titikdua]
"""
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

LEWATI = re.compile(r'traducci|coment|translation|notes', re.I)


def bersih(t, tanpa_titikdua):
    t = re.sub(r'\{[^}]*\}', ' ', t)
    t = t.replace('*', ' ')
    t = re.sub(r'\.\.\.+', ' ', t)
    if tanpa_titikdua:
        t = t.replace(':', '')
    t = re.sub(r'\s+', ' ', t).strip(' .,;')
    return t.strip()


def parse_satu(path, tanpa_titikdua):
    root = ET.parse(path).getroot()
    waktu = {ts.get('TIME_SLOT_ID'): int(ts.get('TIME_VALUE') or 0)
             for ts in root.iter('TIME_SLOT')}
    for tier in root.iter('TIER'):
        tid = tier.get('TIER_ID') or ''
        if LEWATI.search(tid):
            continue
        for ann in tier.iter('ALIGNABLE_ANNOTATION'):
            a = waktu.get(ann.get('TIME_SLOT_REF1'))
            b = waktu.get(ann.get('TIME_SLOT_REF2'))
            v = ann.find('ANNOTATION_VALUE')
            if a is None or b is None or v is None or not (v.text or '').strip():
                continue
            t = bersih(v.text, tanpa_titikdua)
            if t and b > a:
                yield tid, a, b, t


if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    tanpa = '--tanpa-titikdua' in sys.argv
    files = [src] if os.path.isfile(src) else sorted(
        glob.glob(f'{src}/**/*.eaf', recursive=True))
    n = 0
    ms = 0
    with open(out, 'w', encoding='utf-8') as o:
        for f in files:
            try:
                for tid, a, b, t in parse_satu(f, tanpa):
                    o.write(f'{f}\t{tid}\t{a}\t{b}\t{t}\n')
                    n += 1
                    ms += b - a
            except ET.ParseError as e:
                print(f'RUSAK {f}: {e}', file=sys.stderr)
    print(f'{len(files)} eaf | {n} ujaran | {ms/3600000:.1f} jam bersuara')
