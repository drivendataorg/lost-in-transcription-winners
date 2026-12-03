#!/usr/bin/env python3
"""patch_dockerfile_uv.py — sisipkan `ENV UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4` TEPAT sebelum instruksi RUN pertama yang menjalankan `uv sync`
(instruksi RUN bisa multi-baris dgn '\\' — Dockerfile runtime resmi: `RUN --mount=type=cache,... \\` lalu `    uv sync`). Idempoten. Gagal nyaring (exit 1) bila
tak ada RUN berisi uv sync. Insiden: sed satu-baris 770152f6 tidak cocok dgn RUN multi-baris → k1 akan FAIL dockerfile-patch-gagal (ditemukan 16 Sep 00:15 sebelum terjadi).
Pakai: patch_dockerfile_uv.py runtime/Dockerfile"""
import sys
p = sys.argv[1]; lines = open(p, encoding='utf-8').read().split('\n')
if any('UV_HTTP_TIMEOUT=600' in l for l in lines): print('sudah ada'); sys.exit(0)
i = 0; target = None
while i < len(lines):
    if lines[i].lstrip().upper().startswith('RUN'):
        j = i; blok = [lines[i]]
        while blok[-1].rstrip().endswith('\\') and j + 1 < len(lines): j += 1; blok.append(lines[j])
        if any('uv sync' in b for b in blok): target = i; break
        i = j + 1
    else: i += 1
if target is None: print('TIDAK ADA RUN berisi uv sync'); sys.exit(1)
lines.insert(target, 'ENV UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=4')
open(p, 'w', encoding='utf-8').write('\n'.join(lines)); print(f'ENV disisipkan sebelum baris {target+1}')
