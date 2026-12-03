"""Potong klip latih Jember dari mp3: nama <id>_<mulai5>_<akhir5>.wav (detik).
Pakai: potong_jbr.py <dir_mp3> <latih_ref.tsv> <dir_out> [shard] [total_shard]"""
import os
import subprocess
import sys

dir_mp3, ref, dir_out = sys.argv[1], sys.argv[2], sys.argv[3]
shard = int(sys.argv[4]) if len(sys.argv) > 4 else 0
tot = int(sys.argv[5]) if len(sys.argv) > 5 else 1
os.makedirs(dir_out, exist_ok=True)
n = g = 0
for i, line in enumerate(open(ref, encoding='utf-8')):
    if i % tot != shard or '\t' not in line:
        continue
    nama = line.split('\t')[0]
    b = nama[:-4].split('_')
    if len(b) != 3:
        continue
    mid, mulai, akhir = b[0], int(b[1]), int(b[2])
    src = f'{dir_mp3}/{mid}.mp3'
    dst = f'{dir_out}/{nama}'
    if os.path.exists(dst) or not os.path.exists(src):
        continue
    r = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y',
                        '-ss', str(mulai), '-to', str(akhir), '-i', src,
                        '-ac', '1', '-ar', '16000', dst])
    if r.returncode == 0:
        n += 1
    else:
        g += 1
    if n % 500 == 0 and n:
        print(f'shard {shard}: {n}', flush=True)
print(f'POTONG-JBR-SHARD-{shard}-SELESAI {n} klip ({g} gagal)', flush=True)
