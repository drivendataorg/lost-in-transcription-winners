#!/bin/bash
# lib_job.sh — BOOTSTRAP BERSAMA semua job Verda (15 Sep 2026, perintah user "kesalahan ini tidak boleh terulang, harus mustahil").
# Pelajaran yang dulu hanya TULISAN kini jadi KODE di satu tempat; praterbang_v2.sh MEWAJIBKAN job baru memakai fungsi ini (lihat cek "lib_job").
# Kelas insiden yang ditutup:  (1) python3-dev hilang → triton "Python.h" (2210qv, 15 Sep; pelajaran #4 4 Sep)  (2) pip --no-deps → dep hilang (2200qv nagisa)
#   (3) gerbang disk angka tetap tanpa melihat isi volume (1700nb 119G<170G)  (4) volume baru mentah tanpa filesystem (probe7b 15 Sep 00:13)
# Pakai (di job, sesudah say/fail didefinisikan):  source /root/job/lib_job.sh; lj_mount; lj_deps_dasar; lj_disk_gate <GB perlu> "<alasan>"; lj_pip <venv> <paket...>
lj_mount(){   # disk data non-root → mkfs HANYA bila tanpa filesystem → mount /data (idempoten)
  local ROOTDEV DEV d; ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""
  for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
  [ -n "$DEV" ] || fail no-data-disk
  blkid "$DEV" >/dev/null 2>&1 || { say "lj_mount: format $DEV (volume baru tanpa filesystem)"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
  mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount
  say "lj_mount: $DEV di /data, sisa $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"
}
lj_deps_dasar(){   # apt dasar WAJIB sebelum venv/pip/torch.compile/triton/vLLM; DIVERIFIKASI (bukan hanya dipasang)
  export DEBIAN_FRONTEND=noninteractive
  # 25 Sep (insiden 23kf2: FAIL apt-dasar 3 mnt sesudah boot, stderr dibuang): mesin baru sering masih memegang kunci dpkg (update otomatis/cloud-init).
  # Kini: tunggu kunci s/d 10 mnt (DPkg::Lock::Timeout), ulang 3×, dan EKOR galat masuk log (jangan pangkas stderr).
  local i ok=0
  for i in 1 2 3; do
    apt-get -qq -o DPkg::Lock::Timeout=600 update > /tmp/apt_upd.log 2>&1
    if apt-get -qq -o DPkg::Lock::Timeout=600 install -y python3-dev python3-venv build-essential ffmpeg zip unzip > /tmp/apt_ins.log 2>&1; then ok=1; break; fi
    say "lj_deps_dasar: percobaan $i gagal — ekor: $(tail -3 /tmp/apt_ins.log | tr '\n' ' ' | cut -c1-240)"; sleep 30
  done
  [ $ok = 1 ] || fail "apt-dasar: $(tail -2 /tmp/apt_ins.log | tr '\n' ' ' | cut -c1-200)"
  ls /usr/include/python3*/Python.h >/dev/null 2>&1 || fail "python3-dev terpasang tapi Python.h tak ada"
  command -v gcc >/dev/null && command -v ffmpeg >/dev/null || fail "build-essential/ffmpeg tak lengkap"
  say "lj_deps_dasar: python3-dev ($(ls /usr/include/python3*/Python.h | head -1)) gcc ffmpeg OK"
}
lj_cc_siap(){   # GPU varian Confidential Computing (.CC) boot dgn status "not ready" → torch melihat CPU saja / CUDA error 802.
  # SOLUSI TERBUKTI (sesi casmi26, JURNAL.md 22 Sep 17:25: latih FPNet 76 mnt sukses di 1RTXPRO6000.30V.CC spot, 187 TFLOPS fp16).
  # Dipanggil SELALU (bukan hanya di .CC): pada kartu non-CC perintahnya tidak ada / no-op, jadi aman & idempoten.
  nvidia-smi conf-compute -srs 1 >/dev/null 2>&1 || true
  say "lj_cc_siap: conf-compute -srs 1 dikirim; status = $(nvidia-smi conf-compute -q 2>/dev/null | tr '\n' ' ' | cut -c1-120 || echo 'perintah tak ada (kartu non-CC)')"
}
lj_torch_fa2(){   # $1 venv — pasang torch yang ABI-nya COCOK dgn wheel flash-attn kita, lalu BUKTIKAN.
  # Insiden 23 Sep 1955g4: "pip install torch==2.11.0" dari PyPI kini memberi cu130, sedangkan wheel prebuilt kita
  # flash_attn-2.8.3+cu128torch2.11 dibangun utk cu128 -> ImportError libcudart.so.12 (gerbang venv gagal, $0,08 terbakar).
  # Katalog mjun0812 tidak punya cu130 utk torch 2.11 (cu130 hanya utk torch 2.14), jadi yang dikunci torch-nya, bukan wheelnya.
  $1/bin/pip install -q "torch==2.11.0" "torchvision" --index-url https://download.pytorch.org/whl/cu128 || fail pip-torch-cu128
  $1/bin/python - <<'PYCHK' || fail "torch-bukan-cu128 (wheel flash-attn kita dibangun utk cu128)"
import torch, sys
v = torch.version.cuda or ""
print("lj_torch_fa2: torch", torch.__version__, "cuda", v, "avail", torch.cuda.is_available(), flush=True)
sys.exit(0 if v.startswith("12.8") else 1)
PYCHK
}
lj_disk_gate(){   # $1 = GB yang dibutuhkan job RUNID ini dari volume awal; $2 = rincian
  # 28 Sep (insiden 20260928T18o7n8: eviksi → relaunch di volume sama → gerbang menghitung ulang port+venv yang SUDAH ada → FAIL palsu 34G<45G):
  # SADAR-RESUME — lolos pertama mencatat pemakaian /data per RUNID; saat resume RUNID sama, ruang yang sudah dipakai job ini dikurangkan (minimal 5 GB wajib kosong).
  local AV US NEED=$1 F=/data/.lj_disk_gate_${RUNID:-tanpa_runid}
  AV=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); US=$(df --output=used -BG /data | tail -1 | tr -dc 0-9)
  if [ -f $F ]; then
    local US0 TUMBUH; US0=$(cat $F); TUMBUH=$(( US - US0 )); [ $TUMBUH -gt 0 ] && NEED=$(( NEED - TUMBUH )); [ $NEED -lt 5 ] && NEED=5
    say "lj_disk_gate RESUME: terpakai ${US}G (lolos pertama ${US0}G) → perlu ${NEED}G dari ${1}G"
  fi
  [ "$AV" -ge "$NEED" ] || fail=disk fail "disk /data ${AV}G < ${NEED}G perlu ($2)"
  [ -f $F ] || echo "$US" > $F
  say "lj_disk_gate: ${AV}G ≥ ${NEED}G ($2)"
}
lj_pip(){   # $1 venv; sisanya paket. DEPENDENSI SELALU dipasang, dikunci pip freeze venv (torch/vllm/transformers tak bergeser). --no-deps HANYA utk berkas .whl lokal/URL.
  local V=$1; shift; [ -x $V/bin/python ] || fail "lj_pip: venv $V tak ada"
  local a; for a in "$@"; do [ "$a" = "--no-deps" ] && fail "lj_pip: --no-deps dilarang (pakai lj_pip_whl utk wheel prebuilt)"; done
  $V/bin/python -m pip freeze 2>/dev/null | grep -v -i -E "^($(printf '%s|' "$@" | sed 's/[=<>].*//g; s/|$//'))([=<> ]|$)" > /tmp/lj_kunci.txt
  $V/bin/python -m pip install -q "$@" -c /tmp/lj_kunci.txt || fail "lj_pip: pasang $* gagal"
}
lj_pip_whl(){   # $1 venv, $2 wheel (.whl) — --no-deps sah utk wheel prebuilt; $3.. dependensi eksplisit wheel itu (mis. einops) dipasang lewat lj_pip
  local V=$1 W=$2; shift 2; case "$W" in *.whl) ;; *) fail "lj_pip_whl: bukan .whl: $W";; esac
  $V/bin/python -m pip install -q --no-deps "$W" || fail "lj_pip_whl: $W"
  [ $# -gt 0 ] && lj_pip $V "$@"
}
lj_unduh_paralel(){   # $1 s3uri, $2 tujuan, $3 ukuran (byte), $4.. REG — unduh N bagian PARALEL via HTTP Range, lalu gabung.
  # Sebab (16 Sep): B2 sedang buruk — `aws s3 cp` putus berulang, dan satu aliran curl cuma ±8 MB/dtk (71,6 GB = 2,4 jam).
  # Beberapa aliran mengalikan laju, dan tiap bagian kecil bisa diulang sendiri tanpa mengorbankan bagian lain.
  # Disk: bagian dihapus SEGERA setelah disalin ke tujuan → puncak ≈ ukuran + satu bagian, bukan dua kali ukuran.
  local URI=$1 DST=$2 WANT=$3; shift 3; local RG="$*"
  local PART=${LJ_PART_BYTES:-4294967296} PAR=${LJ_PARALEL:-8} D; D=$(dirname "$DST")/.bagian_$(basename "$DST")
  local URL; URL=$(aws s3 presign "$URI" --expires-in 43200 $RG) || { echo "lj_unduh_paralel: presign gagal"; return 1; }
  local N=$(( (WANT + PART - 1) / PART ))
  echo "lj_unduh_paralel: $WANT B → $N bagian × $PART B, $PAR paralel"
  mkdir -p "$D"
  seq 0 $((N-1)) | xargs -P "$PAR" -I{} bash -c '
    i={}; D="'"$D"'"; PART='"$PART"'; WANT='"$WANT"'; URL="'"$URL"'"
    a=$(( i * PART )); b=$(( a + PART - 1 )); [ $b -ge $WANT ] && b=$(( WANT - 1 ))
    harap=$(( b - a + 1 )); f="$D/p$i"
    for t in 1 2 3 4 5; do
      [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$harap" ] && exit 0
      curl -sS -L --connect-timeout 30 -r "$a-$b" -o "$f" "$URL" || true
      [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$harap" ] && exit 0
      rm -f "$f"; sleep $(( t * 5 ))
    done
    echo "lj_unduh_paralel: bagian $i GAGAL" >&2; exit 1'
  local i harap ok=1
  for i in $(seq 0 $((N-1))); do
    harap=$PART; [ $i = $((N-1)) ] && harap=$(( WANT - i * PART ))
    [ -f "$D/p$i" ] && [ "$(stat -c %s "$D/p$i")" = "$harap" ] || { echo "lj_unduh_paralel: bagian $i hilang/ukuran salah"; ok=0; break; }
  done
  [ $ok = 1 ] || { echo "lj_unduh_paralel: ada bagian gagal → jatuh ke jalur berurutan"; return 1; }
  : > "$DST"
  for i in $(seq 0 $((N-1))); do cat "$D/p$i" >> "$DST" && rm -f "$D/p$i"; done
  rmdir "$D" 2>/dev/null
  [ "$(stat -c %s "$DST")" = "$WANT" ] || { echo "lj_unduh_paralel: hasil gabungan $(stat -c %s "$DST") ≠ $WANT"; return 1; }
  echo "lj_unduh_paralel: lengkap $WANT B"
}
lj_unduh_besar(){   # $1 s3uri, $2 tujuan, $3 ukuran harapan (byte), $4 REG-args…  — unduh berkas PULUHAN GB dgn tangguh.
  # Sebab (16 Sep, dua insiden): `aws s3 cp` tunggal PUTUS di tengah pada 71,6 GB ("Connection broken: IncompleteRead")
  #   → job 0020un mati; lalu fp8_kemas 0910fp mati lagi karena perbaikannya TIDAK dipakai ulang (disalin, bukan dibagi).
  # Jalur 1-2 = aws s3 cp (multipart paralel, cepat). Parsialnya TAK bisa dilanjutkan (multipart menulis ke offset acak
  #   → bisa berlubang), jadi tiap percobaan mulai bersih. Jalur 3-5 = curl -C - atas presigned URL (sekuensial → byte
  #   0..N dijamin sah → resume antar percobaan benar-benar aman). Kebenaran tetap digerbang sha di pemanggil.
  local URI=$1 DST=$2 WANT=$3; shift 3; local RG="$*"
  export AWS_RETRY_MODE=adaptive AWS_MAX_ATTEMPTS=10
  [ -f "$DST" ] && [ "$(stat -c %s "$DST")" != "$WANT" ] && { echo "lj_unduh_besar: parsial $(stat -c %s "$DST") ≠ $WANT → buang"; rm -f "$DST"; }
  # jalur TERCEPAT dulu: banyak aliran Range paralel. Kalau gagal, jatuh ke aws/curl berurutan di bawah (bukan menyerah).
  if lj_unduh_paralel "$URI" "$DST" "$WANT" $RG; then return 0; fi
  local u
  for u in 1 2 3 4 5 6 7 8 9 10 11 12; do
    [ -f "$DST" ] && [ "$(stat -c %s "$DST")" = "$WANT" ] && { echo "lj_unduh_besar: lengkap ($WANT B) pada percobaan $((u-1))"; return 0; }
    if [ "$u" -le 2 ]; then
      rm -f "$DST"; echo "lj_unduh_besar: percobaan $u/12 (aws s3 cp, $WANT B)"
      aws s3 cp "$URI" "$DST" $RG --only-show-errors || echo "lj_unduh_besar: percobaan $u gagal (aws)"
    else
      local URL; URL=$(aws s3 presign "$URI" --expires-in 43200 $RG) || { echo "lj_unduh_besar: presign gagal"; return 1; }
      echo "lj_unduh_besar: percobaan $u/12 (curl -C -, lanjut dari $(stat -c %s "$DST" 2>/dev/null || echo 0) B)"
      # JANGAN pakai --retry bersama -C - : saat curl mengulang SENDIRI di dalam prosesnya, ia menulis berkas dari awal
      # → kemajuan 54 GB hilang seketika (terlihat di denyut disk 127G → 181G, insiden 0930fp). Biarkan LOOP ini yang
      # mengulang: tiap iterasi memanggil curl baru, dan -C - membaca ukuran berkas saat itu → benar-benar menyambung.
      curl -sS -L -C - --connect-timeout 30 -o "$DST" "$URL" || echo "lj_unduh_besar: percobaan $u gagal (curl)"
    fi
    echo "lj_unduh_besar: sesudah $u → $(stat -c %s "$DST" 2>/dev/null || echo 0) / $WANT B"
    [ -f "$DST" ] && [ "$(stat -c %s "$DST")" = "$WANT" ] || sleep 20
  done
  [ -f "$DST" ] && [ "$(stat -c %s "$DST")" = "$WANT" ]
}
lj_impor(){   # $1 python; $2 daftar modul dipisah koma — gagal nyaring bila salah satu tak bisa diimpor (tangkap dep hilang SEBELUM GPU dipakai)
  "$1" -c "import importlib,sys; [importlib.import_module(m) for m in '$2'.split(',') if m]; print('lj_impor OK: $2')" || fail "lj_impor: $2"
}
