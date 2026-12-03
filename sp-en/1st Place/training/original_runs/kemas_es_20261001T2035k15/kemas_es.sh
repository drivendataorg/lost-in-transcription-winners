#!/bin/bash
# KEMAS v1 es-en + UJI IMAGE RESMI (Verda A100 on-demand, image cuda-13.0-docker, root, disk OS ≥100G): unduh bobot r2/r1 (B2) + base HF snapshot →
# kemas_es.py (verifikasi buka-isi, zip STORED, sha) → unggah zip ke B2 → klon runtime resmi → docker pull image resmi → data/data dari devset
# (test_metadata.csv kolom resmi audio_filename,file_duration_seconds,language=enspa + submission_format.csv) → SMOKE (5 klip, IS_SMOKE=1, ≤60 dtk)
# → FULL 155 klip (batas 7200) → score.py resmi (uv) vs ground_truth_dev.csv → marker KEMAS_ES_DONE (wer=, smoke=, full=, sha=) / FAIL.
# HIPOTESIS TERTULIS: WER resmi image = 10,09 (±0,05 drift bf16/urutan batch); full ≤ 15 mnt di A100; smoke ≤ 60 dtk. Taksiran ≤$2 (A100 22V $1,79/j ±45 mnt).
# DOKCEK: runtime README/justfile 5 Sep (commit 05b8938): image lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition:latest,
#   run = docker run --rm --gpus all --mount data/data→/code_execution/data(ro) --mount submission/→/code_execution/submission --network none IMG;
#   entrypoint unzip→uv run src/main.py; score: uv run --script score.py <gt> --predicted-path <csv>. Kontainer uid 1000 → chmod a+rwX.
# SPOT-AMAN (kebijakan user 5 Sep): volume spg-data di-mount /data; bobot/base/zip/venv/runtime/docker data-root di /data → eviksi = relaunch
# otomatis (spg_luncur) dan tiap fase skip-done (berkas ada+utuh → lewati). RESUME/skip-done per fase.
# --- v6b (22 Sep 2026) ---
# HIPOTESIS: tahap vLLM (subproses per model) mengembalikan 10 lintasan greedy; FULL: "tahap vLLM: selesai" tanpa DEGRADASI; kolam 28 Qwen;
#   uji KESETARAAN di image yang sama (PARITAS=1): lintasan r1/r2/zs_es/zs_none HF vs vLLM → |ΔWER| ≤ 0,3 poin per sistem (gerbang jv) .
# --- v6 (21 Sep 2026) ---
# HIPOTESIS: zip v6 (v5 + VibeVoice-ASR 9B ZS keluarga ketiga, 5 lintasan Qwen dibuang; kode VibeVoice vendored + stub diffusers) jalan di image resmi;
#   log SMOKE bisu; FULL (verbose lokal) → VibeVoice selesai tanpa DEGRADASI, WER VibeVoice sendiri (sdpa) ≈ 15,5 ± 1 (terukur FA2 15,48);
#   proyeksi 592 klip ≤ 105 mnt (v5 nyata di platform 101,6 mnt ≈ proyeksi replika).
# GERBANG: smoke bisu · 155 baris · Whisper×2 + VibeVoice selesai · ROVER selesai · tanpa DEGRADASI · VibeVoice sendiri ≤ 17 · proyeksi ≤ 105 mnt.
# --- v5 (21 Sep 2026) ---
# HIPOTESIS: zip v5 (v4b + whisper_lv3 + ROVER keluarga di inferensi.py, main.py = pembungkus log bisu) jalan di image resmi, 155 baris;
#   log SMOKE (jalur platform, bisu) HANYA berisi literal 'inference starting/running/complete'; FULL dijalankan LIT_LOG_VERBOSE=1 (uji lokal saja)
#   supaya waktu tiap lintasan terbaca: kedua lintasan Whisper TIDAK dilewati, 'ROVER selesai' tercetak, tanpa DEGRADASI; proyeksi 592 klip <=100 mnt.
#   Skor dev TERCEMAR (r2ft dilatih di dev) = validasi pipa saja; mutu = evaluator lipat 8,87.
# GERBANG: smoke <=60 dtk & log bisu · full 155 baris · Whisper x2 jalan · ROVER selesai · proyeksi <=100 mnt.
# --- v3 (12 Sep 2026) ---
# HIPOTESIS: zip v3 (4 aset: ckpt_r2ft, ckpt_r2, ckpt_r1, base) berjalan di image resmi dan menulis 155 baris;
#   proyeksi waktu ke 592 klip <= 100 mnt (anggaran main.py) sehingga SELURUH rencana muat; skor dev (TERCEMAR, r2ft
#   dilatih atas seluruh devset) hanya memvalidasi pipa, bukan mutu. Angka bersih = fold: 0,0923 (v2 = 0,1019).
# GERBANG: smoke <= 60 dtk DAN full menulis 155 baris DAN tak ada lintasan yang gagal DAN proyeksi 592 klip tercetak.
#   Bila proyeksi > 100 mnt: rencana dipangkas (buang r2_tempo/zs_es) SEBELUM submisi, jangan andalkan pemotong waktu saja.
# DOKCEK v3: main.py memakai (a) jalur .transcribe() utk greedy = persis yang menghasilkan papan 0,1389, dan
#   (b) jalur HF generate beam-8 = persis jobs/nbest_es/dekode_nbest.py yang mengukur 0,1015/0,0985 (fase C).
#   Perakitan MBR memakai lit_es.mbr_pilih_1 + rakit_1 yang DIVERIFIKASI lokal mereproduksi 0,0935/0,0899 dan ens 155/155.
set -u
RUNID="${RUNID:?RUNID wajib}"; NAME=kemas_es; S3=s3://lomba-arsip-khafid-2026/lomba/es/v2; S3L=s3://lomba-arsip-khafid-2026/lomba
REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; JOB=/root/job; LOG=$JOB/job.out; OUT=$JOB/out; mkdir -p $OUT; W=/data/kemas
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/KEMAS_ES_FAIL-$RUNID" $REG; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive GIT_TERMINAL_PROMPT=0
command -v aws >/dev/null || fail awscli
[ "$(curl -s -m 6 -o /dev/null -w '%{http_code}' https://s3.us-east-005.backblazeb2.com)" != "000" ] || fail b2-tak-terjangkau-subnet
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
say "BOOT runid=$RUNID host=$(hostname) ip=$(curl -s -m 5 ifconfig.me)"
# --- volume data persisten → /data (pola k1_kemas.sh: disk non-root pertama; format ext4 bila kosong) ---
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-disk; mkdir -p /data; mountpoint -q /data || { blkid "$DEV" >/dev/null 2>&1 || mkfs.ext4 -q -F "$DEV"; mount "$DEV" /data || fail mount; }
mkdir -p $W; say "volume /data: $(df -h /data | awk 'NR==2{print $2" total, "$4" bebas"}') isi: $(ls $W | tr '\n' ' ')"
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$AVAIL" -ge 8 ] || fail=disk fail "disk /data ${AVAIL}G<8G"   # 20:06: gerbang 20G salah-alarm krn bobot cache sendiri (13G) sudah di /data; yang berat ada di disk OS
AVOS=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); PERLU_OS=95; [ "${VV:-0}" = 1 ] && PERLU_OS=130; [ -n "${OMNI_B2:-}" ] && PERLU_OS=200; [ "$AVOS" -ge $PERLU_OS ] || fail=disk fail "disk OS ${AVOS}G<${PERLU_OS}G (v6: zip 38 + image 36 + ekstraksi 38; stage dihapus sesudah zip)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || fail nvidia-smi
# --- deps: docker+nvidia (image Verda cuda-docker), venv kecil utk kemas (torch cpu + safetensors + huggingface_hub), uv utk score.py ---
say deps
command -v docker >/dev/null || fail deps-docker
# docker data-root TETAP di disk OS (image resmi ±36 GB + layer ekstraksi zip 13 GB; volume 50 GB tak cukup). Audit 10:50: override /data/docker dicabut.
# FAKTA 10:50 (SSH run-3): data-root /data/docker hanya metadata (204K); layer image mendarat di penyimpanan containerd disk OS → gerbang = ruang KEDUA disk, bukan lokasi root dir.
say "docker root dir: $(docker info 2>/dev/null | awk -F': ' '/Docker Root Dir/{print $2}') | OS bebas $(df -h / | awk 'NR==2{print $4}') | /data bebas $(df -h /data | awk 'NR==2{print $4}')"
docker info >/dev/null 2>&1 || fail deps-docker-daemon
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y python3-venv python3-dev build-essential git unzip zip ffmpeg >/dev/null 2>&1 && { ok=1; break; }; say "apt gagal, coba $i"; sleep 20; done; [ "$ok" = 1 ] || fail apt-5x
for i in 1 2 3 4 5 6; do docker run --rm --gpus all nvidia/cuda:13.0.1-base-ubuntu22.04 nvidia-smi -L >/dev/null 2>&1 && break; say "docker/nvidia belum siap ($i)"; systemctl start docker; sleep 20; [ $i = 6 ] && fail deps-nvidia-container; done
VENV=$W/venv; [ -f $VENV/.ok ] || { rm -rf $VENV; python3 -m venv $VENV && $VENV/bin/pip install -q --upgrade pip && $VENV/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu && $VENV/bin/pip install -q safetensors "huggingface_hub[hf_transfer]" && touch $VENV/.ok; } || fail pip
# 24 Sep (ledger reproduksi, celah §8.1 REPRODUKSI-V9): pip freeze penuh diarsipkan di out/ (tersinkron B2), pola jv-id freeze-*.txt
$VENV/bin/python -m pip freeze > $OUT/freeze_venv_kemas.txt || fail freeze
command -v ffprobe >/dev/null || fail deps-ffprobe
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH=/root/.local/bin:$PATH; command -v uv >/dev/null || fail deps-uv
# --- bobot ---
say bobot
for pair in "r2:juara_miami_r2/checkpoint-3198" "r1:juara_miami/checkpoint-1736"; do tag=${pair%%:*}; key=${pair#*:}
  mkdir -p $W/ckpt_$tag; aws s3 sync "$S3L/$key/" $W/ckpt_$tag/ $REG --only-show-errors --exclude "rng_state.pth" --exclude "scheduler.pt" --exclude "trainer_state.json" --exclude "training_args.bin" || fail "s3-ckpt-$tag"
  [ "$(stat -c %s $W/ckpt_$tag/model.safetensors)" -gt 4000000000 ] || fail "ckpt-$tag-size"; done
[ -f $W/base/config.json ] || HF_HUB_ENABLE_HF_TRANSFER=1 $VENV/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-1.7B', local_dir='$W/base')" || fail hf-base
[ -f $W/base/chat_template.json ] && [ -f $W/base/preprocessor_config.json ] || fail base-utuh
# --- kemas ---
# 13:22: zip ditaruh di DISK OS (volume 50G tak muat stage 12G + zip 13G)
# 12:45 v2: R2_DIR = dir ckpt r2 (v2 memakai r2ft di slot ini lewat --env; v3 memakai r2 polos + r2ft terpisah)
# 12 Sep 20:05 FAIL "R2_DIR: unbound variable": penetapan ini dulu TERTELAN komentar sebaris pada baris yang sama.
say KEMAS
VER="${VER:-v3}"
ZIP=/root/submission_$VER.zip
R2_DIR="${R2_DIR:-$W/ckpt_r2}"
if [ -n "${R2_B2:-}" ] && [ ! -f "$R2_DIR/model.safetensors" ]; then mkdir -p "$R2_DIR"; aws s3 sync "$R2_B2" "$R2_DIR/" $REG --only-show-errors || fail s3-r2ft; fi
[ -f "$R2_DIR/model.safetensors" ] && [ -f "$R2_DIR/chat_template.json" ] || fail "r2-dir $R2_DIR tak utuh"
# 28 Sep (1730k13 FAIL selisih-buat sesudah zip dasar dipindah ke volume): zip dasar v13 yang SUDAH di /data (sha dicek) dipakai lagi, tak diunduh ulang
if { [ -n "${PK_B2:-}${P4_ADAPTER_B2:-}${COH_B2:-}" ] || [ "${V14T:-0}" = 1 ]; } && [ ! -s $ZIP ] && [ -s /data/zip_dasar.zip ] && [ -n "${ZIP_SHA16:-}" ]; then
  sha256sum /data/zip_dasar.zip | grep -q "^$ZIP_SHA16" && { say "zip dasar v13 di volume (sha cocok) → dipakai lagi"; mv /data/zip_dasar.zip $ZIP; } || rm -f /data/zip_dasar.zip
fi
[ -s $ZIP ] || [ -z "${ZIP_B2:-}" ] || { say "unduh zip dasar $ZIP_B2"; aws s3 cp "$ZIP_B2" $ZIP $REG --only-show-errors || rm -f $ZIP; }
[ -s $ZIP ] && [ -n "${ZIP_SHA16:-}" ] && [ ! -f $ZIP.rakit_ok ] && { sha256sum $ZIP | grep -q "^$ZIP_SHA16" || { say "sha zip dasar tak cocok → bangun ulang"; rm -f $ZIP; }; }
# v3: aset ke-4 = r2ft (r2 + SFT devset penuh). R2FT_B2 wajib utk v3; R2_DIR tetap r2 polos (juara_miami_r2).
R2FT_DIR="${R2FT_DIR:-$W/ckpt_r2ft}"
if [ -n "${R2FT_B2:-}" ] && [ ! -f "$R2FT_DIR/model.safetensors" ]; then mkdir -p "$R2FT_DIR"; aws s3 sync "$R2FT_B2" "$R2FT_DIR/" $REG --only-show-errors --exclude "optimizer.pt" --exclude "training_args.bin" || fail s3-r2ft; fi
ARG_R2FT=""; [ -f "$R2FT_DIR/model.safetensors" ] && ARG_R2FT="--r2ft $R2FT_DIR"
# v4 (opsional, WHISPER=1): faster-whisper large-v3 ct2 dari HF → aset ke-5. Terukur menambah -0,0014 (satu lintasan lang=es).
ARG_WH=""
if [ "${WHISPER:-0}" = 1 ]; then
  WH_DIR=$W/whisper_lv3
  [ -f $WH_DIR/model.bin ] || $VENV/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('${WH_REPO:-Systran/faster-whisper-large-v3}', local_dir='$WH_DIR')" || fail hf-whisper
  [ -f $WH_DIR/model.bin ] || fail whisper-tak-utuh
  ARG_WH="--whisper $WH_DIR"
fi
# v6 (VV=1): VibeVoice-ASR (HF, 17 GB) + tokenizer Qwen2.5-7B (json/txt) → aset ke-6/7; kode vendored ikut dari $JOB/vv_kode
ARG_VV=""
if [ "${VV:-0}" = 1 ]; then
  [ -f $W/vibevoice_asr/config.json ] || HF_HUB_ENABLE_HF_TRANSFER=1 $VENV/bin/python -c "from huggingface_hub import snapshot_download as s; s('microsoft/VibeVoice-ASR', local_dir='$W/vibevoice_asr', ignore_patterns=['figures/*'])" || fail hf-vibevoice
  [ -f $W/qwen25_tok/tokenizer.json ] || $VENV/bin/python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-7B', local_dir='$W/qwen25_tok', allow_patterns=['*.json','*.txt'])" || fail hf-qwen-tok
  [ -d $JOB/vv_kode/vibevoice ] || fail vv-kode-hilang
  ARG_VV="--vibevoice $W/vibevoice_asr --qwentok $W/qwen25_tok"
fi
[ "$VER" = v3 ] && [ -z "$ARG_R2FT" ] && fail r2ft-hilang
[ -s $ZIP ] || $VENV/bin/python $JOB/kemas_es.py --r2 "$R2_DIR" --r1 $W/ckpt_r1 --base $W/base $ARG_R2FT $ARG_WH $ARG_VV --src $JOB --out $ZIP --stage /root/kemas_stage 2>&1 | tee $OUT/kemas.txt || fail kemas
# v9 (24 Sep, OMNI_B2): zip v8c (ZIP_B2, sha dicek) + kode v9 + assets/omni_fp8 → zip v9 lewat rakit_v9.py (aset v8c disalin entri demi entri,
#   CRC dijaga; hanya inferensi.py/lit_es.py/tahap_omni.py yang berganti). Zip dasar dipindah ke volume supaya disk OS cukup (35 + 68 GB).
if [ -n "${OMNI_B2:-}" ] && ! unzip -l $ZIP | grep -q "assets/omni_fp8/config.json"; then
  [ -n "${ZIP_B2:-}" ] && [ -n "${ZIP_SHA16:-}" ] || fail v9-butuh-zip-dasar-bersha
  # 24 Sep (v10): folder PER SUMBER — dulu $W/omni_fp8 tetap ⇒ FP8 v9 lama (14 berkas) dianggap lengkap & unduhan FP8 baru DILEWATI (v10 akan membawa Omni v9)
  OF=$W/omni_fp8_$(echo "$OMNI_B2" | md5sum | cut -c1-10); NB=$(aws s3 ls "$OMNI_B2/" --recursive $REG | grep -c .); [ "$NB" -gt 5 ] || fail omni-b2-kosong
  [ "$(find $OF -type f 2>/dev/null | wc -l)" = "$NB" ] || { mkdir -p $OF; aws s3 sync "$OMNI_B2/" $OF/ $REG --only-show-errors || fail s3-omni; }
  [ "$(find $OF -type f | wc -l)" = "$NB" ] || fail "omni-tak-utuh $(find $OF -type f | wc -l)!=$NB"
  say "RAKIT v9: zip v8c + omni_fp8 ($(du -sh $OF | cut -f1))"
  mv $ZIP /data/zip_dasar.zip || fail pindah-zip-dasar
  $VENV/bin/python $JOB/rakit_v9.py /data/zip_dasar.zip $JOB $OF $ZIP > $OUT/rakit_v9.txt 2>&1; cat $OUT/rakit_v9.txt
  grep -q RAKIT-V9-OK $OUT/rakit_v9.txt || fail rakit-v9
  # 24 Sep (ceklis klaim, keputusan user: LICENSE MPL-2.0 WAJIB di akar zip mulai v10)
  unzip -l $ZIP | awk '{print $4}' | grep -qx LICENSE || fail license-tak-ada-di-zip
  rm -f /data/zip_dasar.zip
fi
# v12 (27 Sep, WHFT_B2 = folder CT2 Whisper-FT di B2): zip dasar (ZIP_B2, mis. v11, sha dicek) + assets/whisper_lv3/ DIGANTI utuh lewat rakit_ganti.py
#   (entri lain disalin mentah, CRC dijaga; kode TAK berubah). Gerbang: RAKIT-GANTI-OK + berkas CT2 wajib.
if [ -n "${WHFT_B2:-}" ] && [ ! -f $ZIP.rakit_ok ]; then   # $ZIP.rakit_ok = zip SUDAH v12 (RESUME: jangan hapus/rakit ulang)
  [ -n "${ZIP_B2:-}" ] && [ -n "${ZIP_SHA16:-}" ] || fail v12-butuh-zip-dasar-bersha
  WHD=$W/whft_$(echo "$WHFT_B2" | md5sum | cut -c1-10); NB=$(aws s3 ls "$WHFT_B2/" --recursive $REG | grep -c .); [ "$NB" -ge 5 ] || fail whft-b2-kosong
  [ "$(find $WHD -type f 2>/dev/null | wc -l)" = "$NB" ] || { mkdir -p $WHD; aws s3 sync "$WHFT_B2/" $WHD/ $REG --only-show-errors || fail s3-whft; }
  [ "$(find $WHD -type f | wc -l)" = "$NB" ] || fail "whft-tak-utuh $(find $WHD -type f | wc -l)!=$NB"
  say "RAKIT v12: zip dasar + whisper_lv3 ← Whisper-FT ($(du -sh $WHD | cut -f1))"
  mv $ZIP /data/zip_dasar.zip || fail pindah-zip-dasar
  $VENV/bin/python $JOB/rakit_ganti.py /data/zip_dasar.zip assets/whisper_lv3/ $WHD $ZIP > $OUT/rakit_ganti.txt 2>&1; grep -v DENYUT $OUT/rakit_ganti.txt
  grep -q RAKIT-GANTI-OK $OUT/rakit_ganti.txt || fail rakit-ganti
  unzip -l $ZIP | awk '{print $4}' | grep -qx LICENSE || fail license-tak-ada-di-zip
  rm -f /data/zip_dasar.zip; touch $ZIP.rakit_ok
fi
# v13 (28 Sep, PK_B2 = dir ekspor Parakeet runtime di B2): zip dasar v12 (ZIP_B2, sha dicek) → rakit_v13.py: inferensi.py ← inferensi_v13.py; + parakeet_rt.py,
#   selisih16.py, assets/parakeet_ft/ (ekspor fp32 + NOTICE CC-BY-4.0), assets/ckpt_r2ft_delta/ (selisih 16-bit thd ckpt_r2; dirakit ulang di paket saat mulai);
#   BUANG assets/ckpt_r2ft/model.safetensors (config/tokenizer tetap). Gerbang: selisih dirakit ulang bit-identik DI SINI dulu; RAKIT-V13-OK; LICENSE ada.
if [ -n "${PK_B2:-}" ] && [ ! -f $ZIP.rakit_ok ]; then
  [ -n "${ZIP_B2:-}" ] && [ -n "${ZIP_SHA16:-}" ] || fail v13-butuh-zip-dasar-bersha
  for f in inferensi_v13.py parakeet_rt.py selisih16.py rakit_v13.py; do [ -s $JOB/$f ] || fail "v13-$f-hilang"; done
  $VENV/bin/python -c "import numpy" 2>/dev/null || $VENV/bin/pip install -q numpy || fail v13-numpy   # 1730k13 FAIL: venv kemas tanpa numpy (selisih16)
  $VENV/bin/python -c "import numpy; print('numpy', numpy.__version__)" | tee -a $LOG || fail v13-numpy-impor
  PKD=$W/pk_$(echo "$PK_B2" | md5sum | cut -c1-10); mkdir -p $PKD
  for f in meta.json enc.safetensors dec.safetensors pre.safetensors; do [ -s $PKD/$f ] || aws s3 cp "$PK_B2/$f" $PKD/$f $REG --only-show-errors || fail "s3-pk-$f"; done
  printf '%s\n' "Parakeet-TDT-0.6b-v3 (NVIDIA) fine-tuned for this submission; original model: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3" \
    "Licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: fine-tuned on Bangor Miami corpus + synthetic data; weights exported for a NeMo-free runtime." > $PKD/NOTICE
  mv $ZIP /data/zip_dasar.zip || fail pindah-zip-dasar
  DL=$W/delta_r2ft; rm -rf $DL /data/s16a /data/s16b; mkdir -p /data/s16a /data/s16b
  unzip -p /data/zip_dasar.zip assets/ckpt_r2/model.safetensors > /data/s16a/model.safetensors || fail unzip-r2
  unzip -p /data/zip_dasar.zip assets/ckpt_r2ft/model.safetensors > /data/s16b/model.safetensors || fail unzip-r2ft
  $VENV/bin/python $JOB/selisih16.py buat /data/s16a/model.safetensors /data/s16b/model.safetensors $DL | tee $OUT/selisih_buat.txt; grep -q BUAT-OK $OUT/selisih_buat.txt || fail selisih-buat
  $VENV/bin/python $JOB/selisih16.py rakit /data/s16a/model.safetensors $DL /data/s16b/rakit.safetensors | tee $OUT/selisih_rakit.txt; grep -q "RAKIT-OK" $OUT/selisih_rakit.txt || fail selisih-rakit
  cmp -s /data/s16b/rakit.safetensors /data/s16b/model.safetensors || fail selisih-tak-identik; rm -rf /data/s16a /data/s16b
  say "RAKIT v13: zip v12 + Parakeet ($(du -sh $PKD | cut -f1)) + ckpt_r2ft sbg selisih ($(du -sh $DL | cut -f1))"
  $VENV/bin/python $JOB/rakit_v13.py /data/zip_dasar.zip $ZIP --ganti inferensi.py=$JOB/inferensi_v13.py --tambah1 parakeet_rt.py=$JOB/parakeet_rt.py \
    --tambah1 selisih16.py=$JOB/selisih16.py --tambah assets/parakeet_ft/=$PKD --tambah assets/ckpt_r2ft_delta/=$DL --buang assets/ckpt_r2ft/model.safetensors > $OUT/rakit_v13.txt 2>&1
  grep -v DENYUT $OUT/rakit_v13.txt; grep -q RAKIT-V13-OK $OUT/rakit_v13.txt || fail rakit-v13
  unzip -l $ZIP | awk '{print $4}' | grep -qx LICENSE || fail license-tak-ada-di-zip
  rm -f /data/zip_dasar.zip; touch $ZIP.rakit_ok
fi
# v14 (29 Sep, P4_ADAPTER_B2 = dir adapter Phi-4 FT di B2): zip dasar v13 (ZIP_B2, sha dicek) → rakit_v13.py: inferensi.py ← inferensi_v14.py; + pak16.py;
#   + assets/phi4/ (berkas NON-bobot HF PR #70) + assets/phi4/adapter/adapter_config.json; bobot besar TERKOMPRES pak16 (tanpa rugi) di assets/pak16/<rel>/:
#   vibevoice_asr/*.safetensors, ckpt_r2/model.safetensors, phi4/model-*.safetensors, phi4/adapter/adapter_model.safetensors; entri asli VibeVoice & ckpt_r2 DIBUANG.
#   Gerbang: tiap pak dibuka ulang di sini = sha256 asli; RAKIT-V13-OK (alat generik); LICENSE ada; zip ≤ 62,25 GB (terbukti diterima).
if [ -n "${P4_ADAPTER_B2:-}" ] && [ ! -f $ZIP.rakit_ok ]; then
  [ -n "${ZIP_B2:-}" ] && [ -n "${ZIP_SHA16:-}" ] || fail v14-butuh-zip-dasar-bersha
  for f in inferensi_v14.py pak16.py rakit_v13.py; do [ -s $JOB/$f ] || fail "v14-$f-hilang"; done
  [ -s /data/zip_dasar.zip ] || mv $ZIP /data/zip_dasar.zip || fail pindah-zip-dasar
  P4=/data/p4asset; PK=/data/p4pak; mkdir -p $P4/adapter $PK
  [ -f $P4/.ok ] || { HF_HUB_ENABLE_HF_TRANSFER=0 $VENV/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('microsoft/Phi-4-multimodal-instruct', revision='refs/pr/70', local_dir='$P4',
  ignore_patterns=['vision-lora/*', 'speech-lora/*', 'examples/*', 'figures/*', '*.pdf', '*.md', '.gitattributes'])" > $OUT/p4_unduh.txt 2>&1 && touch $P4/.ok; } || { tail -5 $OUT/p4_unduh.txt; fail p4-unduh; }
  for f in adapter_config.json adapter_model.safetensors; do [ -s $P4/adapter/$f ] || aws s3 cp "$P4_ADAPTER_B2/$f" $P4/adapter/$f $REG --only-show-errors || fail "s3-p4-$f"; done
  # r2 (29 Sep): encoder audio hasil latih (opsional; ada ⇒ wajib ikut & dikompres)
  aws s3 ls "$P4_ADAPTER_B2/audio_embed.safetensors" $REG >/dev/null 2>&1 && { [ -s $P4/adapter/audio_embed.safetensors ] || aws s3 cp "$P4_ADAPTER_B2/audio_embed.safetensors" $P4/adapter/audio_embed.safetensors $REG --only-show-errors || fail s3-p4-audio; }
  ls $P4/model-0000*-of-*.safetensors >/dev/null 2>&1 && [ -s $P4/config.json ] && [ -s $P4/tokenizer.json ] && [ -s $P4/preprocessor_config.json ] || fail p4-berkas-kurang
  printf '%s\n' "Phi-4-multimodal-instruct (Microsoft) — MIT License (https://huggingface.co/microsoft/Phi-4-multimodal-instruct, revision refs/pr/70 'Convert to HF format')." \
    "The speech LoRA adapter (assets/phi4/adapter) was fine-tuned for this submission on the Bangor Miami corpus + synthetic data." > $P4/NOTICE
  rm -rf $P4/.cache
  # daftar berkas yang dikompres (jalur relatif di bawah assets/)
  VVS=$(unzip -Z1 /data/zip_dasar.zip | grep -E '^assets/(vibevoice_asr/.*\.safetensors|parakeet_ft/.*\.safetensors|whisper_lv3/model\.bin)$'); [ -n "$VVS" ] || fail v14-vv-tak-ada   # r2: + Parakeet & Whisper (ruang utk encoder audio Phi-4)
  echo "$VVS" | grep -q vibevoice_asr && echo "$VVS" | grep -q parakeet_ft && echo "$VVS" | grep -q whisper_lv3/model.bin || fail v14-daftar-pak-kurang
  EX=/data/p4ex; mkdir -p $EX
  for n in $VVS assets/ckpt_r2/model.safetensors; do r=${n#assets/}
    [ -f $PK/$r/meta.json ] && continue
    mkdir -p $EX/$(dirname $r); unzip -p /data/zip_dasar.zip $n > $EX/$r || fail "unzip-$r"
    $VENV/bin/python $JOB/pak16.py pak $EX/$r $PK/$r | tee -a $OUT/pak16.txt; grep -q "PAK-OK $(basename $r)" $OUT/pak16.txt || fail "pak-$r"
    $VENV/bin/python $JOB/pak16.py buka $PK/$r $EX/$r.cek | tee -a $OUT/pak16.txt; cmp -s $EX/$r $EX/$r.cek || fail "pak-tak-identik-$r"; rm -f $EX/$r $EX/$r.cek
  done
  for f in $(cd $P4 && ls model-0000*-of-*.safetensors) adapter/adapter_model.safetensors $( [ -s $P4/adapter/audio_embed.safetensors ] && echo adapter/audio_embed.safetensors); do r=phi4/$f
    [ -f $PK/$r/meta.json ] || { $VENV/bin/python $JOB/pak16.py pak $P4/$f $PK/$r | tee -a $OUT/pak16.txt; grep -q "PAK-OK $(basename $f)" $OUT/pak16.txt || fail "pak-$r"
      $VENV/bin/python $JOB/pak16.py buka $PK/$r $EX/cek.bin | tee -a $OUT/pak16.txt; cmp -s $P4/$f $EX/cek.bin || fail "pak-tak-identik-$r"; rm -f $EX/cek.bin; }
  done
  P4N=/data/p4nonbobot; rm -rf $P4N; mkdir -p $P4N; (cd $P4 && find . -type f ! -name 'model-0000*-of-*.safetensors' ! -path './adapter/adapter_model.safetensors' ! -path './adapter/audio_embed.safetensors' ! -name '.ok' -exec cp --parents {} $P4N/ \;) || fail p4-nonbobot
  say "RAKIT v14: zip v13 + Phi-4 non-bobot ($(du -sh $P4N | cut -f1)) + pak16 ($(du -sh $PK | cut -f1)); buang mentah: $(echo $VVS | wc -w) berkas + ckpt_r2"
  BUANG=""; for n in $VVS assets/ckpt_r2/model.safetensors; do BUANG="$BUANG --buang $n"; done
  $VENV/bin/python $JOB/rakit_v13.py /data/zip_dasar.zip $ZIP --ganti inferensi.py=$JOB/inferensi_v14.py --tambah1 pak16.py=$JOB/pak16.py \
    --tambah assets/phi4/=$P4N --tambah assets/pak16/=$PK $BUANG > $OUT/rakit_v14.txt 2>&1
  grep -v DENYUT $OUT/rakit_v14.txt; grep -q RAKIT-V13-OK $OUT/rakit_v14.txt || fail rakit-v14
  unzip -l $ZIP | awk '{print $4}' | grep -qx LICENSE || fail license-tak-ada-di-zip
  ZS=$(stat -c %s $ZIP); say "zip v14 $ZS bita"; [ "$ZS" -le 62250000000 ] || fail "zip-v14-${ZS}-lewat-62,25GB"
  rm -f /data/zip_dasar.zip; touch $ZIP.rakit_ok
fi
# v14t (29 Sep, V14T=1): zip dasar v13 (ZIP_B2, sha dicek) → rakit_v13.py --ganti inferensi.py=inferensi_v14t.py (Omni TTA ≤60 dtk); aset & kode lain IDENTIK (CRC).
if [ "${V14T:-0}" = 1 ] && [ ! -f $ZIP.rakit_ok ]; then
  [ -n "${ZIP_B2:-}" ] && [ -n "${ZIP_SHA16:-}" ] || fail v14t-butuh-zip-dasar-bersha
  V14T_INF="${V14T_INF:-inferensi_v14t.py}"   # 29 Sep: v14tq = inferensi_v14tq.py (+ r2ft tempo ≤60 dtk)
  for f in $V14T_INF rakit_v13.py; do [ -s $JOB/$f ] || fail "v14t-$f-hilang"; done
  [ -s /data/zip_dasar.zip ] || mv $ZIP /data/zip_dasar.zip || fail pindah-zip-dasar
  $VENV/bin/python $JOB/rakit_v13.py /data/zip_dasar.zip $ZIP --ganti inferensi.py=$JOB/$V14T_INF > $OUT/rakit_v14t.txt 2>&1
  grep -v DENYUT $OUT/rakit_v14t.txt; grep -q RAKIT-V13-OK $OUT/rakit_v14t.txt || fail rakit-v14t
  unzip -l $ZIP | awk '{print $4}' | grep -qx LICENSE || fail license-tak-ada-di-zip
  rm -f /data/zip_dasar.zip; touch $ZIP.rakit_ok
fi
# v15 (1 Okt, COH_B2 = dir Cohere-FT FORMAT RESMI bf16 di B2, cohrt_es 1735rt): zip dasar v14t (ZIP_B2, sha dicek) → rakit_v13.py: inferensi.py ← inferensi_v15.py;
#   + pak16.py + tahap_cohere.py + assets/cohere/ (berkas NON-bobot resmi + LICENSE Apache-2.0 + NOTICE); bobot besar TERKOMPRES pak16 (tanpa rugi, pola v14) di
#   assets/pak16/<rel>/: vibevoice_asr/*.safetensors, parakeet_ft/*.safetensors, whisper_lv3/model.bin, ckpt_r2/model.safetensors, cohere/model.safetensors.
#   Gerbang: tiap pak dibuka ulang = sha256 asli; RAKIT-V13-OK; LICENSE ada; zip ≤ 62,25 GB. W6 (bobot Cohere) DITANAM di inferensi_v15.py (LIT_W6 bawaan).
if [ -n "${COH_B2:-}" ] && [ ! -f $ZIP.rakit_ok ]; then
  [ -n "${ZIP_B2:-}" ] && [ -n "${ZIP_SHA16:-}" ] || fail v15-butuh-zip-dasar-bersha
  for f in inferensi_v15.py pak16.py rakit_v13.py tahap_cohere.py; do [ -s $JOB/$f ] || fail "v15-$f-hilang"; done
  [ -s /data/zip_dasar.zip ] || mv $ZIP /data/zip_dasar.zip || fail pindah-zip-dasar
  CO=/data/cohasset; PK=/data/cohpak; mkdir -p $CO $PK
  [ -f $CO/.ok ] || { aws s3 sync "$COH_B2/" $CO/ $REG --only-show-errors && touch $CO/.ok; } || fail s3-cohere
  [ -s $CO/model.safetensors ] && [ -s $CO/config.json ] && [ -s $CO/tokenizer.model ] && [ -s $CO/modeling_cohere_asr.py ] || fail cohere-berkas-kurang
  [ -s $CO/LICENSE ] || curl -sfL -m 60 https://www.apache.org/licenses/LICENSE-2.0.txt -o $CO/LICENSE || fail lisensi-apache-unduh
  grep -q "Apache License" $CO/LICENSE || fail lisensi-apache-isi
  printf '%s\n' "Cohere Transcribe 03-2026 (Cohere Labs) — Apache License 2.0 (https://huggingface.co/CohereLabs/cohere-transcribe-03-2026; weights obtained from the byte-identical public mirror evewashere/cohere-transcribe-03-2026-ungated, sha256 of model.safetensors verified equal to the official file)." \
    "The weights in this directory were fully fine-tuned for this submission on the Bangor Miami corpus + synthetic data (MODIFIED from the original)." > $CO/NOTICE
  VVS=$(unzip -Z1 /data/zip_dasar.zip | grep -E '^assets/(vibevoice_asr/.*\.safetensors|parakeet_ft/.*\.safetensors|whisper_lv3/model\.bin)$'); [ -n "$VVS" ] || fail v15-vv-tak-ada
  echo "$VVS" | grep -q vibevoice_asr && echo "$VVS" | grep -q parakeet_ft && echo "$VVS" | grep -q whisper_lv3/model.bin || fail v15-daftar-pak-kurang
  EX=/data/cohex; mkdir -p $EX
  for n in $VVS assets/ckpt_r2/model.safetensors; do r=${n#assets/}
    [ -f $PK/$r/meta.json ] && continue
    mkdir -p $EX/$(dirname $r); unzip -p /data/zip_dasar.zip $n > $EX/$r || fail "unzip-$r"
    $VENV/bin/python $JOB/pak16.py pak $EX/$r $PK/$r | tee -a $OUT/pak16.txt; grep -q "PAK-OK $(basename $r)" $OUT/pak16.txt || fail "pak-$r"
    $VENV/bin/python $JOB/pak16.py buka $PK/$r $EX/$r.cek | tee -a $OUT/pak16.txt; cmp -s $EX/$r $EX/$r.cek || fail "pak-tak-identik-$r"; rm -f $EX/$r $EX/$r.cek
  done
  r=cohere/model.safetensors
  [ -f $PK/$r/meta.json ] || { $VENV/bin/python $JOB/pak16.py pak $CO/model.safetensors $PK/$r | tee -a $OUT/pak16.txt; grep -q "PAK-OK model.safetensors" $OUT/pak16.txt || fail "pak-$r"
    $VENV/bin/python $JOB/pak16.py buka $PK/$r $EX/cek.bin | tee -a $OUT/pak16.txt; cmp -s $CO/model.safetensors $EX/cek.bin || fail "pak-tak-identik-$r"; rm -f $EX/cek.bin; }
  CON=/data/cohnonbobot; rm -rf $CON; mkdir -p $CON; (cd $CO && find . -maxdepth 1 -type f ! -name model.safetensors ! -name '.ok' ! -name 'README.md' -exec cp {} $CON/ \;) || fail cohere-nonbobot
  say "RAKIT v15: zip v14t + Cohere non-bobot ($(du -sh $CON | cut -f1)) + pak16 ($(du -sh $PK | cut -f1)); buang mentah: $(echo $VVS | wc -w) berkas + ckpt_r2"
  # 1 Okt: W6 (bobot Cohere) ditentukan vonis K6 (cpu_es 1700k6) yang berjalan PARALEL ⇒ tunggu berkas W6_B2 (isi 0.06|0.10|0.14) lalu tanam sbg bawaan LIT_W6
  INF=$JOB/inferensi_v15.py
  if [ -n "${W6_B2:-}" ]; then
    for i in $(seq 1 240); do aws s3 cp "$W6_B2" /tmp/w6.txt $REG --only-show-errors >/dev/null 2>&1 && break; [ $(( i % 10 )) = 1 ] && say "menunggu W6 dari vonis K6 ($i/240)"; sleep 30; done
    W6V=$(tr -dc '0-9.' < /tmp/w6.txt 2>/dev/null); [[ "$W6V" =~ ^0\.(06|10|14)$ ]] || fail "w6-tak-sah-[$W6V]"
    sed "s/os.environ.get(\"LIT_W6\", \"0.10\")/os.environ.get(\"LIT_W6\", \"$W6V\")/" $JOB/inferensi_v15.py > /data/inferensi_v15_w6.py
    grep -q "LIT_W6\", \"$W6V\")" /data/inferensi_v15_w6.py || fail w6-tak-tertanam; INF=/data/inferensi_v15_w6.py; say "W6 = $W6V (vonis K6) ditanam"
  fi
  BUANG=""; for n in $VVS assets/ckpt_r2/model.safetensors; do BUANG="$BUANG --buang $n"; done
  $VENV/bin/python $JOB/rakit_v13.py /data/zip_dasar.zip $ZIP --ganti inferensi.py=$INF --tambah1 pak16.py=$JOB/pak16.py --tambah1 tahap_cohere.py=$JOB/tahap_cohere.py \
    --tambah assets/cohere/=$CON --tambah assets/pak16/=$PK $BUANG > $OUT/rakit_v15.txt 2>&1
  grep -v DENYUT $OUT/rakit_v15.txt; grep -q RAKIT-V13-OK $OUT/rakit_v15.txt || fail rakit-v15
  unzip -l $ZIP | awk '{print $4}' | grep -qx LICENSE || fail license-tak-ada-di-zip
  ZS=$(stat -c %s $ZIP); say "zip v15 $ZS bita"; [ "$ZS" -le 62250000000 ] || fail "zip-v15-${ZS}-lewat-62,25GB"
  rm -f /data/zip_dasar.zip; touch $ZIP.rakit_ok
fi
rm -rf /root/kemas_stage   # stage 12 GB dihapus SEGERA setelah zip (puncak disk OS: zip 13 + image 36 + ekstraksi 13 = 62 < 96)
[ -f $OUT/kemas.txt ] && { grep -q '"sha256"' $OUT/kemas.txt || fail kemas-json; }; unzip -l $ZIP | tail -3; unzip -p $ZIP main.py | diff -q - $JOB/main.py || fail zip-main-diff
SHA=$(sha256sum $ZIP | cut -c1-16); say "zip sha=$SHA $(du -h $ZIP | cut -f1)"
# 24 Sep (1640k10): unggah zip 67 GB ±21–30 mnt TANPA baris log ⇒ peluncur hampir memvonis MATI-BISU (30 mnt) ⇒ denyut tiap 5 mnt selama unggah.
SHAFULL=$(sha256sum $ZIP | cut -d" " -f1); ZIPB2="${ZIP_B2:-$OUTS3/submission_$VER.zip}"; { [ -n "${OMNI_B2:-}${WHFT_B2:-}${PK_B2:-}${P4_ADAPTER_B2:-}${COH_B2:-}" ] || [ "${V14T:-0}" = 1 ]; } && ZIPB2="$OUTS3/submission_$VER.zip"
if [ -n "${ZIP_B2:-}" ] && [ -z "${OMNI_B2:-}${WHFT_B2:-}${PK_B2:-}${P4_ADAPTER_B2:-}${COH_B2:-}" ] && [ "${V14T:-0}" != 1 ]; then say "zip dasar dari B2 → tidak diunggah ulang ($ZIP_B2)"; else
  ( while sleep 300; do say "DENYUT-UNGGAH zip $VER ke B2 ($(du -h $ZIP | cut -f1))"; done ) & DU=$!
  aws s3 ls "$OUTS3/submission_$VER.zip" $REG >/dev/null 2>&1 || aws s3 cp $ZIP "$OUTS3/submission_$VER.zip" $REG --only-show-errors || { kill $DU; fail s3-zip; }
  kill $DU 2>/dev/null; say "zip $VER di B2: $OUTS3/submission_$VER.zip sha256 $SHAFULL"; fi
# --- runtime resmi ---
# 13:22: runtime + submission/ (hardlink zip) di disk OS, satu filesystem dgn zip. (13:34 FAIL copy-clips: komentar sebaris menelan git clone → komentar dipindah ke baris sendiri)
# 22 Sep FAIL 0710k6d: instance tak bisa menjangkau github.com (timeout 132 dtk) → cermin repo runtime di B2 (dikloning 22 Sep, repo kecil) dipakai DULU, GitHub cadangan 3×.
say RUNTIME; RT=/root/rt
if [ ! -d $RT/.git ]; then
  aws s3 cp $S3/runtime/lit_runtime_repo.tgz /root/lit_runtime_repo.tgz $REG --only-show-errors && tar xzf /root/lit_runtime_repo.tgz -C /root && mv /root/rtrepo $RT && say "runtime dari cermin B2 ($(cd $RT && git log -1 --format=%h))"
  for i in 1 2 3; do [ -d $RT/.git ] && break; git clone -q https://github.com/drivendataorg/lost-in-transcription-runtime.git $RT && break; say "git clone gagal ($i)"; sleep 20; done
fi
[ -d $RT/.git ] || fail git-runtime
cd $RT && mkdir -p data/data/clips submission && rm -rf data/data/clips/* submission/submission.csv submission/log.txt
[ -s $W/enspa_dev.tar.gz ] || aws s3 cp $S3L/es/enspa_dev.tar.gz $W/enspa_dev.tar.gz $REG --only-show-errors || fail s3-dev; sha256sum $W/enspa_dev.tar.gz | grep -q 504fbee8e98bb431 || fail dev-sha
mkdir -p $W/dev && tar xzf $W/enspa_dev.tar.gz -C $W/dev || fail untar; cp $W/dev/enspa_dev/clips/*.mp3 data/data/clips/ || fail copy-clips
$VENV/bin/python - <<'PY' || fail format
import csv, os, subprocess
names = sorted(os.listdir('data/data/clips')); assert len(names) == 155, len(names)
with open('data/data/test_metadata.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['audio_filename', 'file_duration_seconds', 'language'])
    for n in names:
        d = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f'data/data/clips/{n}'], capture_output=True, text=True).stdout.strip() or 0)
        w.writerow([n, int(round(d)), 'enspa'])
with open('data/data/submission_format.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['audio_filename', 'transcript']); [w.writerow([n, '']) for n in names]
print('format ok', len(names))
PY
chmod -R a+rwX submission data
# 10:30 FAIL docker-pull: ACR tidak punya tag :latest (justfile) — tag yang ADA & lulus di nah/jv = :gpu-latest (DOKCEK track-nahuatl/jobs/kemas/kemas.sh). Urutan eksplisit, tiap langkah dicatat.
# 12 Sep 20:19-20:49: ACR mencekik ke 1 MB/dtk (17/21 lapisan lalu mandek 30 mnt). Pull kini DIBATASI WAKTU (PULL_MAKS, bawaan 900 dtk);
# lewat batas -> jatuh ke build lokal dari runtime/ yang memakai uv.lock panitia (versi pustaka identik, ±25 mnt, jaringan 12 MB/dtk).
# PULL_MAKS=1 utk praktis MELEWATI ACR (timeout GNU: 0 = TANPA batas, jadi jangan pakai 0).
IMG=local.invalid/lost-in-transcription-competition:dev; ACR=lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition
# 12 Sep: eviksi spot menghapus disk OS → image hasil build (25 mnt) HILANG. Simpan sekali ke B2, muat ulang ±6 mnt.
IMG_B2="$S3/image/lit_runtime.tar"
if ! docker image inspect $IMG >/dev/null 2>&1 && aws s3 ls "$IMG_B2" $REG >/dev/null 2>&1; then
  say "muat image dari B2 (hindari pull ACR & build 25 mnt)"
  aws s3 cp "$IMG_B2" /root/lit_runtime.tar $REG --only-show-errors && docker load -i /root/lit_runtime.tar > $OUT/load.txt 2>&1 && docker tag lit-runtime:v1 $IMG
  rm -f /root/lit_runtime.tar
  docker image inspect $IMG >/dev/null 2>&1 && say "image dari B2 SIAP" || say "muat dari B2 gagal → jalur biasa"
fi
if ! docker image inspect $IMG >/dev/null 2>&1; then
  for tag in gpu-latest latest; do say "docker pull $ACR:$tag"
    ( while sleep 120; do say "pull-denyut $tag lapisan_selesai=$(grep -c 'Pull complete' $OUT/pull_$tag.txt 2>/dev/null) disk-os=$(df -h / | awk 'NR==2{print $3}')"; done ) & PD=$!   # 10:55: pull 36 GB bisa >30 mnt → tanpa denyut peluncur memvonis MATI-BISU
    if timeout ${PULL_MAKS:-900} docker pull $ACR:$tag > $OUT/pull_$tag.txt 2>&1; then kill $PD 2>/dev/null; docker tag $ACR:$tag $IMG; say "image resmi $tag dipakai"; break; else kill $PD 2>/dev/null; tail -1 $OUT/pull_$tag.txt; fi; done
  docker image inspect $IMG >/dev/null 2>&1 || { say "pull gagal semua tag → build lokal dari runtime/ (justfile: --target runtime, ±20 mnt)"; DOCKER_BUILDKIT=1 docker build runtime/ --platform=linux/amd64 --target runtime --tag $IMG > $OUT/build.txt 2>&1 || { tail -5 $OUT/build.txt; fail docker-build; }; }
fi
docker image inspect $IMG >/dev/null 2>&1 || fail image-tak-ada
if ! aws s3 ls "$IMG_B2" $REG >/dev/null 2>&1; then
  say "simpan image ke B2 utk run berikutnya (sekali saja)"
  docker tag $IMG lit-runtime:v1
  docker save lit-runtime:v1 -o /root/lit_runtime.tar && aws s3 cp /root/lit_runtime.tar "$IMG_B2" $REG --only-show-errors && say "image tersimpan di B2 ($(du -h /root/lit_runtime.tar | cut -f1))" || say "simpan image GAGAL (tidak fatal)"
  rm -f /root/lit_runtime.tar
fi
# 22 Sep 18:50: stok 1×GPU kosong → mesin multi-GPU boleh, tapi uji tetap SETARA runtime juri (1×A100): kontainer hanya melihat GPU 0
NGPU=$(nvidia-smi -L | grep -c GPU); GPUARG=all; [ "$NGPU" -gt 1 ] && GPUARG=device=0; say "GPU terlihat $NGPU → docker --gpus $GPUARG"
RUN="docker run --rm --gpus $GPUARG --shm-size=8g --mount type=bind,source=$RT/data/data,target=/code_execution/data,readonly --mount type=bind,source=$RT/submission/,target=/code_execution/submission --network none"
rm -f submission/submission.zip; ln $ZIP submission/submission.zip || cp $ZIP submission/submission.zip || fail zip-link; [ "$(stat -c %s submission/submission.zip)" = "$(stat -c %s $ZIP)" ] || fail zip-size
# --- SMOKE: 5 klip, IS_SMOKE=1 ---
say SMOKE; mv data/data data/data_full && mkdir -p data/data/clips && head -1 data/data_full/test_metadata.csv > data/data/test_metadata.csv && head -1 data/data_full/submission_format.csv > data/data/submission_format.csv
for n in $(tail -n +2 data/data_full/submission_format.csv | head -5 | cut -d, -f1); do cp data/data_full/clips/$n data/data/clips/; grep "^$n," data/data_full/test_metadata.csv >> data/data/test_metadata.csv; echo "$n," >> data/data/submission_format.csv; done; chmod -R a+rX data
rm -f submission/submission.csv submission/log.txt; T0=$(date +%s); $RUN -e LOST_IN_TRANSCRIPTION_IS_SMOKE=1 $IMG > $OUT/run_smoke.txt 2>&1; T1=$(date +%s); SM=$((T1-T0)); cp submission/log.txt $OUT/log_smoke.txt 2>/dev/null
say "smoke wall $SM dtk (batas 60)"; cat $OUT/run_smoke.txt | head -20
# v5: jalur platform harus BISU (aturan log lomba). Baris entrypoint panitia (set -x, daftar zip, uv) bukan milik kita; yang DILARANG =
# baris log() kita "[   12.3s] ..." / DENYUT / Traceback / peringatan pustaka. Literal status wajib ada.
grep -qx "inference starting" $OUT/run_smoke.txt && grep -qx "inference complete" $OUT/run_smoke.txt || fail smoke-literal-status-hilang
grep -qE "^\[ *[0-9]+\.[0-9]s\]|DENYUT|Traceback|UserWarning|FutureWarning|ctranslate2|asr_text" $OUT/run_smoke.txt && fail smoke-log-tidak-bisu
# 22 Sep: batas log platform 500 baris; entrypoint panitia ±439 baris di smoke → denyut main.py 300 dtk. Gerbang: smoke log.txt ≤ 450 baris.
NLOG=$(wc -l < $OUT/log_smoke.txt 2>/dev/null || echo 999); say "log smoke $NLOG baris (batas platform 500)"; [ "$NLOG" -le 450 ] || fail "log-smoke-${NLOG}-baris"
[ -f submission/submission.csv ] || { tail -20 $OUT/run_smoke.txt; fail smoke-csv; }; [ "$(tail -n +2 submission/submission.csv | wc -l)" = 5 ] || fail smoke-rows
rm -rf data/data; mv data/data_full data/data
# --- FULL 155 ---
# 22 Sep FAIL 0545k6c: FULL v6b > 30 mnt tanpa baris baru di job.out → pengawas MATI-BISU peluncur membunuh job SEHAT. Denyut tiap 5 mnt.
( while sleep 300; do say "DENYUT-DOCKER $(tail -c 200 $OUT/run_full.txt 2>/dev/null | tr -d '\n' | tail -c 60)"; done ) & DD=$!
say FULL; rm -f submission/submission.csv submission/log.txt; T0=$(date +%s); timeout 7500 $RUN -e LIT_LOG_VERBOSE=1 $IMG > $OUT/run_full.txt 2>&1; T1=$(date +%s); FT=$((T1-T0)); cp submission/log.txt $OUT/log_full.txt 2>/dev/null
say "full wall $FT dtk (batas 7200)"; [ -f submission/submission.csv ] || { tail -20 $OUT/run_full.txt; fail full-csv; }
cp submission/submission.csv $OUT/submission_dev.csv; grep -E "dekode|beam|whisper|rakit|ROVER|DEGRADASI|LEWATI|ditulis|Error|error" $OUT/run_full.txt | tail -40
[ "$(tail -n +2 submission/submission.csv | wc -l)" = 155 ] || fail full-baris
grep -q "whisper whisper_es: selesai" $OUT/run_full.txt && grep -q "whisper whisper_auto: selesai" $OUT/run_full.txt || fail whisper-tak-jalan
grep -q "ROVER selesai" $OUT/run_full.txt || fail rover-tak-selesai
grep -q "DEGRADASI\|LEWATI" $OUT/run_full.txt && fail degradasi-atau-lintasan-dilewati
if [ -n "${P4_ADAPTER_B2:-}" ]; then   # v14: pak16 dibuka DI IMAGE, Phi-4 WAJIB jalan, ROVER v14 aktif
  grep -q "aset pak16 dibuka" $OUT/run_full.txt || grep -q "aset pak16 dibuka" $OUT/run_smoke.txt || fail pak16-tak-dibuka
  grep -q "phi4 phi4: selesai" $OUT/run_full.txt || fail phi4-tak-jalan
  grep -q "ROVER v14: + Phi-4" $OUT/run_full.txt || fail rover-v14-tak-aktif
fi
if [ -n "${COH_B2:-}${V15_UJI:-}" ]; then   # v15 (V15_UJI=1: uji-saja zip v15 rakitan CPU rakit_es, ZIP_B2=zip itu): pak16 dibuka DI IMAGE, Cohere WAJIB jalan, ROVER v15 aktif, Omni TTA tetap terpasang (dasar v14t)
  grep -q "aset pak16 dibuka" $OUT/run_full.txt || grep -q "aset pak16 dibuka" $OUT/run_smoke.txt || fail pak16-tak-dibuka
  grep -q "cohere cohere: selesai" $OUT/run_full.txt || fail cohere-tak-jalan
  grep -q "ROVER v15: + Cohere" $OUT/run_full.txt || fail rover-v15-tak-aktif
  grep -q "Omni TTA: 2 tempo terpasang" $OUT/run_full.txt || fail omni-tta-tak-terpasang
fi
if [ "${V14T:-0}" = 1 ]; then   # v14t: Omni TTA WAJIB terpasang di image & ROVER v14t aktif
  grep -q "Omni TTA: 2 tempo terpasang" $OUT/run_full.txt || fail omni-tta-tak-terpasang
  grep -q "ROVER v14t" $OUT/run_full.txt || fail rover-v14t-tak-aktif
  [ "${V14T_INF:-inferensi_v14t.py}" != inferensi_v14tq.py ] || grep -q "ROVER v14tq" $OUT/run_full.txt || fail rover-v14tq-tak-aktif
fi
if [ -n "${PK_B2:-}${P4_ADAPTER_B2:-}${COH_B2:-}${V15_UJI:-}" ] || [ "${V14T:-0}" = 1 ]; then   # v13: Parakeet WAJIB jalan, ROVER v13 aktif, ckpt_r2ft dirakit dari selisih DI IMAGE
  grep -q "ckpt_r2ft dirakit dari selisih" $OUT/run_full.txt || grep -q "ckpt_r2ft dirakit dari selisih" $OUT/run_smoke.txt || fail r2ft-selisih-tak-dirakit
  grep -q "parakeet parakeet: selesai" $OUT/run_full.txt || fail parakeet-tak-jalan
  grep -q "ROVER v13: + Parakeet" $OUT/run_full.txt || fail rover-v13-tak-aktif
  [ -f submission/kand_v9.json ] || fail kand-v13-hilang; cp submission/kand_v9.json $OUT/
  ANGGOTA_Q=${ANGGOTA_Q:-17} $VENV/bin/python $JOB/uji_rakit_v9.py submission/kand_v9.json $JOB/ground_truth_dev.csv > $OUT/uji_rakit_v13.txt 2>&1; RU=$?; cat $OUT/uji_rakit_v13.txt
  [ "$RU" = 0 ] || fail "uji-penentu-v13-gagal rc=$RU"
fi
if [ -n "${OMNI_B2:-}" ]; then   # v9: Omni WAJIB benar-benar jalan & bernilai di image resmi
  grep -q "omni omni: selesai" $OUT/run_full.txt || fail omni-tak-jalan
  grep -q "ROVER v9: + Omni" $OUT/run_full.txt || fail rover-v9-tak-aktif
  [ -f submission/omni_dev.csv ] || fail omni-dev-csv-hilang; cp submission/omni_dev.csv $OUT/
  uv run --script score.py $JOB/ground_truth_dev.csv --predicted-path submission/omni_dev.csv 2>&1 | tail -1 | tee $OUT/skor_omni.txt
  WO=$(grep -oE "WER: [0-9.]+" $OUT/skor_omni.txt | grep -oE "[0-9.]+$"); [ -n "$WO" ] || fail skor-omni
  awk -v w="$WO" 'BEGIN{exit !(w <= 0.12)}' || fail "omni-sendiri-${WO}>0.12"
  say "Omni sendiri (FP8 vLLM, paket) WER $WO"
  # 24 Sep UJI PENENTU (jurnal 05:35): dump kandidat → WER per anggota + rakit ulang offline identik 155/155 + jumlah anggota 18/2/1/1
  [ -f submission/kand_v9.json ] || fail kand-v9-hilang; cp submission/kand_v9.json $OUT/
  $VENV/bin/python $JOB/uji_rakit_v9.py submission/kand_v9.json $JOB/ground_truth_dev.csv > $OUT/uji_rakit_v9.txt 2>&1; RU=$?; cat $OUT/uji_rakit_v9.txt
  [ "$RU" = 0 ] || fail "uji-penentu-v9-gagal rc=$RU"
fi
if [ "${VV:-0}" = 1 ]; then
  grep -q "vibevoice vibevoice: selesai" $OUT/run_full.txt || fail vibevoice-tak-jalan
  [ -f submission/vv_dev.csv ] || fail vv-dev-csv-hilang; cp submission/vv_dev.csv $OUT/
  uv run --script score.py $JOB/ground_truth_dev.csv --predicted-path submission/vv_dev.csv 2>&1 | tail -1 | tee $OUT/skor_vv.txt
  WV=$(grep -oE "WER: [0-9.]+" $OUT/skor_vv.txt | grep -oE "[0-9.]+$"); [ -n "$WV" ] || fail skor-vv
  awk -v w="$WV" 'BEGIN{exit !(w <= 0.17)}' || fail "vibevoice-sendiri-${WV}>0.17"
  say "VibeVoice sendiri (sdpa, paket) WER $WV"
fi
# 12:47: variabel WER bernama WR, bukan W (W = /data/kemas)
uv run --script score.py $JOB/ground_truth_dev.csv --predicted-path submission/submission.csv 2>&1 | tail -2 | tee $OUT/skor.txt; WR=$(grep -oE "WER: [0-9.]+" $OUT/skor.txt | grep -oE "[0-9.]+$"); [ -n "$WR" ] || fail skor
say "EKSTRAPOLASI waktu 155 klip -> 592 klip (tes resmi)"
$VENV/bin/python - "$OUT/log_full.txt" "$FT" <<'PY' | tee $OUT/waktu.txt
import re, sys
teks = open(sys.argv[1].replace('log_full.txt', 'run_full.txt'), encoding='utf-8', errors='replace').read(); wall = int(sys.argv[2]); R = 592 / 155
lint = re.findall(r'(dekode|beam|whisper|vibevoice|omni|ROVER) ?(\S*):? selesai.*?\((\d+)s\)', teks)
tot = 0
for jenis, tag, dtk in lint:
    d = int(dtk); tot += d; print(f'  {jenis:6s} {tag:14s} {d:5d} dtk -> {d*R/60:6.1f} mnt pada 592 klip')
sisa = wall - tot
print(f'  lintasan total {tot} dtk ({tot*R/60:.1f} mnt pd 592) | overhead (audio/muat/rakit) {sisa} dtk (~{sisa*R/60:.1f} mnt)')
print(f'  PROYEKSI 592 klip = {(tot+sisa)*R/60:.1f} mnt (batas 120, anggaran main.py 100)')
PY
if [ "${PARITAS:-0}" = 1 ]; then
  grep -q "tahap vLLM: selesai" $OUT/run_full.txt || fail tahap-vllm-tak-jalan
  cp submission/kand_dev.json $OUT/kand_vllm.json || fail kand-vllm-hilang
  say "PARITAS: lintasan greedy HF (r1,r2,zs_es,zs_none) di image yang sama"
  rm -f submission/submission.csv submission/kand_dev.json
  timeout 3600 $RUN -e LIT_LOG_VERBOSE=1 -e LIT_VLLM=0 -e LIT_HANYA=r1,r2,zs_es,zs_none $IMG > $OUT/run_paritas.txt 2>&1
  cp submission/kand_dev.json $OUT/kand_hf.json || fail kand-hf-hilang
  # 22 Sep (0920k6f): '| tee' menelan kode keluar → VONIS GAGAL tetap DONE. Kini keluaran ke berkas dulu, lalu gerbang pada kode keluar python.
  $VENV/bin/python - $OUT/kand_vllm.json $OUT/kand_hf.json $JOB/ground_truth_dev.csv > $OUT/paritas.txt <<'PYP'; RCP=$?
import csv, json, sys
sys.path.insert(0, '/root/job'); from lit_es import normalize_text
V, H = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
R = {r['audio_filename']: r['transcript'] for r in csv.DictReader(open(sys.argv[3], encoding='utf-8'))}
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
def W(names, T): return 100 * sum(ed(normalize_text(R[n]).split(), normalize_text(t).split()) for n, t in zip(names, T)) / sum(len(normalize_text(R[n]).split()) for n in names)
ok = True
for s in ('r1', 'r2', 'zs_es', 'zs_none'):
    if s not in V['slot'] or s not in H['slot']: print(f'{s}: TIDAK ADA'); ok = False; continue
    a, b = V['slot'][s], H['slot'][s]
    beda = 100 * sum(ed(normalize_text(x).lower().split(), normalize_text(y).lower().split()) for x, y in zip(b, a)) / max(1, sum(len(normalize_text(y).split()) for y in b))
    wv, wh = W(V['names'], a), W(H['names'], b); ok &= abs(wv - wh) <= 0.3
    print(f'{s:8s} WER HF {wh:6.2f} · vLLM {wv:6.2f} (Δ {wv-wh:+.2f}) · beda kata {beda:5.2f}%')
print('VONIS PARITAS', 'LOLOS' if ok else 'GAGAL'); sys.exit(0 if ok else 1)
PYP
  cat $OUT/paritas.txt; [ $RCP = 0 ] || fail paritas-vllm-hf
fi
kill $DD 2>/dev/null
PJ=$(grep -oE "PROYEKSI 592 klip = [0-9.]+" $OUT/waktu.txt | grep -oE "[0-9.]+$"); [ -n "$PJ" ] || fail proyeksi-waktu-tak-terbaca
awk -v p="$PJ" -v m="${PROYEKSI_MAKS:-105}" 'BEGIN{exit !(p <= m)}' || fail "proyeksi-${PJ}mnt>${PROYEKSI_MAKS:-105}"
# v8 (22 Sep): dev tak punya klip > 60 dtk → jalur FTSEG + penjaga per potongan tak tersentuh di FULL. FTSEG_UJI=1: run ke-2 dgn LIT_FTSEG=10
#   (anggota ft dipotong di klip dev > 10 dtk) = uji FUNGSI jalur itu di image resmi (WER = info, bukan gerbang mutu).
if [ "${FTSEG_UJI:-0}" = 1 ]; then
  say "FTSEG_UJI: run ke-2 LIT_FTSEG=10"; rm -f submission/submission.csv; T0=$(date +%s)
  timeout 7500 $RUN -e LIT_LOG_VERBOSE=1 -e LIT_FTSEG=10 $IMG > $OUT/run_ftseg.txt 2>&1; FS=$(( $(date +%s) - T0 ))
  [ -f submission/submission.csv ] || { tail -20 $OUT/run_ftseg.txt; fail ftseg-uji-csv; }
  grep -q "ROVER selesai" $OUT/run_ftseg.txt || fail ftseg-uji-rover
  grep -qE "Traceback|DEGRADASI|LEWATI" $OUT/run_ftseg.txt && fail ftseg-uji-galat
  # 25 Sep (v11): unit Omni sendiri (LIT_OMNI_SEG 28) utk klip > LIT_FTSEG — jalur ini hanya tersentuh di run ini ⇒ WAJIB terbukti jalan & masuk ROVER
  if unzip -p $ZIP inferensi.py | grep -q LIT_OMNI_SEG && unzip -l $ZIP | grep -q "assets/omni_fp8/config.json"; then
    grep -q "unit Omni: potongan" $OUT/run_ftseg.txt || fail ftseg-uji-unit-omni-tak-aktif
    grep -q "ROVER v9: + Omni" $OUT/run_ftseg.txt || fail ftseg-uji-omni-tak-masuk-rover
    say "FTSEG_UJI: unit Omni $(grep -oE 'unit Omni: potongan[^|]*' $OUT/run_ftseg.txt | head -1) · Omni masuk ROVER"
  fi
  cp submission/submission.csv $OUT/submission_ftseg.csv
  uv run --script score.py $JOB/ground_truth_dev.csv --predicted-path submission/submission.csv 2>&1 | tail -1 > $OUT/skor_ftseg.txt
  WF=$(grep -oE "WER: [0-9.]+" $OUT/skor_ftseg.txt | grep -oE "[0-9.]+$"); [ -n "$WF" ] || fail skor-ftseg
  say "FTSEG_UJI WER $WF (info; FULL biasa $WR) wall ${FS}s $(grep -c 'penjaga potongan' $OUT/run_ftseg.txt) baris penjaga"
fi
kill $SYNC 2>/dev/null; aws s3 sync $OUT "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=155 wer_resmi=$WR wer_vv=${WV:-na} wer_ftseg10=${WF:-na} smoke=${SM}s full=${FT}s sha=$SHA sha256=$SHAFULL zip=$ZIPB2 dasar=${ZIP_B2:-none} omni=${OMNI_B2:-none} ver=$VER r2=$R2_DIR runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/KEMAS_ES_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=155 wer_resmi=$WR smoke=${SM}s full=${FT}s sha=$SHA"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
