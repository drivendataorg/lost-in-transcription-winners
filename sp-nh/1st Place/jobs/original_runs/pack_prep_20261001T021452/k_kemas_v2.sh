#!/bin/bash
# K — KEMAS/UJI v2 ala k1_kemas.sh jv: volume /data persisten (docker data-root, repo, image, zip) → build image SEKALI; smoke 5 klip + dev penuh 337 + score.py resmi.
# Dijalankan startup script nah_luncur.py (RUNID dari env). Marker S3: K_KEMAS_V2_DONE/FAIL-<RUNID>. Resume/skip-done: image, zip, repo dilewati bila sudah di /data.
# DOKCEK: k1_kemas.sh jv (lulus 28 Agu–1 Sep): mount volume by-id/lsblk, daemon.json data-root=/data/docker, docker run --gpus all --network none, uv run --script score.py.
set -u
RUNID="${RUNID:?RUNID wajib}"; VER="${VER:-v2}"; NAME=k_kemas_v2; S3=s3://lomba-arsip-khafid-2026/lomba/nah/v2; S3N=s3://lomba-arsip-khafid-2026/lomba/nah; REG="--profile b2 --region us-east-005 --endpoint-url https://s3.us-east-005.backblazeb2.com"   # 4 Sep: gudang B2
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=/root/job/job.out
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/fail.txt; aws s3 cp /tmp/fail.txt "$MARK/K_KEMAS_V2_FAIL-$RUNID" $REG; aws s3 cp $LOG "$OUTS3/job.out" $REG; aws s3 sync /data/out_k "$OUTS3/out" $REG --only-show-errors; sleep 5; poweroff; exit 1; }
export DEBIAN_FRONTEND=noninteractive
# --- volume data persisten ---
ROOTDEV=$(findmnt -no SOURCE / | sed -E 's/p?[0-9]+$//'); DEV=""; for d in $(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}'); do [ "$d" != "$ROOTDEV" ] && DEV=$d; done
[ -n "$DEV" ] || fail no-data-volume; blkid "$DEV" >/dev/null 2>&1 || { say "format $DEV"; mkfs.ext4 -q -F "$DEV" || fail mkfs; }
mkdir -p /data; mountpoint -q /data || mount "$DEV" /data || fail mount; mkdir -p /data/out_k /data/docker /data/rt /data/zip; rm -rf /data/out_k/*
# 3 Sep 15:40 (unzip di kontainer "No space left"): SAPU_VOLUME=1 → buang bahan yang ada salinannya di S3 / tak dipakai RUN (parquet J3, zip dasar v2b, reshard, decoder cadangan)
if [ "${SAPU_VOLUME:-0}" = 1 ]; then say "SAPU_VOLUME: sisa sebelum $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"; rm -rf /data/ds /data/v[0-9]* /data/zip/*_tmp.zip /data/paket_latih.tar* /data/dev_mp3.tgz /data/dev16k.tgz; [ "${SAPU_KEMAS:-0}" = 1 ] && { say "SAPU_KEMAS: buang omni7b/venv/out_* (volume kemas; pack berjalan di volume latih)"; rm -rf /data/omni7b /data/venv /data/out_ft_azz /data/out_finalenc /data/out_lid /data/out_ft /data/dev16k; }; for z in /data/zip/submission_nah_*.zip; do [ "$(basename $z)" = "submission_nah_${VER:-v2}.zip" ] || { say "SAPU_VOLUME: buang $z (ada di S3)"; rm -f "$z"; }; done; rm -f /data/out_ft*/decoder_last.safetensors /data/out_final*/decoder_last.safetensors /data/out_final*/decoder_best.safetensors /data/out_ft*/state.pt /data/out_fold*/*.safetensors; say "SAPU_VOLUME: sisa sesudah $(df --output=avail -BG /data | tail -1 | tr -dc 0-9)G"; du -sh /data/* 2>/dev/null | sort -h | tail -n 6; fi
AVAIL=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); MINDISK=40; [ "${PHASE:-all}" = run ] && MINDISK=25; [ "$AVAIL" -ge $MINDISK ] || fail=disk fail "disk /data ${AVAIL}G<${MINDISK}G"; say "volume $DEV di /data, sisa ${AVAIL}G (min ${MINDISK}G, PHASE=${PHASE:-all})"   # 3 Sep 15:33: PHASE=run hanya butuh ruang kecil (volume nah-ft sisa 31 GB)
( while true; do aws s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; aws s3 sync /data/out_k "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
# 3 Sep 01:25: PHASE=prep (instance CPU on-demand: sapu cache docker, build image, unduh zip+dev → DONE-PREP + poweroff) | run (GPU: smoke+full) | all
PHASE="${PHASE:-all}"; say "deps PHASE=$PHASE"; if [ "$PHASE" != prep ]; then nvidia-smi -L || fail deps-gpu; fi
# docker data-root di volume (image persisten lintas instance)
# 3 Sep 01:03 (FAIL build 'No space left'): docker image Verda memakai containerd-snapshotter → penyimpanan image di /var/lib/containerd (disk OS), bukan data-root.
# Fix: matikan snapshotter containerd (docker pakai overlay2 di /data/docker) + root containerd ke /data/containerd.
# 9 Sep (GCE, image DLVM tanpa /etc/docker): pasang docker + nvidia-container-toolkit bila belum ada (Verda: sudah ada, dilewati)
if ! command -v docker >/dev/null; then say "pasang docker-ce + buildx (repo Docker; docker.io Ubuntu tanpa buildx → build gagal 9 Sep)"; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq ca-certificates curl gnupg >/dev/null 2>&1; install -m 0755 -d /etc/apt/keyrings; curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg 2>/dev/null; chmod a+r /etc/apt/keyrings/docker.gpg; echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" > /etc/apt/sources.list.d/docker.list; apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin >/dev/null 2>&1 || fail deps-apt-docker-ce; fi
docker buildx version >/dev/null 2>&1 || { say "buildx tak ada → DOCKER_BUILDKIT=0 (builder lama)"; export DOCKER_BUILDKIT=0; }
if [ "$PHASE" != prep ] && ! command -v nvidia-ctk >/dev/null; then say "pasang nvidia-container-toolkit"; curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg 2>/dev/null; curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' > /etc/apt/sources.list.d/nvidia-container-toolkit.list; apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq nvidia-container-toolkit >/dev/null 2>&1 || fail deps-apt-nvidia-ctk; nvidia-ctk runtime configure --runtime=docker >/dev/null 2>&1 || fail deps-nvidia-ctk-configure; fi
mkdir -p /etc/docker
python3 - <<'PY' || fail deps-daemon-json
import json, os; os.makedirs('/etc/docker', exist_ok=True); p='/etc/docker/daemon.json'; d=json.load(open(p)) if os.path.exists(p) else {}; d['data-root']='/data/docker'; f=d.get('features',{}); f['containerd-snapshotter']=False; d['features']=f; json.dump(d, open(p,'w'), indent=1); print(d)
PY
mkdir -p /data/containerd /etc/containerd; ( containerd config default 2>/dev/null || cat /etc/containerd/config.toml 2>/dev/null || echo 'version = 2' ) | sed -E 's|^root = .*|root = "/data/containerd"|' > /etc/containerd/config.toml.baru; grep -q '^root = ' /etc/containerd/config.toml.baru || sed -i '1a root = "/data/containerd"' /etc/containerd/config.toml.baru; mv /etc/containerd/config.toml.baru /etc/containerd/config.toml
# 3 Sep 01:20 (FAIL build "dpkg: corrupt info database"): eviksi spot saat layer image ditulis → berkas kosong pasca-crash ext4 di /data/docker (instance berikut memakai layer rusak).
# Sapu cache docker bila ditandai kotor (docker.dirty dipasang sebelum build, dicabut setelah sukses) atau WIPE_DOCKER=1.
if [ -f /data/docker.dirty ] || [ "${WIPE_DOCKER:-0}" = 1 ]; then say "sapu cache docker (dirty=$([ -f /data/docker.dirty ] && echo ya || echo tidak) WIPE_DOCKER=${WIPE_DOCKER:-0})"; systemctl stop docker docker.socket containerd 2>/dev/null || true; rm -rf /data/docker /data/containerd /data/docker.dirty; mkdir -p /data/docker /data/containerd; fi
systemctl restart containerd || true; systemctl restart docker || fail deps-docker-restart; docker info 2>/dev/null | grep -E 'Docker Root Dir|Storage Driver|containerd' | head -3 | tee -a /data/out_k/docker.txt; command -v docker >/dev/null || fail deps-docker; docker info >/dev/null 2>&1 || fail deps-docker-daemon
nvidia-smi conf-compute -srs 1 >/dev/null 2>&1 || true   # 26 Sep: GPU varian .CC wajib di-set ready SEBELUM CUDA/docker (sama dgn k_ft_omni.sh); no-op di kartu non-CC
if [ "$PHASE" != prep ]; then for i in 1 2 3 4 5 6; do docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L >/dev/null 2>&1 && break; say "docker/nvidia belum siap ($i)"; sleep 20; done
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L || fail deps-docker-gpu; fi
ok=0; for i in 1 2 3 4 5; do apt-get -qq -o DPkg::Lock::Timeout=300 update >/dev/null 2>&1 && apt-get -qq -o DPkg::Lock::Timeout=300 install -y ffmpeg unzip zip python3-venv >/dev/null 2>&1 && { ok=1; break; }; say "apt gagal $i"; sleep 20; done; [ "$ok" = 1 ] || fail apt-5x
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH=/root/.local/bin:$PATH; command -v uv >/dev/null || fail deps-uv
# --- repo runtime (dari paket job, skip-done bila sudah di /data) ---
RT=/data/rt; [ -f $RT/score.py ] || { tar xzf /root/job/runtime_repo.tgz -C $RT --strip-components=1 || fail runtime-tgz; }; [ -f $RT/score.py ] && [ -f $RT/runtime/Dockerfile ] || fail runtime-isi
# --- image runtime: sekali (persisten di /data/docker) ---
IMG=local.invalid/lost-in-transcription-competition:dev
# 15 Sep: IMG_RESMI=1 → tarik image PUBLIKASI panitia (ACR anonim, tag gpu-latest = build main a3540ce7 9 Sep; tag :latest di justfile TIDAK ADA) — uji v15 dulu memakai build lokal repo 2 Sep (spec lama)
if [ "${IMG_RESMI:-0}" = 1 ]; then IMG=lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition:gpu-latest; DIG_HARAP=sha256:7a311286889722f5867c4c44b76b4d5a2416b0a4303210d4f01d9aae0440ae3e
  docker image inspect $IMG >/dev/null 2>&1 && say "image resmi sudah ada (skip-done)" || { say "docker pull image resmi $IMG"; T0=$(date +%s); touch /data/docker.dirty; ( while true; do sleep 300; say "DENYUT pull $(( $(date +%s)-T0 ))s docker=$(du -sh /data/docker 2>/dev/null | cut -f1)"; done ) & DPID=$!; for i in 1 2 3; do docker pull $IMG > /data/out_k/pull.txt 2>&1 && break; say "pull gagal $i"; sleep 30; done; docker image inspect $IMG >/dev/null 2>&1 || { tail -5 /data/out_k/pull.txt; fail pull-resmi; }; rm -f /data/docker.dirty; kill $DPID 2>/dev/null; say "pull selesai $(( $(date +%s)-T0 ))s"; }   # 25 Sep: denyut 5 mnt selama pull 20 GB (insiden kprepv20: pengawas MATI-BISU membunuh pull sehat yang senyap 30 mnt)
  docker image inspect $IMG --format '{{json .RepoDigests}}' | tee /data/out_k/digest.txt | grep -q "$DIG_HARAP" || fail "digest-resmi-beda $(cat /data/out_k/digest.txt)"
fi
if [ "${IMG_RESMI:-0}" != 1 ] && ! docker image inspect $IMG >/dev/null 2>&1; then
  say "build image dari runtime/ (SEKALI, ±25 mnt; tersimpan di volume)"; T0=$(date +%s); cd $RT; touch /data/docker.dirty
  DOCKER_BUILDKIT=1 docker build runtime/ --platform=linux/amd64 --target runtime --tag $IMG > /data/out_k/build.txt 2>&1 || { tail -8 /data/out_k/build.txt; fail build; }
  rm -f /data/docker.dirty
  say "build selesai $(( $(date +%s)-T0 ))s"
else say "image sudah ada di volume (skip-done)"; fi
docker image inspect $IMG --format '{{.Id}} {{.Size}}' | tee /data/out_k/image.txt
# --- data dev mp3 + format ---
cd $RT; mkdir -p data submission; rm -rf data/data data/data_full submission/*; mkdir -p data/data
[ -d /data/nahuatl_dev/clips ] && [ "$(ls /data/nahuatl_dev/clips | wc -l)" = 337 ] || { rm -rf /data/nahuatl_dev; aws s3 cp $S3N/dev_mp3.tgz /data/dev_mp3.tgz $REG --only-show-errors || fail s3-dev; echo "$(sha256sum /data/dev_mp3.tgz | cut -c1-16)" | grep -q 9b24568651e1b013 || fail dev-sha; tar xzf /data/dev_mp3.tgz -C /data/ || fail untar; }
cp -r /data/nahuatl_dev/clips data/data/clips && [ "$(ls data/data/clips | wc -l)" = 337 ] || fail dev-count
python3 - <<'PY' || fail format
import csv, subprocess
rows=list(csv.DictReader(open('/data/nahuatl_dev/metadata.tsv',encoding='utf-8'),delimiter='\t'))
w=csv.writer(open('data/data/submission_format.csv','w',newline='')); w.writerow(['audio_filename','transcript']); [w.writerow([r['audio_filename'],'']) for r in rows]
m=csv.writer(open('data/data/test_metadata.csv','w',newline='')); m.writerow(['audio_filename','file_duration_seconds','language'])
for r in rows:
    d=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f"data/data/clips/{r['audio_filename']}"],capture_output=True,text=True).stdout.strip() or 0); m.writerow([r['audio_filename'],int(round(d)),'espnah'])   # 3 Sep 17:56: tes asli = 'espnah' utk semua klip (smoke id-752)
g=csv.writer(open('/data/ground_truth.csv','w',newline='')); g.writerow(['audio_filename','transcript']); [g.writerow([r['audio_filename'],r['transcript']]) for r in rows]; print('format ok',len(rows))
PY
chmod -R a+rwX submission data
RUN="docker run --rm --gpus all --shm-size=8g --network none --mount type=bind,source=$RT/data/data,target=/code_execution/data,readonly --mount type=bind,source=$RT/submission,target=/code_execution/submission"
# --- zip dari S3 ke volume (skip-done) ---
# 3 Sep 02:15 v2b: turunkan zip baru dari zip dasar di volume (ganti main.py saja) — hemat unggah 15,6 GB dari VPS (disk VPS sisa 18 GB, bobot tak ada di VPS)
# 21 Sep: turunan-dari-zip-dasar HANYA bila B2 belum punya zip $VER penuh — v17 pack ensemble mengunggah zip lengkap (~25 GB, 3 pasang lora/dec); turunan yg cuma mengganti main.py akan MENIMPA-nya
# 29 Sep v29: CTC_RUNID → tambahkan models/ctc/ (base hf_ctc7b + LoRA/head final + KenLM ARPA + ctc.json) dan ganti models/dekode.json dgn milik SRC_MAIN (rover_pivot 0) ke zip turunan.
tambah_ctc(){ local Z=$1; [ -n "${CTC_RUNID:-}" ] || return 0; local C=/data/ctcpak/models/ctc; rm -rf /data/ctcpak; mkdir -p $C/base
  aws s3 sync $S3N/hf_ctc7b/ $C/base/ $REG --only-show-errors --exclude 'PORT-NOTES.json' || return 1
  aws s3 cp $S3/k_ctc7b/$CTC_RUNID/final/lora_best.safetensors $C/lora.safetensors $REG --only-show-errors && aws s3 cp $S3/k_ctc7b/$CTC_RUNID/final/head_best.safetensors $C/head.safetensors $REG --only-show-errors && aws s3 cp $S3/k_ctc7b/$CTC_RUNID/final/lora.json $C/lora.json $REG --only-show-errors && aws s3 cp $S3/k_ctc7b/$CTC_RUNID/out/final_lm/lm_4g.arpa $C/lm_4g.arpa $REG --only-show-errors || return 1
  [ "$(ls $C/base/*.safetensors | wc -l)" = 3 ] && [ -s $C/lm_4g.arpa ] && [ -f $C/base/config.json ] && [ -f $C/base/omniASR_tokenizer_written_v2.model ] || return 1
  printf '{"lm": "lm_4g.arpa", "alpha": %s, "beta": %s, "beam": %s, "bobot": %s, "chunk": 48}\n' "${CTC_ALPHA:-0.3}" "${CTC_BETA:-0.5}" "${CTC_BEAM:-64}" "${CTC_BOBOT:-1.5}" > $C/ctc.json
  cp /root/job/${SRC_MAIN:-src}/dekode.json /data/ctcpak/models/dekode.json || return 1
  ( cd /data/ctcpak && zip -q -X -0 -r $Z models ) || return 1; say "CTC ditambahkan ke zip: $(du -sh $C | cut -f1) ctc.json=$(cat $C/ctc.json | tr -d '\n')"; }
# 29 Sep v29b: GANTI_ANGGOTA="i=<s3 dir finalenc>[,j=...]" → ganti models/lora_i/{lora.safetensors,lora.json} + models/dec_i/decoder.safetensors (dari lora.safetensors + decoder_final) di zip turunan.
ganti_anggota(){ local Z=$1; [ -n "${GANTI_ANGGOTA:-}" ] || return 0; local S=/data/gantipak; rm -rf $S; local GA; IFS=',' read -ra GA <<< "$GANTI_ANGGOTA"
  for x in "${GA[@]}"; do local i=${x%%=*} d=${x#*=}; mkdir -p $S/models/lora_$i $S/models/dec_$i
    aws s3 cp $d/lora.safetensors $S/models/lora_$i/lora.safetensors $REG --only-show-errors && aws s3 cp $d/lora.json $S/models/lora_$i/lora.json $REG --only-show-errors && aws s3 cp $d/decoder_final.safetensors $S/models/dec_$i/decoder.safetensors $REG --only-show-errors || return 1
    [ "$(stat -c %s $S/models/dec_$i/decoder.safetensors)" = 2640532336 ] && [ "$(stat -c %s $S/models/lora_$i/lora.safetensors)" = 604155048 ] || return 1
    unzip -l $Z "models/lora_$i/lora.safetensors" "models/dec_$i/decoder.safetensors" >/dev/null || return 1; done
  ( cd $S && zip -q -X -0 -r $Z models ) || return 1; say "anggota diganti: $GANTI_ANGGOTA"; }
if [ -n "${VER_BASE:-}" ] && [ ! -f /data/zip/submission_nah_${VER}.zip ] && ! aws s3 ls $S3N/kemas/$VER/submission_nah_${VER}.zip $REG >/dev/null 2>&1; then B=/data/zip/submission_nah_${VER_BASE}.zip; [ -f $B ] || { say "unduh zip dasar $VER_BASE"; aws s3 cp $S3N/kemas/$VER_BASE/submission_nah_${VER_BASE}.zip $B $REG --only-show-errors || fail s3-zip-base; }; TMPZ=/data/zip/submission_nah_${VER}_tmp.zip; cp $B $TMPZ && ( cd /root/job/${SRC_MAIN:-src} && zip -q -X -0 $TMPZ $(find . -maxdepth 1 -type f -printf '%P\n') ) && tambah_ctc $TMPZ && ganti_anggota $TMPZ && unzip -tq $TMPZ >/dev/null || fail zip-turun; mv $TMPZ /data/zip/submission_nah_${VER}.zip; unzip -p /data/zip/submission_nah_${VER}.zip main.py | diff -q - /root/job/${SRC_MAIN:-src}/main.py >/dev/null || fail zip-mainpy; if [ -f /root/job/${SRC_MAIN:-src}/dekode.py ]; then unzip -p /data/zip/submission_nah_${VER}.zip dekode.py | diff -q - /root/job/${SRC_MAIN:-src}/dekode.py >/dev/null || fail zip-dekodepy; fi; aws s3 cp /data/zip/submission_nah_${VER}.zip $S3N/kemas/$VER/submission_nah_${VER}.zip $REG --only-show-errors || fail s3-zip-up; say "zip $VER diturunkan dari $VER_BASE + main.py baru; diunggah ke S3 kemas/$VER"; fi
ZIP=/data/zip/submission_nah_${VER}.zip; [ -f $ZIP ] || { aws s3 cp $S3N/kemas/$VER/submission_nah_${VER}.zip $ZIP $REG --only-show-errors || fail s3-zip; }
SHA=$(sha256sum $ZIP | cut -c1-16); say "zip $ZIP $(stat -c %s $ZIP) B sha $SHA"; unzip -l $ZIP | tail -1 | tee /data/out_k/zip.txt
if [ "$PHASE" = prep ]; then kill $SYNC 2>/dev/null; aws s3 sync /data/out_k "$OUTS3/out" $REG --only-show-errors; echo "PREP n=0 image=$(cat /data/out_k/image.txt) zip_sha=$SHA dev=337 runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/K_KEMAS_V2_DONE-$RUNID" $REG || fail s3-marker; say "DONE PREP n=0 (image+zip+dev siap di volume; lanjut PHASE=run di GPU)"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff; fi
# --- SMOKE 5 klip (IS_SMOKE=1), non-fatal (batas 60 dtk panitia hanya informasi) ---
mv data/data data/data_full && mkdir -p data/data/clips && head -1 data/data_full/submission_format.csv > data/data/submission_format.csv && head -1 data/data_full/test_metadata.csv > data/data/test_metadata.csv
for n in $(tail -n +2 data/data_full/submission_format.csv | head -5 | cut -d, -f1); do cp data/data_full/clips/$n data/data/clips/; grep "^$n," data/data_full/submission_format.csv >> data/data/submission_format.csv; grep "^$n," data/data_full/test_metadata.csv >> data/data/test_metadata.csv; done; chmod -R a+rwX data
say SMOKE; cp $ZIP submission/submission.zip; rm -f submission/submission.csv submission/log.txt; T0=$(date +%s); $RUN -e LOST_IN_TRANSCRIPTION_IS_SMOKE=1 $IMG > /data/out_k/run_smoke.txt 2>&1; rc=$?; SM=$(( $(date +%s)-T0 ))
echo "smoke rc=$rc wall=${SM}s rows=$(tail -n +2 submission/submission.csv 2>/dev/null | wc -l)" | tee -a /data/out_k/waktu.txt; grep -E '^\[|wrote|Error|error|Traceback' /data/out_k/run_smoke.txt | tail -6
rm -rf data/data; mv data/data_full data/data; chmod -R a+rwX data
# --- FULL dev 337 ---
# 15 Sep: FULL_N=1235 → replikasi klip dev (salinan berganti nama r<k>_) sampai ukuran tes (1.235) utk mengukur waktu & VRAM nyata; skor tetap dari 337 klip asli
NFULL=337; if [ -n "${FULL_N:-}" ] && [ "${FULL_N}" -gt 337 ]; then python3 - <<'PY' || fail replikasi
import csv, os, shutil
N=int(os.environ['FULL_N']); sf=list(csv.reader(open('data/data/submission_format.csv'))); tm=list(csv.reader(open('data/data/test_metadata.csv')))
asli_sf=sf[1:338]; asli_tm=tm[1:338]; assert len(asli_sf)==337 and len(asli_tm)==337
k=1; n=337
while n < N:
    for a, b in zip(asli_sf, asli_tm):
        if n >= N: break
        nb=f'r{k}_{a[0]}'; shutil.copyfile(f'data/data/clips/{a[0]}', f'data/data/clips/{nb}'); sf.append([nb, '']); tm.append([nb]+b[1:]); n+=1
    k+=1
csv.writer(open('data/data/submission_format.csv','w',newline='')).writerows(sf); csv.writer(open('data/data/test_metadata.csv','w',newline='')).writerows(tm)
print('replikasi', len(sf)-1, 'klip; berkas', len(os.listdir('data/data/clips')))
PY
NFULL=$FULL_N; chmod -R a+rwX data; fi
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> /data/out_k/gpu_mem.txt 2>/dev/null; sleep 5; done ) & GPUMON=$!
say FULL; rm -f submission/submission.csv submission/log.txt; T0=$(date +%s); ( while true; do sleep 300; say "DENYUT FULL $(( $(date +%s)-T0 ))s | $(grep -E '^\[' /data/out_k/run_full.txt 2>/dev/null | tail -1 | cut -c1-60)"; done ) & HB=$!; timeout 7500 $RUN $IMG > /data/out_k/run_full.txt 2>&1; rc=$?; kill $HB 2>/dev/null; FT=$(( $(date +%s)-T0 ))
kill $GPUMON 2>/dev/null; MEMMAX=$(sort -n /data/out_k/gpu_mem.txt 2>/dev/null | tail -1); echo "full rc=$rc wall=${FT}s rows=$(tail -n +2 submission/submission.csv 2>/dev/null | wc -l) klip=$NFULL vram_maks_MiB=${MEMMAX:-?} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" | tee -a /data/out_k/waktu.txt; grep -E '^\[|wrote|Error|error|Traceback' /data/out_k/run_full.txt | tail -8; [ "$rc" = 0 ] || fail "full rc=$rc wall=${FT}s vram=${MEMMAX:-?}"
cp submission/submission.csv /data/out_k/submission_full.csv; [ "$(tail -n +2 /data/out_k/submission_full.csv | wc -l)" = "$NFULL" ] || fail "rows $(tail -n +2 /data/out_k/submission_full.csv | wc -l) != $NFULL"
python3 -c "
import csv; r=list(csv.reader(open('/data/out_k/submission_full.csv'))); o=[r[0]]+[x for x in r[1:] if not x[0].startswith('r') or '_' not in x[0][:4]]
csv.writer(open('/data/out_k/submission_dev.csv','w',newline='')).writerows(o); print('asli', len(o)-1)" || fail filter-asli
[ "$(tail -n +2 /data/out_k/submission_dev.csv | wc -l)" = 337 ] || fail "rows asli $(tail -n +2 /data/out_k/submission_dev.csv | wc -l)"
uv run --script score.py /data/ground_truth.csv --predicted-path /data/out_k/submission_dev.csv 2>&1 | tail -2 | tee /data/out_k/skor.txt; W=$(grep -oE "WER: [0-9.]+" /data/out_k/skor.txt | grep -oE "[0-9.]+$"); [ -n "$W" ] || fail skor
# 15 Sep: EXTRA_ZIP_VER (mis. v15) → jalankan zip lain di image & GPU yang sama pada 337 klip asli (pembanding waktu/VRAM; bukti penyebab)
EX=""; if [ -n "${EXTRA_ZIP_VER:-}" ]; then EZ=/data/zip/submission_nah_${EXTRA_ZIP_VER}.zip; [ -f $EZ ] || { aws s3 cp $S3N/kemas/$EXTRA_ZIP_VER/submission_nah_${EXTRA_ZIP_VER}.zip $EZ $REG --only-show-errors || fail s3-extra-zip; }
  rm -f data/data/clips/r[0-9]*_*; python3 -c "
import csv
for f in ('data/data/submission_format.csv','data/data/test_metadata.csv'):
    r=list(csv.reader(open(f))); o=[r[0]]+[x for x in r[1:] if not (x[0].startswith('r') and '_' in x[0][:4])]; csv.writer(open(f,'w',newline='')).writerows(o); print(f, len(o)-1)" || fail extra-data
  say "EXTRA $EXTRA_ZIP_VER 337 klip"; cp $EZ submission/submission.zip; rm -f submission/submission.csv submission/log.txt /data/out_k/gpu_mem_extra.txt; ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> /data/out_k/gpu_mem_extra.txt 2>/dev/null; sleep 5; done ) & GM2=$!
  T0=$(date +%s); timeout 7500 $RUN $IMG > /data/out_k/run_extra_${EXTRA_ZIP_VER}.txt 2>&1; rc2=$?; ET=$(( $(date +%s)-T0 )); kill $GM2 2>/dev/null; M2=$(sort -n /data/out_k/gpu_mem_extra.txt 2>/dev/null | tail -1)
  EX="extra_${EXTRA_ZIP_VER}_rc=$rc2 extra_wall=${ET}s extra_vram=${M2:-?} extra_rows=$(tail -n +2 submission/submission.csv 2>/dev/null | wc -l)"; echo "$EX" | tee -a /data/out_k/waktu.txt; grep -E '^\[|Error|Traceback' /data/out_k/run_extra_${EXTRA_ZIP_VER}.txt | tail -5; fi
kill $SYNC 2>/dev/null; aws s3 sync /data/out_k "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=337 wer_resmi=$W smoke=${SM}s full=${FT}s klip=$NFULL vram=${MEMMAX:-?} img=${IMG_RESMI:-0} $EX sha=$SHA runid=$RUNID $(date -u +%FT%TZ)" > /tmp/done.txt; aws s3 cp /tmp/done.txt "$MARK/K_KEMAS_V2_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=337 wer_resmi=$W smoke=${SM}s full=${FT}s klip=$NFULL vram=${MEMMAX:-?} $EX"; aws s3 cp $LOG "$OUTS3/job.out" $REG; sleep 5; poweroff
