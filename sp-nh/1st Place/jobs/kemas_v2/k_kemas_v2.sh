#!/bin/bash
# K — KEMAS/UJI v2 ala k1_kemas.sh jv: folder kerja $LIT_DATA (repo, zip; image di docker milik pengguna) → build image SEKALI; smoke 5 klip + dev penuh 337 + score.py resmi.
# RUNID dari env. Marker S3: K_KEMAS_V2_DONE/FAIL-<RUNID>. Resume/skip-done: image, zip, repo dilewati bila sudah di $LIT_DATA.
# DOKCEK: k1_kemas.sh jv (lulus 28 Agu–1 Sep): docker run --gpus all --network none, uv run --script score.py.
set -u
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"   # job folder = this script's folder; LIT_DATA/LIT_STORE checked in lit_env.sh
trap 'kill $(jobs -p) 2>/dev/null' EXIT   # stop background loops when the job ends (the cloud VM used to power off)
RUNID="${RUNID:?RUNID wajib}"; VER="${VER:-v2}"; NAME=k_kemas_v2; S3=$LIT_STORE/lomba/nah/v2; S3N=$LIT_STORE/lomba/nah; REG=""   # bucket = local folder $LIT_STORE (lit_s3)
MARK="$S3/markers"; OUTS3="$S3/$NAME/$RUNID"; LOG=$LIT_DATA/logs/${NAME}_$RUNID.out
exec > >(tee -a "$LOG") 2>&1   # job log (the cloud launcher used to capture it)
say(){ echo "[$(date -u +%H:%M:%S)] $*"; }
fail(){ say "FAIL alasan=$1"; echo "alasan=$1 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/fail_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/fail_$RUNID.txt "$MARK/K_KEMAS_V2_FAIL-$RUNID" $REG; lit_s3 cp $LOG "$OUTS3/job.out" $REG; lit_s3 sync $LIT_DATA/out_k "$OUTS3/out" $REG --only-show-errors; exit 1; }
# --- folder kerja $LIT_DATA ---
mkdir -p $LIT_DATA/out_k $LIT_DATA/rt $LIT_DATA/zip; rm -rf "${LIT_DATA:?}"/out_k/*
# 3 Sep 15:40 (unzip di kontainer "No space left"): SAPU_VOLUME=1 → buang bahan yang ada salinannya di S3 / tak dipakai RUN (parquet J3, zip dasar v2b, reshard, decoder cadangan)
if [ "${SAPU_VOLUME:-0}" = 1 ]; then say "SAPU_VOLUME: sisa sebelum $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"; rm -rf "${LIT_DATA:?}"/ds "${LIT_DATA:?}"/v[0-9]* "${LIT_DATA:?}"/zip/*_tmp.zip "${LIT_DATA:?}"/paket_latih.tar* "${LIT_DATA:?}"/dev_mp3.tgz "${LIT_DATA:?}"/dev16k.tgz; [ "${SAPU_KEMAS:-0}" = 1 ] && { say "SAPU_KEMAS: buang omni7b/venv/out_* (volume kemas; pack berjalan di volume latih)"; rm -rf "${LIT_DATA:?}"/omni7b "${LIT_DATA:?}"/venv "${LIT_DATA:?}"/out_ft_azz "${LIT_DATA:?}"/out_finalenc "${LIT_DATA:?}"/out_lid "${LIT_DATA:?}"/out_ft "${LIT_DATA:?}"/dev16k; }; for z in $LIT_DATA/zip/submission_nah_*.zip; do [ "$(basename $z)" = "submission_nah_${VER:-v2}.zip" ] || { say "SAPU_VOLUME: buang $z (ada di S3)"; rm -f "$z"; }; done; rm -f $LIT_DATA/out_ft*/decoder_last.safetensors $LIT_DATA/out_final*/decoder_last.safetensors $LIT_DATA/out_final*/decoder_best.safetensors $LIT_DATA/out_ft*/state.pt $LIT_DATA/out_fold*/*.safetensors; say "SAPU_VOLUME: sisa sesudah $(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9)G"; du -sh $LIT_DATA/* 2>/dev/null | sort -h | tail -n 6; fi
AVAIL=$(df --output=avail -BG $LIT_DATA | tail -1 | tr -dc 0-9); MINDISK=40; [ "${PHASE:-all}" = run ] && MINDISK=25; [ "$AVAIL" -ge $MINDISK ] || fail=disk fail "disk $LIT_DATA ${AVAIL}G<${MINDISK}G"; say "folder kerja $LIT_DATA, sisa ${AVAIL}G (min ${MINDISK}G, PHASE=${PHASE:-all})"   # 3 Sep 15:33: PHASE=run hanya butuh ruang kecil (volume nah-ft sisa 31 GB)
( while true; do lit_s3 cp $LOG "$OUTS3/job.out" $REG >/dev/null 2>&1; lit_s3 sync $LIT_DATA/out_k "$OUTS3/out" $REG --only-show-errors; sleep 120; done ) &
SYNC=$!
# 3 Sep 01:25: PHASE=prep (instance CPU on-demand: build image, unduh zip+dev → DONE-PREP) | run (GPU: smoke+full) | all
PHASE="${PHASE:-all}"; say "deps PHASE=$PHASE"; if [ "$PHASE" != prep ]; then nvidia-smi -L || fail deps-gpu; fi
# docker (+ NVIDIA Container Toolkit for GPU phases) must already be set up for this user: checked, not installed; docker keeps its own storage location
if [ "$PHASE" = prep ]; then lit_need docker; docker info >/dev/null 2>&1 || lit_stop "docker is installed but $(id -un) cannot use it"; else lit_need_docker_gpu; fi
docker buildx version >/dev/null 2>&1 || { say "buildx tak ada → DOCKER_BUILDKIT=0 (builder lama)"; export DOCKER_BUILDKIT=0; }
if [ "$PHASE" != prep ]; then for i in 1 2 3 4 5 6; do docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L >/dev/null 2>&1 && break; say "docker/nvidia belum siap ($i)"; sleep 20; done
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L || fail deps-docker-gpu; fi
# system tools are checked, not installed
lit_need ffmpeg ffprobe unzip zip python3 uv
# --- repo runtime (dari paket job, skip-done bila sudah di $LIT_DATA) ---
RT=$LIT_DATA/rt; [ -f $RT/score.py ] || { tar xzf $JOB/runtime_repo.tgz -C $RT --strip-components=1 || fail runtime-tgz; }; [ -f $RT/score.py ] && [ -f $RT/runtime/Dockerfile ] || fail runtime-isi
# --- image runtime: sekali (disimpan oleh docker) ---
IMG=local.invalid/lost-in-transcription-competition:dev
# 15 Sep: IMG_RESMI=1 → tarik image PUBLIKASI panitia (ACR anonim, tag gpu-latest = build main a3540ce7 9 Sep; tag :latest di justfile TIDAK ADA) — uji v15 dulu memakai build lokal repo 2 Sep (spec lama)
if [ "${IMG_RESMI:-0}" = 1 ]; then IMG=lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition:gpu-latest; DIG_HARAP=sha256:7a311286889722f5867c4c44b76b4d5a2416b0a4303210d4f01d9aae0440ae3e
  docker image inspect $IMG >/dev/null 2>&1 && say "image resmi sudah ada (skip-done)" || { say "docker pull image resmi $IMG"; T0=$(date +%s); ( while true; do sleep 300; say "DENYUT pull $(( $(date +%s)-T0 ))s"; done ) & DPID=$!; for i in 1 2 3; do docker pull $IMG > $LIT_DATA/out_k/pull.txt 2>&1 && break; say "pull gagal $i"; sleep 30; done; docker image inspect $IMG >/dev/null 2>&1 || { tail -5 $LIT_DATA/out_k/pull.txt; fail pull-resmi; }; kill $DPID 2>/dev/null; say "pull selesai $(( $(date +%s)-T0 ))s"; }   # 25 Sep: denyut 5 mnt selama pull 20 GB (insiden kprepv20: pengawas MATI-BISU membunuh pull sehat yang senyap 30 mnt)
  docker image inspect $IMG --format '{{json .RepoDigests}}' | tee $LIT_DATA/out_k/digest.txt | grep -q "$DIG_HARAP" || fail "digest-resmi-beda $(cat $LIT_DATA/out_k/digest.txt)"
fi
if [ "${IMG_RESMI:-0}" != 1 ] && ! docker image inspect $IMG >/dev/null 2>&1; then
  say "build image dari runtime/ (SEKALI, ±25 mnt)"; T0=$(date +%s); cd $RT
  DOCKER_BUILDKIT=1 docker build runtime/ --platform=linux/amd64 --target runtime --tag $IMG > $LIT_DATA/out_k/build.txt 2>&1 || { tail -8 $LIT_DATA/out_k/build.txt; fail build; }
  say "build selesai $(( $(date +%s)-T0 ))s"
else say "image sudah ada di volume (skip-done)"; fi
docker image inspect $IMG --format '{{.Id}} {{.Size}}' | tee $LIT_DATA/out_k/image.txt
# --- data dev mp3 + format ---
cd "$RT" || fail cd-rt; mkdir -p data submission; rm -rf "${RT:?}"/data/data "${RT:?}"/data/data_full "${RT:?}"/submission/*; mkdir -p data/data
[ -d $LIT_DATA/nahuatl_dev/clips ] && [ "$(ls $LIT_DATA/nahuatl_dev/clips | wc -l)" = 337 ] || { rm -rf "${LIT_DATA:?}"/nahuatl_dev; lit_s3 cp $S3N/dev_mp3.tgz $LIT_DATA/dev_mp3.tgz $REG --only-show-errors || fail s3-dev; echo "$(sha256sum $LIT_DATA/dev_mp3.tgz | cut -c1-16)" | grep -q 9b24568651e1b013 || fail dev-sha; tar xzf $LIT_DATA/dev_mp3.tgz -C $LIT_DATA/ || fail untar; }
cp -r $LIT_DATA/nahuatl_dev/clips data/data/clips && [ "$(ls data/data/clips | wc -l)" = 337 ] || fail dev-count
python3 - <<'PY' || fail format
import csv, subprocess, os; LD = os.environ['LIT_DATA']
rows=list(csv.DictReader(open(LD + '/nahuatl_dev/metadata.tsv',encoding='utf-8'),delimiter='\t'))
w=csv.writer(open('data/data/submission_format.csv','w',newline='')); w.writerow(['audio_filename','transcript']); [w.writerow([r['audio_filename'],'']) for r in rows]
m=csv.writer(open('data/data/test_metadata.csv','w',newline='')); m.writerow(['audio_filename','file_duration_seconds','language'])
for r in rows:
    d=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f"data/data/clips/{r['audio_filename']}"],capture_output=True,text=True).stdout.strip() or 0); m.writerow([r['audio_filename'],int(round(d)),'espnah'])   # 3 Sep 17:56: tes asli = 'espnah' utk semua klip (smoke id-752)
g=csv.writer(open(LD + '/ground_truth.csv','w',newline='')); g.writerow(['audio_filename','transcript']); [g.writerow([r['audio_filename'],r['transcript']]) for r in rows]; print('format ok',len(rows))
PY
chmod -R a+rwX submission data
RUN="docker run --rm --gpus all --shm-size=8g --network none --mount type=bind,source=$RT/data/data,target=/code_execution/data,readonly --mount type=bind,source=$RT/submission,target=/code_execution/submission"
# --- zip dari S3 ke volume (skip-done) ---
# 3 Sep 02:15 v2b: turunkan zip baru dari zip dasar di volume (ganti main.py saja) — hemat unggah 15,6 GB dari VPS (disk VPS sisa 18 GB, bobot tak ada di VPS)
# 21 Sep: turunan-dari-zip-dasar HANYA bila B2 belum punya zip $VER penuh — v17 pack ensemble mengunggah zip lengkap (~25 GB, 3 pasang lora/dec); turunan yg cuma mengganti main.py akan MENIMPA-nya
# 29 Sep v29: CTC_RUNID → tambahkan models/ctc/ (base hf_ctc7b + LoRA/head final + KenLM ARPA + ctc.json) dan ganti models/dekode.json dgn milik SRC_MAIN (rover_pivot 0) ke zip turunan.
tambah_ctc(){ local Z=$1; [ -n "${CTC_RUNID:-}" ] || return 0; local C=$LIT_DATA/ctcpak/models/ctc; rm -rf "${LIT_DATA:?}"/ctcpak; mkdir -p $C/base
  lit_s3 sync $S3N/hf_ctc7b/ $C/base/ $REG --only-show-errors --exclude 'PORT-NOTES.json' || return 1
  lit_s3 cp $S3/k_ctc7b/$CTC_RUNID/final/lora_best.safetensors $C/lora.safetensors $REG --only-show-errors && lit_s3 cp $S3/k_ctc7b/$CTC_RUNID/final/head_best.safetensors $C/head.safetensors $REG --only-show-errors && lit_s3 cp $S3/k_ctc7b/$CTC_RUNID/final/lora.json $C/lora.json $REG --only-show-errors && lit_s3 cp $S3/k_ctc7b/$CTC_RUNID/out/final_lm/lm_4g.arpa $C/lm_4g.arpa $REG --only-show-errors || return 1
  [ "$(ls $C/base/*.safetensors | wc -l)" = 3 ] && [ -s $C/lm_4g.arpa ] && [ -f $C/base/config.json ] && [ -f $C/base/omniASR_tokenizer_written_v2.model ] || return 1
  printf '{"lm": "lm_4g.arpa", "alpha": %s, "beta": %s, "beam": %s, "bobot": %s, "chunk": 48}\n' "${CTC_ALPHA:-0.3}" "${CTC_BETA:-0.5}" "${CTC_BEAM:-64}" "${CTC_BOBOT:-1.5}" > $C/ctc.json
  cp $JOB/${SRC_MAIN:-src}/dekode.json $LIT_DATA/ctcpak/models/dekode.json || return 1
  ( cd $LIT_DATA/ctcpak && zip -q -X -0 -r $Z models ) || return 1; say "CTC ditambahkan ke zip: $(du -sh $C | cut -f1) ctc.json=$(cat $C/ctc.json | tr -d '\n')"; }
# 29 Sep v29b: GANTI_ANGGOTA="i=<s3 dir finalenc>[,j=...]" → ganti models/lora_i/{lora.safetensors,lora.json} + models/dec_i/decoder.safetensors (dari lora.safetensors + decoder_final) di zip turunan.
# Release: ANGGOTA="0=<finalenc dir>,1=...,2=..." adds every member to the package built from scratch (no base archive); the check that the member already existed in the base is gone.
ganti_anggota(){ local Z=$1; [ -n "${ANGGOTA:-}" ] || return 1; local S=$LIT_DATA/gantipak; rm -rf "${S:?}"; local GA; IFS=',' read -ra GA <<< "$ANGGOTA"
  for x in "${GA[@]}"; do local i=${x%%=*} d=${x#*=}; mkdir -p $S/models/lora_$i $S/models/dec_$i
    lit_s3 cp $d/lora.safetensors $S/models/lora_$i/lora.safetensors $REG --only-show-errors && lit_s3 cp $d/lora.json $S/models/lora_$i/lora.json $REG --only-show-errors && lit_s3 cp $d/decoder_final.safetensors $S/models/dec_$i/decoder.safetensors $REG --only-show-errors || return 1
    [ "$(stat -c %s $S/models/dec_$i/decoder.safetensors)" = 2640532336 ] && python3 -c "
import json, struct, os, sys
d = '$S/models/lora_$i'; r = json.load(open(d + '/lora.json'))['r']; f = d + '/lora.safetensors'; b = open(f, 'rb'); n = struct.unpack('<Q', b.read(8))[0]; h = json.loads(b.read(n)); h.pop('__metadata__', None)
A = [k for k in h if k.endswith('.A')]; B = [k for k in h if k.endswith('.B')]; tot = 8 + n + sum(v['data_offsets'][1] - v['data_offsets'][0] for v in h.values())
ok = len(A) == 768 == len(B) and all(h[k]['shape'][0] == r for k in A) and all(h[k]['shape'][1] == r for k in B) and os.path.getsize(f) == tot
print('cek LoRA', d, 'r', r, 'A', len(A), 'ukuran', os.path.getsize(f), '==', tot, ok); sys.exit(0 if ok else 1)" || return 1   # 1 Okt: LoRA soup rank n·32 → cek HEADER (768 pasang, bentuk = r lora.json, ukuran = header + data), bukan ukuran tetap
  done
  ( cd $S && zip -q -X -0 -r $Z models ) || return 1; say "anggota: $ANGGOTA"; }
# Release: rakit_dasar builds the rest of the package from the stage outputs (the original runs copied it from a previous archive, VER_BASE, back to v2):
#   root = the inference code $JOB/$SRC_MAIN (src_v17, byte-identical to the scored archive) + the repository LICENSE; models/dekode.json = $SRC_MAIN/dekode.json;
#   models/omni7b/ = port_omni output (lomba/nah/hf_omni7b); models/lid/ = LID output (LID_S3, default lomba/nah/volume_arsip/out_lid);
#   models/routing.json = every variety to dec_0 (as in the scored archive). Not rebuilt: models/FT-NOTES.json (notes, not read) and models/lora/ (leftover, not loaded).
rakit_dasar(){ local Z=$1 P=$LIT_DATA/rakitpak; rm -rf "${P:?}"; mkdir -p $P/models/omni7b $P/models/lid
  ( cd $JOB/${SRC_MAIN:-src} && cp $(find . -maxdepth 1 -type f -printf '%P\n') $P/ ) || return 1; [ -f $P/LICENSE ] || [ ! -f $JOB/../../LICENSE ] || cp $JOB/../../LICENSE $P/LICENSE || return 1; cp $P/dekode.json $P/models/dekode.json || return 1
  lit_s3 sync $S3N/hf_omni7b/ $P/models/omni7b/ $REG --only-show-errors || return 1
  [ "$(ls $P/models/omni7b/model-*.safetensors | wc -l)" = 4 ] && [ -f $P/models/omni7b/omni_config.json ] && [ -f $P/models/omni7b/omniASR_tokenizer_written_v2.model ] || return 1
  for f in lid.safetensors lid.json; do lit_s3 cp ${LID_S3:-$S3N/volume_arsip/out_lid}/$f $P/models/lid/$f $REG --only-show-errors || return 1; done
  printf '{\n "azz": "dec_0",\n "nhw": "dec_0",\n "nhi": "dec_0"\n}' > $P/models/routing.json
  ( cd $P && zip -q -X -0 -r $Z . ) || return 1; say "dasar dirakit dari keluaran tahap: $(du -sh $P | cut -f1)"; rm -rf "${P:?}"; }
# Release: the package is built from the stage outputs when kemas/$VER does not exist yet (was: derived from the previous archive VER_BASE).
if [ ! -f $LIT_DATA/zip/submission_nah_${VER}.zip ] && ! lit_s3 ls $S3N/kemas/$VER/submission_nah_${VER}.zip $REG >/dev/null 2>&1; then [ -n "${ANGGOTA:-}" ] && [ -n "${CTC_RUNID:-}" ] || fail "ANGGOTA and CTC_RUNID are needed to build $VER"; TMPZ=$LIT_DATA/zip/submission_nah_${VER}_tmp.zip; rm -f $TMPZ; rakit_dasar $TMPZ && tambah_ctc $TMPZ && ganti_anggota $TMPZ && unzip -tq $TMPZ >/dev/null || fail zip-rakit; mv $TMPZ $LIT_DATA/zip/submission_nah_${VER}.zip; unzip -p $LIT_DATA/zip/submission_nah_${VER}.zip main.py | diff -q - $JOB/${SRC_MAIN:-src}/main.py >/dev/null || fail zip-mainpy; if [ -f $JOB/${SRC_MAIN:-src}/dekode.py ]; then unzip -p $LIT_DATA/zip/submission_nah_${VER}.zip dekode.py | diff -q - $JOB/${SRC_MAIN:-src}/dekode.py >/dev/null || fail zip-dekodepy; fi; lit_s3 cp $LIT_DATA/zip/submission_nah_${VER}.zip $S3N/kemas/$VER/submission_nah_${VER}.zip $REG --only-show-errors || fail s3-zip-up; say "zip $VER dirakit dari keluaran tahap; diunggah ke S3 kemas/$VER"; fi
ZIP=$LIT_DATA/zip/submission_nah_${VER}.zip; [ -f $ZIP ] || { lit_s3 cp $S3N/kemas/$VER/submission_nah_${VER}.zip $ZIP $REG --only-show-errors || fail s3-zip; }
SHA=$(sha256sum $ZIP | cut -c1-16); say "zip $ZIP $(stat -c %s $ZIP) B sha $SHA"; unzip -l $ZIP | tail -1 | tee $LIT_DATA/out_k/zip.txt
if [ "$PHASE" = prep ]; then kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out_k "$OUTS3/out" $REG --only-show-errors; echo "PREP n=0 image=$(cat $LIT_DATA/out_k/image.txt) zip_sha=$SHA dev=337 runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_KEMAS_V2_DONE-$RUNID" $REG || fail s3-marker; say "DONE PREP n=0 (image+zip+dev siap di volume; lanjut PHASE=run di GPU)"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0; fi
# --- SMOKE 5 klip (IS_SMOKE=1), non-fatal (batas 60 dtk panitia hanya informasi) ---
mv data/data data/data_full && mkdir -p data/data/clips && head -1 data/data_full/submission_format.csv > data/data/submission_format.csv && head -1 data/data_full/test_metadata.csv > data/data/test_metadata.csv
for n in $(tail -n +2 data/data_full/submission_format.csv | head -5 | cut -d, -f1); do cp data/data_full/clips/$n data/data/clips/; grep "^$n," data/data_full/submission_format.csv >> data/data/submission_format.csv; grep "^$n," data/data_full/test_metadata.csv >> data/data/test_metadata.csv; done; chmod -R a+rwX data
say SMOKE; cp $ZIP submission/submission.zip; rm -f submission/submission.csv submission/log.txt; T0=$(date +%s); $RUN -e LOST_IN_TRANSCRIPTION_IS_SMOKE=1 $IMG > $LIT_DATA/out_k/run_smoke.txt 2>&1; rc=$?; SM=$(( $(date +%s)-T0 ))
echo "smoke rc=$rc wall=${SM}s rows=$(tail -n +2 submission/submission.csv 2>/dev/null | wc -l)" | tee -a $LIT_DATA/out_k/waktu.txt; grep -E '^\[|wrote|Error|error|Traceback' $LIT_DATA/out_k/run_smoke.txt | tail -6
rm -rf "${RT:?}"/data/data; mv data/data_full data/data; chmod -R a+rwX data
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
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $LIT_DATA/out_k/gpu_mem.txt 2>/dev/null; sleep 5; done ) & GPUMON=$!
say FULL; rm -f submission/submission.csv submission/log.txt; T0=$(date +%s); ( while true; do sleep 300; say "DENYUT FULL $(( $(date +%s)-T0 ))s | $(grep -E '^\[' $LIT_DATA/out_k/run_full.txt 2>/dev/null | tail -1 | cut -c1-60)"; done ) & HB=$!; timeout 7500 $RUN $IMG > $LIT_DATA/out_k/run_full.txt 2>&1; rc=$?; kill $HB 2>/dev/null; FT=$(( $(date +%s)-T0 ))
kill $GPUMON 2>/dev/null; MEMMAX=$(sort -n $LIT_DATA/out_k/gpu_mem.txt 2>/dev/null | tail -1); echo "full rc=$rc wall=${FT}s rows=$(tail -n +2 submission/submission.csv 2>/dev/null | wc -l) klip=$NFULL vram_maks_MiB=${MEMMAX:-?} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" | tee -a $LIT_DATA/out_k/waktu.txt; grep -E '^\[|wrote|Error|error|Traceback' $LIT_DATA/out_k/run_full.txt | tail -8; [ "$rc" = 0 ] || fail "full rc=$rc wall=${FT}s vram=${MEMMAX:-?}"
cp submission/submission.csv $LIT_DATA/out_k/submission_full.csv; [ "$(tail -n +2 $LIT_DATA/out_k/submission_full.csv | wc -l)" = "$NFULL" ] || fail "rows $(tail -n +2 $LIT_DATA/out_k/submission_full.csv | wc -l) != $NFULL"
python3 -c "
import csv; r=list(csv.reader(open('$LIT_DATA/out_k/submission_full.csv'))); o=[r[0]]+[x for x in r[1:] if not x[0].startswith('r') or '_' not in x[0][:4]]
csv.writer(open('$LIT_DATA/out_k/submission_dev.csv','w',newline='')).writerows(o); print('asli', len(o)-1)" || fail filter-asli
[ "$(tail -n +2 $LIT_DATA/out_k/submission_dev.csv | wc -l)" = 337 ] || fail "rows asli $(tail -n +2 $LIT_DATA/out_k/submission_dev.csv | wc -l)"
uv run --script score.py $LIT_DATA/ground_truth.csv --predicted-path $LIT_DATA/out_k/submission_dev.csv 2>&1 | tail -2 | tee $LIT_DATA/out_k/skor.txt; W=$(grep -oE "WER: [0-9.]+" $LIT_DATA/out_k/skor.txt | grep -oE "[0-9.]+$"); [ -n "$W" ] || fail skor
# 15 Sep: EXTRA_ZIP_VER (mis. v15) → jalankan zip lain di image & GPU yang sama pada 337 klip asli (pembanding waktu/VRAM; bukti penyebab)
EX=""; if [ -n "${EXTRA_ZIP_VER:-}" ]; then EZ=$LIT_DATA/zip/submission_nah_${EXTRA_ZIP_VER}.zip; [ -f $EZ ] || { lit_s3 cp $S3N/kemas/$EXTRA_ZIP_VER/submission_nah_${EXTRA_ZIP_VER}.zip $EZ $REG --only-show-errors || fail s3-extra-zip; }
  rm -f data/data/clips/r[0-9]*_*; python3 -c "
import csv
for f in ('data/data/submission_format.csv','data/data/test_metadata.csv'):
    r=list(csv.reader(open(f))); o=[r[0]]+[x for x in r[1:] if not (x[0].startswith('r') and '_' in x[0][:4])]; csv.writer(open(f,'w',newline='')).writerows(o); print(f, len(o)-1)" || fail extra-data
  say "EXTRA $EXTRA_ZIP_VER 337 klip"; cp $EZ submission/submission.zip; rm -f submission/submission.csv submission/log.txt $LIT_DATA/out_k/gpu_mem_extra.txt; ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $LIT_DATA/out_k/gpu_mem_extra.txt 2>/dev/null; sleep 5; done ) & GM2=$!
  T0=$(date +%s); timeout 7500 $RUN $IMG > $LIT_DATA/out_k/run_extra_${EXTRA_ZIP_VER}.txt 2>&1; rc2=$?; ET=$(( $(date +%s)-T0 )); kill $GM2 2>/dev/null; M2=$(sort -n $LIT_DATA/out_k/gpu_mem_extra.txt 2>/dev/null | tail -1)
  EX="extra_${EXTRA_ZIP_VER}_rc=$rc2 extra_wall=${ET}s extra_vram=${M2:-?} extra_rows=$(tail -n +2 submission/submission.csv 2>/dev/null | wc -l)"; echo "$EX" | tee -a $LIT_DATA/out_k/waktu.txt; grep -E '^\[|Error|Traceback' $LIT_DATA/out_k/run_extra_${EXTRA_ZIP_VER}.txt | tail -5; fi
kill $SYNC 2>/dev/null; lit_s3 sync $LIT_DATA/out_k "$OUTS3/out" $REG --only-show-errors || fail s3-sync
echo "n=337 wer_resmi=$W smoke=${SM}s full=${FT}s klip=$NFULL vram=${MEMMAX:-?} img=${IMG_RESMI:-0} $EX sha=$SHA runid=$RUNID $(date -u +%FT%TZ)" > $LIT_DATA/tmp/done_$RUNID.txt; lit_s3 cp $LIT_DATA/tmp/done_$RUNID.txt "$MARK/K_KEMAS_V2_DONE-$RUNID" $REG || fail s3-marker
say "DONE n=337 wer_resmi=$W smoke=${SM}s full=${FT}s klip=$NFULL vram=${MEMMAX:-?} $EX"; lit_s3 cp $LOG "$OUTS3/job.out" $REG; exit 0
