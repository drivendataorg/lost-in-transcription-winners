#!/bin/bash
# EVAL WS (2 Okt 2026 04:1x WIB; pra-registrasi RENCANA-V2 02 Oct 04:0x): Whisper-LoRA + TAHAP-2 dev per fold (job whisperlora_s2_jv, wls2.jsonl = model A di C2 + model B di C5, held-out).
# SALINAN jalan_KW_eval.sh; hyp 'wl' = wls2. Varian pra-daftar: q_dasar · kontrol_wzs · wls2_01 (ganti ZS 0,1) · pq25_wls2_zs (P_Q 0,25 + ZS + wls2 0,1) · wls2_zs (ZS + wls2 0,1).
# GERBANG 139 SILANG vs kontrol_wzs: KEDUA fold (WER ≤ −0,10 · sub-lain < 0 · nonid+sisipan < 0). 132 dicetak (info).
# Pakai: WSU=<runid whisperlora_s2_jv> [TIPE=… LOK=…] EVJ=<runid> bash v2/infra/jalan_WS_eval.sh
set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../training/jobs/lit_env.sh"   # LIT_DATA/LIT_STORE checks, lit_s3
cd $LIT_DATA/lomba-transkripsi || exit 1; echo "pid=$$"   # the author's working tree (v2/analisis/...); not part of this repository
S3=$LIT_STORE/lomba/v2; REG=""
WSU=${WSU:?WSU wajib}; EVJ=${EVJ:?EVJ wajib}; W=v2/analisis/wasit; QE=$W/inti2_Q/eval_20260929T06qe
SPD=$LIT_DATA/tmp   # was a fixed scratch folder under /tmp
say(){ echo "[$(date +%H:%M:%S)] WS-EVAL $*"; }
lit_s3 cp $S3/whisperlora_s2_jv/$WSU/out/dump/wls2.jsonl $W/a7/wl_u.jsonl $REG --only-show-errors || { say "BERHENTI: hyp wls2"; exit 1; }
for f in $W/inti2_Q/omni_i2_2.jsonl $W/inti2_Q/omni_i2_5.jsonl $W/a7/o7s2_jav_Latn_u.jsonl $W/a7/o7jv_jav_Latn_u.jsonl $W/a7/wl_u.jsonl $W/a7/wzs_u.jsonl $QE/inti3.jsonl; do [ -f $f ] && [ "$(grep -c . $f)" = 372 ] || { say "BERHENTI: $f tak ada/372"; exit 1; }; done
python3 - <<'PY' || { say "BERHENTI: konfig"; exit 1; }
import json, os
d = json.load(open('v2/analisis/wasit/qtag/konfig_A7w_fa2.json'))
R = os.environ['LIT_DATA'] + '/lomba-transkripsi/'
d['oa'].update({'wl': R + 'v2/analisis/wasit/a7/wl_u.jsonl', 'wzs': R + 'v2/analisis/wasit/a7/wzs_u.jsonl'})
V = {'q_dasar': {'P_W': 0.1, 'OA': [['o7jv', 0.2]], 'P_Q': 0.31},
     'kontrol_wzs': {'P_W': 0.0, 'OA': [['o7jv', 0.2], ['wzs', 0.1]], 'P_Q': 0.31},
     'wls2_01': {'P_W': 0.0, 'OA': [['o7jv', 0.2], ['wl', 0.1]], 'P_Q': 0.31},
     'pq25_wls2_zs': {'P_W': 0.1, 'OA': [['o7jv', 0.2], ['wl', 0.1]], 'P_Q': 0.25},
     'wls2_zs': {'P_W': 0.1, 'OA': [['o7jv', 0.2], ['wl', 0.1]], 'P_Q': 0.31}}
d['varian'] = V; json.dump(d, open('v2/analisis/wasit/qtag/konfig_WS.json', 'w'), indent=1); print('konfig_WS.json:', list(V))
PY
B=$SPD/bundel_ws_$EVJ; rm -rf "${B:?}"; mkdir -p $B/v2/analisis/wasit/{qtag,inti2_Q,a7,lama} $B/v2/analisis/sonar/hyp_20260927 $B/v2/data $B/nb
cp v2/analisis/{97_wasit_lipat,125_sonar,127_dekomposisi_nonid,128_hyp_paket,129_proyektor_papan,139_gerbang_w1}.py $B/v2/analisis/
cp v2/analisis/sonar/kalibrasi_129.json $B/v2/analisis/sonar/; cp v2/analisis/sonar/hyp_20260927/*.jsonl $B/v2/analisis/sonar/hyp_20260927/
cp $W/qtag/konfig_WS.json $W/qtag/{s2l2,s2l5,pod}_{Indonesian,Javanese}_fa2.jsonl $B/v2/analisis/wasit/qtag/
cp $W/k1_0545_tahap_whisper.json $W/k1_0545_submission.csv $B/v2/analisis/wasit/
cp $W/inti2_Q/omni_i2_[25].jsonl $B/v2/analisis/wasit/inti2_Q/; cp $W/a7/o7jv_jav_Latn_u.jsonl $W/a7/wl_u.jsonl $W/a7/wzs_u.jsonl $B/v2/analisis/wasit/a7/
cp $QE/inti3.jsonl $B/v2/analisis/wasit/lama/q_acuan.jsonl; cp $W/qtag_fa2/hasil_20260928T10qf2/wj3_fa2.jsonl $B/v2/analisis/wasit/lama/wj3_fa2.jsonl
cp v2/data/{dev_all,dev_lipat_hanya2,dev_lipat_hanya5}.jsonl $B/v2/data/
cat > $B/v2/analisis/ws.sh <<'SH'
set -u; O=$LIT_DATA/out/$EVJ; mkdir -p $O; V="q_dasar kontrol_wzs wls2_01 pq25_wls2_zs wls2_zs"
for v in $V; do HYP_OUT=$O/$v.jsonl python3 128_hyp_paket.py wasit/qtag/konfig_WS.json $v "wasit/inti2_Q/omni_i2_{C}.jsonl" > $O/log_$v.txt 2>&1 & done
wait; grep -H "HYP_PAKET" $O/log_*.txt | sed 's#.*/log_##' | cut -c1-130
for v in $V; do [ "$(grep -c . $O/$v.jsonl)" = 372 ] || { echo "GAGAL: $v tak 372 klip"; tail -3 $O/log_$v.txt; exit 1; }; done
echo "=== IDENTITAS q_dasar vs eval 06qe ==="; python3 - $O <<'PYI'
import json, sys; O = sys.argv[1]
A = {json.loads(l)['id']: json.loads(l)['hyp'] for l in open('wasit/lama/q_acuan.jsonl')}; B = {json.loads(l)['id']: json.loads(l)['hyp'] for l in open(f'{O}/q_dasar.jsonl')}
print('q_dasar: klip beda dari acuan Q =', sum(A[i] != B[i] for i in A), '/372')
PYI
VK=$(for v in wls2_01 pq25_wls2_zs wls2_zs; do echo $v=$O/$v.jsonl; done)
echo "=== KONTROL urutan: kontrol_wzs vs q_dasar ==="; python3 139_gerbang_w1.py $O/q_dasar.jsonl kontrol_wzs=$O/kontrol_wzs.jsonl | grep -E "ACUAN|kontrol"
echo "=== GERBANG SILANG 139 vs kontrol_wzs ==="; python3 139_gerbang_w1.py $O/kontrol_wzs.jsonl $VK
echo "=== 139 vs A2 (wj3_fa2), info ==="; python3 139_gerbang_w1.py wasit/lama/wj3_fa2.jsonl q_dasar=$O/q_dasar.jsonl $VK | grep -v "^SILANG\|^VONIS"
python3 125_sonar.py v22=sonar/hyp_20260927/hyp_v22.jsonl wj3=wasit/lama/wj3_fa2.jsonl $(for v in $V; do echo $v=$O/$v.jsonl; done) > $O/sonar.txt 2>&1
python3 127_dekomposisi_nonid.py v22=sonar/hyp_20260927/hyp_v22.jsonl wj3=wasit/lama/wj3_fa2.jsonl $(for v in $V; do echo $v=$O/$v.jsonl; done) > $O/dekomp.txt 2>&1; grep -E "^q_|^wj3" $O/dekomp.txt
echo "VONIS-WS selesai"
SH
echo "ws|EVJ=$EVJ bash ws.sh" > $B/jalan.txt
# The original packed this bundle, uploaded it and ran ws.sh on a rented CPU VM (cloud launcher + cpu_rover job, not included).
# This release runs the same bundle locally; its outputs ($LIT_DATA/out/$EVJ) and the ws.sh log land in $G as before.
G=$W/inti2_Q/ws_$EVJ; mkdir -p $G
(cd $B/v2/analisis && EVJ=$EVJ bash ws.sh) > $G/ws.txt 2>&1 || { say "BERHENTI: ws.sh"; exit 1; }
cp -r $LIT_DATA/out/$EVJ/. $G/ || { say "BERHENTI: hasil tak tersalin"; exit 1; }
rm -rf "${B:?}"
say "HASIL:"; grep -E "HYP_PAKET|klip beda|ACUAN|^varian|^q_|SILANG|VONIS|GAGAL|Traceback" $G/ws.txt | cut -c1-200
say "132:"; (cd v2/analisis && timeout 60 python3 132_satu_alat_papan.py ../../$G/sonar.txt ../../$G/dekomp.txt 2>&1 | sed -n '/RAMALAN/,$p' | cut -c1-260)
say SELESAI
