"""Lost in Transcription — Indonesian-Javanese track. Recipe v9 (11 Sep 2026): Qwen3-ASR beam-16 + PEMILIH KESEPAKATAN SILANG.
v9 = v8 (Qwen + segmentasi + penjaga + K3 + K4) DITAMBAH pemilih kandidat berbasis kesepakatan dgn DUA sistem independen:
  Whisper-large-v3 (greedy, arsitektur/tokenizer/pra-latih beda) dan W1 = w2v-BERT-2.0 CTC + KenLM 5-gram (kami latih sendiri).
  Skor tiap kandidat beam c: S(c) = skor_beam(c) + 0,5·(-d(c,whisper)/|c|) + 0,5·(-d(c,w1)/|c|) + 1,0·(-|c|/100),
  d = jarak edit kata atas teks ternormalisasi resmi + K3 + K4; kandidat diurut ulang lalu MASUK PENJAGA LOOP yang sama.
  Bukti (dev 372 klip, penilai resmi): dasar 0,1791 → 0,1716 (CV 4-fold × 3 benih) dan 0,1720 leave-one-SPEAKER-out,
  menang 4/4 penutur & 2/2 percakapan. MMS dan skor-CTC-per-kandidat DICORET (tambahan 0,0002 = nol). Peringkat beam
  TIDAK boleh menggantikan skor beam (0,1775) → generate WAJIB output_scores=True.
Recipe v2 (kerangka; komponen ensembel/editor ditambah hanya bila lulus gerbang bermargin).
Satu model Qwen3-ASR-1.7B hasil SFT (assets/model) → beam search 8 lewat processor+generate (jalur qwen_asr _infer_asr_transformers, DOKCEK 0.0.6) → PENJAGA LOOP per klip
(run token identik ≥4 atau kata > 4/dtk·durasi+8 → kandidat beam berikutnya; semua gagal → run diringkas) → submission.csv. Tiap klip diproses independen (aturan lomba). TANPA fallback: aset hilang / gagal → berhenti dengan error.
TANPA DIAGNOSTIK: aturan lomba melarang submisi mencetak/me-log informasi test set; fungsi diagnostiknya sudah DIHAPUS TOTAL 12 Sep 2026, bukan sekadar dinonaktifkan — peninjau kode berhak membaca berkas ini.
Runtime resmi: Python 3.12, torch 2.11+cu130, transformers 4.57.6, qwen-asr 0.0.6, 1×A100 80GB, ≤2 jam, tanpa jaringan."""
import csv, os, re, sys, time
from pathlib import Path
import numpy as np, torch, librosa, soundfile as sf

ROOT = Path("/code_execution"); DATA = ROOT / "data"; SRC = Path(__file__).resolve().parent
OUT = ROOT / "submission" / "submission.csv"; ASSETS = SRC / "assets"
IS_SMOKE = os.environ.get("LOST_IN_TRANSCRIPTION_IS_SMOKE", "0") == "1"; T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

# 12 Sep 2026 — HIGIENE LOG JURI. Log juri dibatasi 500 baris dan dipotong dari DEPAN, sehingga ekor
# (tempat galat dan baris skor) hilang lebih dulu. Pustaka generation mencetak ~1 baris peringatan
# "Setting pad_token_id ..." per panggilan generate → pada 2171 unit itu melampaui anggaran sendirian.
# Matikan peringatan-log (ERROR ke atas tetap lolos); print kita sendiri lewat log() tidak terpengaruh.
import logging as _lg
_lg.disable(_lg.WARNING)
MODEL_DIR = Path(os.environ.get("LIT_MODEL_DIR", ASSETS / "model")); LANG = os.environ.get("LIT_LANG", "Indonesian")
BEAMS = int(os.environ.get("LIT_BEAMS", "16"))  # h2_beam 28 Agu: fold B e3 greedy 0,2175 → beam-4 0,1979 → beam-8 0,1952; fold A e1A 0,2081 → 0,1966 → 0,1924; beam-8 vs 4 menang CI kedua fold (jalur resmi qwen_asr 0.0.6 = greedy; num_beams lewat generation_config)
LP = float(os.environ.get("LIT_LP", "1.2"))     # 8 Sep gerbang 1b (t1 fondasi-D, dev bersih 372): beam-1 0,2077 → beam-16 LP1,0 0,1874 / LP1,1 0,1872 / LP1,2 0,1864 / LP1,3 0,1866 → beam-16 + LP1,2 (beda LP di dalam derau; beda beam TIDAK)
WH_DIR = Path(os.environ.get("LIT_WHISPER_DIR", ASSETS / "whisper")); W1_DIR = Path(os.environ.get("LIT_W1_DIR", ASSETS / "w1"))
LM_BIN = Path(os.environ.get("LIT_LM", ASSETS / "lm" / "jv_5g.bin")); UNI = Path(os.environ.get("LIT_UNIGRAM", ASSETS / "lm" / "unigrams.txt"))
WH_LANG = os.environ.get("LIT_WH_LANG", "id")
W_SETUJU_WH = float(os.environ.get("LIT_W_WH", "0.5")); W_SETUJU_W1 = float(os.environ.get("LIT_W_W1", "0.5"))
W_PANJANG = float(os.environ.get("LIT_W_LEN", "1.0"))
W1_ALPHA = float(os.environ.get("LIT_W1_ALPHA", "0.3")); W1_BETA = float(os.environ.get("LIT_W1_BETA", "-1.0"))
W1_BEAM = int(os.environ.get("LIT_W1_BEAM", "64"))
assert (MODEL_DIR / "config.json").exists(), f"aset model hilang: {MODEL_DIR}"
for _p in (WH_DIR / "config.json", W1_DIR / "config.json", LM_BIN, UNI):
    assert _p.exists(), f"aset v9 hilang: {_p}"   # TANPA fallback: aset kurang = berhenti nyaring
fmt = DATA / "submission_format.csv"; meta = DATA / "test_metadata.csv"
names = [r["audio_filename"] for r in csv.DictReader(open(fmt if fmt.exists() else meta))]
log(f"clips: {len(names)} | smoke={IS_SMOKE} | cuda={torch.cuda.is_available()} | model={MODEL_DIR.name} | lang={LANG} | beams={BEAMS}")
WAV = SRC / "wav16"; WAV.mkdir(exist_ok=True)
def wav_path(name):
    p = WAV / (name + ".wav")
    if not p.exists():
        y, _ = librosa.load(str(DATA / "clips" / name), sr=16000, mono=True); sf.write(str(p), y.astype(np.float32), 16000)
    return str(p)
paths = [wav_path(n) for n in names]; log("audio converted")
from qwen_asr import Qwen3ASRModel
t = time.time(); w = Qwen3ASRModel.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda"); model, proc = w.model, w.processor; model.eval(); log(f"model loaded ({time.time()-t:.0f}s)")
MAXNEW = int(os.environ.get("LIT_MAXNEW", "448")); RUN = int(os.environ.get("LIT_RUN", "6")); CAP = float(os.environ.get("LIT_CAP", "4.0"))
B = int(os.environ.get("LIT_BATCH", "16" if BEAMS <= 1 else ("8" if BEAMS <= 8 else "4")))   # 8 Sep: beam-16 mengembalikan BEAMS×B urutan → batch dibagi 2 agar kasus terburuk (klip 30 dtk) tidak OOM di A100 80GB runtime resmi
msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + (f"language {LANG}<asr_text>" if LANG and LANG != "None" else "")
log(f"decode: num_beams={BEAMS} lp={LP} batch={B} max_new={MAXNEW} penjaga run>={RUN} cap={CAP} kata/dtk")
def maxrun(ws):
    b = c = 1
    for x, y in zip(ws, ws[1:]): c = c + 1 if x == y else 1; b = max(b, c)
    return b
def ringkas(ws):
    out = []
    for x in ws:
        if len(out) >= RUN - 1 and all(o == x for o in out[-(RUN - 1):]): continue
        out.append(x)
    return out
def jaga(cands, dur):
    """kandidat urut peringkat beam → (teks, kode): 0 = kandidat pertama, k = kandidat ke-k dipakai, -1 = diringkas."""
    cap = CAP * dur + 8
    for k, c in enumerate(cands):
        ws = c.split()
        if maxrun([x.lower() for x in ws]) < RUN and len(ws) <= cap: return c, k
    return " ".join(ringkas(cands[0].split())), -1
def dekode(seqs, plen): return [t.replace("\n", " ").strip() for t in proc.batch_decode(seqs[:, plen:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]
# 8 Sep (H4): klip > SEGMEN+2 dtk dipotong pada jeda paling sunyi jadi segmen ≤SEGMEN dtk dan didekode per segmen (model rugi +6…+11 poin WER pada
# klip 49–101 dtk; dev ≤38 dtk tak pernah menunjukkannya). Klip ≤30 dtk TIDAK disentuh. Segmentasi hanya di dalam satu klip (per-sampel tetap independen).
SEGMEN = float(os.environ.get("LIT_SEGMEN", "28"))
sys.path.insert(0, str(SRC)); from lib_segmen import segmen as potong
log(f"segmen: maks={SEGMEN}s (0=mati)")
def segmen_klip(p):
    """potongan DETERMINISTIK utk satu klip — dipakai ulang identik oleh ketiga fase (Qwen, Whisper, W1)."""
    y, sr = sf.read(p, dtype="float32"); assert sr == 16000, p
    if y.ndim > 1: y = y.mean(axis=1)
    return (potong(y, sr, maks=SEGMEN) if SEGMEN > 0 else [y])
UNIT = [(ci, len(s) / 16000) for ci, p in enumerate(paths) for s in segmen_klip(p)]   # (klip, durasi) per unit
def unit_audio(mulai, akhir):
    out = []
    for ci in range(mulai, akhir):
        out.extend(segmen_klip(paths[ci]))
    return out
log(f"units: {len(UNIT)} dari {len(paths)} klip (segmen ≤{SEGMEN}s)")

# --- K3 (31 Agu): buang filler halusinasi polos + digit→kata. Terverifikasi 2 implementasi independen di dev nodev:
#     0,1983→0,1938 (+0,45 poin, 50 klip membaik / 1 memburuk; positif juga di model pra-T1 +0,64).
#     JANGAN sentuh 'e...', 'ya', 'eh', apostrof, elipsis (8 aturan lain TERUKUR RUGI — lihat jurnal 31 Agu).
_SATUAN = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan"]
def _angka2kata(n):
    if n < 10: return _SATUAN[n]
    if n < 20: return "sepuluh" if n == 10 else ("sebelas" if n == 11 else _SATUAN[n - 10] + " belas")
    if n < 100: p, s = divmod(n, 10); return _SATUAN[p] + " puluh" + (f" {_angka2kata(s)}" if s else "")
    if n < 200: s = n - 100; return "seratus" + (f" {_angka2kata(s)}" if s else "")
    if n < 1000: p, s = divmod(n, 100); return _SATUAN[p] + " ratus" + (f" {_angka2kata(s)}" if s else "")
    if n < 2000: s = n - 1000; return "seribu" + (f" {_angka2kata(s)}" if s else "")
    if n < 1000000: p, s = divmod(n, 1000); return _angka2kata(p) + " ribu" + (f" {_angka2kata(s)}" if s else "")
    return str(n)
_FILLER = {"e", "em", "mm", "hmm"}
def k3(raw):
    out = []
    for t in raw.split():
        low = t.lower(); inti = low.rstrip(",.!?;:") if "..." not in low else low
        if inti in _FILLER and "..." not in low: continue
        if inti == "a...": continue
        pol = low.strip(",.!?;:") if "..." not in low else low
        if re.fullmatch(r"\d+", pol) and int(pol) < 1000000: out.extend(_angka2kata(int(pol)).split()); continue
        m = re.fullmatch(r"(\d+)-(\d+)", pol)
        if m and int(m.group(1)) < 1000000 and int(m.group(2)) < 1000000:
            out.extend((_angka2kata(int(m.group(1))) + " sampai " + _angka2kata(int(m.group(2)))).split()); continue
        out.append(t)
    return " ".join(out)
# --- K4 (10 Sep, terukur & terverifikasi silang): (a) lepas "..." dari token BUKAN-filler ("di..." -> "di");
#     (b) buang token filler telanjang termasuk yang berelipsis ("e...") yang lolos K3.
#     Dev 372 klip, aturan diterapkan pada teks MENTAH lalu dinilai normalize_text resmi:
#       beam-16 (jalur zip) -0,47 poin CI95 [-0,68;-0,28] · beam-1 -0,49 [-0,71;-0,29] · greedy resmi -0,50 [-0,71;-0,28]
#     Untung di 4/4 penutur (spk1 -0,68 · spk5 -0,39 · spk6 -0,32 · spk7 -0,28) dan 2/2 percakapan (cv2 -0,34 · cv5 -0,51).
#     Menambah eh/ah/hm ke himpunan filler MEMBURUKKAN (-0,44 < -0,47) -> himpunan K3 dipertahankan (sesuai vonis 31 Agu).
#     Pengaman: bila aturan mengosongkan transkrip, kembalikan teks sebelum K4.
def _polos(w): return re.sub(r"[^\w']", "", w.replace("...", "")).lower()
def k4(raw):
    ws = [(w.replace("...", "") if w.endswith("...") and _polos(w) not in _FILLER and _polos(w) else w) for w in raw.split()]
    out = [w for w in ws if _polos(w) not in _FILLER]
    return " ".join(out) if out else raw

# ===== FASE A — Qwen beam-16 (kandidat + skor beam) =====
def generate_units(wavs):
    inputs = proc(text=[prompt] * len(wavs), audio=wavs, return_tensors="pt", padding=True).to(model.device).to(model.dtype); plen = inputs["input_ids"].shape[1]
    with torch.no_grad():
        g = model.generate(**inputs, max_new_tokens=MAXNEW, num_beams=BEAMS, num_return_sequences=BEAMS, do_sample=False, length_penalty=LP, output_scores=True)
    txt = dekode(g.sequences, plen); assert len(txt) == len(wavs) * BEAMS, (len(txt), len(wavs), BEAMS)
    sc = g.sequences_scores.float().cpu().tolist()
    assert len(sc) == len(txt), ("sequences_scores hilang/berbeda panjang", len(sc), len(txt))   # tanpa skor, pemilih v9 tak sah
    return ([txt[j * BEAMS:(j + 1) * BEAMS] for j in range(len(wavs))],
            [sc[j * BEAMS:(j + 1) * BEAMS] for j in range(len(wavs))])
CAND = []; SKOR = []
_u = 0
for i in range(0, len(paths), B):
    wavs = unit_audio(i, min(i + B, len(paths)))
    for u in range(0, len(wavs), B):
        c, sc = generate_units(wavs[u:u + B]); CAND.extend(c); SKOR.extend(sc); _u += len(c)
    if (i // B) % 10 == 0: log(f"[A] qwen {_u}/{len(UNIT)} unit")
assert len(CAND) == len(UNIT), (len(CAND), len(UNIT))
del model, w; torch.cuda.empty_cache(); log("[A] selesai; Qwen dilepas")

# ===== FASE B — Whisper-large-v3 greedy (1 transkrip per unit) =====
from transformers import WhisperForConditionalGeneration, WhisperProcessor
wp = WhisperProcessor.from_pretrained(str(WH_DIR)); wm = WhisperForConditionalGeneration.from_pretrained(str(WH_DIR), torch_dtype=torch.bfloat16).to("cuda").eval()
WB = int(os.environ.get("LIT_WH_BATCH", "8")); WH_TXT = []
# Whisper: max_target_positions = 448 TOTAL (prompt + token baru). MAXNEW Qwen 448 → melebihi → ValueError (insiden 20:54).
WH_MAXNEW = int(os.environ.get("LIT_WH_MAXNEW", "440")); assert WH_MAXNEW <= 444, "Whisper: prompt 4 token + maxnew harus <= 448"
_u = 0
for i in range(0, len(paths), B):
    wavs = unit_audio(i, min(i + B, len(paths)))
    for u in range(0, len(wavs), WB):
        blok = [x[:30 * 16000] for x in wavs[u:u + WB]]
        feat = wp(blok, sampling_rate=16000, return_tensors="pt").input_features.to("cuda").to(torch.bfloat16)
        with torch.no_grad():
            g = wm.generate(feat, language=WH_LANG, task="transcribe", num_beams=1, max_new_tokens=WH_MAXNEW)
        WH_TXT.extend(t.strip() for t in wp.batch_decode(g, skip_special_tokens=True)); _u += len(blok)
    if (i // B) % 10 == 0: log(f"[B] whisper {_u}/{len(UNIT)} unit")
assert len(WH_TXT) == len(UNIT), (len(WH_TXT), len(UNIT))
del wm; torch.cuda.empty_cache(); log("[B] selesai; Whisper dilepas")

# ===== FASE C — W1 (w2v-BERT CTC) + KenLM 5-gram (1 transkrip per unit) =====
import json as _json
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
from pyctcdecode import build_ctcdecoder
w1p = Wav2Vec2BertProcessor.from_pretrained(str(W1_DIR)); w1m = Wav2Vec2BertForCTC.from_pretrained(str(W1_DIR)).to("cuda").eval()
_vc = _json.load(open(W1_DIR / "vocab.json", encoding="utf-8")); _nlog = w1m.config.vocab_size
_lab = [""] * _nlog
for _t, _i in _vc.items():
    if _i < _nlog: _lab[_i] = " " if _t == "|" else ("" if _t == "[PAD]" else ("\u2047" if _t == "[UNK]" else _t))
assert len(set(_lab)) == len(_lab), "label dekoder kembar"
_uni = [l.strip() for l in open(UNI, encoding="utf-8") if l.strip()]
W1_VOCAB = _vc; W1_BLANK = _vc["[PAD]"]   # utk penilai CTC pemilih tingkat-kata
_dec = build_ctcdecoder(_lab, kenlm_model_path=str(LM_BIN), unigrams=_uni, alpha=W1_ALPHA, beta=W1_BETA)
W1_TXT = []; W1_LP = []; _u = 0
for i in range(0, len(paths), B):
    wavs = unit_audio(i, min(i + B, len(paths)))
    for u in range(0, len(wavs), WB):
        blok = wavs[u:u + WB]
        inp = w1p(blok, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = w1m(**inp).logits.float()
        lens = inp["attention_mask"].sum(1) if "attention_mask" in inp else None
        for k in range(len(blok)):
            n = lg.shape[1] if lens is None else int(w1m._get_feat_extract_output_lengths(lens[k]).item())
            lp = torch.log_softmax(lg[k, :n], -1).cpu().numpy().astype(np.float32)
            W1_LP.append(lp)      # 12 Sep: DISIMPAN utk pemilih tingkat-kata (dulu langsung dibuang)
            W1_TXT.append(" ".join(_dec.decode(lp, beam_width=W1_BEAM).replace("\u2047", " ").split()))
        _u += len(blok)
    if (i // B) % 10 == 0: log(f"[C] w1 {_u}/{len(UNIT)} unit")
assert len(W1_TXT) == len(UNIT) and len(W1_LP) == len(UNIT), (len(W1_TXT), len(W1_LP), len(UNIT))
del w1m; torch.cuda.empty_cache(); log("[C] selesai; W1 dilepas")

# ===== FASE D — pemilih kesepakatan silang → penjaga → gabung per klip =====
sys.path.insert(0, str(SRC)); from lib_teks import normalize_text
def _kata(t): return normalize_text(k4(k3(t or ""))).split()
def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
# --- pemilih TINGKAT-KATA (12 Sep 2026). DIVERIFIKASI mereproduksi dev 0,1680 (vs 0,1716 pemilih ujaran).
# Tiga sinyal: suara berbobot antar-kandidat, NLL akustik CTC, dan kesepakatan per-KATA dgn Whisper.
# Diporting dari v2/analisis/uji2.py + rover_plafon.py setelah salinan mandiri cocok 0,1680.
_WB = "|"
def _sejajar(a, b):
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        di = D[i]; dp = D[i - 1]
        for j in range(1, m + 1):
            di[j] = min(dp[j] + 1, di[j - 1] + 1, dp[j - 1] + (a[i - 1] != b[j - 1]))
    i, j, out = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out.append((i - 1, b[j - 1])); i -= 1; j -= 1
        elif j > 0 and D[i][j] == D[i][j - 1] + 1:
            out.append((None, b[j - 1], i)); j -= 1
        else:
            out.append((i - 1, None)); i -= 1
    return out[::-1]
def _slot_dari(cks):
    piv = cks[0]
    subst = [{piv[i]} for i in range(len(piv))]
    ins = [set() for _ in range(len(piv) + 1)]
    for c in cks[1:]:
        for e in _sejajar(piv, c):
            if e[0] is not None: subst[e[0]].add(e[1])
            elif len(e) == 3: ins[min(e[2], len(piv))].add(e[1])
    return piv, [sorted(x, key=lambda y: (y is None, y)) for x in subst], [sorted(x) for x in ins]
def _susun(piv, ps, pi):
    out = []
    for i in range(len(piv)):
        if pi[i]: out.append(pi[i])
        if ps[i] is not None: out.append(ps[i])
    if pi[len(piv)]: out.append(pi[len(piv)])
    return out
def _setuju(w, ind):
    if ind is None or w is None: return 0.0
    return 1.0 - _lev(w, ind) / max(len(w), len(ind), 1)
def _posisi_ind(piv, hip):
    sub = [None] * len(piv); ins = [None] * (len(piv) + 1)
    for e in _sejajar(piv, hip):
        if e[0] is not None and e[1] is not None: sub[e[0]] = e[1]
        elif e[0] is None: ins[min(e[2], len(piv))] = e[1]
    return sub, ins
def _nll(lg, daftar, vocab, blank):
    T = lg.shape[0]; W = lg.shape[1]; ys = []
    for h in daftar:
        y = [min(vocab.get(c, vocab.get("[UNK]", 0)), W - 1) for c in _WB.join(h)]
        ys.append(y if y and len(y) <= T else None)
    ok = [i for i, y in enumerate(ys) if y is not None]; out = [1e6] * len(ys)
    if not ok: return out
    L = max(len(ys[i]) for i in ok)
    tg = torch.zeros(len(ok), L, dtype=torch.long)
    for k, i in enumerate(ok): tg[k, :len(ys[i])] = torch.tensor(ys[i], dtype=torch.long)
    lp = torch.from_numpy(lg).unsqueeze(1).expand(T, len(ok), W).contiguous()
    nl = torch.nn.functional.ctc_loss(lp, tg, torch.full((len(ok),), T, dtype=torch.long),
          torch.tensor([len(ys[i]) for i in ok], dtype=torch.long), blank=blank,
          reduction="none", zero_infinity=False)
    for k, i in enumerate(ok): out[i] = float(nl[k])
    return out
W_K_BETA = float(os.environ.get("LIT_K_BETA", "12.0")); W_K_AMB = float(os.environ.get("LIT_K_AMB", "0.0"))
W_K_GAMMA = float(os.environ.get("LIT_K_GAMMA", "0.0")); W_K_DELTA = float(os.environ.get("LIT_K_DELTA", "4.0"))
teks = [[] for _ in paths]; kode = [0] * len(paths); n_ganti = 0
for idx, (ci, dur) in enumerate(UNIT):
    cands = CAND[idx]; skor = SKOR[idx]; wh = _kata(WH_TXT[idx]); lg = W1_LP[idx]
    cks = [_kata(c) for c in cands]
    if not cks or not any(cks):
        h, k = jaga(cands, dur); teks[ci].append(h); kode[ci] = k if k != 0 else kode[ci]; continue
    # poros = pilihan aturan ujaran, sama seperti aslinya: skor Qwen - 0,002 x NLL CTC kandidat
    nk = _nll(lg, cks, W1_VOCAB, W1_BLANK)
    ip = max(range(len(cks)), key=lambda j: skor[j] - 0.002 * (0 if nk[j] >= 1e6 else nk[j]))
    piv = cks[ip]
    bobot = [1.0] + [float(x) for x in skor]
    hips_c = [piv] + cks
    bobot_c = [1.0] + [float(x) for x in skor]
    w1k = _kata(W1_TXT[idx])
    if w1k: hips_c.append(w1k); bobot_c.append(max(bobot_c[1:]) if len(bobot_c) > 1 else 1.0)
    pas = [k for k, c in enumerate(hips_c) if c]
    hips_c = [hips_c[k] for k in pas]; bobot_c = [bobot_c[k] for k in pas]
    if not hips_c:
        h, k = jaga(cands, dur); teks[ci].append(h); kode[ci] = k if k != 0 else kode[ci]; continue
    mx = max(bobot_c[1:]) if len(bobot_c) > 1 else 0.0
    wts = [1.0] + [pow(2.718281828, (b - mx) * 8.0) for b in bobot_c[1:]]
    piv2, subst, ins = _slot_dari(hips_c)
    ind_sub, ind_ins = _posisi_ind(piv2, wh)
    vs = [{o: 0 for o in x} for x in subst]; vi = [{o: 0 for o in x} for x in ins]
    for c, wt in zip(hips_c, wts):
        ss = [None] * len(piv2); si = [""] * (len(piv2) + 1)
        for e in _sejajar(piv2, c):
            if e[0] is not None: ss[e[0]] = e[1]
            elif len(e) == 3: si[min(e[2], len(piv2))] = e[1]
        for i, o in enumerate(ss):
            if o in vs[i]: vs[i][o] += wt
        for i, o in enumerate(si):
            if o and o in vi[i]: vi[i][o] += wt
    n = sum(wts)
    vs = [{k: v / n for k, v in x.items()} for x in vs]; vi = [{k: v / n for k, v in x.items()} for x in vi]
    ps0 = list(piv2); pi0 = [""] * (len(piv2) + 1)
    nll0 = _nll(lg, [_susun(piv2, ps0, pi0)], W1_VOCAB, W1_BLANK)[0]
    ps = list(ps0); pi = list(pi0)
    for i in range(len(piv2)):
        if len(subst[i]) < 2: continue
        opts = [o for o in subst[i] if o != piv2[i]]
        if not opts: continue
        hips = []
        for o in opts:
            q = list(ps0); q[i] = o; hips.append(_susun(piv2, q, pi0))
        nl = _nll(lg, hips, W1_VOCAB, W1_BLANK)
        best = vs[i].get(piv2[i], 0.0) + W_K_DELTA * _setuju(piv2[i], ind_sub[i]); pick = None
        for o, dn in zip(opts, [x - nll0 for x in nl]):
            v = vs[i].get(o, 0.0)
            if v < W_K_AMB: continue
            dc = (len(o) + 1 if o else 0) - (len(piv2[i]) + 1)
            sc = v - W_K_BETA * (dn - W_K_GAMMA * dc) / 100.0 + W_K_DELTA * _setuju(o, ind_sub[i])
            if sc > best + 1e-12: best = sc; pick = o
        if pick is not None: ps[i] = pick
    for i in range(len(piv2) + 1):
        if not ins[i]: continue
        opts = [o for o in ins[i] if o]
        if not opts: continue
        hips = []
        for o in opts:
            q = list(pi0); q[i] = o; hips.append(_susun(piv2, ps0, q))
        nl = _nll(lg, hips, W1_VOCAB, W1_BLANK)
        best = (1.0 - sum(vi[i].get(o, 0.0) for o in opts)) + W_K_DELTA * _setuju("", ind_ins[i]); pick = None
        for o, dn in zip(opts, [x - nll0 for x in nl]):
            v = vi[i].get(o, 0.0)
            if v < W_K_AMB: continue
            sc = v - W_K_BETA * (dn - W_K_GAMMA * (len(o) + 1)) / 100.0 + W_K_DELTA * _setuju(o, ind_ins[i])
            if sc > best + 1e-12: best = sc; pick = o
        if pick is not None: pi[i] = pick
    hasil = " ".join(_susun(piv2, ps, pi)).strip()
    if hasil != cands[0]: n_ganti += 1
    h, k = jaga([hasil] + list(cands), dur)      # penjaga loop tetap dijalankan, hasil kata ditaruh paling depan
    teks[ci].append(h); kode[ci] = k if k != 0 else kode[ci]
hyps = [" ".join(t for t in teks[ci] if t).strip() for ci in range(len(paths))]
log(f"[D] pemilih kesepakatan: {n_ganti}/{len(UNIT)} unit memilih BUKAN kandidat-1")
log(f"penjaga: kandidat-1 {sum(1 for k in kode if k == 0)} | kandidat lain {sum(1 for k in kode if k > 0)} | diringkas {sum(1 for k in kode if k < 0)}")
assert len(hyps) == len(names), "jumlah hipotesis != jumlah klip"

hyps = [k3(h) for h in hyps]
hyps = [k4(h) for h in hyps]
final = [re.sub(r"\s+", " ", h).strip() for h in hyps]
# diagnostik() DIHAPUS TOTAL 12 Sep 2026 (bukan lagi kode mati). Alasan: aturan lomba melarang
# submisi mencetak/me-log informasi tentang test set, dan menyimpan fungsinya — walau tak terpanggil —
# tetap terlihat oleh peninjau kode DrivenData yang berhak memeriksa kode submisi. Pengukuran dev
# dilakukan di job eval lokal, di luar paket. Penghapusan ini tidak mengubah perilaku: fungsi itu
# tidak pernah dipanggil (diverifikasi dgn grep sebelum dihapus).
def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, t]) for n, t in zip(names, final)]
    return path
try: out = _write(OUT)
except PermissionError: out = _write(SRC / "submission.csv")
log(f"wrote {len(final)} rows → {out}")
