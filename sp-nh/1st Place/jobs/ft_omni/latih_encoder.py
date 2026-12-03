"""v7 — adaptasi ENCODER + decoder dari AUDIO MENTAH (bukan fitur ter-cache).
Encoder wav2vec2 omni 7B (bf16, beku) + LoRA (r, alpha) pada q/k/v/out_proj tiap lapis (fp32, dilatih) + gradient checkpointing;
decoder (DecoderOnly dari latih_decoder: fp32 master, init dari --init-dec) dilatih penuh. Autocast bf16.
Data: dev di luar fold (×oversample) + replay N klip SLR92 (FLAC dari parquet), teks → konvensi lomba (teks_target). Batch menurut total detik audio (padding + attention_mask encoder).
Eval fold (bersih): audio → encoder adaptif → greedy (dekode.py) dgn lang-id BENAR (efek LID diketahui terpisah ±1,5). Simpan lora.safetensors (A/B) + decoder_best.safetensors + metrics.json.
Uji lokal: --tiny (wav2vec2 kecil acak + decoder kecil + audio sintetis)."""
import argparse, os, sys, io, csv, json, time, math, random, collections, re, unicodedata, glob
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latih_decoder import DecoderOnly, muat_decoder, PREFIX
import dekode
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
LANGK = {'azz': 104, 'nhw': 1073, 'nhi': 1069}
LANG_KORPUS = {'slr92': 104, 'tetelancingo': 1069, 'cv26_ncx': 1049, 'cv26_nlv': 1087, 'tts_azz': 104, 'tts_nhw': 1073, 'tts_nhi': 1069, 'slr92_ps': 104, 'omni_nhq': 1071, 'cv27_ncx': 1049, 'cv27_nlv': 1087, 'cv27_nhi': 1069, 'omni_nhn': 1070, 'omni_nhg': 1068, 'syn_azz': 104, 'syn_nhi': 1069, 'syn2_azz': 104, 'syn2_nhi': 1069, 'syn2t_azz': 104, 'syn2t_nhi': 1069, 'syn3_azz': 104, 'syn3_nhi': 1069, 'syn3_spa': 104, 'syn2v_azz': 104, 'syn2v_nhi': 1069, 'syn4_azz': 104, 'syn4_nhw': 1073, 'syn4_nhi': 1069, 'zaca': 1069, 'zaca2': 1069, 'hidalgo': 1073, 'hidalgo2': 1073, 'hidalgo_ps': 1073, 'hidalgo_psk': 1073}   # 30 Sep: sintetis VoxCPM2+LoRA Nahuatl (jobs/vox_nah/k_vox_prod.sh)   # 24 Sep: Omnilingual ASR Corpus (CC BY 4.0), indeks = lookup omnilingual_asr 0.2.0 (+1 spt azz 103→104)   # 14 Sep: SLR92 berlabel-semu (transkripsi model kita sendiri)   # 9 Sep: sintetis MMS-TTS   # 5 Sep: indeks = languges_lookup_table.parquet omni (ncx 1048, nlv 1086) + 1 (sama spt azz 103→104)

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32, dropout=0.0):
        super().__init__(); self.base = base; self.r = r; self.scale = alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features)); self.B = nn.Parameter(torch.zeros(base.out_features, r)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for p in self.base.parameters(): p.requires_grad_(False)
    def forward(self, x):
        return self.base(x) + (self.drop(x).to(self.A.dtype) @ self.A.T @ self.B.T).to(x.dtype) * self.scale

def pasang_lora(encoder, r, alpha, sasaran=('q_proj', 'k_proj', 'v_proj', 'out_proj'), dropout=0.0):
    # 4 Sep: sasaran boleh berpath ('feed_forward.intermediate_dense'); nama polos = di bawah .attention (kompatibel v7-B)
    n = 0
    for layer in encoder.encoder.layers:
        for nm in sasaran:
            induk, attr = (layer.attention, nm) if '.' not in nm else (getattr(layer, nm.split('.')[0]), nm.split('.')[1])
            base = getattr(induk, attr); setattr(induk, attr, LoRALinear(base, r, alpha, dropout)); n += 1
    return n

def lora_state(encoder):
    return {k: v.detach().to('cpu', torch.float32).contiguous() for k, v in encoder.state_dict().items() if k.endswith('.A') or k.endswith('.B')}

PUNKT = re.compile(r'[.,;:!?¿¡"«»()\[\]—–…]'); ELIPSIS = False; KAPITAL = False   # 28 Sep (audit 10 submisi): KAPITAL=True → target TIDAK di-lowercase seluruhnya; kapital nama diri dipertahankan (normalisasi resmi hanya menurunkan awal kalimat)   # 4 Sep: ELIPSIS=True → penanda kata terpotong 'ken...' dipertahankan (skor resmi mempertahankannya; 110 token di dev nhw+nhi)
def amith_ke_lomba(t):
    """30 Sep v31: ejaan J. D. Amith (Zacatlán ASR, konvensi 02_Transcription-conventions) → konvensi dev lomba, SEBELUM teks_target/terapkan.
    [..] (tak terdengar/huruf tak diucapkan) dibuang · *spa** / *spa* → penanda dibuang, isi Spanyol utuh · ':' (vokal panjang) dibuang ·
    b' (implosif, refleks *kw) → kw · elisi k' → k (tanpa memecah kata) · saltillo h → j (dev: nej, kemaj, aj; h hanya di kata Spanyol)
    kecuali 'ch' dan token yang ada di leksikon Spanyol konvensi (hasta, ahora …) · 'n' lepas → 'in'. w→u, kw→ku oleh terapkan."""
    from konvensi import LEX as _LEXSPA
    _NAH_H = {'neh', 'yeh', 'eh', 'ah', 'oh', 'nah', 'uh', 'otiyayah'}   # 30 Sep: token Nahuatl yang kebetulan ada di leksikon wordfreq es (neh 869×, yeh 828×; dev: nej, yej, aj, ej)
    t = unicodedata.normalize('NFC', t or '').lower().replace('\u2019', "'").replace('\u2018', "'")
    if os.environ.get('AMITH_BERSIH', '0') == '1':   # 1 Okt (baca ulang penuh zip Amith, perintah user): tanda transkriber yang lolos ke target
        if re.search(r'\[\s*(\.\.\.|…)\s*\]', t): return ''   # [...] = tak terdengar → label kurang kata padahal audio ada → klip dibuang (lolos() menolak teks kosong); Hidalgo 29 / Zacatlán 15 klip
        t = re.sub(r'\[([^\]\}]*)\}', r'[\1]', t)   # salah ketik kurung tutup: [k}anah
        t = re.sub(r'\+(?=\w[^*]*\*\*)', '*', t)   # salah ketik pembuka Spanyol: +rosario** → *rosario**
        # 1 Okt ±19:40 (uji vs kosakata dev, 4.669 kemunculan berkurung/apostrof Amith): bentuk LENGKAP lebih cocok dev — ada-di-dev 17,6 % (V3) vs 13,3 % (lama: buang isi);
        # sejalan normalize() resmi Amith (create_asr_dataset.py: kurung dibuang tandanya saja + replace_apostrophes) kecuali k'w → kw (k'wi:ka = kwi:ka, bukan kiwi:ka)
        t = re.sub(r'\[([^\]]*)\]', r'\1', t)   # [k]ati → kati · noch[i] → nochi · t[l]e:n → tle:n (lama: 'ati' / 'noch' / 't en')
        t = t.replace("k'w", 'kw')
        for _a, _b in (("sek'", 'sek'), ("n'", 'ni'), ("t'", 'ti'), ("'k", 'k'), ("k'", 'ki')): t = t.replace(_a, _b)   # = replace_apostrophes Amith
        t = re.sub(r'[$#`=|¨´{}]', '', t)   # tanda transkriber lepas: $yaya (Hidalgo 30×), #, `, |, ¨
    t = re.sub(r'\[[^\]]*\]', ' ', t); seg = re.split(r'\*+', t); out = []
    for i, x in enumerate(seg):
        if i % 2: out.append(x); continue
        x = x.replace(':', '').replace("b'", 'kw').replace("'", '')
        out.append(' '.join(w if re.sub(r'[^a-záéíóúñü]', '', w) in _LEXSPA and re.sub(r'[^a-záéíóúñü]', '', w) not in _NAH_H else re.sub(r'(?<!c)h', 'j', w) for w in x.split()))
    t = ' '.join(out).replace(':', '')
    if os.environ.get('BUANG_EJ', '0') == '1':   # 1 Okt (otopsi v31 sesi jv): pengisi ragu 'eh' \u2192 'ej' (Zacatl\u00e1n 259\u00d7, dev 3\u00d7) = 62/79 sisipan tambahan nhw ZF; dibuang
        t = re.sub(r"(?<![\w\u00c0-\u024f'])e[hj](?![\w\u00c0-\u024f'])", ' ', t)
    return re.sub(r'(?<![\w\u00c0-\u024f])n(?![\w\u00c0-\u024f])', 'in', t)   # 'n' lepas (reduksi artikel 'in', 4.138× di Zacatlán) → 'in' (dev: 'in' 95×, 'n' lepas 0×)

def hidalgo_ke_lomba(t):
    """1 Okt v33 (sesi jv): Hidalgo/Huasteca Barat (nhw) = amith_ke_lomba + buang token yang TIDAK ada di dev nhw (profil 1 Okt: 'n' lepas 894×, pengisi 'mm' 1.522×,
    'e' 442×; dev nhw 'in' 0×, 'mm' 2× di seluruh dev) SEBELUM pemetaan (agar 'n' tidak jadi 'in' seperti Zacatlán/nhi)."""
    t = unicodedata.normalize('NFC', t or '').lower().replace(':', '').replace('\u2019', "'")   # ':' dulu: 'e:li' TIDAK boleh kehilangan 'e'
    t = re.sub(r"(?<![\w\u00c0-\u024f'])(n|mm+|e)(?![\w\u00c0-\u024f'])", ' ', t)
    return amith_ke_lomba(t)

def teks_target(t, terapkan):
    t = unicodedata.normalize('NFC', t).replace('…', '...')
    if KAPITAL:   # 28 Sep: normalisasi RESMI dulu pada teks mentah (tanda baca utuh) → huruf awal kalimat diturunkan persis seperti skorer; nama diri tetap; baru tanda baca dibuang
        from score_official import normalize_text as _nt_resmi   # gagal-nyaring bila modul tak ada
        t = _nt_resmi(t)
    else: t = t.lower()
    if ELIPSIS: t = re.sub(r'\.{3,}', '\x00', t)
    t = PUNKT.sub(' ', t)
    if ELIPSIS: t = re.sub(r'(^|\s)\x00+', ' ', re.sub(r'\x00+', '\x00', t)).replace('\x00', '...')   # '...' lepas (tanpa kata di depannya) dibuang spt normalize_text; menempel ke kata sebelumnya
    t = re.sub(r'\s+', ' ', t).strip(); t = re.sub(r'\s+', ' ', terapkan(t)).strip()
    return t

@torch.no_grad()
def dekode_audio(it, sf):
    if it['src'][0] == 'pq': w, sr = sf.read(io.BytesIO(it['src'][1]), dtype='float32')
    else: w, sr = sf.read(it['src'][1], dtype='float32')
    if w.ndim > 1: w = w.mean(1)
    assert sr == 16000, (it['nama'], sr)
    if len(w) < 1600: w = np.pad(w, (0, 1600 - len(w)))
    return w.astype(np.float32)

AUG_EQ = 0; AUG_VTLP = 0; AUG_REVERB = 0.0; AUG_HIT = collections.Counter()   # 10 Sep
def rir(rng, sr=16000):
    """10 Sep: impuls ruangan sintetis — pantulan awal jarang + ekor derau meluruh eksponensial (RT60 acak)."""
    rt60 = rng.uniform(0.12, 0.5); n = int(rt60 * sr); t = np.arange(n) / sr
    h = np.random.RandomState(rng.randint(0, 2 ** 31 - 1)).randn(n) * np.exp(-6.9078 * t / rt60)
    h[0] = 1.0
    for _ in range(rng.randint(2, 5)):                      # pantulan awal
        k = rng.randint(int(0.002 * sr), max(int(0.03 * sr), int(0.002 * sr) + 1)); h[k] += rng.uniform(0.2, 0.7)
    return (h / (np.sqrt(np.sum(h ** 2)) + 1e-8)).astype(np.float64)


def vtlp(w, rng, maks=0.12):
    """10 Sep: perturbasi panjang saluran vokal — lengkung frekuensi linear-sepotong pd spektrum penuh (formant bergeser, tempo TETAP)."""
    a = rng.uniform(1 - maks, 1 + maks); X = np.fft.rfft(w); n = len(X); f = np.arange(n, dtype=np.float64) / max(n - 1, 1)
    fb = 0.75                                               # batas lengkung (fraksi Nyquist)
    src = np.where(f <= fb * min(1.0, 1.0 / a), f * a, 1.0 - (1.0 - f) * (1.0 - fb * min(1.0, 1.0 / a) * a) / max(1e-6, 1.0 - fb * min(1.0, 1.0 / a)))
    idx = np.clip(src * (n - 1), 0, n - 1)
    Y = np.interp(idx, np.arange(n), X.real) + 1j * np.interp(idx, np.arange(n), X.imag)
    return np.fft.irfft(Y, n=len(w))


def augment(w, rng, speed=0.12):
    """5 Sep: perturbasi kecepatan (resample linear → tempo+pitch berubah, ≈penutur lain) + gain acak ±6 dB; klip ke [-1,1].
    AUG_EQ=1 (5 Sep 11:45): + kanal acak = kurva EQ halus (tilt ±6 dB + riak ±3 dB) via FFT + derau putih SNR 15–35 dB (≈mikrofon/HP lain)."""
    f = rng.uniform(1 - speed, 1 + speed); idx = np.arange(0, len(w) - 1, f, dtype=np.float64)
    w2 = np.interp(idx, np.arange(len(w), dtype=np.float64), w) * (10 ** (rng.uniform(-6, 6) / 20))
    if AUG_VTLP and rng.random() < 0.5: w2 = vtlp(w2, rng); AUG_HIT['vtlp'] += 1   # 10 Sep: geser formant (variasi penutur)
    if AUG_REVERB and rng.random() < AUG_REVERB:              # 10 Sep: gema ruangan
        h = rir(rng); w2 = np.convolve(w2, h)[:len(w2)]; AUG_HIT['reverb'] += 1
    if AUG_EQ and rng.random() < 0.7:
        X = np.fft.rfft(w2); fr = np.linspace(0.0, 1.0, len(X)); kurva = 10 ** ((rng.uniform(-6, 6) * (fr - 0.5) + rng.uniform(-3, 3) * np.sin(2 * np.pi * fr * rng.uniform(1, 3))) / 20)
        w2 = np.fft.irfft(X * kurva, n=len(w2))
        rms = float(np.sqrt(np.mean(w2 ** 2)) + 1e-8); w2 = w2 + np.random.RandomState(rng.randint(0, 2 ** 31 - 1)).randn(len(w2)) * rms / (10 ** (rng.uniform(15, 35) / 20))
    return np.clip(w2, -1.0, 1.0).astype(np.float32)

def encoder_forward(enc, wavs, dev, grad):
    """wavs list np.float32 → list [S_i, d_enc] (bf16, dgn graf bila grad). layer_norm per ujaran sebelum padding; attention_mask."""
    lens = [len(w) for w in wavs]; T = max(lens); B = len(wavs)
    x = torch.zeros(B, T, dtype=torch.float32)
    for i, w in enumerate(wavs):
        t = torch.from_numpy(w); x[i, :len(w)] = F.layer_norm(t, t.shape)
    x = x.to(dev, enc.feature_projection.projection.weight.dtype); mask = torch.zeros(B, T, dtype=torch.long, device=dev)   # bf16 di produksi; fp32 di --tiny
    for i, l in enumerate(lens): mask[i, :l] = 1
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx: h = enc(x, attention_mask=mask).last_hidden_state
    fl = enc._get_feat_extract_output_lengths(torch.tensor(lens)).tolist()
    return [h[i, :fl[i]] for i in range(B)]

def main():
    global ELIPSIS, KAPITAL, AUG_EQ, AUG_VTLP, AUG_REVERB   # 10 Sep: BUG terulang — saklar baru wajib masuk 'global', kalau tidak augment() melihat nilai modul (NameError/0). 4 Sep 19:25: BUG fold D — tanpa 'global', ELIPSIS=bool(a.elipsis) hanya lokal → target latih tetap membuang '...' (hyp 0/98)
    ap = argparse.ArgumentParser()
    ap.add_argument('--omni'); ap.add_argument('--init-dec', default=None, help='decoder awal (safetensors bf16 hasil ft); kosong = decoder omni7b'); ap.add_argument('--ds', default=None); ap.add_argument('--dev', default=None); ap.add_argument('--dev-meta', default=None)
    ap.add_argument('--out', required=True); ap.add_argument('--outk', required=True); ap.add_argument('--dev-fold', default='1/3'); ap.add_argument('--fold-by', default='convo', choices=['convo','speaker'], help='speaker = fold per PENUTUR (tes lomba: tanpa tumpang tindih penutur dgn dev)'); ap.add_argument('--oversample', type=int, default=5); ap.add_argument('--replay-n', type=int, default=2000); ap.add_argument('--selaras', type=int, default=0, help='9 Sep: selaraskan ejaan replay slr92 ke konvensi lomba (konvensi_slr)'); ap.add_argument('--replay-acak', type=int, default=0, help='26 Sep: 1 = sampel ACAK seragam dari SELURUH korpus (default lama: 3×N baris lolos saring PERTAMA dlm urutan parquet → SLR92 hanya ±34/738 rekaman)'); ap.add_argument('--replay-corpus', default='', help='5 Sep: kuota replay per korpus, mis. "slr92:2000,cv26_ncx:1500,cv26_nlv:1500" (kosong = slr92:replay_n)'); ap.add_argument('--train-dialek', default='', choices=['', 'azz', 'nhw', 'nhi'], help='tahap spesialis: latih hanya klip dev dialek ini; evaluasi fold tetap utuh untuk routing berpasangan')
    ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--lr-dec', type=float, default=1e-5); ap.add_argument('--lr-lora', type=float, default=1e-4); ap.add_argument('--r', type=int, default=16); ap.add_argument('--alpha', type=int, default=32)
    ap.add_argument('--batch-detik', type=float, default=240.0); ap.add_argument('--batch-maks', type=int, default=16); ap.add_argument('--warmup', type=int, default=20); ap.add_argument('--clip', type=float, default=1.0); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--sasaran', default='q_proj,k_proj,v_proj,out_proj', help='modul LoRA per lapisan; path berlapis mis. feed_forward.intermediate_dense'); ap.add_argument('--resume-ckpt', type=int, default=1, help='28 Sep: checkpoint LANGKAH + resume identik (bobot, optimizer, langkah, RNG, posisi data, lapis encoder unfreeze); 0 = mati'); ap.add_argument('--kapital', type=int, default=0, help='28 Sep: 1 = target pertahankan kapital nama diri (normalisasi resmi), 0 = lowercase semua (lama)'); ap.add_argument('--elipsis', type=int, default=0); ap.add_argument('--min-cps', type=float, default=7.0); ap.add_argument('--max-cps', type=float, default=22.0); ap.add_argument('--tiny', action='store_true'); ap.add_argument('--eval-maks', type=int, default=None)
    ap.add_argument('--aug', type=float, default=0.0, help='5 Sep: peluang augmentasi per klip latih (perturbasi kecepatan/pitch ±aug-speed + gain ±6 dB) utk ketahanan penutur baru'); ap.add_argument('--aug-speed', type=float, default=0.12); ap.add_argument('--aug-vtlp', type=int, default=0, help='10 Sep: perturbasi panjang saluran vokal (formant)'); ap.add_argument('--aug-reverb', type=float, default=0.0, help='10 Sep: peluang gema ruangan sintetis'); ap.add_argument('--aug-eq', type=int, default=0, help='5 Sep: augmentasi kanal (EQ acak + derau) di atas --aug'); ap.add_argument('--specaug', type=float, default=0.0, help='5 Sep: mask_time_prob SpecAugment wav2vec2 saat latih (0 = mati; coba 0.05)'); ap.add_argument('--beam', default='1', help='daftar lebar beam utk eval, mis. "1,4" → hyp_ep1.tsv (greedy) + hyp_ep1_b4.tsv'); ap.add_argument('--beam-alpha', type=float, default=0.6)
    ap.add_argument('--lora-dropout', type=float, default=0.0, help='20 Sep E3: dropout pada cabang LoRA (regularisasi utk kondisi tak terlihat: percakapan/penutur baru); 0 = mati'); ap.add_argument('--unfreeze', type=int, default=0, help='20 Sep D2: jumlah lapis TERATAS encoder yang ikut dilatih penuh (0 = hanya LoRA). Butuh --lr-enc kecil; tidak didukung bersama soup/ens/ckpt-avg'); ap.add_argument('--lr-enc', type=float, default=1e-5, help='20 Sep D2: LR utk bobot encoder yang dibuka (--unfreeze)'); ap.add_argument('--init-lora', default='', help='14 Sep: muat A/B LoRA awal (lora_best.safetensors model fold/final) — adapter lanjutan, mis. model klip-pendek'); ap.add_argument('--dur-maks-latih', type=float, default=0.0, help='14 Sep (tandem long-short): latih HANYA klip berdurasi ≤ T detik (dev + replay); 0 = semua'); ap.add_argument('--soup', type=int, default=0, help='14 Sep: rerata BOBOT benih-benih ENS_SEEDS (LoRA init SAMA, hanya urutan data/augmentasi berbeda) → eval ep1soup; memangkas derau antar-run (1,15 poin)'); ap.add_argument('--eval-lang-all', type=int, default=0, help='14 Sep: dekode tiap klip eval dgn KETIGA token dialek + skor → hyp_<tag>_L<idx>.tsv (utk mengukur mekanisme ragu/LID runtime secara offline)'); ap.add_argument('--vc-dialek', default='', help='14 Sep: batasi klip VC ke dialek ini (mis. nhi) — fold1: nhi −3,2 tapi azz +1,4 saat semua dialek dipakai'); ap.add_argument('--vc-ds', default='', help='14 Sep: dataset konversi suara turunan dev (kolom text, audio_bytes, audio_size, sumber=klip dev asal, dialek); hanya turunan klip LATIH fold yang dipakai'); ap.add_argument('--ckpt-avg-start', type=float, default=0.0, help='14 Sep: rata-rata cekpoin — mulai simpan snapshot setelah fraksi langkah ini (0 = mati)'); ap.add_argument('--ckpt-avg-every', type=int, default=20); ap.add_argument('--ens-seeds', default='', help='5 Sep: seed tambahan (koma) → latih model ke-2.. dari init yang sama, eval tunggal (ep<E>_s<seed>) + ENSEMBLE rerata log-prob (ep<E>_ens)')
    a = ap.parse_args(); SELARAS = int(a.selaras); ELIPSIS = bool(a.elipsis); KAPITAL = bool(a.kapital); a.sasaran = [x for x in a.sasaran.split(',') if x]; os.makedirs(a.out, exist_ok=True); os.makedirs(a.outk, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() and not a.tiny else 'cpu'
    import soundfile as sf
    if a.tiny:
        np.random.seed(a.seed)
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        cfg = dict(encoder=dict(dim=32, layers=2, heads=4, ffn=64), decoder=dict(dim=32, ffn=48, layers=2, heads=4, kv_heads=4), vocab=40, n_special=1, n_langs=8, lid_marker=40, bos=0, eos=2, pad=1)
        enc = Wav2Vec2Model(Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, conv_dim=[8]*7, conv_kernel=[10,3,3,3,3,2,2], conv_stride=[5,2,2,2,2,2,2], feat_extract_norm='layer', do_stable_layer_norm=True, layer_norm_eps=1e-5, apply_spec_augment=False, mask_time_prob=0.0, hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0, layerdrop=0.0, vocab_size=32))
        m = DecoderOnly(cfg); items = []
        for i in range(24): items.append(dict(nama=f'tr{i}', set='train', lang=3 % cfg['n_langs'], teks='a b c d', src=('wav', None), _wav=np.random.randn(16000 * (1 + i % 3)).astype(np.float32)))
        dev_rows = []
        for i in range(6): items.append(dict(nama=f'dv{i}', set='dev', lang=3, bahasa='azz', teks='a b', src=('wav', None), _wav=np.random.randn(16000 * 2).astype(np.float32))); dev_rows.append(dict(audio_filename=f'dv{i}.mp3', language='azz', transcript='a b', convo_id=str(i % 3)))
        class SP:
            def encode(self, t): return [5 + (ord(c) % 30) for c in t]
            def decode(self, toks): return ' '.join(chr(97 + (t % 26)) for t in toks)
        sp = SP(); terapkan = lambda t: t; normalize_text = lambda t: t.lower(); import jiwer
        def audio(it): return it['_wav']
    else:
        import sentencepiece as spm, jiwer, pyarrow.dataset as pds
        from konvensi import terapkan, nah as ke_konvensi; from score_official import normalize_text; from omni_hf import muat; from konvensi_slr import selaraskan
        cfg = json.load(open(os.path.join(a.omni, 'omni_config.json'))); sp = spm.SentencePieceProcessor(model_file=os.path.join(a.omni, 'omniASR_tokenizer_written_v2.model'))
        full = muat(a.omni, 'cpu', torch.bfloat16); enc = full.encoder; del full
        m = muat_decoder(a.omni, cfg)
        if a.init_dec == 'base': log('init decoder = DASAR omni (tanpa fine-tune SLR92)')   # 5 Sep: uji tuas init
        elif a.init_dec:
            from safetensors.torch import load_file
            sd = {k: v.float() for k, v in load_file(a.init_dec).items()}; missing, unexpected = m.load_state_dict(sd, strict=False); missing = [k for k in missing if not k.startswith('decoder.embed_tokens')]; assert not missing and not unexpected, (missing[:5], unexpected[:5]); log('decoder init dari', a.init_dec)
        dev_rows = list(csv.DictReader(open(a.dev_meta, encoding='utf-8'), delimiter='\t')); items = []
        for r in dev_rows:
            k = os.path.splitext(r['audio_filename'])[0]; items.append(dict(nama=k, set='dev', lang=LANGK[r['language']], teks=teks_target(r['transcript'], terapkan), src=('wav', os.path.join(a.dev, k + '.wav')), convo=r['convo_id'], bahasa=r['language']))
        # replay SLR92 dari parquet (saring kepadatan)
        RC = {}
        for part in (a.replay_corpus or f'slr92:{a.replay_n}').split(','):
            c, n = part.split(':'); RC[c.strip()] = int(n)
        assert all(c in LANG_KORPUS for c in RC), f'korpus replay tak dikenal: {RC}'
        dset = pds.dataset(os.path.join(a.ds, 'version=0'), format='parquet', partitioning='hive'); kand = {c: [] for c in RC}
        def lolos(c, teks_j, sz):
            tt = teks_target(ke_konvensi(teks_j.lower()) if c.startswith('cv27_') else hidalgo_ke_lomba(teks_j) if c in ('hidalgo', 'hidalgo2') else amith_ke_lomba(teks_j) if c in ('zaca', 'zaca2') else teks_j, (lambda x: x) if c.endswith('_spa') else terapkan); dur = sz / 16000   # 30 Sep: korpus Spanyol sintetis → ejaan Spanyol (tanpa konverter nah)   # 26 Sep adendum 18: CV27 ejaan klasik → konvensi
            if SELARAS and (c == 'slr92' or c.startswith('omni_') or c.startswith('cv27_')): tt = selaraskan(tt)   # 24 Sep: korpus Omnilingual ikut diselaraskan (pos→pues dsb.)   # 9 Sep: konvensi v2
            if not tt or dur < 2 or dur > 30 or len(tt.split()) < 2 or not (a.min_cps <= len(tt) / dur <= a.max_cps): return None
            return tt
        rep = []
        if a.replay_acak:   # 26 Sep: lintasan 1 tanpa audio → pilih acak seragam per korpus (benih run) → lintasan 2 ambil audio baris terpilih saja
            elig = {c: [] for c in RC}; g = 0
            for bt in dset.to_batches(columns=['text', 'corpus', 'audio_size'], batch_size=512, use_threads=False):
                teks = bt.column('text').to_pylist(); corp = bt.column('corpus').to_pylist(); siz = bt.column('audio_size').to_pylist()
                for j in range(bt.num_rows):
                    c = corp[j]
                    if c in RC:
                        tt = lolos(c, teks[j], siz[j])
                        if tt: elig[c].append((g + j, tt, siz[j]))
                g += bt.num_rows
            rng_rep = random.Random(a.seed * 1000 + 17); pilih = {}
            for c in RC:
                assert elig[c] or RC[c] == 0, f'GAGAL-NYARING: korpus replay {c} tidak punya kandidat di {a.ds}'
                for gi, tt, sz in rng_rep.sample(elig[c], min(RC[c], len(elig[c]))): pilih[gi] = (c, tt, sz)
                log(f'replay {c}: {min(RC[c], len(elig[c]))} klip ACAK dari {len(elig[c])} baris lolos saring (kuota {RC[c]})')
            g = 0
            for bt in dset.to_batches(columns=['audio_bytes', 'text'], batch_size=512, use_threads=False):
                for j in range(bt.num_rows):
                    if g + j in pilih:
                        c, tt, sz = pilih[g + j]; assert lolos(c, bt.column('text')[j].as_py(), sz) == tt, 'GAGAL-NYARING: urutan baris lintasan 2 ≠ lintasan 1'; flac = bt.column('audio_bytes')[j].values.to_numpy(zero_copy_only=False).astype(np.int8).tobytes()
                        rep.append(dict(nama=f'rep{len(rep)}', set='replay', lang=LANG_KORPUS[c], teks=tt, src=('pq', flac), n_samp=sz, korpus=c))
                g += bt.num_rows
            assert len(rep) == len(pilih), (len(rep), len(pilih))
        else:
            for bt in dset.to_batches(columns=['text', 'audio_bytes', 'corpus', 'audio_size'], batch_size=512):
                teks = bt.column('text').to_pylist(); corp = bt.column('corpus').to_pylist(); siz = bt.column('audio_size').to_pylist()
                for j in range(bt.num_rows):
                    c = corp[j]
                    if c not in RC or len(kand[c]) >= RC[c] * 3: continue
                    tt = teks_target(ke_konvensi(teks[j].lower()) if c.startswith('cv27_') else hidalgo_ke_lomba(teks[j]) if c in ('hidalgo', 'hidalgo2') else amith_ke_lomba(teks[j]) if c in ('zaca', 'zaca2') else teks[j], (lambda x: x) if c.endswith('_spa') else terapkan); dur = siz[j] / 16000   # 30 Sep: korpus Spanyol sintetis   # 26 Sep adendum 18
                    if SELARAS and (c == 'slr92' or c.startswith('omni_') or c.startswith('cv27_')): tt = selaraskan(tt)   # 24 Sep: korpus Omnilingual ikut diselaraskan (pos→pues dsb.)   # 9 Sep: konvensi v2
                    if not tt or dur < 2 or dur > 30 or len(tt.split()) < 2 or not (a.min_cps <= len(tt) / dur <= a.max_cps): continue
                    kand[c].append((j, bt, tt, siz[j]))
                if all(len(kand[c]) >= RC[c] * 3 for c in RC): break
            for c in RC:
                random.shuffle(kand[c]); assert kand[c] or RC[c] == 0, f'GAGAL-NYARING: korpus replay {c} tidak punya kandidat di {a.ds}'
                for j, bt, tt, sz in kand[c][:RC[c]]:
                    flac = bt.column('audio_bytes')[j].values.to_numpy(zero_copy_only=False).astype(np.int8).tobytes(); rep.append(dict(nama=f'rep{len(rep)}', set='replay', lang=LANG_KORPUS[c], teks=tt, src=('pq', flac), n_samp=sz, korpus=c))
                log(f'replay {c}: {min(RC[c], len(kand[c]))} klip (dari {len(kand[c])} kandidat, kuota {RC[c]})')
        items += rep; log(f'replay total {len(rep)} klip')
        if a.vc_ds:   # 14 Sep: konversi suara — label ASLI dev, suara lain; set='vc', dipilih per fold berdasarkan klip asal
            vds = pds.dataset(os.path.join(a.vc_ds, 'version=0'), format='parquet', partitioning='hive'); nvc = 0
            for bt in vds.to_batches(columns=['text', 'audio_bytes', 'audio_size', 'sumber', 'dialek'], batch_size=256):
                T = bt.column('text').to_pylist(); S = bt.column('audio_size').to_pylist(); SB = bt.column('sumber').to_pylist(); DL = bt.column('dialek').to_pylist()
                for j in range(bt.num_rows):
                    if a.vc_dialek and DL[j] not in a.vc_dialek.split(','): continue
                    tt = teks_target(T[j], terapkan)
                    if not tt: continue
                    flac = bt.column('audio_bytes')[j].values.to_numpy(zero_copy_only=False).astype(np.int8).tobytes()
                    items.append(dict(nama=f'vc{nvc}', set='vc', lang=LANGK[DL[j]], teks=tt, src=('pq', flac), n_samp=int(S[j]), sumber=SB[j])); nvc += 1
            assert nvc > 0, f'GAGAL-NYARING: --vc-ds {a.vc_ds} tidak memuat satu pun klip'
            log(f'VC dimuat: {nvc} klip turunan dev (dialek: {dict(collections.Counter(it["lang"] for it in items if it["set"] == "vc"))})')
        def audio(it): return dekode_audio(it, sf)
    # ---- fold per convo ----
    K, N = a.dev_fold.split('/'); N = int(N)
    if not a.tiny:
        byk = {}
        for lg in sorted(set(r['language'] for r in dev_rows)):
            kunci = 'convo_id' if a.fold_by == 'convo' else 'speaker'   # 4 Sep: fold per penutur (azz 9/20, nhi 1/2, nhw 40 → fold 1 saja = kasus tanpa data nhw)
            cv = sorted(set(r[kunci] for r in dev_rows if r['language'] == lg), key=lambda c: int(c) if c.isdigit() else c)
            for i, c in enumerate(cv): byk[(lg, c)] = 1 + i % N
        fold_of = {os.path.splitext(r['audio_filename'])[0]: byk[(r['language'], r[kunci])] for r in dev_rows}
    else: fold_of = {f'dv{i}': 1 + i % N for i in range(6)}
    dev_items = [it for it in items if it['set'] == 'dev']
    if K == 'all': dev_train = dev_items; dev_eval = dev_items
    else: K = int(K); dev_train = [it for it in dev_items if fold_of[it['nama']] != K]; dev_eval = [it for it in dev_items if fold_of[it['nama']] == K]
    n_dev_sebelum = len(dev_train)
    if a.train_dialek:
        dev_train = [it for it in dev_train if it.get('bahasa') == a.train_dialek]
        assert dev_train, f'GAGAL-NYARING: train-dialek={a.train_dialek} tidak punya klip latih pada fold {a.dev_fold}'
        log(f'TRAIN-DIALEK {a.train_dialek}: dev latih {n_dev_sebelum} -> {len(dev_train)}; eval tetap {len(dev_eval)}')
    vc_train = [it for it in items if it['set'] == 'vc' and (K == 'all' or fold_of.get(it['sumber']) != K)] if a.vc_ds else []
    if a.vc_ds and not a.tiny:
        bocor = [it for it in items if it['set'] == 'vc' and K != 'all' and fold_of.get(it['sumber']) == K]; assert all(fold_of.get(it['sumber']) is not None for it in items if it['set'] == 'vc'), 'GAGAL-NYARING: klip VC dgn sumber tak dikenal'
        log(f'VC per fold {a.dev_fold}: dipakai {len(vc_train)} (turunan klip latih), dibuang {len(bocor)} (turunan klip EVAL — anti-bocor)')
    train = dev_train * a.oversample + [it for it in items if it['set'] in ('replay', 'train')] + vc_train
    n_el = sum(1 for it in dev_train for w in it['teks'].split() if w.endswith('...')); log(f"target dev: {len(dev_train)} klip (ELIPSIS={ELIPSIS})")
    if ELIPSIS and n_el == 0 and not a.tiny: raise SystemExit('GAGAL-NYARING: --elipsis 1 tapi target latih tidak memuat satu pun token "..." (saklar tidak bekerja) — 4 Sep')
    if (not ELIPSIS) and n_el > 0: raise SystemExit('GAGAL-NYARING: ELIPSIS off tapi target memuat "..."')
    if a.eval_maks: dev_eval = dev_eval[:a.eval_maks]
    AUG_EQ = int(a.aug_eq); AUG_VTLP = int(a.aug_vtlp); AUG_REVERB = float(a.aug_reverb); log('AUG_VTLP', AUG_VTLP, 'AUG_REVERB', AUG_REVERB); log('SELARAS', SELARAS); BEAMS = [int(x) for x in str(a.beam).split(',')]; rng_aug = random.Random(a.seed + 7); log(f'AUG p={a.aug} speed±{a.aug_speed} eq={AUG_EQ} | BEAM eval {BEAMS} beam_alpha {a.beam_alpha}'); log(f'DEV-FOLD {a.dev_fold} by={a.fold_by}: latih dev {len(dev_train)}×{a.oversample} + replay {sum(1 for it in items if it["set"] in ("replay", "train"))} = {len(train)} | eval {len(dev_eval)} klip')
    # ---- model ke GPU ----
    n_lora = pasang_lora(enc, a.r, a.alpha, a.sasaran, a.lora_dropout); enc.to(dev); enc.gradient_checkpointing_enable(); enc.train()
    if a.init_lora:
        from safetensors.torch import load_file as _lf
        _st = _lf(a.init_lora); _mis, _unx = enc.load_state_dict({k: v.to(dev) for k, v in _st.items()}, strict=False); _nab = sum(1 for k in enc.state_dict() if k.endswith('.A') or k.endswith('.B'))
        assert not _unx and len(_st) == _nab, f'GAGAL-NYARING: init-lora {a.init_lora}: {len(_st)} tensor vs {_nab} A/B modul (r/sasaran beda?) unexpected={_unx[:3]}'; log(f'LoRA init dari {a.init_lora}: {len(_st)} tensor')
    if a.specaug > 0:
        enc.config.apply_spec_augment = True; enc.config.mask_time_prob = a.specaug; enc.config.mask_time_length = 10; enc.config.mask_feature_prob = 0.0; enc.config.mask_time_min_masks = 1
        if not hasattr(enc, 'masked_spec_embed'): enc.masked_spec_embed = nn.Parameter(torch.zeros(enc.config.hidden_size, dtype=enc.feature_projection.projection.weight.dtype, device=dev), requires_grad=False)   # dibuat HF hanya bila augment aktif saat init; nol = frame ditutup
        log(f'SpecAugment aktif: mask_time_prob {a.specaug} panjang 10 (hanya saat train())')
    lora_params = [p for n, p in enc.named_parameters() if n.endswith('.A') or n.endswith('.B')]
    for n, p in enc.named_parameters(): p.requires_grad_(n.endswith('.A') or n.endswith('.B'))
    enc_params = []
    if a.unfreeze > 0:
        assert a.unfreeze <= len(enc.encoder.layers), (a.unfreeze, len(enc.encoder.layers))
        assert not a.ens_seeds and a.soup == 0 and a.ckpt_avg_start == 0, 'GAGAL-NYARING: --unfreeze belum didukung bersama soup/ens-seeds/ckpt-avg (bobot encoder tak ikut tersimpan)'
        _ab = {id(p) for p in lora_params}
        last = enc.encoder.layers[-a.unfreeze:]
        for ly in last:
            for p in ly.parameters(): p.requires_grad_(True)
        enc_params = [p for ly in last for p in ly.parameters() if id(p) not in _ab]
        log(f'UNFREEZE {a.unfreeze} lapis teratas: {len(enc_params)} tensor, {sum(p.numel() for p in enc_params)/1e6:.1f}M param (lr {a.lr_enc}); LoRA tetap jalan')
    m = m.to(dev).float(); m.train()
    M0 = {k: v.detach().to('cpu', torch.bfloat16).clone() for k, v in m.state_dict().items()} if a.ens_seeds else None
    L0 = lora_state(enc) if a.ens_seeds else None   # 14 Sep: init LoRA yang sama utk soup (A/B antar-benih sejajar hanya bila init sama)
    log(f'LoRA: {n_lora} modul, {sum(p.numel() for p in lora_params) / 1e6:.1f}M param (r={a.r}, alpha={a.alpha}) | decoder {sum(p.numel() for p in m.parameters()) / 1e6:.0f}M')
    dec_decay, dec_nodecay = [], []
    for n_, p in m.named_parameters(): (dec_nodecay if (p.ndim < 2 or 'embed' in n_ or 'norm' in n_) else dec_decay).append(p)
    opt = torch.optim.AdamW([{'params': dec_decay, 'weight_decay': 0.01, 'lr': a.lr_dec}, {'params': dec_nodecay, 'weight_decay': 0.0, 'lr': a.lr_dec}, {'params': lora_params, 'weight_decay': 0.0, 'lr': a.lr_lora}] + ([{'params': enc_params, 'weight_decay': 0.0, 'lr': a.lr_enc}] if enc_params else []), betas=(0.9, 0.98), eps=1e-8, fused=(dev == 'cuda'))
    toks = {it['nama']: sp.encode(it['teks']) for it in {it['nama']: it for it in train}.values()}
    # batch: urut durasi, ≤ batch-detik total padded
    def durasi(it): return len(it['_wav']) / 16000 if '_wav' in it else (it.get('n_samp', 0) / 16000 if it['src'][0] == 'pq' else sf.info(it['src'][1]).frames / 16000)
    for it in train: it['dur'] = it.get('dur') or durasi(it)
    if a.dur_maks_latih > 0:   # 14 Sep tandem long-short: adapter klip pendek
        n0 = len(train); train = [it for it in train if it['dur'] <= a.dur_maks_latih]; nd = sum(1 for it in train if it['set'] == 'dev'); log(f'DUR-MAKS-LATIH {a.dur_maks_latih}s: {n0} → {len(train)} klip latih (dev {nd}, replay/lain {len(train) - nd})')
        assert nd >= 20, f'GAGAL-NYARING: klip dev latih ≤{a.dur_maks_latih}s hanya {nd}'
    def buat_batch(seed, daftar=None):
        srt = sorted(daftar if daftar is not None else train, key=lambda it: it['dur']); batches = []; cur = []; mx = 0.0
        for it in srt:
            if cur and (max(mx, it['dur']) * (len(cur) + 1) > a.batch_detik or len(cur) >= a.batch_maks): batches.append(cur); cur = []; mx = 0.0
            cur.append(it); mx = max(mx, it['dur'])
        if cur: batches.append(cur)
        random.Random(seed).shuffle(batches); return batches
    total_steps = len(buat_batch(0)) * a.epochs
    def lr_scale(s): return s / max(1, a.warmup) if s < a.warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total_steps - a.warmup))))
    base_lr = [g['lr'] for g in opt.param_groups]
    SKOR_HYP = {}; HYP_AKHIR = {}
    def eval_fold(tag, bm=1):
        enc.eval(); m.eval(); hyp = {}; t0 = time.time()
        partial = os.path.join(a.out if CKPT_ON else a.outk, f'eval_{tag}.json')   # 28 Sep: di volume (a.out) agar selamat dari eviksi
        if (a.train_dialek or CKPT_ON) and os.path.exists(partial):
            hyp = json.load(open(partial))
            assert set(hyp) <= {it['nama'] for it in dev_eval}, 'eval resume coverage'
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            for i, it in enumerate(dev_eval):
                if it['nama'] in hyp: continue
                h = encoder_forward(enc, [audio(it)], dev, grad=False)[0]; pre = m.prefix(h, it['lang'] % cfg['n_langs'])[None]
                mx = min(1024, int(60 + 24 * (len(audio(it)) / 16000))); t, sk = dekode.beam(m, pre, mx, beam=bm, alpha=a.beam_alpha) if bm > 1 else dekode.greedy(m, pre, mx); hyp[it['nama']] = terapkan(sp.decode(t)) if t else ''; pass
                if a.train_dialek or CKPT_ON:
                    with open(partial + '.tmp', 'w') as f: json.dump(hyp, f)
                    os.replace(partial + '.tmp', partial)
                if (i + 1) % 50 == 0: log(f'  eval {tag} {i + 1}/{len(dev_eval)}')
        g = collections.defaultdict(lambda: ([], []))
        for r in dev_rows:
            k = os.path.splitext(r['audio_filename'])[0]
            if k in hyp:
                for grp in ('SEMUA', r['language']): g[grp][0].append(normalize_text(r['transcript'])); g[grp][1].append(normalize_text(hyp[k]))
        wer = {grp: round(100 * jiwer.wer(x, y), 2) for grp, (x, y) in g.items()}
        with open(os.path.join(a.outk, f'hyp_{tag}.tsv'), 'w', encoding='utf-8') as o:
            for k, v in hyp.items(): o.write(f'{k}.mp3\t{v}\n')
        log(f'EVAL {tag}: WER {wer} | beam {bm} | {time.time() - t0:.0f} s'); enc.train(); m.train(); HYP_AKHIR.clear(); HYP_AKHIR.update(hyp); return wer
    def eval_lang_all(tag):   # 14 Sep: fitur encoder sekali per klip, lalu greedy dgn tiap token dialek; simpan skor (jumlah log-prob) + n token
        enc.eval(); m.eval(); t0 = time.time(); out = {L: {} for L in LANGK}
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            for i, it in enumerate(dev_eval):
                wav = audio(it); h = encoder_forward(enc, [wav], dev, grad=False)[0]; mx = min(1024, int(60 + 24 * (len(wav) / 16000)))
                for L, li in LANGK.items():
                    t, sk = dekode.greedy(m, m.prefix(h, li % cfg['n_langs'])[None], mx); out[L][it['nama']] = (float(sk), len(t), terapkan(sp.decode(t)) if t else '')
                if (i + 1) % 50 == 0: log(f'  eval-lang-all {tag} {i + 1}/{len(dev_eval)}')
        for L, d in out.items():
            with open(os.path.join(a.outk, f'hyp_{tag}_L{L}.tsv'), 'w', encoding='utf-8') as o:
                for k, (sk, nt, v) in d.items(): o.write(f'{k}.mp3\t{sk:.4f}\t{nt}\t{v}\n')
        log(f'EVAL-LANG-ALL {tag}: {len(dev_eval)} klip × {len(LANGK)} token | {time.time() - t0:.0f} s'); enc.train(); m.train()
    def eval_semua(tag):   # 5 Sep: greedy + beam tambahan (hyp_<tag>_b<k>.tsv) dari model yang sama
        w = eval_fold(tag, BEAMS[0]) if BEAMS[0] == 1 else eval_fold(tag, BEAMS[0])
        for bk in BEAMS[1:]: eval_fold(f'{tag}_b{bk}', bk)
        if a.eval_lang_all and tag != 'ep0': eval_lang_all(tag)
        return w
    # 28 Sep (perintah user "pakai checkpoin"): checkpoint LANGKAH utk semua latihan 1 epoch tanpa ens/ckpt-avg. Sidik konfigurasi mencegah memuat checkpoint run lain.
    import hashlib
    CKPT_ON = bool(a.train_dialek or a.resume_ckpt) and a.epochs == 1 and not a.ens_seeds and not a.ckpt_avg_start
    SIDIK = hashlib.sha1(json.dumps({k: v for k, v in sorted(vars(a).items()) if k not in ('out', 'outk', 'resume_ckpt')}, sort_keys=True, default=str).encode()).hexdigest()[:16]
    CKPT_DETIK = float(os.environ.get('CKPT_DETIK', '420'))
    _ck = os.path.join(a.out, 'd1_resume.pt')
    if CKPT_ON and os.path.exists(_ck):
        _hd = torch.load(_ck, map_location='cpu', weights_only=False)
        if _hd.get('sidik') != SIDIK or _hd.get('fold') != a.dev_fold:
            log(f'CHECKPOINT lama TIDAK cocok (sidik {_hd.get("sidik")} ≠ {SIDIK} atau fold beda) → dihapus, mulai dari awal')
            os.remove(_ck)
            for f_ in glob.glob(os.path.join(a.out, 'eval_*.json')): os.remove(f_)
        del _hd
    elif CKPT_ON:   # run BARU (tanpa checkpoint): eval parsial lama tidak boleh dipakai ulang
        for f_ in glob.glob(os.path.join(a.out, 'eval_*.json')): os.remove(f_)
    _tstep = int(os.environ.get('D1_TEST_CHECKPOINT', '0') or 0)   # uji kering: checkpoint + keluar rc=75 pada langkah ke-N
    log(f'CHECKPOINT: {"AKTIF" if CKPT_ON else "mati"} (sidik {SIDIK}, tiap {CKPT_DETIK:.0f} dtk + akhir latih)')
    json.dump({'r': a.r, 'alpha': a.alpha, 'sasaran': a.sasaran, 'elipsis': int(ELIPSIS)}, open(os.path.join(a.out, 'lora.json'), 'w'))
    metrics = {'ep0': eval_semua('ep0'), 'epochs': {}}; json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
    step = 0; t0 = time.time(); best = 1e9
    AVG = {}; AVGN = [0]   # 14 Sep: rata-rata berjalan snapshot (LoRA + decoder) di CPU fp32
    def latih(seed_run, suffix=''):
        nonlocal step, t0, best
        step = 0; t0 = time.time(); best = 1e9
        resume = None; ckpt = os.path.join(a.out, 'd1_resume.pt')
        if CKPT_ON:
            if os.path.exists(ckpt):
                resume = torch.load(ckpt, map_location='cpu', weights_only=False)
                assert resume['fold'] == a.dev_fold and resume.get('target') == a.train_dialek and resume.get('sidik') == SIDIK, 'GAGAL-NYARING: checkpoint tak cocok run ini'
                enc.load_state_dict(resume['lora'], strict=False); m.load_state_dict(resume['decoder'])
                if resume.get('encfull'): _mx, _ux = enc.load_state_dict({k: v.to(dev) for k, v in resume['encfull'].items()}, strict=False); assert not _ux, _ux[:3]
                opt.load_state_dict(resume['optimizer']); step = resume['step']
                torch.set_rng_state(resume['torch_rng'])
                if dev == 'cuda': torch.cuda.set_rng_state_all(resume['cuda_rng'])
                random.setstate(resume['random_rng']); np.random.set_state(resume['numpy_rng']); rng_aug.setstate(resume['aug_rng'])
                log(f'RESUME step={step}')
        last_ckpt = time.monotonic()
        for ep in range(a.epochs):
            batches = buat_batch(seed_run + ep); losses = resume['losses'] if resume else []
            for bi, b in enumerate(batches):
                if resume and bi < resume['next_batch']: continue
                wavs = [augment(audio(it), rng_aug, a.aug_speed) if a.aug > 0 and rng_aug.random() < a.aug else audio(it) for it in b]
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                    hs = encoder_forward(enc, wavs, dev, grad=True)
                    loss, ntk = m.loss_batch([(h, it['lang'] % cfg['n_langs'], toks[it['nama']]) for h, it in zip(hs, b)])
                loss.backward(); losses.append(loss.item())
                for g, blr in zip(opt.param_groups, base_lr): g['lr'] = blr * lr_scale(step)
                gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], a.clip); opt.step(); opt.zero_grad(set_to_none=True); step += 1
                if a.ckpt_avg_start > 0 and step >= a.ckpt_avg_start * total_steps and step % a.ckpt_avg_every == 0:
                    cur = {**{'lora/' + k: v for k, v in lora_state(enc).items()}, **{'dec/' + k: v.detach().to('cpu', torch.float32) for k, v in m.state_dict().items()}}; AVGN[0] += 1
                    for k, v in cur.items(): AVG[k] = v if k not in AVG else AVG[k].add_(v.sub_(AVG[k]).div_(AVGN[0]))
                    if AVGN[0] == 1 or AVGN[0] % 5 == 0: log(f'CKPT-AVG snapshot {AVGN[0]} pada step {step}')
                if step % 10 == 0 or step == 1:
                    el = time.time() - t0; log(f'DENYUT ep {ep + 1}/{a.epochs} batch {bi + 1}/{len(batches)} step {step}/{total_steps} loss {sum(losses[-10:]) / len(losses[-10:]):.4f} gn {gn:.2f} elapsed {el / 60:.1f} mnt ETA {(total_steps - step) * el / max(1, step) / 60:.0f} mnt')
                if not math.isfinite(loss.item()): log('LOSS NaN/inf → berhenti'); sys.exit(4)
                if CKPT_ON and (time.monotonic() - last_ckpt >= CKPT_DETIK or bi + 1 == len(batches) or (_tstep and step == _tstep)):
                    _ts = time.monotonic()
                    state = dict(fold=a.dev_fold, target=a.train_dialek, sidik=SIDIK, step=step, next_batch=bi + 1, losses=losses,
                                 encfull={n: p.detach().cpu() for n, p in enc.named_parameters() if p.requires_grad and not (n.endswith('.A') or n.endswith('.B'))},
                                 lora=lora_state(enc), decoder={k: v.detach().cpu() for k,v in m.state_dict().items()},
                                 optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state_all() if dev == 'cuda' else [],
                                 random_rng=random.getstate(), numpy_rng=np.random.get_state(), aug_rng=rng_aug.getstate())
                    torch.save(state, ckpt + '.tmp'); os.replace(ckpt + '.tmp', ckpt); del state
                    last_ckpt = time.monotonic(); log(f'CHECKPOINT step={step} ({time.monotonic() - _ts:.0f} dtk tulis)')
                    if _tstep and step == _tstep: raise SystemExit(75)
            w = eval_semua(f'ep{ep + 1}{suffix}'); metrics['epochs'][f'{ep + 1}{suffix}'] = {'wer': w, 'loss': sum(losses) / max(1, len(losses))}
            from safetensors.torch import save_file
            save_file(lora_state(enc), os.path.join(a.out, 'lora_last.safetensors')); save_file({k: v.detach().to('cpu', torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(a.out, 'decoder_last.safetensors'))
            if w['SEMUA'] < best: best = w['SEMUA']; metrics['best'] = [ep + 1, best, w]; save_file(lora_state(enc), os.path.join(a.out, 'lora_best.safetensors')); save_file({k: v.detach().to('cpu', torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(a.out, 'decoder_best.safetensors'))
            json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1); log(f'EPOCH {ep + 1} selesai: loss {metrics["epochs"][f"{ep + 1}{suffix}"]["loss"]:.4f} WER {w}')
            log('AUG-DIPAKAI', dict(AUG_HIT))
            assert not AUG_VTLP or AUG_HIT['vtlp'] > 0, 'GAGAL-NYARING: AUG_VTLP menyala tapi vtlp tak pernah dipakai'
            assert not AUG_REVERB or AUG_HIT['reverb'] > 0, 'GAGAL-NYARING: AUG_REVERB menyala tapi gema tak pernah dipakai'
            if a.ckpt_avg_start > 0:
                assert AVGN[0] >= 2, f'GAGAL-NYARING: ckpt-avg menyala tapi snapshot hanya {AVGN[0]} (start {a.ckpt_avg_start}, every {a.ckpt_avg_every}, total {total_steps})'
                try:
                    enc.load_state_dict({k[5:]: v.to(dev) for k, v in AVG.items() if k.startswith('lora/')}, strict=False); m.load_state_dict({k[4:]: v.to(dev) for k, v in AVG.items() if k.startswith('dec/')})
                    w2 = eval_semua(f'ep{ep + 1}avg{suffix}'); metrics['epochs'][f'{ep + 1}avg{suffix}'] = {'wer': w2, 'snapshot': AVGN[0]}
                    save_file(lora_state(enc), os.path.join(a.out, 'lora_avg.safetensors')); save_file({k: v.detach().to('cpu', torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(a.out, 'decoder_avg.safetensors'))
                    json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1); log(f'CKPT-AVG {AVGN[0]} snapshot: WER terakhir {w} → rata-rata {w2}')
                except Exception as e: log('CKPT-AVG GAGAL (hasil ep terakhir tetap sah):', repr(e)[:300])
    latih(a.seed)
    if a.ens_seeds and not a.tiny or (a.tiny and a.ens_seeds):
        from safetensors.torch import save_file
        E = a.epochs; seeds = [int(x) for x in a.ens_seeds.split(',')]; simpan = [(lora_state(enc), {k: v.detach().to('cpu', torch.bfloat16).clone() for k, v in m.state_dict().items()})]
        for sd2 in seeds:
            torch.manual_seed(sd2)
            if a.soup: enc.load_state_dict({k: v.to(dev) for k, v in L0.items()}, strict=False)   # soup: LoRA mulai dari init IDENTIK
            else:
                for mod in enc.modules():
                    if isinstance(mod, LoRALinear): nn.init.kaiming_uniform_(mod.A, a=math.sqrt(5)); nn.init.zeros_(mod.B)
            m.load_state_dict({k: v.to(dev).float() for k, v in M0.items()}, strict=False); m.train(); enc.train()
            opt.__init__([{'params': dec_decay, 'weight_decay': 0.01, 'lr': a.lr_dec}, {'params': dec_nodecay, 'weight_decay': 0.0, 'lr': a.lr_dec}, {'params': lora_params, 'weight_decay': 0.0, 'lr': a.lr_lora}], betas=(0.9, 0.98), eps=1e-8, fused=(dev == 'cuda'))
            log(f'ENSEMBLE: latih model seed {sd2} dari init yang sama'); latih(sd2, f'_s{sd2}')
            simpan.append((lora_state(enc), {k: v.detach().to('cpu', torch.bfloat16).clone() for k, v in m.state_dict().items()}))
        if a.soup:
            ls_avg = {k: torch.stack([sv[0][k].float() for sv in simpan]).mean(0) for k in simpan[0][0]}
            ds_avg = {k: torch.stack([sv[1][k].float() for sv in simpan]).mean(0) for k in simpan[0][1]}
            enc.load_state_dict({k: v.to(dev) for k, v in ls_avg.items()}, strict=False); m.load_state_dict({k: v.to(dev) for k, v in ds_avg.items()}, strict=False)
            w_soup = eval_semua(f'ep{E}soup'); metrics['epochs'][f'{E}soup'] = {'wer': w_soup, 'benih': len(simpan)}
            save_file(lora_state(enc), os.path.join(a.out, 'lora_soup.safetensors')); save_file({k: v.detach().to('cpu', torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(a.out, 'decoder_soup.safetensors'))
            json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1); log(f'SOUP {len(simpan)} benih: WER {w_soup}')
            assert len(simpan) >= 2, 'GAGAL-NYARING: soup butuh ≥2 benih'
        decs = [] if a.soup else None
        # eval ensemble: fitur per model (tukar bobot LoRA), decoder per model (salinan), rerata log-prob per langkah
        decs = []
        for i, (ls, ds_) in ([] if a.soup else enumerate(simpan)):
            mi = DecoderOnly(cfg); mi.load_state_dict({k: v.float() for k, v in ds_.items()}, strict=False); decs.append(mi.to(dev).eval())
        enc.eval(); hyp = dict(HYP_AKHIR) if a.soup else {}; t0e = time.time()   # soup: blok WER di bawah memakai hyp soup (bukan kosong)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            for i, it in ([] if a.soup else enumerate(dev_eval)):
                pres = []
                for (ls, _), mi in zip(simpan, decs):
                    enc.load_state_dict({k: v.to(dev) for k, v in ls.items()}, strict=False); h = encoder_forward(enc, [audio(it)], dev, grad=False)[0]; pres.append(mi.prefix(h, it['lang'] % cfg['n_langs'])[None])
                t, _ = dekode.greedy_ens(decs, pres, min(1024, int(60 + 24 * (len(audio(it)) / 16000)))); hyp[it['nama']] = terapkan(sp.decode(t)) if t else ''
                if (i + 1) % 50 == 0: log(f'  eval ens {i + 1}/{len(dev_eval)}')
        g = collections.defaultdict(lambda: ([], []))
        for r in dev_rows:
            k = os.path.splitext(r['audio_filename'])[0]
            if k in hyp:
                for grp in ('SEMUA', r['language']): g[grp][0].append(normalize_text(r['transcript'])); g[grp][1].append(normalize_text(hyp[k]))
        wer = {grp: round(100 * jiwer.wer(x, y), 2) for grp, (x, y) in g.items()}
        with open(os.path.join(a.outk, f'hyp_ep{E}_ens.tsv'), 'w', encoding='utf-8') as o:
            for k, v in hyp.items(): o.write(f'{k}.mp3\t{v}\n')
        metrics['epochs'][f'{E}_ens'] = {'wer': wer}; json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1); log(f'EVAL ep{E}_ens: WER {wer} | ensemble {len(decs)} model | {time.time() - t0e:.0f} s')
        for i, (ls, ds_) in enumerate(simpan): save_file(ls, os.path.join(a.out, f'lora_ens{i}.safetensors')); save_file({k: v.contiguous() for k, v in ds_.items()}, os.path.join(a.out, f'decoder_ens{i}.safetensors'))
    # (5 Sep 11:15: blok adaptasi saat tes DIHAPUS — dilarang aturan lomba: tes diproses independen, tanpa pseudo-label)
    log(f'ENC-SELESAI n={len(dev_eval)} wer_best={best:.2f} ep0={metrics["ep0"]} rincian={metrics.get("best")}')

if __name__ == '__main__': main()
