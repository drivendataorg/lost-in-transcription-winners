"""PARAKEET-TDT RUNTIME TANPA NeMo (28 Sep) — anggota keluarga ke-4 paket es-en.
Runtime juri: transformers<5 (4.57.x) TANPA NeMo ⇒ encoder FastConformer = transformers ParakeetEncoder (bawaan 4.57, arsitektur sama), fitur =
fitur = SALINAN FilterbankFeatures.forward NeMo v2.4.0 (preemph → STFT center/reflect (bawaan torch, = NeMo stft) → |X|² → mel fb dari buffer model → log(+2^-24) →
normalisasi per_feature atas seq_len = L//hop+1 → masking) — BUKAN ParakeetFeatureExtractor (1125ek: panjangnya L//hop, beda 1 frame ⇒ selisih 0,6 % WER), dekoder TDT (Embedding + LSTM prediction net + joint Linear/ReLU/Linear) = torch murni,
loop greedy = SALINAN logika NeMo v2.4.0 GreedyTDTInfer._greedy_decode (rnnt_greedy_decoding.py:2594-2715; bawaan max_symbols dari meta).
Bobot dari ekspor_parakeet.py (dir: meta.json · enc.safetensors · dec.safetensors). Kesetaraan teks dgn NeMo diuji (uji_setara.py) sebelum dikemas.
Pakai: m = ParakeetRT(dir); m.transkripsi(y_float32_16k) → teks"""
import json, os
import numpy as np, torch
from safetensors.torch import load_file
from transformers.models.parakeet.configuration_parakeet import ParakeetEncoderConfig
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder


class ParakeetRT:
    def __init__(self, d, device='cuda', dtype=torch.float32):
        self.m = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8')); m = self.m
        self.dev, self.dtype = device, dtype
        self.enc = ParakeetEncoder(ParakeetEncoderConfig(**m['enc_cfg'])).eval()
        sd = load_file(os.path.join(d, 'enc.safetensors')); miss, unexp = self.enc.load_state_dict(sd, strict=False)
        miss = [k for k in miss if not k.endswith('num_batches_tracked')]
        assert not miss and not unexp, f'bobot encoder tak cocok: hilang {miss[:5]} · lebih {unexp[:5]}'
        self.enc.to(device, dtype)
        self.pre = m['pre']; pb = load_file(os.path.join(d, 'pre.safetensors'))
        self.fb = pb['fb'].reshape(-1, pb['fb'].shape[-1]).to(device, torch.float32); self.win = pb['window'].to(device, torch.float32)
        V, H, J, L = m['vocab_size'], m['pred_hidden'], m['joint_hidden'], m['pred_layers']; self.blank = V; self.dur = m['durations']
        self.emb = torch.nn.Embedding(V + 1, H, padding_idx=V); self.lstm = torch.nn.LSTM(H, H, num_layers=L)
        self.j_enc = torch.nn.Linear(m['enc_hidden'], J); self.j_pred = torch.nn.Linear(H, J); self.j_out = torch.nn.Linear(J, V + 1 + len(self.dur))
        dd = load_file(os.path.join(d, 'dec.safetensors'))
        for nm, mod in (('emb', self.emb), ('lstm', self.lstm), ('j_enc', self.j_enc), ('j_pred', self.j_pred), ('j_out', self.j_out)):
            sub = {k[len(nm) + 1:]: v for k, v in dd.items() if k.startswith(nm + '.')}; mod.load_state_dict(sub, strict=True); mod.to(device, dtype).eval()
        self.pieces = m['pieces']; assert len(self.pieces) == V
        self.maxsym = m.get('max_symbols') or 10

    def teks(self, ids):
        return ''.join(self.pieces[i] for i in ids).replace('▁', ' ').strip()

    @torch.no_grad()
    def fitur(self, y):   # salinan FilterbankFeatures.forward (eval: tanpa dither), 1 klip ⇒ [1, T, n_mels]
        p = self.pre; x = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).to(self.dev)[None]; L = x.shape[1]
        if p['preemph']: x = torch.cat((x[:, :1], x[:, 1:] - p['preemph'] * x[:, :-1]), dim=1)
        z = torch.stft(x, n_fft=p['n_fft'], hop_length=p['hop'], win_length=p['win'], window=self.win, center=True, pad_mode='reflect', return_complex=True)   # = NeMo stft (pad_mode bawaan torch)
        z = torch.view_as_real(z); z = torch.sqrt(z.pow(2).sum(-1)).pow(2)
        z = torch.log(torch.matmul(self.fb, z) + 2 ** -24)                      # [1, n_mels, T]
        n = L // p['hop'] + 1; v = z[..., :n]
        mu = v.mean(-1, keepdim=True); sd = torch.sqrt(((v - mu) ** 2).sum(-1, keepdim=True) / (n - 1)) + 1e-5
        z = (z - mu) / sd; z[..., n:] = 0.0
        return z.transpose(1, 2)

    @torch.no_grad()
    def transkripsi(self, y):
        y = np.asarray(y, dtype=np.float32)
        x = self.fitur(y).to(self.dtype)
        h = self.enc(input_features=x).last_hidden_state[0]        # [T', D]
        fe = self.j_enc(h)                                           # [T', J] (proyeksi encoder sekali, spt joint.project_encoder)
        T = fe.shape[0]; hyp = []; state = None; last = None; t = 0; ND = len(self.dur)
        while t < T:
            sym = 0; need = True; skip = 1
            while need and sym < self.maxsym:
                if last is None and state is None:
                    g = torch.zeros(1, 1, self.lstm.hidden_size, device=self.dev, dtype=self.dtype)   # SOS = vektor nol (predict(None))
                else:
                    g = self.emb(torch.tensor([[last]], device=self.dev))                            # [1,1,H]
                go, st2 = self.lstm(g.transpose(0, 1), state)                                         # [1,1,H]
                z = self.j_out(torch.relu(fe[t] + self.j_pred(go[0, 0])))                               # [V+1+ND]
                k = int(z[:-ND].float().argmax()); skip = self.dur[int(z[-ND:].float().argmax())]
                if k != self.blank:
                    hyp.append(k); state = st2; last = k
                sym += 1; t += skip; need = skip == 0
            if skip == 0: skip = 1
            if sym == self.maxsym: t += 1
        return self.teks(hyp)


# 28 Sep (v13): pemotong paket = SALINAN split_audio_into_chunks (qwen_asr 0.0.6, via jobs/parakeetft_es/bangun_unit_fn.py) — yg dipakai dekode_rt.py saat diukur
def potong(wav, sr, max_chunk_sec, search_expand_sec=5.0, min_window_ms=100.0):
    """salinan qwen_asr/inference/utils.py (qwen-asr 0.0.6) — potong di titik energi terendah, tanpa tumpang/celah; potongan <0,5 dtk dipad."""
    wav = np.asarray(wav, dtype=np.float32); total_len = int(wav.shape[0])
    if total_len / float(sr) <= max_chunk_sec: return [wav]
    max_len = int(max_chunk_sec * sr); expand = int(search_expand_sec * sr); win = max(4, int((min_window_ms / 1000.0) * sr))
    chunks = []; start = 0
    while (total_len - start) > max_len:
        cut = start + max_len; left = max(start, cut - expand); right = min(total_len, cut + expand)
        if right - left <= win:
            boundary = cut
        else:
            seg_abs = np.abs(wav[left:right]); ws = np.convolve(seg_abs, np.ones(win, dtype=np.float32), mode='valid')
            mp = int(np.argmin(ws)); boundary = left + mp + int(np.argmin(seg_abs[mp:mp + win]))
        boundary = int(min(max(boundary, start + 1), total_len)); chunks.append(wav[start:boundary]); start = boundary
    chunks.append(wav[start:total_len])
    mn = int(0.5 * sr)
    return [np.pad(c, (0, mn - len(c))).astype(np.float32) if len(c) < mn else c for c in chunks]
