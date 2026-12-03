"""PARAKEET-TDT RUNTIME TANPA NeMo (28 Sep) — anggota keluarga ke-4 paket es-en.
Runtime juri: transformers<5 (4.57.x) TANPA NeMo ⇒ encoder FastConformer = transformers ParakeetEncoder (bawaan 4.57, arsitektur sama), fitur =
ParakeetFeatureExtractor (meniru preprocessor NeMo), dekoder TDT (Embedding + LSTM prediction net + joint Linear/ReLU/Linear) = torch murni,
loop greedy = SALINAN logika NeMo v2.4.0 GreedyTDTInfer._greedy_decode (rnnt_greedy_decoding.py:2594-2715; bawaan max_symbols dari meta).
Bobot dari ekspor_parakeet.py (dir: meta.json · enc.safetensors · dec.safetensors). Kesetaraan teks dgn NeMo diuji (uji_setara.py) sebelum dikemas.
Pakai: m = ParakeetRT(dir); m.transkripsi(y_float32_16k) → teks"""
import json, os
import numpy as np, torch
from safetensors.torch import load_file
from transformers.models.parakeet.configuration_parakeet import ParakeetEncoderConfig
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder
from transformers.models.parakeet.feature_extraction_parakeet import ParakeetFeatureExtractor


class ParakeetRT:
    def __init__(self, d, device='cuda', dtype=torch.float32):
        self.m = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8')); m = self.m
        self.dev, self.dtype = device, dtype
        self.enc = ParakeetEncoder(ParakeetEncoderConfig(**m['enc_cfg'])).eval()
        sd = load_file(os.path.join(d, 'enc.safetensors')); miss, unexp = self.enc.load_state_dict(sd, strict=False)
        miss = [k for k in miss if not k.endswith('num_batches_tracked')]
        assert not miss and not unexp, f'bobot encoder tak cocok: hilang {miss[:5]} · lebih {unexp[:5]}'
        self.enc.to(device, dtype)
        p = m['pre']; self.fe = ParakeetFeatureExtractor(feature_size=p['n_mels'], sampling_rate=16000, hop_length=p['hop'], n_fft=p['n_fft'],
                                                         win_length=p['win'], preemphasis=p['preemph'])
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
    def transkripsi(self, y):
        y = np.asarray(y, dtype=np.float32)
        f = self.fe(y, sampling_rate=16000, return_tensors='pt')
        x = f['input_features'].to(self.dev, self.dtype)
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
