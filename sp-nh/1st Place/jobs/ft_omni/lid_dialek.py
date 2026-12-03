"""Pengenal DIALEK (azz/nhw/nhi) dari fitur encoder omni ter-cache: x = [mean, std] frame (4096-d) → regresi logistik multinomial (torch CPU).
Data: dev 337 (label language, speaker, convo_id) + slr92 (azz, subsampel) + tetelancingo (nhi). nhw hanya dari dev (1 penutur) — tidak ada data lain.
Validasi: (a) CV dev per convo_id 3 fold (+eksternal di latih) — kondisi tes yang diharapkan (penutur sama, percakapan lain);
          (b) CV dev per speaker 2 fold; (c) latih eksternal saja → uji dev (tanpa dev sama sekali).
Akhir: latih semua → <out>/lid.safetensors (W [3,4096] fp32, b [3], mu, sd) + lid.json (kelas, akurasi). DENYUT saat membaca shard. Skip-done: hasil ada → lewati."""
import argparse, os, sys, csv, json, time, collections, random
import torch, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
KELAS = ['azz', 'nhw', 'nhi']; LANG2K = {104: 'azz', 1073: 'nhw', 1069: 'nhi'}
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)

def fitur_klip(t):
    x = t.float(); return torch.cat([x.mean(0), x.std(0, unbiased=False)])

def muat_x(d, pilih):
    """pilih: dict nama → shard; baca per shard (safe_open), kembalikan dict nama → vektor 4096"""
    by = collections.defaultdict(list)
    for n, sid in pilih.items(): by[sid].append(n)
    X = {}; t0 = time.time(); n_done = 0
    for i, (sid, names) in enumerate(sorted(by.items())):
        with safe_open(os.path.join(d, sid + '.safetensors'), framework='pt') as h:
            for n in names: X[n] = fitur_klip(h.get_tensor(n)); n_done += 1
        if (i + 1) % 10 == 0 or i == len(by) - 1: log(f'DENYUT baca shard {i + 1}/{len(by)} klip {n_done}/{len(pilih)} {time.time() - t0:.0f} s')
    return X

def latih(Xtr, ytr, epochs=300, lr=0.5, wd=1e-3):
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-5; Z = (Xtr - mu) / sd
    W = torch.zeros(3, Z.shape[1], requires_grad=True); b = torch.zeros(3, requires_grad=True)
    cnt = torch.bincount(ytr, minlength=3).float(); w_kelas = (cnt.sum() / (3 * cnt.clamp(min=1)))
    opt = torch.optim.LBFGS([W, b], lr=lr, max_iter=epochs, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(Z @ W.T + b, ytr, weight=w_kelas) + wd * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    return W.detach(), b.detach(), mu, sd

def prediksi(W, b, mu, sd, X): return ((X - mu) / sd @ W.T + b).argmax(1)

def akurasi(yp, yt, grup):
    out = {'SEMUA': round(100 * float((yp == yt).float().mean()), 2)}
    for k in range(3):
        m = yt == k
        if m.any(): out[KELAS[k]] = round(100 * float((yp[m] == yt[m]).float().mean()), 2)
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fitur', required=True); ap.add_argument('--dev-meta', required=True); ap.add_argument('--out', required=True); ap.add_argument('--outk', required=True)
    ap.add_argument('--pred-fold', default=None, help='K/N (fold per convo_id): latih dev luar fold + eksternal, tulis prediksi fold K ke <out>/pred_fold.json lalu selesai'); ap.add_argument('--n-slr', type=int, default=3000); ap.add_argument('--n-tet', type=int, default=1500); ap.add_argument('--seed', type=int, default=3)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.outk, exist_ok=True); random.seed(a.seed); torch.manual_seed(a.seed)
    if os.path.exists(os.path.join(a.out, 'lid.safetensors')) and os.path.exists(os.path.join(a.out, 'lid.json')):
        j = json.load(open(os.path.join(a.out, 'lid.json'))); log('skip-done: lid ada', j.get('akurasi')); print(f"LID-SELESAI n=337 {json.dumps(j.get('akurasi'))}"); return
    rows = {}
    for l in open(os.path.join(a.fitur, 'index.tsv'), encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) >= 8: rows[p[0]] = dict(set=p[1], corpus=p[2], lang=int(p[3]), shard=p[6])
    dev = {os.path.splitext(r['audio_filename'])[0]: r for r in csv.DictReader(open(a.dev_meta, encoding='utf-8'), delimiter='\t')}
    dev_names = [n for n in rows if rows[n]['set'] == 'dev']; assert len(dev_names) == 337, len(dev_names)
    slr = [n for n in rows if rows[n]['corpus'] == 'slr92']; tet = [n for n in rows if rows[n]['corpus'] == 'tetelancingo']
    random.shuffle(slr); random.shuffle(tet); slr = slr[:a.n_slr]; tet = tet[:a.n_tet]
    log(f'dev {len(dev_names)} | slr92 {len(slr)} (azz) | tetelancingo {len(tet)} (nhi)')
    pilih = {n: rows[n]['shard'] for n in dev_names + slr + tet}; X = muat_x(a.fitur, pilih)
    def XY(names, lab=None): return torch.stack([X[n] for n in names]), torch.tensor([KELAS.index(lab or dev[n]['language']) for n in names])
    Xd, yd = XY(dev_names); Xs, ys = XY(slr, 'azz'); Xt, yt_ = XY(tet, 'nhi'); Xe = torch.cat([Xs, Xt]); ye = torch.cat([ys, yt_])
    hasil = {}
    if a.pred_fold:
        K, N = a.pred_fold.split('/'); K, N = int(K), int(N); byk = {}
        for lg in KELAS:
            cv = sorted(set(dev[n]['convo_id'] for n in dev_names if dev[n]['language'] == lg), key=lambda c: int(c) if c.isdigit() else c)
            for i, c in enumerate(cv): byk[(lg, c)] = 1 + i % N
        f = torch.tensor([byk[(dev[n]['language'], dev[n]['convo_id'])] for n in dev_names]); tr = f != K
        W, b, mu, sd = latih(torch.cat([Xd[tr], Xe]), torch.cat([yd[tr], ye])); yp = prediksi(W, b, mu, sd, Xd[~tr]); pr = torch.softmax(((Xd[~tr] - mu) / sd) @ W.T + b, 1)
        nm = [n for n, t in zip(dev_names, tr.tolist()) if not t]; pred = {n: KELAS[int(k)] for n, k in zip(nm, yp.tolist())}; prob = {n: {KELAS[j]: round(float(pr[i, j]), 4) for j in range(3)} for i, n in enumerate(nm)}
        akur = akurasi(yp, yd[~tr], None); json.dump({'pred': pred, 'prob': prob, 'akurasi': akur, 'fold': a.pred_fold}, open(os.path.join(a.out, 'pred_fold.json'), 'w'), indent=1)
        log(f'PRED-FOLD {a.pred_fold}: {len(pred)} klip, akurasi {akur}'); print(f'LID-PRED-SELESAI n={len(pred)} {json.dumps(akur)}', flush=True); return
    # (a) CV dev per convo (3 fold, seperti fold latih) + eksternal
    def fold_of(kolom, N):
        byk = {}
        for lg in KELAS:
            cv = sorted(set(dev[n][kolom] for n in dev_names if dev[n]['language'] == lg), key=lambda c: int(c) if c.isdigit() else c)
            for i, c in enumerate(cv): byk[(lg, c)] = i % N
        return torch.tensor([byk[(dev[n]['language'], dev[n][kolom])] for n in dev_names])
    for nama, kolom, N in (('convo', 'convo_id', 3), ('speaker', 'speaker', 2)):
        f = fold_of(kolom, N); yp = torch.full_like(yd, -1)
        for k in range(N):
            tr = f != k; W, b, mu, sd = latih(torch.cat([Xd[tr], Xe]), torch.cat([yd[tr], ye])); yp[f == k] = prediksi(W, b, mu, sd, Xd[f == k])
        hasil[f'cv_{nama}'] = akurasi(yp, yd, None); log(f'CV dev per {nama} ({N} fold, +eksternal): {hasil[f"cv_{nama}"]}')
        if nama == 'convo': salah = [(n, dev[n]['language'], KELAS[int(yp[i])]) for i, n in enumerate(dev_names) if yp[i] != yd[i]]; log('  salah:', salah[:12])
    # (c) eksternal saja → dev
    W, b, mu, sd = latih(Xe, ye); hasil['eksternal_saja'] = akurasi(prediksi(W, b, mu, sd, Xd), yd, None); log('eksternal saja → dev:', hasil['eksternal_saja'])
    # akhir: semua
    W, b, mu, sd = latih(torch.cat([Xd, Xe]), torch.cat([yd, ye])); hasil['latih_semua_dev'] = akurasi(prediksi(W, b, mu, sd, Xd), yd, None)
    save_file({'W': W.contiguous(), 'b': b.contiguous(), 'mu': mu.contiguous(), 'sd': sd.contiguous()}, os.path.join(a.out, 'lid.safetensors'))
    json.dump({'kelas': KELAS, 'fitur': 'mean+std frame encoder pra-proyeksi 2048 → 4096', 'akurasi': hasil, 'n_latih': {'dev': len(dev_names), 'slr92': len(slr), 'tet': len(tet)}}, open(os.path.join(a.out, 'lid.json'), 'w'), indent=1)
    json.dump(hasil, open(os.path.join(a.outk, 'lid_akurasi.json'), 'w'), indent=1)
    print(f'LID-SELESAI n=337 {json.dumps(hasil)}', flush=True)

if __name__ == '__main__': main()
