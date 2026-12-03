"""Konverter ejaan Nahuatl → konvensi lomba (u=/w/, k=/k/, s=/s/; kata Spanyol tetap ejaan Spanyol).
Sumber leksikon Spanyol: WSP spanish_sentence + lid //spa + wordfreq es (zipf ≥ ZIPF_MIN). Token yang ada di leksikon Spanyol → tidak disentuh.
Pakai: konvensi.terapkan(teks) ; CLI: python konvensi.py --uji-dev  (idempotensi pada referensi dev)"""
import csv, json, os, re, sys, collections
WSP=os.path.join(os.environ.get('LIT_DATA','.'),'lomba-transkripsi/nahuatl/tetelancingo_nahuatl/corpus.tsv')
LEX_CACHE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'leksikon_spa.json'); ZIPF_MIN=3.5
PUNCT='.,?!¿¡";:…()[]'
def _strip(w): return w.lower().strip(PUNCT)
NAH_CACHE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'leksikon_nah.json')
SPA_KUAT_CACHE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'spa_kuat.json'); ZIPF_KUAT=4.5
def bangun_nah():
    """NAH: kata → [n_tag_nhi, n_tag_spa] dari lid WSP (tag anotator bising: 'porque' dsb. kadang //nhi)."""
    cnt={}
    for x in csv.DictReader(open(WSP,encoding='utf-8'),delimiter='\t'):
        for t in x['lid_tokens'].split():
            w=_strip(t.split('//')[0]); tag=t.split('//')[-1]
            if not w: continue
            c=cnt.setdefault(w,[0,0])
            if tag=='nhi' or (tag=='adapted-spanish-loan' and w not in LEX): c[0]+=1   # pinjaman teradaptasi non-leksikon (quemeh→kemej, queh→kej) dieja cara Nahuatl di devset; yang kata Spanyol asli (habas, corral) tetap Spanyol
            elif tag=='spa': c[1]+=1
    cnt={w:c for w,c in cnt.items() if c[0]>0}
    json.dump(cnt,open(NAH_CACHE,'w'),ensure_ascii=False)
    try:
        from wordfreq import zipf_frequency
        kuat=sorted(w for w in cnt if zipf_frequency(w,'es')>=ZIPF_KUAT)
    except ImportError: kuat=[]
    json.dump(kuat,open(SPA_KUAT_CACHE,'w'),ensure_ascii=False); return cnt
def bangun_leksikon():
    lex=set()
    for x in csv.DictReader(open(WSP,encoding='utf-8'),delimiter='\t'):
        for w in x['spanish_sentence'].split(): lex.add(_strip(w))
        for t in x['lid_tokens'].split():
            if t.endswith('//spa'): lex.add(_strip(t.split('//')[0]))
    try:
        from wordfreq import top_n_list, zipf_frequency
        for w in top_n_list('es', 80000):
            if zipf_frequency(w,'es')>=ZIPF_MIN: lex.add(w.lower())
    except ImportError: print('wordfreq tak ada; leksikon hanya WSP', file=sys.stderr)
    lex-= {''}
    json.dump(sorted(lex),open(LEX_CACHE,'w'),ensure_ascii=False); return lex
LEX=set(json.load(open(LEX_CACHE))) if os.path.exists(LEX_CACHE) else bangun_leksikon()
NAH=json.load(open(NAH_CACHE)) if os.path.exists(NAH_CACHE) else bangun_nah()
SPA_KUAT=set(json.load(open(SPA_KUAT_CACHE))) if os.path.exists(SPA_KUAT_CACHE) else set()
PMIN=5
PREFIKS={w[:L] for w in LEX if len(w)>=PMIN for L in range(PMIN,len(w)+1)}   # awalan kata Spanyol ≥5 huruf (akar Spanyol dalam kata campuran dilindungi)
def _lindungi(core):
    """Kembalikan daftar bool per karakter: True = bagian akar Spanyol (jangan dikonversi)."""
    n=len(core); prot=[False]*n
    for i in range(n):
        for L in range(min(n-i,24),PMIN-1,-1):
            if core[i:i+L] in PREFIKS:
                for j in range(i,i+L): prot[j]=True
                break
    for i in range(n-1):   # digraf 'ch': h setelah c terlindungi ikut terlindungi (jangan jadi j)
        if prot[i] and core[i]=='c' and core[i+1]=='h': prot[i+1]=True
    return prot
# Kata Nahuatl yang kebetulan ada di leksikon Spanyol (homograf) → tetap dikonversi. Diisi dari bukti dev/WSP, bukan tebakan.
PAKSA_NAH=set()
def nah(w):
    w=re.sub(r'qu(?=[eiéí])','k',w)
    w=re.sub(r'c(?=[aouáóú])','k',w)
    w=re.sub(r'c(?![heiéí])','k',w)          # c di akhir kata / sebelum konsonan selain h
    w=re.sub(r'(?<!c)hu','u',w); w=w.replace('tz','ts').replace('z','s').replace('kw','ku').replace('w','u')
    w=re.sub(r'(?<!c)h','j',w)          # saltillo: devset SEMUA varian menulis j (tejua, ojkon, yej); h hanya di kata Spanyol
    w=re.sub(r'(?<=[aeiou])uh(?=[^aeiou]|$)','u',w)   # cauhtli → cautli ? (diuji pada dev; nonaktifkan bila salah)
    return w
def token(w):
    core=_strip(w)
    if w[:1] in '[(': return w   # tag [laugh]/(???) dibuang normalizer
    if not core or not re.search(r'qu|c|z|hu|w|tz|uh|h',core): return w
    nah_dikenal = core in PAKSA_NAH or (core in NAH and NAH[core][0] > NAH[core][1] and core not in SPA_KUAT)
    if core in LEX and not nah_dikenal: return w
    # pertahankan kapital awal + tanda baca pinggir
    pre=w[:len(w)-len(w.lstrip(PUNCT))]; suf=w[len(w.rstrip(PUNCT)):] if w.rstrip(PUNCT)!=w else ''
    mid=w[len(pre):len(w)-len(suf)] if suf else w[len(pre):]
    low=mid.lower(); prot=[False]*len(low) if nah_dikenal else _lindungi(low)
    if any(prot):   # konversi hanya segmen tak terlindungi
        segs=[]; i=0
        while i<len(low):
            j=i
            while j<len(low) and prot[j]==prot[i]: j+=1
            segs.append(low[i:j] if prot[i] else nah(low[i:j])); i=j
        baru=''.join(segs)
    else: baru=nah(low)
    if mid[:1].isupper(): baru=baru[:1].upper()+baru[1:]
    return pre+baru+suf
def terapkan(teks):
    out=[]; awal=True
    for w in teks.split():
        core=_strip(w)
        if core and w.lstrip(PUNCT)[:1].isupper() and not awal: out.append(w)   # kapital di tengah kalimat = nama diri → biarkan
        else: out.append(token(w))
        awal=bool(re.search(r'[.!?…]$',w))
    return ' '.join(out)
if __name__=='__main__':
    if '--bangun' in sys.argv: LEX=bangun_leksikon(); NAH=bangun_nah(); print('leksikon spa',len(LEX),'nah',len(NAH))
    if '--uji-dev' in sys.argv:
        rows=list(csv.DictReader(open(os.path.join(os.environ.get('LIT_DATA','.'),'dev_metadata.tsv'),encoding='utf-8'),delimiter='\t'))
        ubah=collections.Counter(); per=collections.Counter(); tot=collections.Counter()
        for r in rows:
            ws=r['transcript'].split(); ts=terapkan(r['transcript']).split()
            for w,t in zip(ws,ts):
                tot[r['language']]+=1
                if t!=w: ubah[(w,t)]+=1; per[r['language']]+=1
        print('leksikon spa',len(LEX),'| token dev berubah (harusnya ≈0):',{k:f'{per[k]}/{tot[k]}' for k in tot})
        for (a,b),n in ubah.most_common(40): print(f'{n:3d} {a} -> {b}')
