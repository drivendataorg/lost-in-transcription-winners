#!/usr/bin/env python3
"""lib_extra.py — penulis artefak format-EXTRA untuk t0_varian0.sh, SATU sumber kebenaran.

KENAPA ADA: 12 Sep 2026 gerbang t0 `20260912T1300t0` MATI di `extra-skema` karena collage_train.jsonl-ku
hanya berkolom {id,sumber,audio,text,text_raw,tag}. Skema yang diminta t0 (dibaca dari berkas yang SUDAH
terbukti lolos, `raw/jatengsin3_train.jsonl`):
    wajib = {audio, text, duration, prompt, ref, tag}   ← dan SEMUA baris wajib ber-set-kunci sama
    audio   : path ABSOLUT $LIT_DATA/wav/<nama>/<berkas>   (diperiksa os.path.isfile di mesin)
    text    : "language <TAG><asr_text><teks>"
    duration: int MILIDETIK, wajib 400 <= d <= 30500
    prompt  : ''    ref: teks    tag: label bahasa
Supaya kesalahan yang sama tidak terulang di pipa mana pun, penulis ini dipakai BERSAMA oleh
c1_collage.sh dan c4_podcast.sh. Klip di luar rentang durasi DIBUANG dan DIHITUNG (bukan disenyapkan).
"""
import json, os, wave


def lit_data():
    """Working folder of the jobs (was the data disk of the original cloud VMs)."""
    d = os.environ.get('LIT_DATA')
    if not d:
        raise SystemExit('LIT_DATA is not set: export LIT_DATA=<working folder> (see README, "Run training")')
    return d.rstrip('/')


def kelas_lang(teks):
    """Tag bahasa utk kolom `tag`/`text`: 'Javanese' bila mayoritas kata Jawa, selain itu 'Indonesian'."""
    import re
    JV = {"ora", "iki", "kui", "kuwi", "opo", "sing", "wis", "wes", "nek", "ono", "ana", "iso", "karo",
          "aku", "kowe", "dewe", "dhewe", "ngono", "ki", "piye", "kepiye", "mari", "lah", "ta", "kok",
          "arep", "mau", "sak", "duwe", "gak", "nggak", "sesuk", "wingi", "saiki", "mrene", "mrono",
          "endi", "pira", "piro", "sopo", "sapa", "keno", "kudu", "ae", "wae", "kon", "tak", "yo"}
    w = [x.lower().strip('.,!?";:') for x in re.findall(r"[\w'-]+", teks)]
    if not w:
        return 'Indonesian'
    return 'Javanese' if sum(1 for x in w if x in JV) / len(w) >= 0.30 else 'Indonesian'


def tulis_extra(man_isi, keluar, nama, dir_wav, wav_klip):
    """man_isi: iterable baris manifest {id, audio ('wav/<berkas>'), text_raw}.
    keluar: path jsonl EXTRA. nama: nama sumber (mis. 'collage'/'podcast').
    dir_wav: direktori klip di mesin (mis. $LIT_DATA/out_collage/wav). wav_klip: prefix di EXTRA (mis. 'wav_%s')."""
    D = lit_data()
    n = 0
    buang_dur = 0
    kurang = 0
    with open(keluar, 'w', encoding='utf-8') as f:
        for l in man_isi:
            if not l.strip():
                continue
            r = json.loads(l)
            teks = str(r.get('text_raw') or r.get('ref') or '').strip()
            if not teks:
                kurang += 1
                continue
            berkas = os.path.basename(r['audio'])
            wp = os.path.join(dir_wav, berkas)
            if not os.path.isfile(wp):
                kurang += 1
                continue
            try:
                with wave.open(wp) as w:
                    ms = int(round(w.getnframes() / w.getframerate() * 1000))
            except Exception:
                kurang += 1
                continue
            if not (400 <= ms <= 30500):
                buang_dur += 1
                continue
            tag = kelas_lang(teks)
            f.write(json.dumps({
                'id': r['id'], 'sumber': nama,
                'audio': f"{D}/wav/{nama}/{berkas}", 'audio_aug': None,
                'text': f"language {tag}<asr_text>{teks}", 'prompt': '',
                'duration': ms, 'ref': teks, 'tag': tag,
                'convo': None, 'speaker': None,
            }, ensure_ascii=False) + '\n')
            n += 1
    print(f'EXTRA {nama}: {n} baris ditulis · dibuang krn durasi {buang_dur} · kurang berkas/teks {kurang}',
          flush=True)
    # ===== GERBANG MEMERIKSA DIRINYA SENDIRI (12 Sep 2026) =====
    # Pelajaran yang membunuh gerbang t0 `20260912T1300t0`: berkas EXTRA-ku tak sesuai kontrak penerima
    # (kolom wajib {audio,text,duration,prompt,ref,tag}, audio ABSOLUT, duration int 400–30500, teks
    # ber-`<asr_text>`) dan mesin mati 4 menit setelah terbang. Waktu itu aku MEMANG menguji — tapi ujiannya
    # hidup di kepalaku, bukan di kode. Disiplin Fable: "kalau sebuah aturan hanya ada di kepalaku, anggap
    # aturan itu belum ada". Jadi kontrak penerima sekarang diperiksa DI SINI, setiap kali berkas ditulis.
    rows = [json.loads(l) for l in open(keluar, encoding='utf-8') if l.strip()]
    assert rows, f'EXTRA {nama}: berkas kosong'
    wajib = {'audio', 'text', 'duration', 'prompt', 'ref', 'tag'}
    kunci = set(rows[0])
    assert wajib <= kunci, f'EXTRA {nama}: kolom wajib hilang {sorted(wajib - kunci)}'
    for i, r in enumerate(rows):
        assert set(r) == kunci, f'EXTRA {nama}: kunci baris {i} beda {sorted(set(r) ^ kunci)}'
        assert isinstance(r['duration'], int) and 400 <= r['duration'] <= 30500, f'EXTRA {nama}: duration baris {i} = {r.get("duration")}'
        assert '<asr_text>' in r['text'], f'EXTRA {nama}: teks baris {i} tanpa <asr_text>'
        assert r['audio'].startswith(f'{D}/wav/'), f'EXTRA {nama}: audio baris {i} tidak absolut: {r["audio"]}'
    assert not any(r.get('sumber') == 'dev' for r in rows), f'EXTRA {nama}: KEBOCORAN dev'
    print(f'EXTRA {nama}: LULUS kontrak penerima ({len(rows)} baris, {len(kunci)} kolom)', flush=True)
    return n
