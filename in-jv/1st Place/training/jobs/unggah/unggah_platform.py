"""Unggah submission.zip ke situs lomba lewat browser headless (JS asli situs → Azure Blob).
Pakai: python unggah.py <zip> <smoke|normal> [catatan]
Log progres ke stdout; marker akhir: UNGGAH-SELESAI url=... | UNGGAH-GAGAL ...
"""
import sys, time, os
from playwright.sync_api import sync_playwright

CH = os.environ.get('CH_PATH') or None   # mesin Verda: chromium bawaan playwright
ZIP, MODE = sys.argv[1], sys.argv[2]
NOTE = sys.argv[3] if len(sys.argv) > 3 else ''
URL = 'https://competitions.mozilladatacollective.com/competitions/1/lost-in-transcription-in-jv/submissions/'
HERE = os.path.dirname(os.path.abspath(__file__))
# GERBANG IZIN (16 Sep 2026): submisi NORMAL masuk papan dan memakan jatah harian → hanya jalan bila user memberi izin
# eksplisit, dibuktikan dengan token hari itu di env. Tanpa token = smoke saja (aturan mutlak: nol submisi tanpa izin).
IZIN_TOKEN = 'v24-2okt2026'   # izin user 2 Okt 23:0x WIB: "cek ws pastikan tdk ada yg salah lalu kirim ke submisi normal" (paket WS k1_kemas/20261002T08wsk5) · lama: izin user 1 Okt 05:4x WIB: "kirim q" (paket Q k1_kemas/20260929T11Qk1) · lama: izin user 26 Sep 15:4x WIB: "submit v22 sekarang !!!!" · + 25 Sep 08:2x "opsi b, submit ke submisi ya, ok" (opsi B 51,6 GB) · izin user 24 Sep 23:0x WIB: "ok buat submisi untuk merebut pringkat 1 dan membeli informasi papan" → paket kolam vB8 (kemas_fp8/20260924T23kf7) (lama: intiB-24sep2026)
assert MODE == 'smoke' or (MODE == 'normal' and os.environ.get('IZIN_SUBMISI_NORMAL') == IZIN_TOKEN), \
    f'mode {MODE!r} ditolak: submisi normal butuh IZIN_SUBMISI_NORMAL={IZIN_TOKEN} (izin eksplisit user); selain itu hanya smoke'
assert os.path.isfile(ZIP), ZIP
print(f'[0s] zip={ZIP} bytes={os.path.getsize(ZIP)} mode={MODE}', flush=True)
t0 = time.time()
L = lambda m: print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, executable_path=CH)
    ctx = b.new_context(viewport={'width': 1200, 'height': 900}, storage_state=(os.environ.get('STATE_JSON') or os.path.join(HERE, 'state.json')))
    pg = ctx.new_page()
    pg.on('dialog', lambda d: (L(f'DIALOG: {d.message}'), d.accept()))
    pg.goto(URL, wait_until='networkidle', timeout=120000)
    if 'login' in pg.url:
        L('UNGGAH-GAGAL sesi login hilang'); sys.exit(1)
    form = pg.locator('form#id_form')
    L(f'form ada={form.count()} smoke-left={form.get_attribute("data-smoke-left")} normal-left={form.get_attribute("data-any-normal-left")}')
    # buka modal bila ada tombol
    try:
        pg.get_by_text('Make new submission', exact=False).first.click(timeout=5000)
        pg.wait_for_timeout(1000)
    except Exception as e:
        L(f'(tanpa klik modal: {str(e)[:60]})')
    form.locator('input[type=file]').set_input_files(ZIP)
    L('file terpasang')
    if MODE == 'smoke':
        form.get_by_role('button', name='Smoke test', exact=False).click()
    else:
        form.get_by_role('button', name='Normal submission', exact=False).click()
    pg.wait_for_timeout(500)
    st = pg.evaluate("() => { const d = Alpine.$data(document.getElementById('id_form')); return {smoke: d.isSmokeTest, state: d.state, err: d.errors, file: d.file && d.file.name} }")
    L(f'state awal: {st}')
    assert st['smoke'] == (MODE == 'smoke'), st
    assert st['file'] and st['file'].endswith('.zip'), st
    if NOTE:
        form.locator('#id_private_note').fill(NOTE)
    btns = form.locator('button[type=submit]')
    L('tombol submit: ' + repr([btns.nth(i).inner_text().strip() for i in range(btns.count())]))
    vis = [i for i in range(btns.count()) if btns.nth(i).is_visible()]
    assert vis, 'tombol submit tak terlihat'
    btns.nth(vis[-1]).click()
    last = -1
    while True:
        time.sleep(10)
        try:
            d = pg.evaluate("() => { const d = Alpine.$data(document.getElementById('id_form')); return {state: d.state, pct: d.uploadPercentage, err: d.errors, uuid: d.codeJobUuid} }")
        except Exception as e:
            # navigasi (form POST → halaman status) membuat evaluate gagal
            pg.wait_for_load_state('networkidle', timeout=120000)
            L(f'navigasi → {pg.url}')
            break
        if d['pct'] != last or d['state'] not in ('uploading',):
            L(f"state={d['state']} {d['pct']}% uuid={d['uuid']} err={d['err']!r}")
            last = d['pct']
        if d['state'] == 'uploading': pernah_unggah = True
        # 6 Sep (smoke v5 id-954): setelah 95% form KEMBALI ke pending/uuid None tanpa navigasi padahal submisi sudah tercatat
        # di server → skrip lama menunggu 3 jam. Kini: pernah 'uploading' lalu 'pending' tanpa uuid = selesai → verifikasi di daftar.
        if globals().get('pernah_unggah') and d['state'] == 'pending' and not d['uuid']:
            L('form kembali ke pending setelah unggah → anggap terkirim; verifikasi di daftar submisi'); break
        if d['state'] == 'failed':
            L(f"UNGGAH-GAGAL {d['err']}"); pg.screenshot(path=os.path.join(HERE, 'gagal.png')); sys.exit(2)
        if time.time() - t0 > float(os.environ.get('BATAS_JAM', '3')) * 3600:
            L('UNGGAH-GAGAL timeout 3 jam'); sys.exit(3)
    pg.wait_for_timeout(3000)
    L('TEKS: ' + ' '.join(pg.inner_text('body').split())[:1200])
    pg.screenshot(path=os.path.join(HERE, 'sesudah.png'), full_page=True)
    ctx.storage_state(path=(os.environ.get('STATE_JSON') or os.path.join(HERE, 'state.json')))
    L(f'UNGGAH-SELESAI url={pg.url}')
    b.close()
