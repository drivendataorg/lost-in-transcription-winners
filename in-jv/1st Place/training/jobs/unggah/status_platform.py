"""Cetak status semua submisi (normal + smoke) dari halaman Submissions. Satu baris per submisi."""
import sys, re, os
from playwright.sync_api import sync_playwright
CH = os.environ.get('CH_PATH') or None   # mesin Verda: chromium bawaan playwright
HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get('STATUS_URL') or 'https://competitions.mozilladatacollective.com/competitions/1/lost-in-transcription-in-jv/submissions/'   # 1 Okt: STATUS_URL = halaman submisi track lain (baca saja)
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, executable_path=CH)
    ctx = b.new_context(viewport={'width': 1200, 'height': 900}, storage_state=(os.environ.get('STATE_JSON') or os.path.join(HERE, 'state.json')))
    pg = ctx.new_page()
    pg.goto(URL, wait_until='networkidle', timeout=90000)
    if 'login' in pg.url:
        print('SESI-HILANG'); sys.exit(1)
    t = ' '.join(pg.inner_text('body').split())
    m = re.search(r'Submissions used (\d+ of \d+)', t); print('JATAH', m.group(1) if m else '?')
    for row in pg.query_selector_all('tr'):
        s = ' '.join(row.inner_text().split())
        if re.search(r'\bid-\d+\b', s):
            print('ROW', s[:300])
    b.close()
