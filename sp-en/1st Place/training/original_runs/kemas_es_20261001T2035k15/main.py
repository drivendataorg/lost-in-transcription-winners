"""Lost in Transcription es-en — PEMBUNGKUS LOG AMAN (v5, 21 Sep 2026; pola sesi nah harness/safe_submission_entry.py).
Aturan resmi: "Submission does not print or log any information about the test dataset" + log ditinjau "to prevent data exfiltration".
Maka SELURUH stdout/stderr (Python & native: transformers, ctranslate2, ffmpeg) dialihkan ke /dev/null; log platform hanya berisi
literal tetap: 'inference starting' / 'inference running' (denyut tiap 300 dtk, berbasis waktu; 22 Sep: entrypoint panitia sendiri memakai ±439 dari 500 baris log → sisakan ruang utk jejak galat) / 'inference complete' / 'inference failed'.
Saat gagal: hanya NAMA kelas eksepsi + nomor baris kode kita (tanpa pesan eksepsi, yang bisa memuat turunan data) — info kode, bukan data.
Inferensi sebenarnya = inferensi.py (dijalankan runpy sebagai __main__). LIT_LOG_VERBOSE=1 hanya dipasang pada uji lokal kita di devset."""
import os
from pathlib import Path
import runpy
import sys
import threading
import traceback

EVENTS = frozenset(('inference starting', 'inference running', 'inference complete', 'inference failed'))


def main():
    impl = Path(__file__).resolve().parent / 'inferensi.py'
    if os.environ.get('LIT_LOG_VERBOSE') == '1':   # hanya uji devset lokal kita; platform tak pernah memasangnya
        runpy.run_path(str(impl), run_name='__main__'); return 0
    sys.stdout.flush(); sys.stderr.flush()
    status_fd = os.dup(1)
    stop = threading.Event()

    def event(message, extra=''):
        if message not in EVENTS: raise ValueError('Invalid status event')
        os.write(status_fd, (message + extra + '\n').encode('ascii', 'replace'))

    def heartbeat():
        while not stop.wait(300): event('inference running')

    event('inference starting')
    with open(os.devnull, 'w') as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    failed, extra = False, ''
    try:
        runpy.run_path(str(impl), run_name='__main__')
    except SystemExit as exc:
        failed = exc.code not in (None, 0)
        if failed: extra = ': SystemExit'
    except BaseException as exc:
        failed = True
        baris = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename.endswith(('inferensi.py', 'lit_es.py'))]
        extra = f': {type(exc).__name__}' + (f' inferensi/lit_es baris {baris[-1]}' if baris else '')
    finally:
        stop.set(); thread.join(timeout=5)
        event('inference failed' if failed else 'inference complete', extra if failed else '')
        os.close(status_fd)
    return 1 if failed else 0


if __name__ == '__main__': raise SystemExit(main())
