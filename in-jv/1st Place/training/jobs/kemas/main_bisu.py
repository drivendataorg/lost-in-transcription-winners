"""main.py paket (pembungkus BISU) — standar log track Nahuatl (`track-nahuatl/harness/safe_submission_entry.py`, disalin 24 Sep 2026).
Checklist resmi: "Submission does not print or log any information about the test dataset"; log ditinjau panitia.
Inferensi sebenarnya = inference_impl.py (kode v13 apa adanya). SEMUA stdout/stderr (Python + native + subproses) dibuang ke /dev/null;
log platform hanya literal tetap: inference starting / running (tiap 120 dtk) / complete / failed. Eksepsi tetap menggagalkan job (exit ≠ 0).
LIT_VERBOSE=1 (HANYA diset uji runtime lokal k1_kemas utk gerbang DEGRADASI/ANGGARAN; platform tak pernah mengesetnya) → tanpa pembisuan."""
import os
from pathlib import Path
import runpy
import sys
import threading

EVENTS = frozenset(('inference starting', 'inference running', 'inference complete', 'inference failed'))


def main():
    root = Path(__file__).resolve().parent
    if os.environ.get('LIT_VERBOSE') == '1':
        runpy.run_path(str(root / 'inference_impl.py'), run_name='__main__'); return 0
    sys.stdout.flush(); sys.stderr.flush()
    status_fd = os.dup(1)
    stop = threading.Event()

    def event(message):
        if message not in EVENTS: raise ValueError('Invalid status event')
        os.write(status_fd, (message + '\n').encode('ascii'))

    def heartbeat():
        while not stop.wait(120): event('inference running')

    event('inference starting')
    with open(os.devnull, 'w') as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    failed = False
    try:
        runpy.run_path(str(root / 'inference_impl.py'), run_name='__main__')
    except SystemExit as exc:
        failed = exc.code not in (None, 0)
    except BaseException:
        failed = True
    finally:
        stop.set(); thread.join(timeout=5)
        event('inference failed' if failed else 'inference complete')
        os.close(status_fd)
    return 1 if failed else 0


if __name__ == '__main__': raise SystemExit(main())
