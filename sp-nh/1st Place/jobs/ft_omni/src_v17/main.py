"""Production main.py wrapper: fixed status events, no dataset-derived logs.

Package inference as inference_impl.py. Native stdout/stderr and Python prints
are silenced; the trusted heartbeat writes only fixed literals to a saved fd.
An inference exception still fails the job with a nonzero exit code.
"""
import os
from pathlib import Path
import runpy
import sys
import threading

EVENTS = frozenset(('inference starting', 'inference running', 'inference complete', 'inference failed'))


def main():
    root = Path(__file__).resolve().parent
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
