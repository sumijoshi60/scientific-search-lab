"""Publish immutable source packets while public-source retrieval is running."""
import contextlib
import io
import importlib
import json
from pathlib import Path
import time

import build_packets

HERE = Path(__file__).resolve().parent


def main():
    previous = None
    while True:
        with contextlib.redirect_stdout(io.StringIO()):
            importlib.reload(build_packets)
            build_packets.main()
        current = json.loads((HERE / 'packet_progress.json').read_text())
        if current != previous:
            print(json.dumps(current), flush=True)
            previous = current
        if (HERE / 'packets_complete.json').exists():
            print('Packet watcher completed.', flush=True)
            return
        time.sleep(5)


if __name__ == '__main__':
    main()
