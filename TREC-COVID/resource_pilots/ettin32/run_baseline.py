"""Serial current-model control, after the Ettin measurements finish."""
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

if __name__ == '__main__':
    status = json.loads((HERE/'run_status.json').read_text())
    if len(status) != 6 or any(s.get('returncode') != 0 for s in status):
        raise ValueError('Finish/review Ettin configurations before control timing')
    for device in ['cpu','mps']:
        with (HERE/f'minilm_control_{device}.log').open('w') as stream:
            subprocess.run([str(ROOT/'.venv-semantic/bin/python'),'-u',str(HERE/'baseline.py'),
                '--device',device],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=180)
        print('Matched MiniLM',device,'complete',flush=True)
